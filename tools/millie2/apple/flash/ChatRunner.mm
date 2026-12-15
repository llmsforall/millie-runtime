#import "Session.h"
#include "../../flash/ChatRequest.hpp"
#include "../../ChatProtocol.hpp"
#include <functional>
#include <mutex>

namespace {
using millie2::Json;
NSString *text(const std::string &value) {
    auto *result=[[NSString alloc] initWithBytes:value.data() length:value.size() encoding:NSUTF8StringEncoding];
    if(!result)throw std::invalid_argument("Expected UTF-8 text");
    return result;
}
NSDictionary *chatRequest(const Json &body,bool vision,const std::string &model) {
    auto requestBody=millie2::flash::chatRequest(body,vision,model);
    if (auto mode=body.find("flash_prefill"); mode!=body.end()) {
        if (!mode->is_string() || (*mode!="auto" && *mode!="narrow" && *mode!="wide"))
            throw std::invalid_argument("flash_prefill must be auto, narrow, or wide");
        requestBody["flashPrefill"]=*mode;
    }
    std::string normalized=requestBody.dump();
    auto *data=[NSData dataWithBytes:normalized.data() length:normalized.size()];
    NSDictionary *request=[NSJSONSerialization JSONObjectWithData:data options:NSJSONReadingMutableContainers error:nil];
    if(!request)throw std::invalid_argument("Invalid Flash request");
    for(NSMutableDictionary *turn in request[@"messages"]){
        if(NSString *reason=turn[@"reasoning"])turn[@"reasoning"]=[reason stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    }
    return request;
}
}

int main(int argc,char **argv) {
    @autoreleasepool {try{
        if(argc<6)throw std::invalid_argument("Expected model, Metal profile, cache directory, port and model identity");
        NSString *precision=nil,*projector=nil;
        int next=6;
        if(next<argc && std::string(argv[next])!="--mmproj")precision=text(argv[next++]);
        if(next<argc && std::string(argv[next])=="--mmproj" && next+2==argc){
            projector=text(argv[next+1]);
            next+=2;
        }
        if(next!=argc)throw std::invalid_argument("Expected optional precision and --mmproj PROJECTOR");
        int port=std::stoi(argv[4]);
        if(port<1 || port>65535)throw std::invalid_argument("Invalid port");
        MillieFlashSession *session=[[MillieFlashSession alloc] initWithPath:text(argv[1])
            profile:[NSURL fileURLWithPath:text(argv[2])] cache:[NSURL fileURLWithPath:text(argv[3])]
            hyperconnectionPrecision:precision];
        if(projector)[session setVisionProjectorPath:projector];
        const auto model=millie2::flash::modelAlias(argv[1]);
        std::mutex inference;
        httplib::Server server;
        const int residentExperts=getenv("PHONE_FLASH_RESIDENTS")?std::stoi(getenv("PHONE_FLASH_RESIDENTS")):64;
        const double expertBias=getenv("PHONE_BIAS")?std::stod(getenv("PHONE_BIAS")):0.5;
        const bool hasException=getenv("PHONE_FLASH_ONE_EXEMPT")!=nullptr;
        const int rbaBlocks=getenv("PHONE_RBA_BLOCKS")?std::stoi(getenv("PHONE_RBA_BLOCKS")):16384;
        const double rbaBias=getenv("PHONE_RBA_BIAS")?std::stod(getenv("PHONE_RBA_BIAS")):0.5;
        millie2::chatMetadata(server,model,argv[5],1048576,{{"backend","metal"},{"attention","streamed"},
            {"resident_experts",residentExperts},{"expert_bias",expertBias},{"exception",hasException},{"kv_type","Q8_0"},
            {"hyperconnection_precision",session.hyperconnectionPrecision.UTF8String},
            {"resident_tokens",4*rbaBlocks},{"bias_std",rbaBias}},projector!=nil);
        server.Post("/tokenize",[&](const auto &req,auto &res){@autoreleasepool {try{
            auto body=Json::parse(req.body);
            auto tokens=[session tokenize:text(body.value("content",body.value("prompt",std::string())))];
            Json ids=Json::array();for(NSNumber *token in tokens)ids.push_back(token.intValue);
            millie2::respond(res,{{"tokens",ids}});
        }catch(const std::exception &e){millie2::respond(res,{{"error",{{"message",e.what()}}}},400);}}});
        auto responses=millie2::responseRoutes(server);
        server.Post(R"(/v1/(chat/completions|responses))",[&](const auto &req,auto &res){@autoreleasepool {try{
            millie2::ChatProtocol protocol(req,responses);
            const auto &body=protocol.body;
            NSDictionary *request=chatRequest(body,projector!=nil,model);
            if(projector){
                std::lock_guard guard(inference);
                request=[session prepareVisionInput:request];
            }
            auto tools=body.value("tools",Json::array());
            const size_t prompt=[session promptLength:request];
            if(prompt>=1048576)throw std::invalid_argument("Prompt fills the 1M context");
            // Without max_tokens the reply may run to the end of the context.
            size_t budget=request[@"max_tokens"]?[request[@"max_tokens"] unsignedIntegerValue]:1048576-prompt;
            if(prompt+budget>1048576)throw std::invalid_argument("Prompt and requested output exceed the 1M context");
            millie2::serveChatReply(req,res,std::move(protocol),NSUUID.UUID.UUIDString.UTF8String,model,
                [request[@"promptTemplate"][@"thinkingBudgetTokens"] intValue]>0,std::move(tools),budget,
                [&,request](const millie2::EmitReply &emit,const millie2::StopReply &disconnected){@autoreleasepool {
                    std::lock_guard guard(inference);
                    if(disconnected())throw std::runtime_error("Client disconnected");
                    NSMutableDictionary *current=[request mutableCopy];
                    current[@"shouldStop"]=^BOOL{return disconnected();};
                    auto result=[session reply:current delta:^(NSString *piece){emit(std::string(piece.UTF8String));}];
                    return millie2::ChatUsage{[result[@"promptTokens"] unsignedIntegerValue],
                        [result[@"estimatedTokens"] unsignedIntegerValue],[result[@"promptTokensReused"] unsignedIntegerValue]};
                }});
        }catch(const millie2::PreviousResponseNotFound &e){millie2::respond(res,{{"error",{{"message",e.what()}}}},404);}catch(const std::exception &e){millie2::respond(res,{{"error",{{"message",e.what()}}}},400);}}});
        // Delete a conversation's cached prefix once a client is done with it.
        server.Delete(R"(/v1/conversations/(.+))",[&](const auto &req,auto &res){@autoreleasepool {try{
            std::lock_guard guard(inference);
            [session discardConversation:text(req.matches[1].str())];
            millie2::respond(res,{{"deleted",true}});
        }catch(const std::exception &e){millie2::respond(res,{{"error",{{"message",e.what()}}}},400);}}});
        if(!server.listen("127.0.0.1",port))throw std::runtime_error("Could not listen on localhost");
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}}
    return 0;
}
