#import "Session.h"
#include "../../flash/ChatRequest.hpp"
#include <functional>
#include <mutex>

namespace {
using millie2::Json;
using millie2::flash::alias;
NSString *text(const std::string &value) {
    auto *result=[[NSString alloc] initWithBytes:value.data() length:value.size() encoding:NSUTF8StringEncoding];
    if(!result)throw std::invalid_argument("Expected UTF-8 text");
    return result;
}
NSDictionary *chatRequest(const Json &body) {
    auto requestBody=millie2::flash::chatRequest(body);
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
        if(argc!=6 && argc!=7)throw std::invalid_argument("Expected model, Metal profile, cache directory, port and model identity");
        int port=std::stoi(argv[4]);
        if(port<1 || port>65535)throw std::invalid_argument("Invalid port");
        MillieFlashSession *session=[[MillieFlashSession alloc] initWithPath:text(argv[1])
            profile:[NSURL fileURLWithPath:text(argv[2])] cache:[NSURL fileURLWithPath:text(argv[3])]
            hyperconnectionPrecision:argc==7?text(argv[6]):nil];
        std::mutex inference;
        httplib::Server server;
        millie2::chatMetadata(server,alias,argv[5],1048576,{{"backend","metal"},{"attention","streamed"},
            {"resident_experts",64},{"expert_bias",0.5},{"exception",false},{"kv_type","Q8_0"},
            {"hyperconnection_precision",session.hyperconnectionPrecision.UTF8String},
            {"resident_tokens",65536},{"bias_std",0.5}});
        server.Post("/tokenize",[&](const auto &req,auto &res){@autoreleasepool {try{
            auto body=Json::parse(req.body);
            auto tokens=[session tokenize:text(body.value("content",body.value("prompt",std::string())))];
            Json ids=Json::array();for(NSNumber *token in tokens)ids.push_back(token.intValue);
            millie2::respond(res,{{"tokens",ids}});
        }catch(const std::exception &e){millie2::respond(res,{{"error",{{"message",e.what()}}}},400);}}});
        server.Post("/v1/chat/completions",[&](const auto &req,auto &res){@autoreleasepool {try{
            auto body=Json::parse(req.body);
            NSDictionary *request=chatRequest(body);
            auto tools=body.value("tools",Json::array());
            const size_t prompt=[session promptLength:request];
            if(prompt>=1048576)throw std::invalid_argument("Prompt fills the 1M context");
            // Without max_tokens the reply may run to the end of the context.
            size_t budget=request[@"max_tokens"]?[request[@"max_tokens"] unsignedIntegerValue]:1048576-prompt;
            if(prompt+budget>1048576)throw std::invalid_argument("Prompt and requested output exceed the 1M context");
            res.set_chunked_content_provider("text/event-stream",[&,request,budget,tools=std::move(tools)](size_t,httplib::DataSink &sink){@autoreleasepool {
                return millie2::streamTextReply(sink,"chatcmpl-"+std::string(NSUUID.UUID.UUIDString.UTF8String),alias,[request[@"promptTemplate"][@"thinkingBudgetTokens"] intValue]>0,tools,budget,[&](auto emit,std::function<bool()> &disconnected){
                    // One request runs at a time. A client that leaves while
                    // queued or during prefill releases the model at the next batch.
                    std::lock_guard guard(inference);
                    if(disconnected())throw std::runtime_error("Client disconnected");
                    NSMutableDictionary *current=[request mutableCopy];
                    current[@"shouldStop"]=^BOOL{return disconnected();};
                    // Pin the formatted turn before appending the assistant generation marker.
                    auto result=[session reply:current delta:^(NSString *piece){emit(std::string(piece.UTF8String));}];
                    size_t cached=[result[@"promptTokensReused"] unsignedIntegerValue];
                    return millie2::ChatUsage{[result[@"promptTokens"] unsignedIntegerValue],[result[@"estimatedTokens"] unsignedIntegerValue],cached};
                });
            }});
        }catch(const std::exception &e){millie2::respond(res,{{"error",{{"message",e.what()}}}},400);}}});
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
