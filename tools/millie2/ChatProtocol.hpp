#pragma once
#include "ChatHTTP.hpp"
#include "Responses.hpp"
#include <list>
#include <memory>

namespace millie2 {
using StopReply=std::function<bool()>;
using EmitReply=std::function<void(const std::string &)>;
using GenerateReply=std::function<ChatUsage(const EmitReply &,const StopReply &)>;

struct PreviousResponseNotFound : std::runtime_error {
    PreviousResponseNotFound() : std::runtime_error("Previous response not found in this serving session") {}
};

class ResponseStore {
    struct Record {
        std::string id;
        std::string input;
        std::string response;
    };
    std::mutex mutex;
    std::list<Record> records;
    std::map<std::string,std::list<Record>::iterator> index;
    size_t bytes=0;

    void erase(std::list<Record>::iterator record) {
        bytes-=record->input.size()+record->response.size();
        index.erase(record->id);
        records.erase(record);
    }
public:
    Json input(const std::string &id) {
        std::lock_guard lock(mutex);
        const auto found=index.find(id);
        if(found==index.end())throw PreviousResponseNotFound();
        Json input=Json::parse(found->second->input);
        const auto response=Json::parse(found->second->response);
        for(const auto &item : response.at("output"))input.push_back(item);
        records.splice(records.end(),records,found->second);
        return input;
    }
    void save(const Json &input,const Json &response) {
        auto id=response.at("id").get<std::string>();
        Record record{id,input.dump(-1,' ',false,Json::error_handler_t::replace),response.dump(-1,' ',false,Json::error_handler_t::replace)};
        std::lock_guard lock(mutex);
        // Retain recent Responses within the same memory budget as one maximum-size request.
        const size_t size=record.input.size()+record.response.size();
        while(!records.empty() && bytes+size>32*1024*1024)erase(records.begin());
        bytes+=size;
        index[id]=records.insert(records.end(),std::move(record));
    }
    Json get(const std::string &id) {
        std::lock_guard lock(mutex);
        const auto found=index.find(id);
        if(found==index.end())return nullptr;
        records.splice(records.end(),records,found->second);
        return Json::parse(found->second->response);
    }
    bool remove(const std::string &id) {
        std::lock_guard lock(mutex);
        const auto found=index.find(id);
        if(found==index.end())return false;
        erase(found->second);
        return true;
    }
};

inline std::shared_ptr<ResponseStore> responseRoutes(httplib::Server &server) {
    auto store=std::make_shared<ResponseStore>();
    server.Get(R"(/v1/responses/([^/]+))",[store](const auto &req,auto &res){
        auto result=store->get(req.matches[1].str());
        if(result.is_null())return respond(res,{{"error",{{"message","Response not found"}}}},404);
        respond(res,result);
    });
    server.Delete(R"(/v1/responses/([^/]+))",[store](const auto &req,auto &res){
        const auto id=req.matches[1].str();
        if(!store->remove(id))return respond(res,{{"error",{{"message","Response not found"}}}},404);
        respond(res,{{"id",id},{"object","response.deleted"},{"deleted",true}});
    });
    return store;
}

struct ChatProtocol {
    bool stream;
    bool responses;
    Json original;
    Json body;
    Json input;
    std::shared_ptr<ResponseStore> store;
    ChatProtocol(const httplib::Request &request,std::shared_ptr<ResponseStore> history) :
        responses(request.path=="/v1/responses"),original(Json::parse(request.body)) {
        stream=original.value("stream",false);
        if (responses) {
            const auto previous=original.value("previous_response_id",Json(nullptr));
            input=previous.is_null()?Json::array():history->input(previous.get<std::string>());
            const auto &current=original.at("input");
            if(current.is_string())input.push_back({{"role","user"},{"content",current}});
            else if(current.is_array())for(const auto &item : current)input.push_back(item);
            else throw std::invalid_argument("Expected Responses input to be a string or array");
            auto expanded=original;
            expanded["input"]=input;
            body=responsesToChat(expanded);
            if(original.value("store",true))store=std::move(history);
        } else body=original;
        body["stream"]=true;
    }
};

inline Json completeChat(const std::string &id,const std::string &model,bool thinking,const Json &tools,size_t budget,
                         const GenerateReply &generate,const StopReply &stop) {
    std::string content,reasoning;
    Json calls=Json::array();
    ChatStream parser(id,thinking,tools,[&](const Json &delta){
        content+=delta.value("content",std::string());
        reasoning+=delta.value("reasoning_content",std::string());
        if (!delta.contains("tool_calls")) return;
        for (const auto &part : delta.at("tool_calls")) {
            if (part.contains("id")) {
                calls.push_back(part);
                calls.back().erase("index");
            } else calls.at(part.at("index").get<size_t>()).at("function").at("arguments").get_ref<std::string &>()
                +=part.at("function").at("arguments").get<std::string>();
        }
    });
    const auto usage=generate([&](const std::string &text){parser.feed(text);},stop);
    const bool atLimit=budget && usage.completion>=budget;
    parser.feed("",true,atLimit);
    Json message={{"role","assistant"},{"content",content.empty()&&!calls.empty()?Json(nullptr):Json(content)}};
    if (!reasoning.empty()) message["reasoning_content"]=std::move(reasoning);
    if (!calls.empty()) message["tool_calls"]=std::move(calls);
    const char *finish=atLimit?"length":parser.hasCalls()?"tool_calls":"stop";
    return {{"id",id},{"object","chat.completion"},{"created",chatCreated()},{"model",model},
        {"choices",Json::array({{{"index",0},{"message",std::move(message)},{"finish_reason",finish}}})},{"usage",chatUsage(usage)}};
}

inline void serveChatReply(const httplib::Request &request,httplib::Response &reply,ChatProtocol protocol,
                           std::string id,std::string model,bool thinking,Json tools,size_t budget,GenerateReply generate) {
    if (!protocol.responses) id="chatcmpl-"+id;
    if (!protocol.responses && !protocol.stream) {
        respond(reply,completeChat(id,model,thinking,tools,budget,generate,request.is_connection_closed));
        return;
    }
    if (!protocol.responses) {
        reply.set_chunked_content_provider("text/event-stream",[=](size_t,httplib::DataSink &sink){
            return streamTextReply(sink,id,model,thinking,tools,budget,generate);
        });
        return;
    }
    id="resp_"+id;
    if (!protocol.stream) {
        ResponsesOutput output(id,model,chatCreated(),protocol.original);
        ChatStream parser(id,thinking,tools,[&](Json delta){output.delta(delta);});
        const auto usage=generate([&](const std::string &text){parser.feed(text);},request.is_connection_closed);
        const bool truncated=budget && usage.completion>=budget;
        parser.feed("",true,truncated);
        auto result=output.finish(usage.prompt,usage.completion,usage.cached,truncated);
        if(protocol.store)protocol.store->save(protocol.input,result);
        respond(reply,result);
        return;
    }
    reply.set_chunked_content_provider("text/event-stream",[id=std::move(id),model=std::move(model),thinking,tools=std::move(tools),
        original=std::move(protocol.original),input=std::move(protocol.input),store=std::move(protocol.store),
        budget,generate=std::move(generate)](size_t,httplib::DataSink &sink){
        auto send=[&](const Json &message){
            const auto event="event: "+message.at("type").get<std::string>()+"\ndata: "+
                message.dump(-1,' ',false,Json::error_handler_t::replace)+"\n\n";
            if(!sink.write(event.data(),event.size()))throw std::runtime_error("Client disconnected");
        };
        try {
            ResponsesOutput output(id,model,chatCreated(),original,send);
            ChatStream parser(id,thinking,tools,[&](Json delta){output.delta(delta);});
            PrefillKeepalive keepalive(sink);
            DisconnectProbe probe(sink);
            try {
                const auto usage=generate([&](const std::string &text){keepalive.stop();parser.feed(text);},[&]{return probe();});
                keepalive.stop();
                if(probe())return false;
                const bool truncated=budget && usage.completion>=budget;
                parser.feed("",true,truncated);
                auto result=output.finish(usage.prompt,usage.completion,usage.cached,truncated);
                if(store)store->save(input,result);
                output.completed(truncated);
            } catch(const std::exception &error) {
                keepalive.stop();
                if(probe())return false;
                output.fail(error.what());
            }
            sink.done();
            return true;
        }catch(const std::exception &error){
            std::cerr<<error.what()<<'\n';
            return false;
        }
    });
}
}
