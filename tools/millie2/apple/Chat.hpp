#pragma once
#include <nlohmann/json.hpp>
#include "jinja/parser.h"
#include <fstream>
#include <functional>

namespace millie2 {
using Json=nlohmann::ordered_json;
inline std::string render(const Json& request,const std::string& source,bool generation=true) {
    auto messages=request.at("messages");
    if(!messages.is_array()||messages.empty()) throw std::invalid_argument("messages must be a nonempty array");
    for(auto& message:messages) {
        auto role=message.at("role").get<std::string>();
        if(role=="developer")message["role"]=role="system";
        if(role!="system"&&role!="user"&&role!="assistant"&&role!="tool")
            throw std::invalid_argument("Unsupported message role: "+role);
        if(message.contains("content")&&message["content"].is_array()) {
            std::string content;
            for(auto& part:message["content"]) {
                if(part.value("type","")!="text") throw std::invalid_argument("This runtime supports text input only");
                content+=part.at("text").get<std::string>();
            }
            message["content"]=content;
        }
        if(message.contains("tool_calls")) for(auto& call:message["tool_calls"]) {
            auto& args=call["function"]["arguments"];
            if(args.is_string()) args=Json::parse(args.get<std::string>());
            if(!args.is_object()) throw std::invalid_argument("Tool arguments must be an object");
        }
    }
    jinja::lexer lex;
    auto program=jinja::parse_from_tokens(lex.tokenize(source));
    jinja::context ctx(source);
    Json globals={{"messages",messages},{"add_generation_prompt",generation},{"tools",request.value("tools",Json::array())}};
    if(request.contains("chat_template_kwargs"))for(auto& item:request.at("chat_template_kwargs").items())globals[item.key()]=item.value();
    jinja::global_from_json(ctx,globals,false);
    jinja::runtime runtime(ctx);
    return jinja::render_string_parts(jinja::runtime::gather_string_parts(runtime.execute(program)));
}
inline std::string trim(std::string s) {
    auto a=s.find_first_not_of(" \r\n\t"),b=s.find_last_not_of(" \r\n\t");
    return a==std::string::npos?"":s.substr(a,b-a+1);
}
inline size_t utf8Prefix(const std::string& bytes,size_t count) {
    for(size_t i=0;i<count;) {
        unsigned char ch=bytes[i];size_t len=ch<128?1:(ch&224)==192?2:(ch&240)==224?3:(ch&248)==240?4:1;
        if(i+len>count)return i;i+=len;
    }
    return count;
}
// Keep markers and incomplete UTF-8 out of streamed user-visible deltas.
class ChatStream {
    std::string pending;
    std::string reasoningTail;
    bool thinking;
    bool afterThinking=false;
    Json tools;
    std::string completionId;
    int callIndex=0;
    std::function<void(Json)> emit;
    // An open <tool_call>: its name and each parameter stream as they complete.
    bool inCall=false,named=false;
    int params=0;
    Json properties;
    Json argument(const std::string& key,std::string value) const {
        // Remove the format's framing newline, preserving indentation and
        // additional newlines inside string arguments (patches/code).
        if(value.rfind("\r\n",0)==0)value.erase(0,2);else if(value.rfind("\n",0)==0)value.erase(0,1);
        if(value.size()>=2&&value.compare(value.size()-2,2,"\r\n")==0)value.resize(value.size()-2);
        else if(!value.empty()&&value.back()=='\n')value.pop_back();
        auto type=properties.contains(key)?properties[key].value("type",Json("string")):Json("string");
        bool stringType=type=="string",nullable=type=="null";
        if(type.is_array())for(auto& item:type){stringType=stringType||item=="string";nullable=nullable||item=="null";}
        if(nullable&&trim(value)=="null")return nullptr;
        if(stringType)return value;
        auto parsed=Json::parse(value,nullptr,false);
        return parsed.is_discarded()?Json(value):parsed;
    }
    void arguments(const std::string& fragment) {
        emit({{"tool_calls",Json::array({{{"index",callIndex-1},{"function",{{"arguments",fragment}}}}})}});
    }
    void text(std::string fragment,bool thinkingEnds=false) {
        if (thinking) {
            fragment=std::move(reasoningTail)+fragment;
            const auto last=fragment.find_last_not_of(" \t\r\n");
            const size_t boundary=last==std::string::npos?0:last+1;
            if(boundary)emit({{"reasoning_content",fragment.substr(0,boundary)}});
            reasoningTail=thinkingEnds?std::string():fragment.substr(boundary);
            return;
        }
        if(afterThinking){
            const auto start=fragment.find_first_not_of("\r\n");
            if(start==std::string::npos)return;
            fragment.erase(0,start);
            afterThinking=false;
        }
        if(!fragment.empty())emit({{"content",std::move(fragment)}});
    }
    // Consumes what it can of an open call. Returns false when it needs more output.
    bool call(bool final,bool truncated) {
        auto incomplete=[&]{
            if(final && !truncated)throw std::runtime_error("Incomplete generated tool call");
            return false;
        };
        const auto close=pending.find("</tool_call>");
        if(!named){
            const auto at=pending.find("<function=");
            const auto stop=at==std::string::npos?std::string::npos:pending.find('>',at);
            if(stop==std::string::npos || (close!=std::string::npos && close<stop)){
                if(close!=std::string::npos)throw std::runtime_error("Malformed generated tool call");
                return incomplete();
            }
            const auto name=trim(pending.substr(at+10,stop-at-10));
            properties=Json::object();
            for(auto& t:tools) if(t.at("function").value("name","")==name)
                properties=t["function"].value("parameters",Json::object()).value("properties",Json::object());
            const auto index=callIndex++;
            emit({{"tool_calls",Json::array({{{"index",index},{"id","call_"+completionId+"_"+std::to_string(index)},
                {"type","function"},{"function",{{"name",name},{"arguments",""}}}}})}});
            named=true;params=0;
            pending.erase(0,stop+1);
            return true;
        }
        const auto done=pending.find("</function>");
        const auto param=pending.find("<parameter=");
        if(param!=std::string::npos && (done==std::string::npos || param<done)){
            const auto key=pending.find('>',param);
            const auto value=key==std::string::npos?std::string::npos:pending.find("</parameter>",key);
            if(value==std::string::npos || (done!=std::string::npos && value>done)){
                // An unterminated parameter inside a closed function is dropped.
                if(done!=std::string::npos){pending.erase(0,done);return true;}
                return incomplete();
            }
            const auto name=trim(pending.substr(param+11,key-param-11));
            arguments((params++?",":"{")+Json(name).dump()+":"+argument(name,pending.substr(key+1,value-key-1)).dump());
            pending.erase(0,value+12);
            return true;
        }
        if(done==std::string::npos){
            if(close!=std::string::npos)throw std::runtime_error("Malformed generated tool call");
            return incomplete();
        }
        if(close==std::string::npos)return incomplete();
        arguments(params?"}":"{}");
        pending.erase(0,close+12);
        inCall=named=false;
        return true;
    }
public:
    ChatStream(std::string id, bool think, Json definitions, std::function<void(Json)> callback)
        : thinking(think), tools(std::move(definitions)), completionId(std::move(id)), emit(std::move(callback)) {}
    bool inThinking()const{return thinking;}
    bool hasCalls()const{return callIndex>0;}
    void feed(const std::string& bytes,bool final=false, bool truncated=false) {
        pending+=bytes;
        for(;;) {
            if(inCall){
                if(!call(final,truncated))return;
                continue;
            }
            const std::string marker=thinking?"</think>":"<tool_call>";
            auto at=pending.find(marker);
            if(at!=std::string::npos) {
                text(pending.substr(0,at),thinking);
                pending.erase(0,at+marker.size());
                if(thinking){thinking=false;afterThinking=true;continue;}
                inCall=true;
                continue;
            }
            size_t hold=0;
            if(!final) for(size_t n=1;n<marker.size()&&n<=pending.size();n++)
                if(pending.compare(pending.size()-n,n,marker,0,n)==0)hold=n;
            size_t count=pending.size()-hold;
            // A BPE token may end partway through a Unicode codepoint.
            count=utf8Prefix(pending,count);
            if(count){text(pending.substr(0,count),final);pending.erase(0,count);}
            if(final&&!truncated&&!pending.empty())throw std::runtime_error("Incomplete UTF-8 output");
            return;
        }
    }
};
}
