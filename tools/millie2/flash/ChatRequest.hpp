#pragma once
#include "../ChatHTTP.hpp"

namespace millie2::flash {
inline const std::string alias="millie-2-flash-preview";
inline std::string modelAlias(const std::filesystem::path &firstShard) {
    if (firstShard.filename() == "Millie-Qwen4-35B-A3B-Q4-00001-of-00008.gguf")
        return "llmsforall/Millie-Qwen4-35B-A3B-Q4";
    return alias;
}
// The reference chat encoder uses json.dumps with its default separators.
inline std::string schemaText(const Json &value) {
    if(!value.is_structured())return value.dump();
    const bool object=value.is_object();
    std::string result=object?"{":"[";
    for(auto it=value.begin();it!=value.end();++it){
        if(it!=value.begin())result+=", ";
        if(object)result+=Json(it.key()).dump()+": ";
        result+=schemaText(it.value());
    }
    return result+(object?"}":"]");
}
inline Json chatRequest(const Json &body, bool vision = false, const std::string &model = alias) {
    if(!body.is_object() || !body.value("stream",false))throw std::invalid_argument("Millie chat requires stream=true");
    if(body.contains("model") && body.at("model")!=model)throw std::invalid_argument("Unknown model");
    Json schemas=Json::array();
    const auto tools=body.value("tools",Json::array());
    if(!tools.is_array())throw std::invalid_argument("Expected tool definitions");
    for(const auto &tool:tools){
        if(tool.at("type")!="function" || !tool.at("function").at("name").is_string())
            throw std::invalid_argument("Expected a function definition");
        schemas.push_back(schemaText(tool));
    }
    const auto &messages=body.at("messages");
    if(!messages.is_array() || messages.empty())throw std::invalid_argument("Expected chat messages");
    Json turns=Json::array();
    std::string system;
    bool sawSystem=false;
    for(const auto &message:messages){
        const auto role=message.at("role").get<std::string>();
        const auto value=message.value("content",Json(nullptr));
        std::string content;
        Json parts;
        if(value.is_string())content=value.get<std::string>();
        else if(value.is_array()){
            const bool hasImage=vision && role=="user" && std::any_of(value.begin(),value.end(),[](const Json &part){
                return part.is_object() && part.value("type","")=="image_url";
            });
            for(const auto &part:value){
                const auto type=part.value("type","");
                if(type=="text"){
                    const auto text=part.at("text").get<std::string>();
                    if(hasImage)parts.push_back({{"text",text}});
                    else content+=text;
                }else if(type=="image_url" && hasImage){
                    parts.push_back({{"image",part.at("image_url").at("url").get<std::string>()}});
                }else throw std::invalid_argument("Expected text input or an image on a vision-enabled server");
            }
        }else if(!value.is_null())throw std::invalid_argument("Expected message content");
        if((role=="system" || role=="developer") && turns.empty() && !sawSystem){system=content;sawSystem=true;}
        else if(role=="user" || role=="system" || role=="developer" || role=="tool" || role=="assistant"){
            Json turn={{"role",role=="developer"?"system":role},{"text",content}};
            if(!parts.is_null())turn["parts"]=std::move(parts);
            if(role=="assistant"){
                Json calls=Json::array();
                for(const auto &call:message.value("tool_calls",Json::array())){
                    const auto &fn=call.at("function");
                    auto args=fn.at("arguments");
                    if(args.is_string())args=Json::parse(args.get<std::string>());
                    if(!args.is_object())throw std::invalid_argument("Expected function arguments");
                    std::string markup="<function="+fn.at("name").get<std::string>()+">\n";
                    for(auto it=args.begin();it!=args.end();++it){
                        markup+="<parameter="+it.key()+">\n"+(it->is_string()?it->get<std::string>():schemaText(*it))+"\n</parameter>\n";
                    }
                    calls.push_back(markup+"</function>\n");
                }
                turn["callBodies"]=calls;
                turn["reasoning"]=message.value("reasoning_content",std::string());
            }
            turns.push_back(std::move(turn));
        }
        else throw std::invalid_argument("Unsupported role or misplaced system message");
    }
    if(turns.empty())throw std::invalid_argument("Expected a user message");
    const int max=completionBudget(body,1048576);
    const auto extra=body.value("vllm_xargs",Json::object());
    const auto limit=body.value("thinking_budget",extra.value("thinking_budget",Json(0)));
    if(!limit.is_number_integer() || limit<0 || limit>1048576)
        throw std::invalid_argument("thinking_budget must be in 0..1048576");
    const int thinkingBudget=limit.get<int>();
    auto effort=body.value("reasoning_effort",std::string("low"));
    if(effort!="low" && effort!="high" && effort!="xhigh" && effort!="off")
        throw std::invalid_argument("reasoning_effort must be off, low, high or xhigh");
    if(thinkingBudget>0 && effort=="off")
        throw std::invalid_argument("Positive thinking_budget requires reasoning effort low, high or xhigh");
    Json request={{"promptTemplate",{{"systemPrompt",system},{"thinkingBudgetTokens",thinkingBudget},{"reasoningEffort",thinkingBudget?effort:"off"}}},
                  {"messages",std::move(turns)},{"toolSchemas",std::move(schemas)},{"cacheTurn",true},{"streamThinking",true},
                  {"conversationId",body.value("conversation_id",std::string("default"))}};
    // Without max_tokens the reply may run to the end of the context.
    if(max)request["max_tokens"]=max;
    // Sampling fields are optional. An absent or null field keeps the runtime default (Sampler.hpp).
    const auto sampling=[&](const char *name,int low,int high,bool integer){
        if(!body.contains(name) || body.at(name).is_null())return;
        const auto &value=body.at(name);
        if(!(integer?value.is_number_integer():value.is_number()) || value<low || value>high)
            throw std::invalid_argument(std::string(name)+" must be "+(integer?"an integer":"a number")+" from "+std::to_string(low)+" to "+std::to_string(high));
        request[name]=value;
    };
    sampling("temperature",0,2,false);
    sampling("top_k",0,1048576,true);
    sampling("top_p",0,1,false);
    sampling("min_p",0,1,false);
    sampling("presence_penalty",-2,2,false);
    if(body.contains("seed")){
        const auto &seed=body.at("seed");
        if(!seed.is_number_unsigned() || seed.get<uint64_t>()>UINT32_MAX)throw std::invalid_argument("Invalid sampler seed");
        request["seed"]=seed;
    }
    return request;
}
}
