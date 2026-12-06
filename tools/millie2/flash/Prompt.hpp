#pragma once
#include "ChatRequest.hpp"
#include "llama.h"

namespace millie2::flash {
using Tokens=std::vector<llama_token>;
inline void append(Tokens &ids,const llama_vocab *vocab,const std::string &s,bool special){
    if(s.empty())return;
    if(s.size()>INT32_MAX)throw std::invalid_argument("Message is too large");
    int n=llama_tokenize(vocab,s.data(),int(s.size()),nullptr,0,false,special);
    if(n>=0 || n==INT32_MIN || size_t(-n)>1048576-ids.size())throw std::invalid_argument("Flash context exceeded");
    auto start=ids.size();
    ids.resize(start-n);
    if(llama_tokenize(vocab,s.data(),int(s.size()),ids.data()+start,-n,false,special)!=-n)
        throw std::runtime_error("Flash tokenization failed");
}
struct Prompt {
    Tokens ids;
    std::vector<size_t> boundaries;
    size_t systemEnd,turnEnd;
};
inline Prompt format(const llama_vocab *vocab,const Json &request){
    Prompt prompt{};
    auto control=[&](const std::string &s){append(prompt.ids,vocab,s,true);};
    auto content=[&](const std::string &s){append(prompt.ids,vocab,s,false);};
    const auto &settings=request.at("promptTemplate");
    control("<|im_start|>system\n");
    content("Reasoning effort is set to "+settings.at("reasoningEffort").get<std::string>()+".");
    if(!request.at("toolSchemas").empty()){
        control("\n\n");
        control("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for(const auto &schema:request.at("toolSchemas")){content(schema.get<std::string>());control("\n");}
        control("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        control("<tool_call>\n");
        content("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        control("</tool_call>");
    }
    control("<|im_end|>\n");
    const auto system=settings.at("systemPrompt").get<std::string>();
    if(!system.empty()){
        control("<|im_start|>system\n");content(system);control("<|im_end|>\n");
    }
    prompt.systemEnd=prompt.ids.size();
    prompt.boundaries.push_back(prompt.systemEnd);
    for(const auto &message:request.at("messages")){
        const auto role=message.at("role").get<std::string>();
        if(role=="assistant")control("<|im_start|>assistant\n<think>");
        else control("<|im_start|>"+role+"\n");
        const auto body=message.at("text").get<std::string>();
        if(role=="assistant"){
            content(trim(message.value("reasoning",std::string())));control("</think>");
            content(trim(body));
            for(const auto &call:message.at("callBodies")){control("<tool_call>\n");content(call.get<std::string>());control("</tool_call>");}
        }else{
            content(body);
            if(role=="tool")control("\n");
        }
        control("<|im_end|>\n");
        prompt.boundaries.push_back(prompt.ids.size());
    }
    prompt.turnEnd=prompt.ids.size();
    control(settings.value("thinkingBudgetTokens",0)>0 ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>");
    prompt.boundaries.push_back(prompt.ids.size());
    return prompt;
}
}
