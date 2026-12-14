#pragma once
#include "apple/Chat.hpp"
#include <map>

namespace millie2 {
inline std::string responseText(const Json &content) {
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) throw std::invalid_argument("Expected text or an array of text parts");
    std::string result;
    for (const auto &part : content) {
        const auto type = part.at("type").get<std::string>();
        if (type != "input_text" && type != "output_text" && type != "reasoning_text" && type != "summary_text")
            throw std::invalid_argument("Unsupported Responses text part: " + type);
        result += part.at("text").get<std::string>();
    }
    return result;
}

inline std::string responseToolName(const std::string &name,const std::string &space) {
    return space.empty()?name:space+"__"+name;
}

// Normalize the same message, function call, and function output items handled
// by the llama.cpp Responses entry point to Millie's shared chat representation.
inline Json responsesToChat(const Json &request) {
    auto body = request;
    auto &messages = body["messages"] = Json::array();
    if (request.contains("instructions") && !request.at("instructions").is_null())
        messages.push_back({{"role", "system"}, {"content", request.at("instructions").get<std::string>()}});
    const auto &input = request.at("input");
    if (input.is_string()) {
        messages.push_back({{"role", "user"}, {"content", input}});
    } else if (input.is_array()) {
        auto assistant = [&]() -> Json & {
            if (messages.empty() || messages.back().at("role") != "assistant")
                messages.push_back({{"role", "assistant"}, {"content", ""}});
            return messages.back();
        };
        for (const auto &item : input) {
            const auto type = item.value("type", "message");
            if (type == "message") {
                const auto role = item.at("role").get<std::string>();
                if (role == "assistant") {
                    auto &turn = assistant();
                    turn["content"] = turn.value("content", std::string()) + responseText(item.at("content"));
                } else if (role == "user" || role == "system" || role == "developer") {
                    const auto &content = item.at("content");
                    if (content.is_string()) {
                        messages.push_back({{"role", role}, {"content", content}});
                    } else {
                        Json parts = Json::array();
                        for (const auto &part : content) {
                            const auto partType = part.at("type").get<std::string>();
                            if (partType == "input_text") parts.push_back({{"type","text"},{"text",part.at("text")}});
                            else if (partType == "input_image") parts.push_back({{"type","image_url"},{"image_url",{{"url",part.at("image_url")}}}});
                            else throw std::invalid_argument("Unsupported Responses input: " + partType);
                        }
                        messages.push_back({{"role", role}, {"content", std::move(parts)}});
                    }
                } else throw std::invalid_argument("Unsupported Responses role: " + role);
            } else if (type == "function_call" || type == "custom_tool_call") {
                auto &turn = assistant();
                if (!turn.contains("tool_calls")) turn["tool_calls"] = Json::array();
                const auto arguments = type == "function_call" ? item.at("arguments").get<std::string>()
                    : Json({{"input", item.at("input").get<std::string>()}}).dump();
                turn["tool_calls"].push_back({{"id", item.at("call_id")}, {"type", "function"},
                    {"function", {{"name", responseToolName(item.at("name"),item.value("namespace",""))}, {"arguments", arguments}}}});
            } else if (type == "function_call_output" || type == "custom_tool_call_output") {
                messages.push_back({{"role", "tool"}, {"tool_call_id",item.at("call_id")},
                    {"content",responseText(item.at("output"))}});
            } else if (type == "reasoning") {
                const auto &content = item.value("content", Json(nullptr));
                if (content.is_array() && !content.empty()) assistant()["reasoning_content"] = responseText(content);
            } else throw std::invalid_argument("Unsupported Responses input item: " + type);
        }
    } else throw std::invalid_argument("Expected Responses input to be a string or array");
    if (request.contains("max_output_tokens")) body["max_completion_tokens"] = request.at("max_output_tokens");
    auto &tools = body["tools"] = Json::array();
    const auto inputTools = request.value("tools", Json::array());
    if (!inputTools.is_array()) throw std::invalid_argument("Expected an array of Responses tools");
    const auto choice = request.value("tool_choice", Json("auto"));
    auto addTool=[&](Json tool,const std::string &space){
        const auto kind = tool.at("type").get<std::string>();
        tool.erase("type");
        tool.erase("defer_loading");
        tool["name"]=responseToolName(tool.at("name"),space);
        if (kind == "custom") {
            if(tool.contains("format") && tool.at("format").contains("definition"))
                tool["description"]=tool.value("description",std::string())+"\nInput format:\n"+
                    tool.at("format").at("definition").get<std::string>();
            tool.erase("format");
            tool["parameters"] = {{"type","object"}, {"properties", {{"input", {{"type","string"}}}}},
                {"required",Json::array({"input"})}, {"additionalProperties",false}};
        } else if (kind != "function") throw std::invalid_argument("Unsupported Responses tool: " + kind);
        tools.push_back({{"type","function"},{"function",std::move(tool)}});
    };
    if (choice != "none") for (const auto &tool : inputTools) {
        if (tool.at("type")=="namespace") {
            const auto space=tool.at("name").get<std::string>();
            for (const auto &entry : tool.at("tools")) addTool(entry,space);
        } else addTool(tool,{});
    }
    if (choice != "none" && choice != "auto")
        throw std::invalid_argument("Responses tool_choice supports auto and none");
    if (request.value("background",false)) throw std::invalid_argument("Background responses are unsupported");
    if (request.contains("text") && request.at("text").is_object() &&
        request.at("text").contains("format") && request.at("text").at("format").value("type","text") != "text")
        throw std::invalid_argument("Structured Responses output is unsupported");
    if (request.contains("reasoning") && request.at("reasoning").is_object()) {
        const auto effort = request.at("reasoning").value("effort","none");
        body["thinking_budget"] = effort == "none" ? 0 : effort == "minimal" ? 64 :
            effort == "low" ? 128 : effort == "medium" ? 256 : effort == "high" ? 512 : 1024;
    }
    body["stream"] = true;
    return body;
}

class ResponsesOutput {
    struct Tool {std::string name,space;bool custom;};
    Json response;
    Json items=Json::array();
    std::map<int,size_t> calls;
    std::map<std::string,Tool> names;
    std::map<size_t,std::string> customInputs;
    std::function<void(const Json &)> emit;
    int sequence=0;
    size_t activeText=0;
    bool writingText=false;

    void event(const std::string &type, Json fields) {
        if (!emit) return;
        fields["type"]=type;
        fields["sequence_number"]=sequence++;
        emit(fields);
    }
    size_t start(Json item) {
        const size_t index=items.size();
        items.push_back(item);
        event("response.output_item.added",{{"output_index",index},{"item",item}});
        return index;
    }
    void finishText(bool truncated=false) {
        if (!writingText) return;
        auto &item=items.at(activeText);
        auto &part=item.at("content").at(0);
        item["status"]=truncated?"incomplete":"completed";
        const Json meta={{"item_id",item.at("id")},{"output_index",activeText},{"content_index",0}};
        auto done=meta;
        done["text"]=part.at("text");
        done["logprobs"]=Json::array();
        event("response.output_text.done",std::move(done));
        done=meta;
        done["part"]=part;
        event("response.content_part.done",std::move(done));
        event("response.output_item.done",{{"output_index",activeText},{"item",item}});
        writingText=false;
    }
    void text(const std::string &fragment) {
        if (!writingText) {
            activeText=start({{"id",response.at("id").get<std::string>()+"_msg_"+std::to_string(items.size())},
                {"type","message"},{"role","assistant"},{"status","in_progress"},{"content",Json::array()}});
            auto &item=items.at(activeText);
            Json part={{"type","output_text"},{"text",""},{"annotations",Json::array()},{"logprobs",Json::array()}};
            item["content"].push_back(part);
            event("response.content_part.added",{{"item_id",item.at("id")},{"output_index",activeText},{"content_index",0},{"part",part}});
            writingText=true;
        }
        auto &item=items.at(activeText);
        item["content"][0]["text"].get_ref<std::string &>()+=fragment;
        event("response.output_text.delta",{{"item_id",item.at("id")},{"output_index",activeText},{"content_index",0},
            {"delta",fragment},{"logprobs",Json::array()}});
    }
public:
    ResponsesOutput(const std::string &id,const std::string &model,int64_t created,const Json &request,
        std::function<void(const Json &)> writer={}) : emit(std::move(writer)) {
        const auto tools=request.value("tools",Json::array());
        auto remember=[&](const Json &tool,const std::string &space){
            const auto name=tool.at("name").get<std::string>();
            if(!names.emplace(responseToolName(name,space),Tool{name,space,tool.at("type")=="custom"}).second)
                throw std::invalid_argument("Duplicate Responses tool name");
        };
        for (const auto &tool : tools) {
            if(tool.at("type")=="namespace"){
                for(const auto &entry : tool.at("tools"))remember(entry,tool.at("name"));
            }else remember(tool,{});
        }
        response={{"id",id},{"object","response"},{"created_at",created},{"status","in_progress"},{"model",model},
            {"output",Json::array()},{"error",nullptr},{"incomplete_details",nullptr},{"usage",nullptr},
            {"instructions",request.value("instructions",Json(nullptr))},{"metadata",request.value("metadata",Json::object())},
            {"parallel_tool_calls",request.value("parallel_tool_calls",true)},{"tool_choice",request.value("tool_choice",Json("auto"))},
            {"previous_response_id",request.value("previous_response_id",Json(nullptr))},{"store",request.value("store",true)},{"tools",tools}};
        event("response.created",{{"response",response}});
        event("response.in_progress",{{"response",response}});
    }
    void delta(const Json &delta) {
        if (auto field=delta.find("content");field!=delta.end()) text(field->get<std::string>());
        if (!delta.contains("tool_calls")) return;
        finishText();
        for (const auto &call : delta.at("tool_calls")) {
            const int callIndex=call.at("index");
            const auto &function=call.at("function");
            if (call.contains("id")) {
                const auto name=function.at("name").get<std::string>();
                const auto &tool=names.at(name);
                Json item={{"id",response.at("id").get<std::string>()+"_call_"+std::to_string(callIndex)},
                    {"type",tool.custom?"custom_tool_call":"function_call"},{"status","in_progress"},
                    {"call_id",call.at("id")},{"name",tool.name},{tool.custom?"input":"arguments",""}};
                if (!tool.space.empty()) item["namespace"]=tool.space;
                calls[callIndex]=start(std::move(item));
            }
            if (auto args=function.find("arguments");args!=function.end()) {
                const auto index=calls.at(callIndex);
                auto &item=items.at(index);
                if (item.at("type")=="function_call") {
                    item["arguments"].get_ref<std::string &>()+=args->get<std::string>();
                    event("response.function_call_arguments.delta",{{"item_id",item.at("id")},{"output_index",index},{"delta",*args}});
                } else customInputs[index]+=args->get<std::string>();
            }
        }
    }
    Json finish(size_t input,size_t output,size_t cached,bool truncated) {
        finishText(truncated);
        for (const auto &[call,index] : calls) {
            auto &item=items.at(index);
            item["status"]=truncated?"incomplete":"completed";
            if (item.at("type")=="custom_tool_call") {
                auto args=Json::parse(customInputs[index],nullptr,false);
                if (!args.is_object() || !args.contains("input") || !args.at("input").is_string()){
                    if (!truncated) throw std::runtime_error("Generated invalid custom tool input");
                    item["input"]="";
                } else item["input"]=args.at("input");
                if (!truncated)
                    event("response.custom_tool_call_input.done",{{"item_id",item.at("id")},{"output_index",index},{"input",item.at("input")}});
            } else if (!truncated) {
                event("response.function_call_arguments.done",{{"item_id",item.at("id")},{"output_index",index},
                    {"name",item.at("name")},{"arguments",item.at("arguments")}});
            }
            event("response.output_item.done",{{"output_index",index},{"item",item}});
        }
        response["status"]=truncated?"incomplete":"completed";
        if (truncated) response["incomplete_details"]={{"reason","max_output_tokens"}};
        response["output"]=std::move(items);
        response["usage"]={{"input_tokens",input},{"input_tokens_details",{{"cached_tokens",cached}}},
            {"output_tokens",output},{"output_tokens_details",{{"reasoning_tokens",0}}},{"total_tokens",input+output}};
        return response;
    }
    void completed(bool truncated) {
        event(truncated?"response.incomplete":"response.completed",{{"response",response}});
    }
    void fail(const std::string &message) {
        response["status"]="failed";
        response["error"]={{"code","server_error"},{"message",message}};
        event("response.failed",{{"response",response}});
    }
};
}
