#pragma once
#include "apple/Chat.hpp"
#include "cpp-httplib/httplib.h"
#include <filesystem>
#include <iostream>

namespace millie2 {
inline std::string readText(const std::filesystem::path &path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot read " + path.string());
    return {std::istreambuf_iterator<char>(input), {}};
}

inline void respond(httplib::Response &response, const Json &body, int status = 200) {
    response.status = status;
    response.set_content(body.dump(), "application/json");
}

inline std::vector<std::string> readTokenBytes(const std::filesystem::path& tokenizerAssets) {
    auto vocab = Json::parse(readText(tokenizerAssets / "vocab-bytes.json")).get<std::vector<std::string>>();
    for (auto &bytes : vocab) {
        std::string decoded;
        for (size_t i = 0; i < bytes.size(); i += 2) {
            decoded.push_back(static_cast<char>(std::stoi(bytes.substr(i, 2), nullptr, 16)));
        }
        bytes = std::move(decoded);
    }
    return vocab;
}

inline void chatMetadata(httplib::Server& server, const std::string& alias,
                         const std::string& digest, int context, const Json& runtime = Json::object()) {
    server.set_payload_max_length(32 * 1024 * 1024);
    server.Get("/health", [](const auto &, auto &response) { respond(response, {{"status", "ok"}}); });
    server.Get("/v1/models", [alias](const auto &, auto &response) {
        respond(response, {{"object", "list"}, {"data", Json::array({{{"id", alias}, {"object", "model"}}})}});
    });
    server.Get("/props", [alias, digest, context, runtime](const auto &, auto &response) {
        respond(response, {{"model_alias", alias}, {"model_sha256", digest},
            {"default_generation_settings", {{"n_ctx", context}}}, {"runtime", runtime}});
    });
}

inline int completionBudget(const Json& body, int maximum) {
    const char* field = body.contains("max_tokens") ? "max_tokens" : "max_completion_tokens";
    const Json value = body.value(field, Json(256u));
    if (!value.is_number_unsigned() || value.get<uint64_t>() == 0 || value.get<uint64_t>() > static_cast<uint64_t>(maximum))
        throw std::invalid_argument(std::string(field) + " must be in 1.." + std::to_string(maximum));
    return value.get<int>();
}

inline bool prepareThinking(Json& body) {
    if (!body.value("stream", false)) throw std::invalid_argument("Millie chat requires stream=true");
    bool thinking = body.value("thinking_budget", 0) > 0
        || body.value("vllm_xargs", Json::object()).value("thinking_budget", 0) > 0;
    body["chat_template_kwargs"] = {{"enable_thinking", thinking}, {"reasoning_effort", "low"}};
    return thinking;
}

struct ChatUsage {
    size_t prompt, completion, cached;
};

// generate owns the backend-specific session and calls emit once per sampled token.
template<class Generate>
bool streamTextReply(httplib::DataSink& sink, const std::string& requestId, const std::string& alias,
                 bool thinking, const Json& tools, size_t maxTokens,
                 Generate generate) {
    auto chunk = [&](Json delta, Json reason = nullptr) -> Json {
        return {{"id", requestId}, {"object", "chat.completion.chunk"}, {"model", alias},
                {"choices", Json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", reason}}})}};
    };
    auto send = [&](const Json& message) {
        auto event = "data: " + message.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n\n";
        if (!sink.write(event.data(), event.size())) throw std::runtime_error("Client disconnected");
    };
    try {
        send(chunk({{"role", "assistant"}}));
        ChatStream parser(requestId, thinking, tools, [&](Json delta) { send(chunk(std::move(delta))); });
        auto usage = generate([&](const std::string& text) { parser.feed(text); });
        const bool atLimit = usage.completion == maxTokens;
        parser.feed("", true, atLimit);
        auto reason = atLimit ? "length" : parser.hasCalls() ? "tool_calls" : "stop";
        auto finished = chunk(Json::object(), reason);
        finished["usage"] = {{"prompt_tokens", usage.prompt}, {"completion_tokens", usage.completion},
                             {"total_tokens", usage.prompt + usage.completion},
                             {"prompt_tokens_details", {{"cached_tokens", usage.cached}}}};
        send(finished);
        const std::string done = "data: [DONE]\n\n";
        if (!sink.write(done.data(), done.size())) return false;
        sink.done();
        return true;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return false;
    }
}
template<class Generate>
bool streamReply(httplib::DataSink& sink, const std::string& requestId, const std::string& alias,
                 bool thinking, const Json& tools, size_t maxTokens,
                 const std::vector<std::string>& vocab, Generate generate) {
    return streamTextReply(sink, requestId, alias, thinking, tools, maxTokens, [&](auto emit) {
        return generate([&](uint32_t token) { emit(vocab.at(token)); });
    });
}

}
