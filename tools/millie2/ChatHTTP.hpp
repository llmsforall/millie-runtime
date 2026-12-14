#pragma once
#include "apple/Chat.hpp"
#include "cpp-httplib/httplib.h"
#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <type_traits>
#include <iostream>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>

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

inline Json codexModelList(const std::string &model,int context,bool vision=false) {
    Json metadata={{"slug",model},{"display_name",model},{"description","Millie local model"},
        {"supported_reasoning_levels",Json::array()},{"shell_type","shell_command"},{"visibility","list"},
        {"supported_in_api",true},{"priority",0},{"base_instructions","You are Millie. Use the provided tools to complete coding tasks and verify your work."},
        {"supports_reasoning_summaries",false},{"support_verbosity",false},{"truncation_policy",{{"mode","tokens"},{"limit",context/2}}},
        {"supports_parallel_tool_calls",false},{"context_window",context},{"experimental_supported_tools",Json::array()},
        {"input_modalities",Json::array({"text"})},{"supports_search_tool",false}};
    if(vision)metadata["input_modalities"].push_back("image");
    return {{"models",Json::array({std::move(metadata)})}};
}

inline void chatMetadata(httplib::Server& server, const std::string& alias,
                         const std::string& digest, int context, const Json& runtime = Json::object(),
                         bool vision = false) {
    if (const char* origin = std::getenv("MILLIE_CORS_ORIGIN"); origin && *origin) {
        const std::string allowed(origin);
        if (allowed.find_first_of("\r\n") != std::string::npos || allowed == "*")
            throw std::invalid_argument("Expected one CORS origin");
        server.set_default_headers({{"Access-Control-Allow-Origin", allowed}});
        server.Options(R"(/v1/(models|chat/completions|responses))", [allowed](const httplib::Request& req, httplib::Response& res) {
            if (req.get_header_value("Origin") != allowed) {
                res.status = 403;
                return;
            }
            res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type");
            res.status = 204;
        });
    }
    server.set_payload_max_length(32 * 1024 * 1024);
    server.Get("/health", [](const auto &, auto &response) { respond(response, {{"status", "ok"}}); });
    server.Get("/v1/models", [alias,context,vision](const auto &request, auto &response) {
        if(request.has_param("client_version"))return respond(response,codexModelList(alias,context,vision));
        respond(response, {{"object", "list"}, {"data", Json::array({{{"id", alias}, {"object", "model"}}})}});
    });
    server.Get("/props", [alias, digest, context, runtime](const auto &, auto &response) {
        respond(response, {{"model_alias", alias}, {"model_sha256", digest},
            {"default_generation_settings", {{"n_ctx", context}}}, {"runtime", runtime}});
    });
}

// Returns 0 when the request sets no limit, so the reply may use the rest of the context.
inline int completionBudget(const Json& body, int maximum) {
    const char* field = body.contains("max_tokens") ? "max_tokens" : "max_completion_tokens";
    if (!body.contains(field) || body.at(field).is_null()) return 0;
    const Json& value = body.at(field);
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

// The HTTP writer owns the sink again before the first token or final event.
class PrefillKeepalive {
    std::mutex mutex;
    std::condition_variable wake;
    bool stopped = false;
    std::thread worker;
public:
    explicit PrefillKeepalive(httplib::DataSink& sink) : worker([this, &sink] {
        std::unique_lock<std::mutex> lock(mutex);
        while (!wake.wait_for(lock, std::chrono::seconds(15), [this] { return stopped; })) {
            constexpr char comment[] = ": keepalive\n\n";
            if (!sink.write(comment, sizeof(comment) - 1)) break;
        }
    }) {}
    void stop() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopped = true;
        }
        wake.notify_one();
        worker.join();
    }
    ~PrefillKeepalive() { stop(); }
};

struct ChatUsage {
    size_t prompt, completion, cached;
};

inline int64_t chatCreated() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

inline Json chatUsage(const ChatUsage &usage) {
    return {{"prompt_tokens", usage.prompt}, {"completion_tokens", usage.completion},
            {"total_tokens", usage.prompt + usage.completion},
            {"prompt_tokens_details", {{"cached_tokens", usage.cached}}}};
}

// Polls the client socket at most every 250 ms. Backends call it between
// batches so a closed request stops prefill or decode instead of finishing.
class DisconnectProbe {
    httplib::DataSink& sink;
    std::chrono::steady_clock::time_point checked{};
    std::atomic_bool gone{false};
public:
    explicit DisconnectProbe(httplib::DataSink& sink) : sink(sink) {}
    bool operator()() {
        if (gone) return true;
        const auto now = std::chrono::steady_clock::now();
        if (now - checked < std::chrono::milliseconds(250)) return false;
        checked = now;
        if (sink.is_writable && !sink.is_writable()) gone = true;
        return gone;
    }
};

// generate owns the backend-specific session and calls emit once per sampled
// token. A generate that also takes a std::function<bool()> receives a probe
// that turns true once the client has gone away.
template<class Generate>
bool streamTextReply(httplib::DataSink& sink, const std::string& requestId, const std::string& alias,
                 bool thinking, const Json& tools, size_t maxTokens,
                 Generate generate) {
    const auto created = chatCreated();
    auto chunk = [&](Json delta, Json reason = nullptr) -> Json {
        return {{"id", requestId}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", alias},
                {"choices", Json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", reason}}})}};
    };
    auto send = [&](const Json& message) {
        auto event = "data: " + message.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n\n";
        if (!sink.write(event.data(), event.size())) throw std::runtime_error("Client disconnected");
    };
    try {
        send(chunk({{"role", "assistant"}}));
        ChatStream parser(requestId, thinking, tools, [&](Json delta) { send(chunk(std::move(delta))); });
        PrefillKeepalive keepalive(sink);
        auto emit = [&](const std::string& text) {
            keepalive.stop();
            parser.feed(text);
        };
        DisconnectProbe probe(sink);
        std::function<bool()> disconnected = [&] { return probe(); };
        ChatUsage usage;
        if constexpr (std::is_invocable_v<Generate&, decltype(emit)&, std::function<bool()>&>) {
            usage = generate(emit, disconnected);
        } else {
            usage = generate(emit);
        }
        keepalive.stop();
        if (probe()) throw std::runtime_error("Client disconnected");
        const bool atLimit = usage.completion == maxTokens;
        parser.feed("", true, atLimit);
        auto reason = atLimit ? "length" : parser.hasCalls() ? "tool_calls" : "stop";
        auto finished = chunk(Json::object(), reason);
        finished["usage"] = chatUsage(usage);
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
