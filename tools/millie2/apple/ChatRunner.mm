#include "../ChatProtocol.hpp"
#include "ios/Generate.hpp"
#include "DemoTokenizer.hpp"
#include "cpp-httplib/httplib.h"
#include <iostream>

using millie2::Json;

using millie2::readText;
using millie2::respond;

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            std::optional<std::pair<int,float>> experts;
            if (argc >= 12 && std::string(argv[argc-3]) == "--expert-profile") {
                experts = {std::stoi(argv[argc-2]), std::stof(argv[argc-1])};
                if (experts->first < 10 || experts->first > 512 ||
                    !std::isfinite(experts->second) || experts->second < 0)
                    throw std::invalid_argument("Invalid expert residency profile");
                argc -= 3;
            }
            if (argc != 9 && argc != 10 && argc != 12) {
                std::cerr << "Usage: millie-serve MODEL ASSETS TOKENIZER_ASSETS TEMPLATE SCRATCH QUANT YARN PORT [native|streamed [RESIDENT_TOKENS BIAS_STD]] [--expert-profile RESIDENT_EXPERTS EXPERT_BIAS]\n";
                return 2;
            }
            const std::string model = argv[1];
            const std::filesystem::path assets = argv[2], tokenizerAssets = argv[3], scratch = argv[5];
            const std::string chatTemplate = readText(argv[4]), quant = argv[6];
            const int yarn = std::stoi(argv[7]), port = std::stoi(argv[8]);
            const std::string attention = argc >= 10 ? argv[9] : "streamed";
            if (attention != "native" && attention != "streamed") throw std::invalid_argument("Invalid attention mode");
            std::optional<FixedKVProfile> profile;
            if (argc == 12) {
                if (attention != "streamed") throw std::invalid_argument("KV residency profile requires streamed attention");
                profile = FixedKVProfile{std::stoi(argv[10]), std::stod(argv[11])};
                profile->validate();
            }
            if (quant != "q3" && quant != "ternary") throw std::invalid_argument("Invalid quant");
            if (yarn != 1 && yarn != 2 && yarn != 4) throw std::invalid_argument("Invalid YaRN factor");
            if (port < 1 || port > 65535) throw std::invalid_argument("Invalid port");
            const std::string alias = "millie-2-" + quant;
            const auto manifest = nm::json((assets / (quant == "q3" ? "assets" : "assets-ternary") / "manifest.json").string());
            millie2::validateHeader(model, manifest);
            DemoTokenizer tokenizer((tokenizerAssets / "demo-tokenizer.json").string());
            const auto vocab = millie2::readTokenBytes(tokenizerAssets);
            std::mutex inference;
            struct SavedPrefix {
                std::vector<int> tokens;
                std::string name;
            };
            SavedPrefix pinned, prepared;
            httplib::Server server;
            Json options = {{"backend", "metal"}, {"attention", attention}, {"yarn_factor", yarn}};
            const int residents = experts ? experts->first : (quant == "q3" ? 32 : 48);
            const float expertBias = experts ? experts->second : 1.5f;
            options["resident_experts"] = residents;
            options["expert_bias"] = expertBias;
            if (attention == "streamed") {
                const FixedKVProfile activeProfile = profile.value_or(FixedKVProfile{});
                options["resident_tokens"] = activeProfile.residentTokens;
                options["bias_std"] = activeProfile.bias;
            }
            const size_t context = attention == "native" ? 4096 : std::min(1000000, 262144 * yarn);
            millie2::chatMetadata(server, alias, manifest.at("model_sha256"), context, options);
            server.Post("/tokenize", [&](const httplib::Request &request, httplib::Response &response) { @autoreleasepool {
                try {
                    const auto body = Json::parse(request.body);
                    respond(response, {{"tokens", tokenizer.encode(body.value("content", body.value("prompt", std::string()))) }});
                } catch (const std::exception &error) {
                    respond(response, {{"error", {{"message", error.what()}}}}, 400);
                }
            }});
            auto responses=millie2::responseRoutes(server);
            server.Post(R"(/v1/(chat/completions|responses))", [&](const httplib::Request &request, httplib::Response &response) { @autoreleasepool {
                try {
                    millie2::ChatProtocol protocol(request,responses);
                    auto body = std::move(protocol.body);
                    const bool thinking = millie2::prepareThinking(body);
                    if (body.contains("reasoning_effort")) {
                        const auto effort = body.at("reasoning_effort").get<std::string>();
                        if (effort != "low" && effort != "medium" && effort != "xhigh")
                            throw std::invalid_argument("reasoning_effort must be low, medium or xhigh");
                        body["chat_template_kwargs"]["reasoning_effort"] = effort;
                    }
                    uint32_t seed = 42;
                    if (body.contains("seed")) {
                        const auto &value = body.at("seed");
                        if (!value.is_number_unsigned() || value.get<uint64_t>() > UINT32_MAX)
                            throw std::invalid_argument("seed must be an integer from 0 through 4294967295");
                        seed = value.get<uint32_t>();
                    }
                    // Sampling fields are optional. Without them the release sampler runs unchanged (ReleaseSampling.hpp).
                    nm::J sampling = nm::J::object();
                    const auto sample = [&](const char *name, int low, int high, bool integer) {
                        if (!body.contains(name) || body.at(name).is_null()) return;
                        const auto &value = body.at(name);
                        if (!(integer ? value.is_number_integer() : value.is_number()) || value < low || value > high)
                            throw std::invalid_argument(std::string(name) + " must be " + (integer ? "an integer" : "a number") +
                                " from " + std::to_string(low) + " to " + std::to_string(high));
                        sampling[name] = integer ? nm::J(value.get<int>()) : nm::J(value.get<double>());
                    };
                    sample("temperature", 0, 2, false);
                    sample("top_k", 0, 1048576, true);
                    sample("top_p", 0, 1, false);
                    sample("min_p", 0, 1, false);
                    sample("presence_penalty", -2, 2, false);
                    const auto tools = body.value("tools", Json::array());
                    auto ids = tokenizer.encode(millie2::render(body, chatTemplate));
                    int maxTokens = millie2::completionBudget(body, 262144);
                    if (ids.empty() || ids.size() >= context) {
                        throw std::invalid_argument("Invalid prompt or output budget");
                    }
                    const size_t remaining = context - ids.size();
                    if (!maxTokens) maxTokens = int(std::min<size_t>(4096, remaining));
                    if (size_t(maxTokens) > remaining) {
                        throw std::invalid_argument("Invalid prompt or output budget");
                    }
                    nm::J generation = {{"quant", quant}, {"prompt_ids", ids}, {"yarn_factor", yarn},
                        {"max_tokens", maxTokens}, {"seed", seed}, {"resident_experts", residents}, {"expert_bias", expertBias},
                        {"stream_attention", attention == "streamed"}};
                    generation.update(sampling);
                    if (profile) generation["kv_profile"] = profile->json();
                    const std::string requestId=NSUUID.UUID.UUIDString.UTF8String;
                    millie2::serveChatReply(request,response,std::move(protocol),requestId,alias,thinking,tools,maxTokens,
                        [&,generation=std::move(generation),ids=std::move(ids),body=std::move(body)]
                        (const millie2::EmitReply &emit,const millie2::StopReply &stop){ @autoreleasepool {
                                auto emitToken=[&](uint32_t token){emit(vocab.at(token));};
                                std::lock_guard lock(inference);
                                auto options = generation;
                                std::string pendingName;
                                // Keep the first call of the user turn available while tool calls advance.
                                const SavedPrefix *best = nullptr;
                                for (const auto *candidate : {&pinned, &prepared}) {
                                    const auto &tokens = candidate->tokens;
                                    if (!tokens.empty() && tokens.size() <= ids.size() &&
                                        (!best || tokens.size() > best->tokens.size()) &&
                                        std::equal(tokens.begin(), tokens.end(), ids.begin())) {
                                        best = candidate;
                                    }
                                }
                                if (best) options["load_prefix"] = best->name;
                                const auto &messages = body.at("messages");
                                const auto lastRole = messages.back().at("role").get<std::string>();
                                const bool turnStart = lastRole == "user";
                                const size_t start = best ? best->tokens.size() : 0;
                                const size_t remaining = ids.size() - start;
                                // FixedKV uses 64-token batches here. Leave enough of the last batch
                                // to avoid switching its suffix to token-by-token or layer-major prefill.
                                const size_t minTail = ids.size() >= 65536 ? 65 : 32;
                                const bool advance = best && quant == "q3" && (turnStart || lastRole == "tool") &&
                                    remaining >= 64 + minTail && remaining < 8192;
                                size_t capture = 0;
                                if (attention == "streamed" && ids.size() > 4096 && (!best || advance)) {
                                    auto history = body;
                                    auto &historyMessages = history.at("messages");
                                    if (!best) {
                                        // A cold start, including a resumed tool loop, uses the last user anchor.
                                        while (!historyMessages.empty() && historyMessages.back().at("role") != "user")
                                            historyMessages.erase(historyMessages.end() - 1);
                                    }
                                    if (!historyMessages.empty()) {
                                        const auto anchor = tokenizer.encode(millie2::render(history, chatTemplate, false));
                                        const size_t stable = std::mismatch(anchor.begin(), anchor.end(), ids.begin(), ids.end()).first
                                            - anchor.begin();
                                        if (!best) capture = stable;
                                        else if (stable > start) capture = start + std::min(stable - start, remaining - minTail) / 64 * 64;
                                    }
                                }
                                if (capture > 4096 && (!best || capture > best->tokens.size())) {
                                    pendingName = NSUUID.UUID.UUIDString.UTF8String;
                                    options["save_prefix"] = pendingName;
                                    options["save_prefix_tokens"] = capture;
                                }
                                nm::J result;
                                try {
                                    result = millie_apple::generate(model, assets, scratch, options,
                                        [&](const char *) {
                                            if (stop()) throw std::runtime_error("Client disconnected");
                                        },
                                        emitToken);
                                } catch (...) {
                                    if (!pendingName.empty()) {
                                        std::error_code ignored;
                                        std::filesystem::remove_all(scratch / "prefixes" / pendingName, ignored);
                                    }
                                    throw;
                                }
                                if (!pendingName.empty()) {
                                    std::error_code ignored;
                                    if (!best && !prepared.name.empty()) {
                                        std::filesystem::remove_all(scratch / "prefixes" / prepared.name, ignored);
                                        prepared = {};
                                    }
                                    auto &slot = !best || turnStart ? pinned : prepared;
                                    if (!slot.name.empty()) std::filesystem::remove_all(scratch / "prefixes" / slot.name, ignored);
                                    slot.name = pendingName;
                                    slot.tokens.assign(ids.begin(), ids.begin() + capture);
                                }
                                const auto prompt = result.at("prompt_tokens").get<size_t>();
                                const auto reused = result.at("restored_prefix_tokens").get<size_t>();
                                std::cerr << "Prompt tokens " << prompt << ", cached " << reused
                                          << ", generated " << result.at("tokens").size()
                                          << " in " << result.at("decode_seconds") << " decode seconds\n";
                                return millie2::ChatUsage{prompt, result.at("tokens").size(), reused};
                        }});
                } catch (const millie2::PreviousResponseNotFound &error) {
                    respond(response, {{"error", {{"message", error.what()}}}}, 404);
                } catch (const std::exception &error) {
                    respond(response, {{"error", {{"message", error.what()}}}}, 400);
                }
            }});
            if (!server.listen("127.0.0.1", port)) throw std::runtime_error("Could not bind local port");
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
}
