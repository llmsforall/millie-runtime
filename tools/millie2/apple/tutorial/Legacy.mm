#include "Runtime.hpp"
#import <CommonCrypto/CommonDigest.h>
#include "../DemoTokenizer.hpp"
#include "../ios/Generate.hpp"

namespace tutorial {
class LegacyEngine final : public Engine {
    fs::path weights, bundle, cache;
    std::string quant, chatTemplate;
    DemoTokenizer tokenizer;
    std::vector<std::string> vocabulary;
    millie_apple::WarmSession warm;

    static std::string key(const std::string &id) {
        unsigned char hash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(id.data(), static_cast<CC_LONG>(id.size()), hash);
        char name[2 * sizeof(hash) + 1];
        for (size_t i = 0; i < sizeof(hash); ++i) snprintf(name + i * 2, 3, "%02x", hash[i]);
        return name;
    }

    Json record(const std::string &id) const {
        std::ifstream input(cache / (key(id) + ".json"));
        return input ? Json::parse(input, nullptr, false) : Json(nullptr);
    }

    fs::path prefix(const Json &record, const std::string &id) const {
        if (!record.is_object()) return {};
        const auto name = record.value("prefix", std::string());
        const auto prefixKey = key(id) + "-";
        if (name.rfind(prefixKey, 0) != 0 || name.find_first_not_of("0123456789abcdefABCDEF-") != std::string::npos)
            return {};
        return fs::is_regular_file(cache / "prefixes" / name / "complete.json") ? cache / "prefixes" / name : fs::path{};
    }

public:
    LegacyEngine(const Json &model, const fs::path &path, const fs::path &cachePath)
        : weights(path), bundle(NSBundle.mainBundle.resourcePath.fileSystemRepresentation), cache(cachePath),
          quant(model.at("backend").get<std::string>()), chatTemplate(millie2::readText(bundle / "chat_template.jinja")),
          tokenizer((bundle / "demo-tokenizer.json").string()), vocabulary(millie2::readTokenBytes(bundle)) {
        if (quant != "q3" && quant != "ternary") throw std::invalid_argument("Unsupported Millie 2 quantization");
        millie2::validateHeader(weights.string(), nm::json((bundle / (quant == "q3" ? "assets" : "assets-ternary") / "manifest.json").string()));
    }

    millie2::ChatUsage reply(const Json &request, const Emit &emit, const Stop &stop, const ReplyObservers &) override {
        auto body = request;
        for (auto &message : body.at("messages")) {
            if (message.at("role") == "developer") message["role"] = "system";
            if (!message.contains("content") || message["content"].is_null()) message["content"] = "";
        }
        millie2::prepareThinking(body);
        const auto id = conversation(body), mode = cacheMode(body);
        const auto ids = tokenizer.encode(millie2::render(body, chatTemplate));
        const auto stable = tokenizer.encode(millie2::render(body, chatTemplate, false));
        const auto capture = size_t(std::mismatch(ids.begin(), ids.end(), stable.begin(), stable.end()).first - ids.begin());
        constexpr size_t context = 262144;
        const int budget = millie2::completionBudget(body, context);
        if (ids.empty() || ids.size() >= context || (budget && ids.size() + budget > context))
            throw std::invalid_argument("Prompt and output exceed the Millie 2 context");
        nm::J options = {{"quant", quant}, {"stream_attention", true}, {"prompt_ids", ids},
            {"max_tokens", budget ? budget : int(std::min<size_t>(1024, context - ids.size()))},
            {"seed", body.value("seed", uint32_t(42))}};
        const auto thinking = body.value("thinking_budget", body.value("vllm_xargs", Json::object()).value("thinking_budget", 0));
        if (thinking > 0) {
            const auto close = std::find(vocabulary.begin(), vocabulary.end(), "</think>");
            if (close == vocabulary.end()) throw std::runtime_error("Missing thinking delimiter");
            options["thinking_budget"] = thinking;
            options["thinking_close_token"] = std::distance(vocabulary.begin(), close);
        }
        const auto previous = mode == "off" ? Json(nullptr) : record(id);
        const auto previousPath = prefix(previous, id);
        size_t reused = 0;
        if (mode == "reuse" && !previousPath.empty() && previous.contains("tokens")) {
            const auto tokens = previous["tokens"].get<std::vector<int>>();
            if (!tokens.empty() && tokens.size() <= capture && std::equal(tokens.begin(), tokens.end(), ids.begin())) {
                options["load_prefix"] = previousPath.filename().string();
                reused = tokens.size();
            }
        }
        std::string stage;
        const auto stagePrefix = [&] {
            stage = key(id) + "-" + NSUUID.UUID.UUIDString.UTF8String;
            options["save_prefix"] = stage;
            options["save_prefix_tokens"] = capture;
        };
        if (mode != "off" && capture > reused) stagePrefix();
        auto check = [&] { if (stop()) throw std::runtime_error("Generation stopped"); };
        bool emitted = false;
        auto generate = [&] {
            return millie_apple::generate(weights, bundle, cache, options, [&](const char *) { check(); },
                [&](int token) { check(); emitted = true; emit(vocabulary.at(token)); }, &warm);
        };
        nm::J result;
        try {
            check();
            try {
                result = generate();
            } catch (const std::exception &) {
                if (!reused || emitted || stop()) throw;
                std::error_code ignored;
                if (!stage.empty()) fs::remove_all(cache / "prefixes" / stage, ignored);
                options.erase("load_prefix");
                stagePrefix();
                result = generate();
            }
            check();
            if (!stage.empty()) {
                const auto filename = cache / (key(id) + ".json");
                const auto state = Json{{"prefix", stage}, {"tokens", std::vector<int>(ids.begin(), ids.begin() + capture)}}.dump();
                NSData *data = [NSData dataWithBytes:state.data() length:state.size()];
                if (![data writeToURL:[NSURL fileURLWithPath:@(filename.c_str())] options:NSDataWritingAtomic error:nil])
                    throw std::runtime_error("Could not store conversation cache metadata");
            }
        } catch (...) {
            std::error_code ignored;
            if (!stage.empty()) fs::remove_all(cache / "prefixes" / stage, ignored);
            throw;
        }
        if (!stage.empty() && !previousPath.empty()) {
            std::error_code ignored;
            fs::remove_all(previousPath, ignored);
        }
        return {ids.size(), result.at("tokens").size(), result.at("restored_prefix_tokens").get<size_t>()};
    }

    bool has(const std::string &id) override { return !prefix(record(id), id).empty(); }
    void clear(const std::string &id) override {
        auto saved = prefix(record(id), id);
        if (!saved.empty()) fs::remove_all(saved);
        fs::remove(cache / (key(id) + ".json"));
        warm.checkpoint.reset();
    }
    // Millie 2 stores the system and tools with each conversation checkpoint.
};

std::unique_ptr<Engine> makeLegacy(const Json &model, const fs::path &weights, const fs::path &cache) {
    return std::make_unique<LegacyEngine>(model, weights, cache);
}
}
