#include "Runtime.hpp"
#import "../flash/Session.h"
#import <CommonCrypto/CommonDigest.h>
#include "../../flash/ChatRequest.hpp"
#include "../flash/ModelStorage.hpp"

namespace tutorial {
static NSString *text(const std::string &s) {
    return [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
}


class FlashEngine final : public Engine {
    MillieFlashSession *session;
public:
    FlashEngine(const Json &model, const fs::path &weights, const fs::path &cache) {
        auto bundle = [NSBundle bundleForClass:MillieFlashSession.class];
        auto profile = [bundle URLForResource:@"metal-profile" withExtension:@"json"];
        NSString *precision = model.contains("hyperconnections") ? text(model.at("hyperconnections")) : nil;
        NSURL *draft = model.contains("draft") ?
            [NSURL fileURLWithPath:text((weights.parent_path()/model.at("draft").get<std::string>()).string())] : nil;
        if (!draft && model.contains("bundled_draft")) {
            NSURL *manifest = [NSBundle.mainBundle URLForResource:@"flash-portable-model" withExtension:@"json"];
            if (!manifest || Json::parse(millie2::readText(manifest.fileSystemRepresentation)) != model)
                throw std::runtime_error("The bundled draft requires the pinned app model manifest");
            const auto &info = model.at("bundled_draft");
            NSString *name = text(info.at("name"));
            draft = [NSBundle.mainBundle URLForResource:name.stringByDeletingPathExtension
                                           withExtension:name.pathExtension];
            if (!draft || fs::file_size(draft.fileSystemRepresentation) != info.at("bytes").get<uint64_t>() ||
                millie2::flash::fileSha256(draft.fileSystemRepresentation) != info.at("sha256").get<std::string>())
                throw std::runtime_error("The bundled draft does not match the pinned app model manifest");
        }
#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
        if (!draft && [NSProcessInfo.processInfo.environment[@"MILLIE_TUTORIAL_SMOKE_VIDEO"] boolValue] &&
            ![NSProcessInfo.processInfo.environment[@"MILLIE_TUTORIAL_SMOKE_FDA"] boolValue] &&
            model.at("repo")=="llmsforall/Millie-Qwen4-35B-A3B-Q4" &&
            model.at("revision")=="87a477e212f0a764b7a9feb05215876c509f9a8c") {
            draft = [NSBundle.mainBundle URLForResource:@"radix-q8" withExtension:@"gguf"];
            if (!draft || millie2::flash::fileSha256(draft.fileSystemRepresentation)!=
                "3504a213bde2aae59371c9dffdbea659d6cec28c67e4a0604eb12b3649e3727c")
                throw std::runtime_error("Missing pinned demo draft model");
        }
#endif
        session = [[MillieFlashSession alloc] initWithPath:text(weights.string()) profile:profile
            cache:[NSURL fileURLWithPath:text(cache.string())] hyperconnectionPrecision:precision draftModel:draft];
        if (!session) throw std::runtime_error("Could not load Flash model");
    }

    NSMutableDictionary *makeRequest(const Json &body, const Stop &stop, const ReplyObservers &observers) {
        auto reference = body;
        reference["model"] = millie2::flash::alias;
        const auto normalized = millie2::flash::chatRequest(reference).dump();
        auto request = (NSMutableDictionary *)[NSJSONSerialization
            JSONObjectWithData:[NSData dataWithBytes:normalized.data() length:normalized.size()]
                       options:NSJSONReadingMutableContainers error:nil];
        if (!request) throw std::invalid_argument("Invalid chat request");
        request[@"conversationId"] = text(conversation(body));
        request[@"cacheMode"] = text(cacheMode(body));
        request[@"shouldStop"] = [^BOOL { return stop(); } copy];
        if(observers.prefill)
            request[@"prefillProgress"] = [^(NSUInteger done, NSUInteger total){ observers.prefill(done,total); } copy];
        return request;
    }

    size_t prepare(const Json &body, const Stop &stop, const ReplyObservers &observers) override {
        auto stats=[session prepareConversation:makeRequest(body,stop,observers)];
        if([stats[@"completed"] isEqual:@NO] || !stats[@"promptTokens"])
            throw std::runtime_error("Document indexing stopped");
        return [stats[@"promptTokens"] unsignedIntegerValue];
    }

    millie2::ChatUsage reply(const Json &body, const Emit &emit, const Stop &stop, const ReplyObservers &observers) override {
        auto *request=makeRequest(body,stop,observers);
        auto stats = [session reply:request delta:^(NSString *piece) { emit(piece.UTF8String ?: ""); }];
        if (![stats[@"completed"] boolValue]) throw std::runtime_error("Generation stopped");
        if(observers.timing)
            observers.timing({[stats[@"visibleTokens"] unsignedIntegerValue],[stats[@"decodeMillis"] doubleValue]});
        return {[stats[@"promptTokens"] unsignedIntegerValue],
                [stats[@"estimatedTokens"] unsignedIntegerValue],
                [stats[@"promptTokensReused"] unsignedIntegerValue]};
    }

    bool has(const std::string &id) override { return [session hasConversation:text(id)]; }
    void clear(const std::string &id) override { [session discardConversation:text(id)]; }
};

std::unique_ptr<Engine> makeEngine(const Json &model, const fs::path &directory, const fs::path &cache) {
    const auto &files = model.at("files");
    for (const auto &file : files) {
        const auto name = file.at("name").get<std::string>();
        if (!fs::is_regular_file(directory / name) ||
            fs::file_size(directory / name) != file.at("bytes").get<uint64_t>()) {
            throw std::runtime_error("Missing or incomplete model file: " + name);
        }
    }
    fs::create_directories(cache);
    const auto weights = directory / model.at("entry").get<std::string>();
    if (model.at("backend") == "flash") return std::make_unique<FlashEngine>(model, weights, cache);
    return makeLegacy(model, weights, cache);
}
}
