#pragma once

#import <Foundation/Foundation.h>
#include "../PhoneConversation.hpp"
#include "../../ChatHTTP.hpp"

namespace tutorial {
using millie2::Json;
using Emit = std::function<void(const std::string &)>;
using Stop = std::function<bool()>;
struct ReplyTiming {
    size_t visibleTokens=0;
    double decodeMillis=0;
};
struct ReplyObservers {
    std::function<void(size_t,size_t)> prefill;
    std::function<void(const ReplyTiming &)> timing;
};
namespace fs = std::filesystem;

using millie2::phone::cacheMode;
using millie2::phone::conversation;

struct Engine {
    virtual ~Engine() = default;
    virtual millie2::ChatUsage reply(const Json &, const Emit &, const Stop &, const ReplyObservers &) = 0;
    virtual size_t prepare(const Json &, const Stop &, const ReplyObservers &) {
        throw std::runtime_error("This model cannot index a text document");
    }
    virtual bool has(const std::string &) = 0;
    virtual void clear(const std::string &) = 0;
};

std::unique_ptr<Engine> makeEngine(const Json &model, const fs::path &directory, const fs::path &cache);
std::unique_ptr<Engine> makeLegacy(const Json &model, const fs::path &weights, const fs::path &cache);
}
