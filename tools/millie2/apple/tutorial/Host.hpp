#pragma once
#include "Runtime.hpp"

namespace tutorial {
class Host {
    std::mutex gate;
    std::unique_ptr<Engine> engine;
    std::string activeModel;
    std::atomic_bool cancel{false};
public:
    void load(const Json &, const fs::path &, const fs::path &);
    millie2::ChatUsage reply(const Json &, const Emit &, const Stop & = {}, const ReplyObservers & = {});
    size_t prepare(const Json &, const ReplyObservers &, const Stop & = {});
    bool has(const std::string &);
    void clear(const std::string &);
    void stopReply() { cancel = true; }
};
}
