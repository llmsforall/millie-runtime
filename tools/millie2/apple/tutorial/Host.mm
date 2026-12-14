#include "Host.hpp"

namespace tutorial {
void Host::load(const Json &model, const fs::path &directory, const fs::path &cache) {
    std::lock_guard lock(gate);
    engine.reset();
    activeModel.clear();
    engine = makeEngine(model, directory, cache);
    activeModel = model.at("repo");
}

millie2::ChatUsage Host::reply(const Json &body, const Emit &emit, const Stop &stop, const ReplyObservers &observers) {
    std::lock_guard lock(gate);
    if (!engine) throw std::runtime_error("Load a model on the iPhone first");
    if (!body.value("stream", false) || body.value("model", activeModel) != activeModel)
        throw std::invalid_argument("Select the active model and set stream=true");
    if (stop && stop()) throw std::runtime_error("Client disconnected");
    cancel = false;
    return engine->reply(body, emit, [&] { return cancel || (stop && stop()); }, observers);
}

size_t Host::prepare(const Json &body, const ReplyObservers &observers, const Stop &stop) {
    std::lock_guard lock(gate);
    if(!engine)throw std::runtime_error("Load a model on the iPhone first");
    cancel=false;
    return engine->prepare(body,[&] { return cancel.load() || (stop && stop()); },observers);
}

bool Host::has(const std::string &id) {
    std::lock_guard lock(gate);
    return engine && engine->has(id);
}

void Host::clear(const std::string &id) {
    std::lock_guard lock(gate);
    if (engine) engine->clear(id);
}

}
