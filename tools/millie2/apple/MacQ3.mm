#include "ios/Generate.hpp"

namespace millie_apple {
nlohmann::json generateMacQ3(
    const std::filesystem::path &model, const std::filesystem::path &resources,
    const std::filesystem::path &scratch, const nlohmann::json &request,
    const std::function<void(const char *)> &progress, const std::function<void(int)> &emitToken) {
    return generate(model, resources, scratch, request, progress, emitToken);
}
}
