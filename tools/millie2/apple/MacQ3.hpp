#pragma once
#include <filesystem>
#include <functional>
#include <nlohmann/json.hpp>

namespace millie_apple {
// Keep the two Metal engine implementations private to their respective binaries.
__attribute__((visibility("default"))) nlohmann::json generateMacQ3(
    const std::filesystem::path &model, const std::filesystem::path &resources,
    const std::filesystem::path &scratch, const nlohmann::json &request,
    const std::function<void(const char *)> &progress, const std::function<void(int)> &emitToken);
}
