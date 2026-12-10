#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace flash_preview {
// Dimensions of the Flash Preview adapter and its matching router kernels.
inline constexpr int adapter_expert_count = 256;
inline constexpr int adapter_experts_per_token = 8;
inline constexpr int trained_seed_count = 64;

inline int resident_count_for_model(int fallback, int expert_count, int experts_per_token) {
    const char *value = std::getenv("PHONE_FLASH_RESIDENTS");
    if (!value) return fallback;
    // At least one token's winners, up to the model's entire expert pool.
    char *end = nullptr;
    const long count = std::strtol(value, &end, 10);
    if (end == value || *end || count < experts_per_token || count > expert_count) {
        throw std::invalid_argument(
            "PHONE_FLASH_RESIDENTS must be a whole number from " + std::to_string(experts_per_token) + " to " +
            std::to_string(expert_count) + " (got '" + value + "')");
    }
    return int(count);
}

inline int resident_count(int fallback) {
    return resident_count_for_model(fallback, adapter_expert_count, adapter_experts_per_token);
}

inline void validate_router_layout(int expert_count, int experts_per_token) {
    if (expert_count != adapter_expert_count || experts_per_token != adapter_experts_per_token) {
        throw std::runtime_error(
            "Flash Preview lookahead router expects " + std::to_string(adapter_expert_count) +
            " experts and " + std::to_string(adapter_experts_per_token) + " per token; model has " +
            std::to_string(expert_count) + " experts and " + std::to_string(experts_per_token) + " per token");
    }
    resident_count_for_model(trained_seed_count, expert_count, experts_per_token);
}
}
