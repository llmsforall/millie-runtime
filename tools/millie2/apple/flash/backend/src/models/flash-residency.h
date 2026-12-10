#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace flash_preview {
inline constexpr int expert_count = 256;
inline constexpr int trained_seed_count = 64;

inline int resident_count(int fallback) {
    const char *value = std::getenv("PHONE_FLASH_RESIDENTS");
    if (!value) return fallback;
    // At least one token's eight winners, up to the entire expert pool.
    char *end = nullptr;
    const long count = std::strtol(value, &end, 10);
    if (end == value || *end || count < 8 || count > expert_count) {
        throw std::invalid_argument(
            "PHONE_FLASH_RESIDENTS must be a whole number from 8 to " +
            std::to_string(expert_count) + " (got '" + value + "')");
    }
    return int(count);
}
}
