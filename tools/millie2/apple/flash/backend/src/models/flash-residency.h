#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace flash_preview {
inline int resident_count(int fallback) {
    const char *value = std::getenv("PHONE_FLASH_RESIDENTS");
    if (!value) return fallback;
    // Any whole number of eligible experts from 8 (one token's winners) to 64.
    char *end = nullptr;
    const long count = std::strtol(value, &end, 10);
    if (end == value || *end || count < 8 || count > 64) {
        throw std::invalid_argument(
            "PHONE_FLASH_RESIDENTS must be a whole number from 8 to 64 (got '" + std::string(value) + "')");
    }
    return int(count);
}
}
