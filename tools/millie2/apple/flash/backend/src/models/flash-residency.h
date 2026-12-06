#pragma once

#include <cstdlib>
#include <cstring>

namespace flash_preview {
inline int resident_count(int fallback) {
    const char *value = std::getenv("PHONE_FLASH_RESIDENTS");
    if (!value) return fallback;
    if (std::strcmp(value, "24") == 0) return 24;
    if (std::strcmp(value, "48") == 0) return 48;
    return fallback;
}
}
