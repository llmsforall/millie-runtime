#pragma once

#include "Chat.hpp"
#import <CommonCrypto/CommonDigest.h>

namespace millie2::phone {
inline std::string cacheMode(const Json &request) {
    auto mode = request.value("cache_control", std::string("reuse"));
    if (mode != "reuse" && mode != "refresh" && mode != "off")
        throw std::invalid_argument("cache_control must be reuse, refresh or off");
    return mode;
}

inline std::string digest(const std::string &value) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(value.data(), static_cast<CC_LONG>(value.size()), hash);
    char hex[2 * sizeof(hash) + 1];
    for (size_t i = 0; i < sizeof(hash); ++i) snprintf(hex + 2 * i, 3, "%02x", hash[i]);
    return hex;
}

inline std::string conversation(const Json &request) {
    if (request.contains("conversation_id")) {
        auto id = request.at("conversation_id").get<std::string>();
        if (id.empty() || id.size() > 256 || id.find_first_of("\r\n\0", 0, 3) != std::string::npos)
            throw std::invalid_argument("Invalid conversation_id");
        return id;
    }
    // Keep the same prefix when the client sends later turns and tool results.
    Json opening = Json::array();
    for (const auto &message : request.at("messages")) {
        opening.push_back(message);
        if (message.at("role") == "user") break;
    }
    return "auto-" + digest(Json::array({opening, request.value("tools", Json::array())}).dump());
}
}
