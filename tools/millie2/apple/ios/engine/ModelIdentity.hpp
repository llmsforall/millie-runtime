#pragma once
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

namespace millie2 {
// This first integration uses the lab's tensor-layout manifest. Reject an
// incompatible GGUF before interpreting bytes at those recorded offsets.
inline void validateHeader(const std::string& path,const nlohmann::json& manifest) {
    size_t bytes=manifest.at("data_offset");
    if(bytes>128*1024*1024)throw std::runtime_error("Invalid manifest header length");
    std::ifstream file(path,std::ios::binary);
    std::vector<unsigned char> header(bytes);
    if(!file.read(reinterpret_cast<char*>(header.data()),bytes))throw std::runtime_error("Cannot read model header");
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(header.data(),static_cast<CC_LONG>(header.size()),digest);
    std::string hash;const char* hex="0123456789abcdef";
    for(unsigned char value:digest){hash+=hex[value>>4];hash+=hex[value&15];}
    if(hash!=manifest.at("header_sha256").get<std::string>())
        throw std::runtime_error("GGUF header does not match this build's tensor manifest");
}
}
