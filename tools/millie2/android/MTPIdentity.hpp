#pragma once
#include <string>
namespace millie_benchmark {
inline constexpr const char* legacy_mtp_manifest_sha256="5a75cbc7f416de307bdf7f1c40a2cc458e1ec205ef1686681e74c269ba1df67c";
inline bool compatible_mtp_checkpoint(const std::string& saved,const std::string& current){
    if(current.empty())return saved.empty();
    if(saved.empty())return current==legacy_mtp_manifest_sha256;
    return saved==current;
}
}
