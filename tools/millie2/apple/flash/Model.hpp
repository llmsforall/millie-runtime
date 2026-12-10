#pragma once

#include "backend/src/models/flash-residency.h"
#include "llama.h"

#include <array>
#include <bitset>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace millie2::flash {

// The app supplies the installed first shard. llama opens the remaining GGUF
// splits relative to it. The trained lookahead adapter lives beside the shards.
inline llama_model *loadTarget(const std::filesystem::path &firstShard, llama_model_params params) {
    const auto router = firstShard.parent_path() / "flash-router.bin";
    constexpr size_t layers = 40;
    constexpr size_t resident = flash_preview::trained_seed_count;
    constexpr size_t matrixBytes = (8 * 2048 + flash_preview::adapter_expert_count * 8) * sizeof(float);
    constexpr size_t routerBytes = layers * resident + (layers - 1) * matrixBytes;
    std::ifstream input(router, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != std::streamoff(routerBytes)) {
        throw std::runtime_error("Missing or incomplete Flash lookahead adapter: " + router.string());
    }
    input.seekg(0);
    for (size_t layer = 0; layer < layers; ++layer) {
        std::array<unsigned char, resident> ids;
        std::bitset<flash_preview::adapter_expert_count> seen;
        if (!input.read(reinterpret_cast<char *>(ids.data()), ids.size())) {
            throw std::runtime_error("Could not read Flash resident experts");
        }
        for (auto id : ids) {
            if (seen.test(id)) {
                throw std::runtime_error("Duplicate resident expert in Flash lookahead adapter");
            }
            seen.set(id);
        }
    }
#ifdef _WIN32
    const int error=_putenv_s("PHONE_FLASH_ROUTER",router.u8string().c_str());
#else
    const int error=setenv("PHONE_FLASH_ROUTER",router.c_str(),1);
#endif
    if (error != 0) {
        throw std::runtime_error("Could not configure the Flash lookahead adapter");
    }
    params.load_mtp = false;
    auto *model = llama_model_load_from_file(firstShard.u8string().c_str(), params);
    if (!model) {
        throw std::runtime_error("Could not load Flash model from " + firstShard.string());
    }
    return model;
}

}
