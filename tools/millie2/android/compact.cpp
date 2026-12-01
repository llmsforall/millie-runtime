// Used in a private install staging directory after verifying the GGUF and native pack.
#include <fcntl.h>
#include <linux/falloc.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main() try {
    constexpr int64_t block = 4096;
    const auto index = nlohmann::json::parse(std::ifstream("experts.json"));
    const auto manifest = nlohmann::json::parse(std::ifstream("manifest.json"));
    int fd = open("model.gguf", O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    struct stat before{}, after{};
    if (fd < 0 || fstat(fd, &before) || before.st_nlink != 1 ||
        !S_ISREG(before.st_mode) || before.st_size != index.at("source_size") ||
        before.st_mtime != index.at("source_mtime") || index.at("tensors").size() != 96)
        throw std::runtime_error("Staged model and prepack index disagree");
    for (int layer = 0; layer < 48; ++layer) {
        for (const char* projection : {"down_proj", "gate_up_proj"}) {
            const auto name = "model.language_model.layers." + std::to_string(layer)
                + ".mlp.experts." + projection;
            const auto& tensor = manifest.at("tensors").at(name);
            const auto& packed = index.at("tensors").at(name);
            const auto offset = tensor.at("offset").get<int64_t>();
            const auto bytes = tensor.at("nbytes").get<int64_t>();
            if (offset < 0 || bytes <= 0 || bytes > before.st_size - offset ||
                offset != packed.at("source_offset") || bytes != packed.at("source_nbytes"))
                throw std::runtime_error("Expert source extent mismatch");
            const auto start = (offset + block - 1) / block * block;
            const auto end = (offset + bytes) / block * block;
            if (end <= start || fallocate(fd, FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE, start, end - start))
                throw std::system_error(errno, std::generic_category(), "Reclaiming expert blocks");
        }
    }
    const timespec times[] = {before.st_atim, before.st_mtim};
    if (futimens(fd, times) || fsync(fd) || fstat(fd, &after) || close(fd) ||
        after.st_size != before.st_size || after.st_blocks >= before.st_blocks)
        throw std::runtime_error("Compacted model failed filesystem checks");
    std::cout << "GGUF allocated bytes after compaction: " << after.st_blocks * 512LL << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
