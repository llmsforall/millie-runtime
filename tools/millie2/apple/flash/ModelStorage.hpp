#pragma once

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace millie2::flash {

inline std::string hexDigest(const unsigned char *digest) {
    char result[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) snprintf(result + 2 * i, 3, "%02x", digest[i]);
    return result;
}

inline std::string fileSha256(const std::filesystem::path &file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) throw std::runtime_error("Could not read " + file.filename().string());
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    std::vector<char> bytes(1 << 20);
    while (input.read(bytes.data(), bytes.size()) || input.gcount())
        CC_SHA256_Update(&context, bytes.data(), static_cast<CC_LONG>(input.gcount()));
    if (!input.eof()) throw std::runtime_error("Could not verify " + file.filename().string());
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context);
    return hexDigest(digest);
}

inline NSURL *sharedModelsRoot() {
    id group = [NSBundle.mainBundle objectForInfoDictionaryKey:@"MillieModelAppGroup"];
    if (![group isKindOfClass:NSString.class] || ![group length]) return nil;
    NSURL *container = [NSFileManager.defaultManager containerURLForSecurityApplicationGroupIdentifier:group];
    return [container URLByAppendingPathComponent:@"Models" isDirectory:YES];
}

inline NSDictionary *fileReceipt(const std::filesystem::path &file, NSString *digest) {
    struct stat st{};
    if (lstat(file.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return nil;
    return @{@"sha256":digest, @"bytes":@(st.st_size), @"device":@(st.st_dev), @"inode":@(st.st_ino),
             @"mtime":@(st.st_mtimespec.tv_sec), @"mtime_ns":@(st.st_mtimespec.tv_nsec),
             @"ctime":@(st.st_ctimespec.tv_sec), @"ctime_ns":@(st.st_ctimespec.tv_nsec)};
}

inline bool completeFlashShards(const std::string &entry, const std::set<std::string> &names) {
    if (!names.count(entry) || !names.count("flash-router.bin")) return false;
    static const std::regex pattern("(.+)-([0-9]{5})-of-([0-9]{5})\\.gguf");
    std::smatch parts;
    if (!std::regex_match(entry, parts, pattern)) return true;
    const int total = std::stoi(parts[3]);
    if (parts[2] != "00001" || total < 2 || size_t(total) >= names.size()) return false;
    const auto prefix = parts[1].str();
    for (int part = 1; part <= total; ++part) {
        char suffix[32];
        snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", part, total);
        if (!names.count(prefix + suffix)) return false;
    }
    return true;
}

}
