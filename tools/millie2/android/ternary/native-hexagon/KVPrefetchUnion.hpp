#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace millie_htp {
// Prefetch selects complete four-token blocks. Deduplicate the block IDs before
// expanding to sorted row IDs, preserving the old sort/unique result exactly.
class KVPrefetchUnion {
    uint32_t blocks_;
    std::vector<uint64_t> bits_;
public:
    explicit KVPrefetchUnion(uint32_t blocks):blocks_(blocks),bits_((uint64_t(blocks)+63)/64,0) {}
    void add(uint32_t block) {
        if(block>=blocks_)throw std::runtime_error("Prefetch KV block outside history");
        bits_[block/64]|=uint64_t(1)<<(block%64);
    }
    std::vector<uint32_t> rows() const {
        size_t count=0;for(auto word:bits_)count+=__builtin_popcountll(word);
        std::vector<uint32_t> result;result.reserve(count*4);
        for(size_t i=0;i<bits_.size();i++) {
            uint64_t word=bits_[i];
            while(word) {
                uint64_t block=i*64+__builtin_ctzll(word);
                if(block>(UINT32_MAX-3)/4)throw std::runtime_error("Prefetch KV row extent");
                for(uint32_t k=0;k<4;k++)result.push_back(uint32_t(block*4+k));
                word&=word-1;
            }
        }
        return result;
    }
};
}
