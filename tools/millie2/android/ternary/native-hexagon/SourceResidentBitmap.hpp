#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace millie_htp {
// Only a snapshot used for active-set selection is compacted. The live causal
// cache keeps its original ordered LRU list throughout admission.
inline std::vector<uint32_t> source_resident_bitmap(const std::vector<uint32_t>&ids,unsigned historical){
 std::vector<uint32_t>words((size_t(historical)+31)/32,0);
 for(auto id:ids){if(id>=historical)throw std::runtime_error("Resident bitmap contains future ID");uint32_t bit=uint32_t(1)<<(id%32);if(words[id/32]&bit)throw std::runtime_error("Resident bitmap duplicate ID");words[id/32]|=bit;}
 return words;
}
inline std::vector<uint32_t> source_resident_bitmap_ids(const std::vector<uint32_t>&words,unsigned historical){
 if(words.size()!=(size_t(historical)+31)/32)throw std::runtime_error("Resident bitmap extent");
 std::vector<uint32_t>ids;ids.reserve(std::min(size_t(4096),size_t(historical)));
 for(size_t word=0;word<words.size();word++){uint32_t bits=words[word];while(bits){uint32_t id=uint32_t(word*32)+unsigned(__builtin_ctz(bits));if(id>=historical)throw std::runtime_error("Resident bitmap trailing bits");ids.push_back(id);bits&=bits-1;}}
 return ids;
}
}
