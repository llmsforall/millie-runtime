#pragma once
#include <vector>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <cstdlib>
namespace millie_htp {
inline std::vector<uint32_t> kv_selected_union(const std::vector<uint32_t>&selected,size_t past,size_t tokens){
 if((getenv("MILLIE_KV_UNION_BITSET")||(tokens>5&&getenv("MILLIE_KV_PREFILL_UNION_BITSET")))&&past+tokens<=16777216){
  size_t total=past+tokens;static thread_local std::vector<uint64_t>bits;bits.resize((total+63)/64);std::fill(bits.begin(),bits.end(),uint64_t(0));
  for(size_t t=0;t<tokens;t++){size_t count=past+t+1;if(count<=2048){for(uint32_t id=0;id<count;id++)bits[id/64]|=uint64_t(1)<<(id%64);}else{if(selected.size()!=tokens*2051)throw std::runtime_error("Bounded KV selection extent");for(size_t j=0;j<2048+count%4;j++){auto id=selected[t*2051+j];if(id>=total)throw std::runtime_error("KV union row outside history");bits[id/64]|=uint64_t(1)<<(id%64);}}}
  std::vector<uint32_t>ids;ids.reserve(std::min(total,tokens*2051));for(size_t i=0;i<bits.size();i++){uint64_t word=bits[i];while(word){unsigned bit=__builtin_ctzll(word);ids.push_back(uint32_t(i*64+bit));word&=word-1;}}return ids;
 }
        std::vector<uint32_t> ids;
        for(size_t t=0;t<tokens;t++){
            size_t count=past+t+1;
            if(count<=2048){for(uint32_t id=0;id<count;id++)ids.push_back(id);}
            else {if(selected.size()!=tokens*2051)throw std::runtime_error("Bounded KV selection extent");for(size_t j=0;j<2048+count%4;j++)ids.push_back(selected[t*2051+j]);}
        }
        std::sort(ids.begin(),ids.end());ids.erase(std::unique(ids.begin(),ids.end()),ids.end());return ids;

}
}
