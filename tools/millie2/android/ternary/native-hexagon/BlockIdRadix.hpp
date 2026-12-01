#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
// Exact integer ordering only. Larger IDs and other extents use std::sort.
inline void sort_selected_block_ids(std::vector<uint32_t>&ids){
 if(ids.size()!=512||*std::max_element(ids.begin(),ids.end())>65535){std::sort(ids.begin(),ids.end());return;}
 std::array<uint32_t,512>temporary;
 for(unsigned shift:{0u,8u}){
  std::array<unsigned,256>offset{};
  for(auto id:ids)++offset[(id>>shift)&255];
  unsigned sum=0;for(auto&count:offset){unsigned n=count;count=sum;sum+=n;}
  for(auto id:ids)temporary[offset[(id>>shift)&255]++]=id;
  std::copy(temporary.begin(),temporary.end(),ids.begin());
 }
}
