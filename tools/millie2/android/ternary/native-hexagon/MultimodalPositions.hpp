#pragma once
#include <array>
#include <vector>
#include <algorithm>
#include <cstdint>
namespace millie_htp {
struct MultimodalPositions {
 std::vector<std::array<int32_t,3>> values;
 int32_t coordinate(uint32_t index,unsigned pair)const{
  if(values.empty())return index;
  const unsigned axis=pair%3==1?1:(pair%3==2&&pair<30?2:0);
  if(index<values.size())return values[index][axis];
  const auto&last=values.back();return std::max({last[0],last[1],last[2]})+1+index-values.size();
 }
};
}
