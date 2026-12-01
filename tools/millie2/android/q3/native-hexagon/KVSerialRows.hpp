#pragma once
#include "KVSelectedUnion.hpp"
namespace millie_htp {
struct KVSerialRow {
 std::vector<uint32_t> selected,rows;
 std::vector<size_t> source_slots;
};
// Match independent N1 key ordering and key count using a gathered batch union.
// Source slots refer to caller-owned immutable row storage, never DSP scratch.
inline std::vector<KVSerialRow> kv_serial_rows(const std::vector<uint32_t>&selected,const std::vector<uint32_t>&union_rows,size_t past,size_t tokens){
 if(!tokens||tokens>4||past>16777216-tokens||union_rows.empty()||(!selected.empty()&&selected.size()!=tokens*2051))throw std::runtime_error("Serial KV plan extent");
 for(size_t i=0;i<union_rows.size();i++)if(union_rows[i]>=past+tokens||(i&&union_rows[i]<=union_rows[i-1]))throw std::runtime_error("Serial KV union order/extent");
 std::vector<KVSerialRow> result(tokens);
 for(size_t t=0;t<tokens;t++){
  auto&row=result[t];
  if(!selected.empty())row.selected.assign(selected.begin()+t*2051,selected.begin()+(t+1)*2051);
  row.rows=kv_selected_union(row.selected,past+t,1);row.source_slots.reserve(row.rows.size());
  for(uint32_t id:row.rows){
   if(id>=past+t+1)throw std::runtime_error("Serial KV selection is noncausal");
   auto found=std::lower_bound(union_rows.begin(),union_rows.end(),id);
   if(found==union_rows.end()||*found!=id)throw std::runtime_error("Serial KV union missing selected row");
   row.source_slots.push_back(size_t(found-union_rows.begin()));
  }
 }
 return result;
}
}
