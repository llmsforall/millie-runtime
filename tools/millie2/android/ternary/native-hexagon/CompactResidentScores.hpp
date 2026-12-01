#pragma once
#include "SparseResidentScores.hpp"
#include <numeric>
namespace millie_htp {
// Read only resident candidates from a canonical key source. In particular,
// GPUSelectorMapped decodes the unchanged Q8 codes/scales without retaining
// a second full-history CPU key array. Keep the existing FMA scoring order.
template<class KeySource> inline Vec compact_resident_sparse_scores(
 Pool&pool,const KeySource&source,const Vec&queries,
 const std::vector<uint32_t>&selected,unsigned rows){
 if(!rows||rows>5||queries.size()!=size_t(rows)*512)throw std::runtime_error("Compact resident query extent");
 for(auto id:selected)if(size_t(id+1)*128>source.size())throw std::runtime_error("Compact resident key extent");
 std::vector<uint16_t>keys(selected.size()*128);
 pool.run(selected.size(),[&](size_t i){for(unsigned j=0;j<128;j++)keys[i*128+j]=source[size_t(selected[i])*128+j];});
 std::vector<uint32_t>local(selected.size());std::iota(local.begin(),local.end(),0);
 return resident_sparse_scores(pool,keys,queries,local,rows);
}
}
