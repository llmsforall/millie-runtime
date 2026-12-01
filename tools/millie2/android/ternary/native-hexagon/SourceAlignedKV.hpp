#pragma once
#include "KVResidency.hpp"
#include "BlockIdRadix.hpp"
#include <numeric>
#include <stdexcept>
namespace millie_htp {
// Reuse moments of the unchanged prefix. The suffix keeps the existing
// two-pass arithmetic; merging may change FP64 rounding and is opt-in.
inline std::pair<double,double> source_merge_moments(std::pair<double,double> prefix,size_t prefix_count,const float*tail,size_t tail_count){
 if(!prefix_count)throw std::runtime_error("Source moments require nonempty prefix");
 if(!tail_count)return prefix;
 auto suffix=KVLogicalCache::moments(tail,tail_count);
 double total=double(prefix_count)+double(tail_count),delta=suffix.first-prefix.first;
 return {prefix.first+delta*(double(tail_count)/total),prefix.second+suffix.second+delta*delta*(double(prefix_count)*double(tail_count)/total)};
}
// Source contract: lookahead admits historical blocks; the current query only
// reselects active blocks within that post-admission set and the current block.
inline void source_kv_admit(KVLogicalCache&cache,const std::vector<float>&early,unsigned position,const uint32_t*prefix_top=nullptr,unsigned prefix_count=0,bool filter_rank=false,bool radix_ids=false,const std::pair<double,double>*known_moments=nullptr,bool single_rank=false){
 const unsigned historical=position/4;if(early.size()!=historical)throw std::runtime_error("Source KV historical score extent");
 if(position<4096)return;
 if(KVLogicalCache::configured_capacity()!=4096||historical<512)throw std::runtime_error("Source KV residency capacity/warmup");
 for(float value:early)if(!std::isfinite(value))throw std::runtime_error("Nonfinite source KV admission score");
 single_rank=single_rank&&prefix_top&&filter_rank;
 std::vector<uint32_t>base;
 auto better=[&](uint32_t a,uint32_t b){return early[a]==early[b]?a<b:early[a]>early[b];};
 if(prefix_top){
  if(prefix_count<512||prefix_count>historical)throw std::runtime_error("Source KV prefix hint extent");
  std::vector<uint8_t>seen(prefix_count);base.reserve(512+historical-prefix_count);
  for(unsigned i=0;i<512;i++){unsigned id=prefix_top[i];if(id>=prefix_count||seen[id])throw std::runtime_error("Source KV prefix hint ID/duplicate");seen[id]=1;base.push_back(id);}
  for(unsigned id=prefix_count;id<historical;id++)base.push_back(id);
  // Adding keys cannot promote an old key outside the old top512.
  if(!single_rank&&base.size()>512){std::partial_sort(base.begin(),base.begin()+512,base.end(),better);base.resize(512);}
 }else{base.resize(historical);std::iota(base.begin(),base.end(),0);std::partial_sort(base.begin(),base.begin()+512,base.end(),better);base.resize(512);}
 auto moments=known_moments?*known_moments:KVLogicalCache::moments(early.data(),early.size());std::vector<std::pair<float,uint32_t>>scores;
 if(filter_rank){
  // The raw top512 supplies512 distinct candidates at or above this cutoff.
  // A nonnegative residency bonus cannot lower them; candidates below it
  // cannot enter the biased top512. Keep equal-score candidates for ID ties.
  if((!single_rank&&base.size()!=512)||base.size()<512)throw std::runtime_error("Source admission cutoff extent");
  // The cached prefix top512 alone supplies512 raw scores >= this
  // threshold. Adding fresh keys or a nonnegative residency bonus cannot
  // lower the true kth score. Rank their union once; extra candidates are
  // harmless, and excluded old nonresidents cannot enter the top512.
  float cutoff=early[base[0]];for(unsigned i=0;i<512;i++)cutoff=std::min(cutoff,early[base[i]]);
  float bonus=float(std::sqrt(moments.second/historical));
  static thread_local std::vector<uint8_t>seen;seen.assign(historical,uint8_t(0));scores.reserve(cache.order.size()+base.size());
  for(unsigned id:cache.order)if(id<historical&&!seen[id]){seen[id]=1;float score=early[id]+bonus;if(score>=cutoff)scores.emplace_back(score,id);}
  for(unsigned id:base)if(!seen[id]){seen[id]=1;if(!single_rank||early[id]>=cutoff)scores.emplace_back(early[id]+0.f,id);}
  if(scores.size()<512)throw std::runtime_error("Source admission cutoff lost candidates");
  KVLogicalCache::select_scores(scores,!getenv("MILLIE_Q3_SOURCE_UNORDERED_RANK"));
 }else scores=cache.ranked(base,historical,moments.second,1.f,[&](unsigned id){return early[id];},!getenv("MILLIE_Q3_SOURCE_UNORDERED_RANK"));
 std::vector<uint32_t>admitted;for(auto pair:scores)admitted.push_back(pair.second);if(radix_ids)sort_selected_block_ids(admitted);else std::sort(admitted.begin(),admitted.end());cache.admit(admitted);
}
inline std::vector<uint32_t> source_kv_active(const std::vector<uint32_t>&resident,const std::vector<float>&actual,unsigned position,bool radix_ids=false){
 const unsigned count=position+1,complete=count/4,historical=position/4;
 if(actual.size()!=complete||complete<512)throw std::runtime_error("Source KV current score extent");
 std::vector<uint32_t>candidates;
 if(position<4096){candidates.resize(complete);std::iota(candidates.begin(),candidates.end(),0);}
 else{
  candidates=resident;for(auto id:candidates)if(id>=historical)throw std::runtime_error("Source KV resident is not historical");
  if(complete>historical)candidates.push_back(historical);
  if(getenv("MILLIE_Q3_SOURCE_FAST_ACTIVE")){
   std::vector<uint8_t>seen(complete);for(auto id:candidates){if(seen[id])throw std::runtime_error("Duplicate source KV resident");seen[id]=1;}
  }else{std::sort(candidates.begin(),candidates.end());if(std::adjacent_find(candidates.begin(),candidates.end())!=candidates.end())throw std::runtime_error("Duplicate source KV resident");}
 }
 if(candidates.size()<512)throw std::runtime_error("Source KV active candidate count");
 for(auto id:candidates)if(!std::isfinite(actual[id]))throw std::runtime_error("Nonfinite source KV current score");
 auto better=[&](uint32_t a,uint32_t b){return actual[a]==actual[b]?a<b:actual[a]>actual[b];};
 if(getenv("MILLIE_Q3_SOURCE_FAST_ACTIVE")){if(candidates.size()>512)std::nth_element(candidates.begin(),candidates.begin()+512,candidates.end(),better);}
 else std::partial_sort(candidates.begin(),candidates.begin()+512,candidates.end(),better);
 candidates.resize(512);if(radix_ids)sort_selected_block_ids(candidates);else std::sort(candidates.begin(),candidates.end());return candidates;
}
}
