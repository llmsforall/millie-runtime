#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <utility>
#include <cstdlib>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
namespace millie_htp {
struct KVLogicalCache {
 std::vector<uint32_t> order; // Oldest first; independent of speculative physical reads.
 void bias_scores(std::vector<float>&scores,float strength)const{
  if(scores.empty()||order.empty()||!strength)return;
  double mean=0,variance=0;for(float v:scores)mean+=v;mean/=scores.size();for(float v:scores){double d=v-mean;variance+=d*d;}
  float bonus=strength*float(std::sqrt(variance/scores.size()));for(auto id:order)if(id<scores.size())scores[id]+=bonus;
 }
 static std::pair<double,double> moments(const float*values,size_t n){
#if defined(__aarch64__)
 if(getenv("MILLIE_KV_VECTOR_MOMENTS")){auto a=vdupq_n_f64(0),b=a;size_t i=0;for(;i+4<=n;i+=4){auto x=vld1q_f32(values+i);a=vaddq_f64(a,vcvt_f64_f32(vget_low_f32(x)));b=vaddq_f64(b,vcvt_f64_f32(vget_high_f32(x)));}double mean=vaddvq_f64(vaddq_f64(a,b));for(;i<n;i++)mean+=values[i];mean/=n;auto center=vdupq_n_f64(mean);a=vdupq_n_f64(0);b=a;i=0;for(;i+4<=n;i+=4){auto x=vld1q_f32(values+i);auto lo=vsubq_f64(vcvt_f64_f32(vget_low_f32(x)),center),hi=vsubq_f64(vcvt_f64_f32(vget_high_f32(x)),center);a=vaddq_f64(a,vmulq_f64(lo,lo));b=vaddq_f64(b,vmulq_f64(hi,hi));}double m2=vaddvq_f64(vaddq_f64(a,b));for(;i<n;i++){double delta=values[i]-mean;m2+=delta*delta;}return {mean,m2};}
#endif
double mean=0,m2=0;for(size_t i=0;i<n;i++)mean+=values[i];mean/=n;for(size_t i=0;i<n;i++){double d=values[i]-mean;m2+=d*d;}return {mean,m2};}
 static void select_scores(std::vector<std::pair<float,uint32_t>>&scores,bool ordered=true){
  auto better=[](auto a,auto b){return a.first==b.first?a.second<b.second:a.first>b.first;};
  // Attention consumes the selected set and its worst member, then sorts IDs.
  // Avoid sorting all512 scores when that intermediate order is not needed.
  if(!ordered){if(scores.size()>512)std::nth_element(scores.begin(),scores.begin()+512,scores.end(),better);scores.resize(512);std::iter_swap(std::max_element(scores.begin(),scores.end(),better),scores.end()-1);return;}
  if(getenv("MILLIE_KV_RANK_NTH")){if(scores.size()>512)std::nth_element(scores.begin(),scores.begin()+512,scores.end(),better);scores.resize(512);std::sort(scores.begin(),scores.end(),better);}
  else{std::partial_sort(scores.begin(),scores.begin()+512,scores.end(),better);scores.resize(512);}
 }
 template<class Get> std::vector<std::pair<float,uint32_t>> ranked(const std::vector<uint32_t>&base,unsigned count,double m2,float strength,Get get,bool ordered=true)const{
  if(getenv("MILLIE_KV_MARK_RANK")&&count<=4194304){
   static thread_local std::vector<uint8_t>flags;flags.resize(count);std::fill(flags.begin(),flags.end(),uint8_t(0));float bonus=strength*float(std::sqrt(m2/count));std::vector<std::pair<float,uint32_t>>scores;scores.reserve(order.size()+base.size());
   for(auto id:order)if(id<count&&!flags[id]){flags[id]=1;scores.emplace_back(get(id)+bonus,id);}
   for(auto id:base){if(id>=count)throw std::runtime_error("KV base score outside historical extent");if(!flags[id]){flags[id]=1;scores.emplace_back(get(id)+0.f,id);}}
   select_scores(scores,ordered);return scores;
  }
  if(getenv("MILLIE_KV_FAST_RANK")){
   auto resident=order;std::sort(resident.begin(),resident.end());resident.erase(std::unique(resident.begin(),resident.end()),resident.end());auto unique_base=base;std::sort(unique_base.begin(),unique_base.end());unique_base.erase(std::unique(unique_base.begin(),unique_base.end()),unique_base.end());
   float bonus=strength*float(std::sqrt(m2/count));std::vector<std::pair<float,uint32_t>>scores;scores.reserve(resident.size()+unique_base.size());
   for(auto id:resident)if(id<count)scores.emplace_back(get(id)+bonus,id);
   for(auto id:unique_base)if(!std::binary_search(resident.begin(),resident.end(),id))scores.emplace_back(get(id)+0.f,id);
   select_scores(scores,ordered);return scores;
  }
  auto candidates=base;for(auto id:order)if(id<count)candidates.push_back(id);std::sort(candidates.begin(),candidates.end());candidates.erase(std::unique(candidates.begin(),candidates.end()),candidates.end());
  auto resident=order;std::sort(resident.begin(),resident.end());float bonus=strength*float(std::sqrt(m2/count));std::vector<std::pair<float,uint32_t>> scores;scores.reserve(candidates.size());
  for(auto id:candidates)scores.emplace_back(get(id)+(std::binary_search(resident.begin(),resident.end(),id)?bonus:0.f),id);
  select_scores(scores,ordered);return scores;
 }
 static size_t configured_capacity(){static const size_t value=[](){size_t n=getenv("MILLIE_KV_RESIDENT_BLOCKS")?std::stoul(getenv("MILLIE_KV_RESIDENT_BLOCKS")):1024;if(n<512||n>16384)throw std::runtime_error("KV resident blocks outside512..16384");return n;}();return value;}
 void admit(const std::vector<uint32_t>&sorted,size_t capacity=configured_capacity()){
  if(getenv("MILLIE_KV_MARK_ADMIT")){
   uint32_t highest=0;for(auto id:order)highest=std::max(highest,id);for(auto id:sorted)highest=std::max(highest,id);
   if(highest<4194304){static thread_local std::vector<uint8_t>flags;flags.resize(size_t(highest)+1);std::fill(flags.begin(),flags.end(),uint8_t(0));for(auto id:sorted)flags[id]|=1;for(auto id:order)flags[id]|=2;std::vector<uint32_t>next;next.reserve(order.size()+sorted.size());for(auto id:order)if(!(flags[id]&1))next.push_back(id);for(auto id:sorted)if(flags[id]&2)next.push_back(id);for(auto id:sorted)if(!(flags[id]&2))next.push_back(id);if(next.size()>capacity)next.erase(next.begin(),next.end()-capacity);order=std::move(next);return;}
  }
  auto old=order;std::sort(old.begin(),old.end());std::vector<uint32_t> next;next.reserve(order.size()+sorted.size());
  for(auto id:order)if(!std::binary_search(sorted.begin(),sorted.end(),id))next.push_back(id);
  for(auto id:sorted)if(std::binary_search(old.begin(),old.end(),id))next.push_back(id);
  for(auto id:sorted)if(!std::binary_search(old.begin(),old.end(),id))next.push_back(id);
  if(next.size()>capacity)next.erase(next.begin(),next.end()-capacity);order=std::move(next);
 }
};
}
