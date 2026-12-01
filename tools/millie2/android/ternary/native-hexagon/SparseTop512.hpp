#pragma once
#include <algorithm>
#include <vector>
#include <numeric>
#include <cstdint>
#include <stdexcept>
#include <cstdlib>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
namespace millie_htp {
inline std::vector<uint32_t> sparse_top512_filtered(const float*scores,unsigned count,bool ordered=true){
 auto better=[&](unsigned a,unsigned b){return scores[a]==scores[b]?a<b:scores[a]>scores[b];};
 unsigned sample=std::min(count,4096u);std::vector<uint32_t>order(sample);std::iota(order.begin(),order.end(),0);
 // The filter is only a speed hint: insufficient candidates still fall back
 // to the exact heap below. Spread the sample across the sequence and aim for
 // twice the required candidates instead of assuming one fixed key count.
 const bool adaptive=getenv("MILLIE_KV_TOP_ADAPTIVE_FILTER")!=nullptr;
 if(adaptive)for(unsigned i=0;i<sample;i++)order[i]=uint64_t(i)*count/sample;
 unsigned rank=adaptive?std::min(sample-1,unsigned(uint64_t(sample)*1024/count)):std::min(32u,sample-1);std::nth_element(order.begin(),order.begin()+rank,order.end(),better);float threshold=scores[order[rank]];
 std::vector<uint32_t>candidates;candidates.reserve(4096);unsigned i=0;
#if defined(__aarch64__)
 auto limit=vdupq_n_f32(threshold);for(;i+4<=count;i+=4){auto mask=vcgeq_f32(vld1q_f32(scores+i),limit);if(vmaxvq_u32(mask))for(unsigned j=0;j<4;j++)if(scores[i+j]>=threshold)candidates.push_back(i+j);}
#endif
 for(;i<count;i++)if(scores[i]>=threshold)candidates.push_back(i);
 if(candidates.size()<512)return {};
 if(candidates.size()>512){std::nth_element(candidates.begin(),candidates.begin()+512,candidates.end(),better);candidates.resize(512);}if(ordered)std::sort(candidates.begin(),candidates.end(),better);return candidates;
}
inline std::vector<uint32_t> sparse_top512(const float*scores,unsigned count,bool ordered=true){
 if(getenv("MILLIE_KV_TOP_FILTER")&&count>=4096){auto filtered=sparse_top512_filtered(scores,count,ordered);if(!filtered.empty())return filtered;}
 if(count<512)throw std::runtime_error("Sparse top512 extent");unsigned seed=getenv("MILLIE_KV_TOP_SEED")?std::min(count,unsigned(std::stoul(getenv("MILLIE_KV_TOP_SEED")))):512;seed=std::max(seed,512u);std::vector<uint32_t>heap(seed);std::iota(heap.begin(),heap.end(),0);
 auto better=[&](unsigned a,unsigned b){return scores[a]==scores[b]?a<b:scores[a]>scores[b];};if(seed>512){std::nth_element(heap.begin(),heap.begin()+512,heap.end(),better);heap.resize(512);}std::make_heap(heap.begin(),heap.end(),better);
 auto insert=[&](unsigned id){if(scores[id]>scores[heap.front()]){std::pop_heap(heap.begin(),heap.end(),better);heap.back()=id;std::push_heap(heap.begin(),heap.end(),better);}};
 unsigned i=seed;
#if defined(__aarch64__)
 for(;i+4<=count;i+=4){auto values=vld1q_f32(scores+i);auto mask=vcgtq_f32(values,vdupq_n_f32(scores[heap.front()]));if(vmaxvq_u32(mask)){insert(i);insert(i+1);insert(i+2);insert(i+3);}}
#endif
 for(;i<count;i++)insert(i);if(ordered)std::sort_heap(heap.begin(),heap.end(),better);return heap;
}
}
