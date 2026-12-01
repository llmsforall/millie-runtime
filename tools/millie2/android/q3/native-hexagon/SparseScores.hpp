#pragma once
#include "Runtime.hpp"
#include <arm_neon.h>
namespace millie_htp {
inline float sparse_key(float v){return v;}
inline float sparse_key(uint16_t v){uint32_t bits=uint32_t(v)<<16;float out;memcpy(&out,&bits,4);return out;}
template<unsigned Rows,typename Key> inline Vec fused_sparse_scores(Pool&pool,const std::vector<Key>&keys,const Vec&queries,size_t blocks){
 float32x4_t q[Rows][128];for(unsigned t=0;t<Rows;t++)for(unsigned j=0;j<128;j++){float lanes[4];for(unsigned h=0;h<4;h++)lanes[h]=queries[t*512+h*128+j];q[t][j]=vld1q_f32(lanes);}
 Vec scores(Rows*blocks);
 pool.run((blocks+1)/2,[&](size_t group){
  size_t first=group*2,number=std::min(size_t(2),blocks-first);float32x4_t a[2][Rows],b[2][Rows];
#pragma unroll
  for(unsigned i=0;i<2;i++){
#pragma unroll
   for(unsigned t=0;t<Rows;t++){a[i][t]=vdupq_n_f32(0);b[i][t]=vdupq_n_f32(0);}
  }
  for(unsigned j=0;j<64;j++){
#pragma unroll
   for(unsigned i=0;i<2;i++)if(i<number){const Key*k=keys.data()+(first+i)*128;float low=sparse_key(k[j]),high=sparse_key(k[64+j]);
#pragma unroll
    for(unsigned t=0;t<Rows;t++){a[i][t]=vfmaq_n_f32(a[i][t],q[t][j],low);b[i][t]=vfmaq_n_f32(b[i][t],q[t][64+j],high);}
   }
  }
#pragma unroll
  for(unsigned i=0;i<2;i++)if(i<number){
#pragma unroll
   for(unsigned t=0;t<Rows;t++){float heads[4],score=0;vst1q_f32(heads,vaddq_f32(a[i][t],b[i][t]));for(float head:heads)score+=std::max(head,0.f);scores[t*blocks+first+i]=score/std::sqrt(128.f);}
  }
 });return scores;
}
template<typename Key> inline Vec fused_sparse_scores(Pool&pool,const std::vector<Key>&keys,const Vec&queries,size_t blocks,unsigned rows){
 switch(rows){case 1:return fused_sparse_scores<1>(pool,keys,queries,blocks);case 2:return fused_sparse_scores<2>(pool,keys,queries,blocks);case 3:return fused_sparse_scores<3>(pool,keys,queries,blocks);case 4:return fused_sparse_scores<4>(pool,keys,queries,blocks);case 5:return fused_sparse_scores<5>(pool,keys,queries,blocks);default:throw std::runtime_error("Fused selector row extent");}
}
}
