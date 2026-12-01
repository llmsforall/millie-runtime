#pragma once
#include "SparseScores.hpp"
#include <arm_neon.h>
namespace millie_htp {
template<unsigned Rows,typename Key> inline Vec reuse_sparse_scores(Pool&pool,const std::vector<Key>&keys,const Vec&queries,size_t blocks){
 float32x4_t q[Rows][128];for(unsigned t=0;t<Rows;t++)for(unsigned j=0;j<128;j++){float lanes[4];for(unsigned h=0;h<4;h++)lanes[h]=queries[t*512+h*128+j];q[t][j]=vld1q_f32(lanes);}
 Vec scores(Rows*blocks);
 pool.run(blocks/2,[&](size_t group){
  size_t first=group*2;constexpr size_t number=2;float32x4_t a[2][Rows],b[2][Rows];
#pragma unroll
  for(unsigned i=0;i<2;i++){
#pragma unroll
   for(unsigned t=0;t<Rows;t++){a[i][t]=vdupq_n_f32(0);b[i][t]=vdupq_n_f32(0);}
  }
  for(unsigned j=0;j<64;j++){
   float low[2],high[2];
#pragma unroll
   for(unsigned i=0;i<2;i++)if(i<number){const Key*k=keys.data()+(first+i)*128;low[i]=sparse_key(k[j]);high[i]=sparse_key(k[64+j]);}
#pragma unroll
   for(unsigned t=0;t<Rows;t++){
    const auto qlow=q[t][j],qhigh=q[t][64+j];
#pragma unroll
    for(unsigned i=0;i<2;i++)if(i<number){a[i][t]=vfmaq_n_f32(a[i][t],qlow,low[i]);b[i][t]=vfmaq_n_f32(b[i][t],qhigh,high[i]);}
   }
  }
#pragma unroll
  for(unsigned i=0;i<2;i++)if(i<number){
#pragma unroll
   for(unsigned t=0;t<Rows;t++){float heads[4],score=0;vst1q_f32(heads,vaddq_f32(a[i][t],b[i][t]));for(float head:heads)score+=std::max(head,0.f);scores[t*blocks+first+i]=score/std::sqrt(128.f);}
  }
 });
 if(blocks%2){const size_t last=blocks-1;const Key*k=keys.data()+last*128;
  for(unsigned t=0;t<Rows;t++){auto a=vdupq_n_f32(0),b=a;
   for(unsigned j=0;j<64;j++){a=vfmaq_n_f32(a,q[t][j],sparse_key(k[j]));b=vfmaq_n_f32(b,q[t][64+j],sparse_key(k[64+j]));}
   float heads[4],score=0;vst1q_f32(heads,vaddq_f32(a,b));for(float head:heads)score+=std::max(head,0.f);scores[t*blocks+last]=score/std::sqrt(128.f);
  }
 }
 return scores;
}
template<typename Key> inline Vec reuse_sparse_scores(Pool&pool,const std::vector<Key>&keys,const Vec&queries,size_t blocks,unsigned rows){
 switch(rows){case 1:return reuse_sparse_scores<1>(pool,keys,queries,blocks);case 2:return reuse_sparse_scores<2>(pool,keys,queries,blocks);case 3:return reuse_sparse_scores<3>(pool,keys,queries,blocks);case 4:return reuse_sparse_scores<4>(pool,keys,queries,blocks);case 5:return reuse_sparse_scores<5>(pool,keys,queries,blocks);default:throw std::runtime_error("Fused selector row extent");}
}
}
