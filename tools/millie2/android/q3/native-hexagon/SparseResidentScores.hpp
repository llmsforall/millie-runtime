#pragma once
#include "SparseScores.hpp"
#include <arm_neon.h>
namespace millie_htp {
template<unsigned Rows,typename Key> inline Vec resident_sparse_scores(Pool&pool,const std::vector<Key>&keys,const Vec&queries,const std::vector<uint32_t>&selected){
 const size_t blocks=selected.size();for(auto id:selected)if(size_t(id+1)*128>keys.size())throw std::runtime_error("Selected sparse key extent");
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
   for(unsigned i=0;i<2;i++)if(i<number){const Key*k=keys.data()+size_t(selected[first+i])*128;float low=sparse_key(k[j]),high=sparse_key(k[64+j]);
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
template<typename Key> inline Vec resident_sparse_scores(Pool&pool,const std::vector<Key>&keys,const Vec&queries,const std::vector<uint32_t>&selected,unsigned rows){
 switch(rows){case 1:return resident_sparse_scores<1>(pool,keys,queries,selected);case 2:return resident_sparse_scores<2>(pool,keys,queries,selected);case 3:return resident_sparse_scores<3>(pool,keys,queries,selected);case 4:return resident_sparse_scores<4>(pool,keys,queries,selected);case 5:return resident_sparse_scores<5>(pool,keys,queries,selected);default:throw std::runtime_error("Fused selector row extent");}
}
}
