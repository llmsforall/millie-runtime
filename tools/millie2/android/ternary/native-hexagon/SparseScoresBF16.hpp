#pragma once
#include "SparseScores.hpp"
#include <sys/auxv.h>
#include <asm/hwcap.h>
namespace millie_htp {
template<unsigned Rows,unsigned Tile> __attribute__((target("bf16"))) inline void bfdot_score_group(const bfloat16x8_t(&q)[Rows][64],const uint16_t*keys,float*output,size_t blocks,size_t first){
 const size_t number=std::min(size_t(Tile),blocks-first);float32x4_t a[Tile][Rows],b[Tile][Rows];
#pragma unroll
 for(unsigned i=0;i<Tile;i++){
#pragma unroll
  for(unsigned t=0;t<Rows;t++)a[i][t]=b[i][t]=vdupq_n_f32(0);
 }
 for(unsigned j=0;j<32;j++){
#pragma unroll
  for(unsigned i=0;i<Tile;i++)if(i<number){const uint16_t*k=keys+(first+i)*128;uint32_t low,high;memcpy(&low,k+j*2,4);memcpy(&high,k+64+j*2,4);auto lo=vreinterpretq_bf16_u16(vreinterpretq_u16_u32(vdupq_n_u32(low))),hi=vreinterpretq_bf16_u16(vreinterpretq_u16_u32(vdupq_n_u32(high)));
#pragma unroll
   for(unsigned t=0;t<Rows;t++){a[i][t]=vbfdotq_f32(a[i][t],q[t][j],lo);b[i][t]=vbfdotq_f32(b[i][t],q[t][32+j],hi);}
  }
 }
#pragma unroll
 for(unsigned i=0;i<Tile;i++)if(i<number){
#pragma unroll
  for(unsigned t=0;t<Rows;t++){float heads[4],score=0;vst1q_f32(heads,vaddq_f32(a[i][t],b[i][t]));for(float head:heads)score+=std::max(head,0.f);output[t*blocks+first+i]=score/std::sqrt(128.f);}
 }
}
inline float bfdot_single_score(const float*query,const uint16_t*key){
 if(!(getauxval(AT_HWCAP2)&HWCAP2_BF16))throw std::runtime_error("BF16 dot hardware unavailable");
 bfloat16x8_t q[1][64];for(unsigned pair=0;pair<64;pair++){uint16_t packed[8];for(unsigned h=0;h<4;h++)for(unsigned j=0;j<2;j++){float value=query[h*128+pair*2+j];uint32_t bits;memcpy(&bits,&value,4);if((bits&65535)||!std::isfinite(value))throw std::runtime_error("BF16 dot requires finite BF16 query values");packed[h*2+j]=bits>>16;}memcpy(&q[0][pair],packed,sizeof(packed));}
 float output=0;bfdot_score_group<1,1>(q,key,&output,1,0);return output;
}
template<unsigned Rows> inline Vec bfdot_sparse_scores(Pool&pool,const std::vector<uint16_t>&keys,const Vec&query,size_t blocks){
 if(!(getauxval(AT_HWCAP2)&HWCAP2_BF16))throw std::runtime_error("BF16 dot hardware unavailable");
 if(keys.size()<blocks*128||query.size()!=Rows*512)throw std::runtime_error("BF16 score extent");
 bfloat16x8_t q[Rows][64];for(unsigned t=0;t<Rows;t++)for(unsigned pair=0;pair<64;pair++){uint16_t packed[8];for(unsigned h=0;h<4;h++)for(unsigned j=0;j<2;j++){float value=query[t*512+h*128+pair*2+j];uint32_t bits;memcpy(&bits,&value,4);if((bits&65535)||!std::isfinite(value))throw std::runtime_error("BF16 dot requires finite BF16 query values");packed[h*2+j]=bits>>16;}memcpy(&q[t][pair],packed,sizeof(packed));}
 constexpr unsigned Tile=Rows==1?8:Rows==2?4:2;Vec output(Rows*blocks);pool.run((blocks+Tile-1)/Tile,[&](size_t group){bfdot_score_group<Rows,Tile>(q,keys.data(),output.data(),blocks,group*Tile);});return output;
}
inline Vec bfdot_sparse_scores(Pool&pool,const std::vector<uint16_t>&keys,const Vec&query,size_t blocks,unsigned rows){switch(rows){case 1:return bfdot_sparse_scores<1>(pool,keys,query,blocks);case 2:return bfdot_sparse_scores<2>(pool,keys,query,blocks);case 3:return bfdot_sparse_scores<3>(pool,keys,query,blocks);case 4:return bfdot_sparse_scores<4>(pool,keys,query,blocks);case 5:return bfdot_sparse_scores<5>(pool,keys,query,blocks);default:throw std::runtime_error("BF16 score rows outside1..5");}}
}
