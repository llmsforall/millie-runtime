#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
namespace millie_htp {
template<class Output> inline void selector_reduce_neon(const float* p,unsigned stride,unsigned count,Output* out){
 const auto zero=vdupq_n_f32(0.f),denominator=vdupq_n_f32(std::sqrt(128.f));
 unsigned k=0;
 for(;k+4<=count;k+=4){
  auto value=zero;
  for(unsigned h=0;h<4;h++){
   auto x=vld1q_f32(p+h*stride+k);
   // Match std::max(x,0), including its choice for NaN and signed zero.
   x=vbslq_f32(vcltq_f32(x,zero),zero,x);
   value=vaddq_f32(value,x);
  }
  float result[4];vst1q_f32(result,vdivq_f32(value,denominator));
  for(unsigned j=0;j<4;j++)out[k+j]=Output(result[j]);
 }
 for(;k<count;k++){float value=0;for(unsigned h=0;h<4;h++)value+=std::max(p[h*stride+k],0.f);out[k]=Output(value/std::sqrt(128.f));}
}
}
