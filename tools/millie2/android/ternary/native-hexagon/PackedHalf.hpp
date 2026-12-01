#pragma once
#include "../native-opencl/src/PackedReference.hpp"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
// Preserve the model's FP16 group scale and BF16 decoded-weight boundary.
// Decode a complete packet so each scale is computed once per16 values.
inline void q4_packet_half(const uint8_t*packet,_Float16*output){
 for(unsigned group=0;group<32;group++){
  float d=scale(packet,group);const uint8_t*codes=packet+34+group*8;
#if defined(__aarch64__)
  uint8x8_t packed=vld1_u8(codes);auto zipped=vzip_u8(vand_u8(packed,vdup_n_u8(15)),vshr_n_u8(packed,4));
  uint16x8_t first=vmovl_u8(zipped.val[0]),second=vmovl_u8(zipped.val[1]);uint16x4_t parts[4]={vget_low_u16(first),vget_high_u16(first),vget_low_u16(second),vget_high_u16(second)};
  for(unsigned part=0;part<4;part++){
   float32x4_t values=vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(parts[part])),vdupq_n_f32(7.5f)),d);
   uint32x4_t bits=vreinterpretq_u32_f32(values);bits=vaddq_u32(bits,vaddq_u32(vdupq_n_u32(32767),vandq_u32(vshrq_n_u32(bits,16),vdupq_n_u32(1))));values=vreinterpretq_f32_u32(vandq_u32(bits,vdupq_n_u32(0xffff0000)));
   vst1_u16(reinterpret_cast<uint16_t*>(output+group*16+part*4),vreinterpret_u16_f16(vcvt_f16_f32(values)));
  }
#else
  for(unsigned j=0;j<16;j++)output[group*16+j]=(_Float16)bf_round((float((codes[j/2]>>((j%2)*4))&15)-7.5f)*d);
#endif
 }
}

// Integer BF16 round-to-nearest-even, identical to bf_round for every bit pattern.
inline void copy_bf16_rounded(const float*source,float*destination,size_t count){
 size_t i=0;
#if defined(__aarch64__)
 for(;i+4<=count;i+=4){auto bits=vreinterpretq_u32_f32(vld1q_f32(source+i));bits=vaddq_u32(bits,vaddq_u32(vdupq_n_u32(32767),vandq_u32(vshrq_n_u32(bits,16),vdupq_n_u32(1))));vst1q_f32(destination+i,vreinterpretq_f32_u32(vandq_u32(bits,vdupq_n_u32(0xffff0000))));}
#endif
 for(;i<count;i++)destination[i]=bf_round(source[i]);
}

#if defined(__aarch64__)
// Vectorize over four independent rows while preserving each row's original
// left-to-right reduction. The baseline's width-multiple-of-eight loop rounds
// products before its scalar additions, so contraction must stay disabled.
inline void norm_four_row_sums(const float*input,size_t width,float*sums){
#pragma clang fp contract(off)
 float32x4_t total=vdupq_n_f32(0.f);
 for(size_t j=0;j<width;j+=4){
  auto a=vld1q_f32(input+j),b=vld1q_f32(input+width+j),c=vld1q_f32(input+2*width+j),d=vld1q_f32(input+3*width+j);
  auto ab=vtrnq_f32(a,b),cd=vtrnq_f32(c,d);
  auto c0=vcombine_f32(vget_low_f32(ab.val[0]),vget_low_f32(cd.val[0]));
  auto c1=vcombine_f32(vget_low_f32(ab.val[1]),vget_low_f32(cd.val[1]));
  auto c2=vcombine_f32(vget_high_f32(ab.val[0]),vget_high_f32(cd.val[0]));
  auto c3=vcombine_f32(vget_high_f32(ab.val[1]),vget_high_f32(cd.val[1]));
  total=vaddq_f32(total,vmulq_f32(c0,c0));total=vaddq_f32(total,vmulq_f32(c1,c1));
  total=vaddq_f32(total,vmulq_f32(c2,c2));total=vaddq_f32(total,vmulq_f32(c3,c3));
 }
 vst1q_f32(sums,total);
}
// Interleave independent row accumulators; keep each row's reduction order.
template<unsigned Rows>inline void norm_group_row_sums(const float*input,size_t width,float*sums){
#pragma clang fp contract(off)
 static_assert(Rows==8||Rows==16);constexpr unsigned groups=Rows/4;float32x4_t total[groups];
 for(unsigned g=0;g<groups;g++)total[g]=vdupq_n_f32(0.f);
 for(size_t j=0;j<width;j+=4){float32x4_t columns[4][groups];
#pragma unroll
  for(unsigned g=0;g<groups;g++){const float*p=input+g*4*width+j;auto a=vld1q_f32(p),b=vld1q_f32(p+width),c=vld1q_f32(p+2*width),d=vld1q_f32(p+3*width);auto ab=vtrnq_f32(a,b),cd=vtrnq_f32(c,d);columns[0][g]=vcombine_f32(vget_low_f32(ab.val[0]),vget_low_f32(cd.val[0]));columns[1][g]=vcombine_f32(vget_low_f32(ab.val[1]),vget_low_f32(cd.val[1]));columns[2][g]=vcombine_f32(vget_high_f32(ab.val[0]),vget_high_f32(cd.val[0]));columns[3][g]=vcombine_f32(vget_high_f32(ab.val[1]),vget_high_f32(cd.val[1]));}
#pragma unroll
  for(unsigned c=0;c<4;c++){
#pragma unroll
   for(unsigned g=0;g<groups;g++)total[g]=vaddq_f32(total[g],vmulq_f32(columns[c][g],columns[c][g]));
  }
 }
 for(unsigned g=0;g<groups;g++)vst1q_f32(sums+g*4,total[g]);
}
#endif

// Lossless repacking of one 512-value source packet into sixteen 32-value
// blocks. Each block stores two FP16 group16 scales and 16 paired nibbles.
inline void q4_packet_group16(const uint8_t*packet,uint8_t*output){
 for(unsigned block=0;block<16;block++){
  _Float16 first=(_Float16)scale(packet,2*block),second=(_Float16)scale(packet,2*block+1);
  uint8_t*dst=output+block*20;memcpy(dst,&first,2);memcpy(dst+2,&second,2);
  const uint8_t*a=packet+34+block*16,*b=a+8;
  for(unsigned j=0;j<16;j++)dst[4+j]=((a[j/2]>>((j%2)*4))&15)|(((b[j/2]>>((j%2)*4))&15)<<4);
 }
}

#if defined(__aarch64__)
// Four independent channels; preserve tap order and every BF16 rounding boundary.
inline void delta_conv_four_channels(const float* const*src,const float*weights,float*out,size_t width,const float*sigmoid_table){
#pragma clang fp contract(off)
 auto rounded=[](float32x4_t v){auto bits=vreinterpretq_u32_f32(v);bits=vaddq_u32(bits,vaddq_u32(vdupq_n_u32(32767),vandq_u32(vshrq_n_u32(bits,16),vdupq_n_u32(1))));return vreinterpretq_f32_u32(vandq_u32(bits,vdupq_n_u32(0xffff0000)));};
 for(size_t j=0;j<width;j+=4){
  auto w=vld4q_f32(weights+j*4);auto sum=vdupq_n_f32(0.f);
  for(unsigned tap=0;tap<4;tap++)sum=vaddq_f32(sum,rounded(vmulq_f32(vld1q_f32(src[tap]+j),w.val[tap])));
  sum=rounded(sum);uint32_t indices[4];vst1q_u32(indices,vshrq_n_u32(vreinterpretq_u32_f32(sum),16));
  float gates[4]={sigmoid_table[indices[0]],sigmoid_table[indices[1]],sigmoid_table[indices[2]],sigmoid_table[indices[3]]};
  vst1q_f32(out+j,rounded(vmulq_f32(sum,rounded(vld1q_f32(gates)))));
 }
}
inline void delta_conv_four_channels_lut(const float* const*src,const float*weights,float*out,size_t width,const float*activation_table){
#pragma clang fp contract(off)
 auto rounded=[](float32x4_t v){auto bits=vreinterpretq_u32_f32(v);bits=vaddq_u32(bits,vaddq_u32(vdupq_n_u32(32767),vandq_u32(vshrq_n_u32(bits,16),vdupq_n_u32(1))));return vreinterpretq_f32_u32(vandq_u32(bits,vdupq_n_u32(0xffff0000)));};
 for(size_t j=0;j<width;j+=4){
  auto w=vld4q_f32(weights+j*4);auto sum=vdupq_n_f32(0.f);
  for(unsigned tap=0;tap<4;tap++)sum=vaddq_f32(sum,rounded(vmulq_f32(vld1q_f32(src[tap]+j),w.val[tap])));
  sum=rounded(sum);uint32_t indices[4];vst1q_u32(indices,vshrq_n_u32(vreinterpretq_u32_f32(sum),16));
  float activated[4]={activation_table[indices[0]],activation_table[indices[1]],activation_table[indices[2]],activation_table[indices[3]]};
  vst1q_f32(out+j,vld1q_f32(activated));
 }
}
#endif
