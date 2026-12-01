#pragma once
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
namespace millie_htp {
inline void mapped_half_store_square(const uint16x8_t*a,_Float16*dst){
  uint16x8_t b[8],c[8];
  for(unsigned k=0;k<4;k++){b[k*2]=vtrn1q_u16(a[k*2],a[k*2+1]);b[k*2+1]=vtrn2q_u16(a[k*2],a[k*2+1]);}
  for(unsigned k=0;k<2;k++)for(unsigned q=0;q<2;q++){
   c[k*4+q]=vreinterpretq_u16_u32(vtrn1q_u32(vreinterpretq_u32_u16(b[k*4+q]),vreinterpretq_u32_u16(b[k*4+q+2])));
   c[k*4+q+2]=vreinterpretq_u16_u32(vtrn2q_u32(vreinterpretq_u32_u16(b[k*4+q]),vreinterpretq_u32_u16(b[k*4+q+2])));
  }
  for(unsigned k=0;k<8;k++){
   uint16x8_t row=k<4?vcombine_u16(vget_low_u16(c[k]),vget_low_u16(c[k+4])):vcombine_u16(vget_high_u16(c[k-4]),vget_high_u16(c[k]));
   float32x4_t lo=vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(row),16)),hi=vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(row),16));
   vst1q_u16(reinterpret_cast<uint16_t*>(dst+k*128),vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(lo),vcvt_f16_f32(hi))));
  }
}
// One GPU tile is [128 features][32 keys]. Convert an eight-key square at a time.
inline void mapped_bf16_half_tile(const uint16_t*src,unsigned rows,_Float16*dst){
 unsigned lane=0;
 for(;lane+8<=rows;lane+=8)for(unsigned j=0;j<128;j+=8){
  uint16x8_t a[8];for(unsigned k=0;k<8;k++)a[k]=vld1q_u16(src+(j+k)*32+lane);mapped_half_store_square(a,dst+lane*128+j);
 }
 for(;lane<rows;lane++)for(unsigned j=0;j<128;j++){uint32_t bits=uint32_t(src[j*32+lane])<<16;float value;memcpy(&value,&bits,4);dst[lane*128+j]=(_Float16)value;}
}
inline uint16x8_t mapped_q8_bf16(int8x8_t codes,float32x4_t scale_lo,float32x4_t scale_hi){
 int16x8_t q=vmovl_s8(codes);float32x4_t lo=vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q))),scale_lo),hi=vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q))),scale_hi);
 uint32x4_t a=vreinterpretq_u32_f32(lo),b=vreinterpretq_u32_f32(hi),one=vdupq_n_u32(1),bias=vdupq_n_u32(0x7fff);
 a=vaddq_u32(a,vaddq_u32(bias,vandq_u32(vshrq_n_u32(a,16),one)));b=vaddq_u32(b,vaddq_u32(bias,vandq_u32(vshrq_n_u32(b,16),one)));
 return vcombine_u16(vshrn_n_u32(a,16),vshrn_n_u32(b,16));
}
inline void mapped_q8_half_tile(const uint8_t*src,unsigned rows,bool dot8,_Float16*dst){
 unsigned lane=0;
 for(;lane+8<=rows;lane+=8){
  auto scales=vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t*>(src+4096+lane*2)));auto lo=vcvt_f32_f16(vget_low_f16(scales)),hi=vcvt_f32_f16(vget_high_f16(scales));
  for(unsigned j=0;j<128;j+=8){uint16x8_t a[8];
   if(dot8){for(unsigned group=0;group<2;group++){auto codes=vld4_s8(reinterpret_cast<const int8_t*>(src+(j/4+group)*128+lane*4));for(unsigned k=0;k<4;k++)a[group*4+k]=mapped_q8_bf16(codes.val[k],lo,hi);}}
   else for(unsigned k=0;k<8;k++)a[k]=mapped_q8_bf16(vld1_s8(reinterpret_cast<const int8_t*>(src+(j+k)*32+lane)),lo,hi);
   mapped_half_store_square(a,dst+lane*128+j);
  }
 }
 for(;lane<rows;lane++){_Float16 scale;memcpy(&scale,src+4096+lane*2,2);for(unsigned j=0;j<128;j++){size_t offset=dot8?(j/4)*128+lane*4+j%4:j*32+lane;float value=float(scale)*float(int8_t(src[offset]));uint32_t bits;memcpy(&bits,&value,4);bits+=0x7fff+((bits>>16)&1);bits&=0xffff0000;memcpy(&value,&bits,4);dst[lane*128+j]=(_Float16)value;}}
}

}
