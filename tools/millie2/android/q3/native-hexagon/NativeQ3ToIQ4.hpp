#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
// Lossless layout conversion: one native32x128 tile -> four matrix32x32 tiles.
// Codebook indices and every original FP16 scale bit are preserved.
template<class WorkPool>inline void native_q3_to_iq4_tiles(const uint8_t*src,uint8_t*dst,size_t tiles,WorkPool&pool){
 if(!src||!dst||!tiles)throw std::runtime_error("Native Q3 matrix tile conversion extent");
 pool.run(tiles,[&](size_t tile){const uint8_t*in=src+tile*1600;uint8_t*out=dst+tile*2304;
  for(unsigned quarter=0;quarter<4;quarter++){const uint8_t*q=in+quarter*384;uint8_t*d=out+quarter*576;
#if defined(__aarch64__)
   for(unsigned v=0;v<8;v++)for(unsigned row0=0;row0<32;row0+=4){
    auto lo=vld1q_u8(q+(v/4)*128+row0*4),hi=vld1q_u8(q+256+row0*4);
    auto low=vandq_u8(vshlq_u8(lo,vdupq_n_s8(-int(2*(v%4)))),vdupq_n_u8(3));
    auto high=vshlq_n_u8(vandq_u8(vshlq_u8(hi,vdupq_n_s8(-int(v))),vdupq_n_u8(1)),2);
    auto codes=vorrq_u8(low,high);auto even=vget_low_u8(vuzp1q_u8(codes,codes)),odd=vget_low_u8(vuzp2q_u8(codes,codes));
    auto packed=vorr_u8(even,vshl_n_u8(odd,4));auto pairs=vuzp_u8(packed,packed);
    uint32_t a=vget_lane_u32(vreinterpret_u32_u8(pairs.val[0]),0),b=vget_lane_u32(vreinterpret_u32_u8(pairs.val[1]),0);
    memcpy(d+(v*2)*32+row0,&a,4);memcpy(d+(v*2+1)*32+row0,&b,4);
   }
#else
   for(unsigned cp=0;cp<16;cp++)for(unsigned row=0;row<32;row++){unsigned v=cp/2,at=row*4+(cp%2)*2,shift=2*(v%4);uint8_t a=((q[(v/4)*128+at]>>shift)&3)|(((q[256+at]>>v)&1)<<2),b=((q[(v/4)*128+at+1]>>shift)&3)|(((q[256+at+1]>>v)&1)<<2);d[cp*32+row]=a|(b<<4);}
#endif
   memcpy(d+512,in+1536,64);
  }
 });
}
