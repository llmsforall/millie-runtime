#pragma once
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

// Four independent GGML Q8_0 blocks. The reciprocal uses the FP32 scale before FP16 storage.
static inline void phone_pack_four_q8_blocks(const float *input,uint8_t *out,size_t count){
    for(size_t index=0;index<count;index+=128,input+=128,out+=136){
        float maxima[4];
        for(unsigned block=0;block<4;++block){
            const float *x=input+32*block;
            float32x4_t max0=vabsq_f32(vld1q_f32(x)),max1=vabsq_f32(vld1q_f32(x+4));
            for(unsigned k=8;k<32;k+=8){
                max0=vmaxq_f32(max0,vabsq_f32(vld1q_f32(x+k)));
                max1=vmaxq_f32(max1,vabsq_f32(vld1q_f32(x+k+4)));
            }
            maxima[block]=vmaxvq_f32(vmaxq_f32(max0,max1));
        }
        const float32x4_t scales=vdivq_f32(vld1q_f32(maxima),vdupq_n_f32(127.f));
        const uint32x4_t nonzero=vcgtq_f32(scales,vdupq_n_f32(0.f));
        const float32x4_t denom=vbslq_f32(nonzero,scales,vdupq_n_f32(1.f));
        float inverse[4];uint16_t scale_bits[4];
        vst1q_f32(inverse,vbslq_f32(nonzero,vdivq_f32(vdupq_n_f32(1.f),denom),vdupq_n_f32(0.f)));
        vst1_u16(scale_bits,vreinterpret_u16_f16(vcvt_f16_f32(scales)));
        for(unsigned block=0;block<4;++block){
            uint8_t *packed=out+34*block;
            memcpy(packed,scale_bits+block,2);
            for(unsigned k=0;k<32;k+=16){
                const float *x=input+32*block+k;
                const auto cvt=[&](unsigned offset){return vmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x+offset),inverse[block])));};
                const auto lo=vmovn_s16(vcombine_s16(cvt(0),cvt(4)));
                const auto hi=vmovn_s16(vcombine_s16(cvt(8),cvt(12)));
                vst1q_s8((int8_t *)packed+2+k,vcombine_s8(lo,hi));
            }
        }
    }
}
