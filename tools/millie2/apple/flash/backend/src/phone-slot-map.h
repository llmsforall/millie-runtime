// Project the 256 logical eligibility bits onto the existing physical bank.
static inline unsigned phone_slot_map_row(const int *owner,unsigned slots,const uint8_t *eligible,int *map){
    unsigned pos=0,count=0;
    const uint8x16x4_t a=vld1q_u8_x4(eligible),b=vld1q_u8_x4(eligible+64);
    const uint8x16x4_t c=vld1q_u8_x4(eligible+128),d=vld1q_u8_x4(eligible+192);
    for(;pos+16<=slots;pos+=16){
        const int32x4x4_t values=vld1q_s32_x4(owner+pos);
        const int16x8_t lo=vmovn_high_s32(vmovn_s32(values.val[0]),values.val[1]);
        const int16x8_t hi=vmovn_high_s32(vmovn_s32(values.val[2]),values.val[3]);
        const uint8x16_t ix=vreinterpretq_u8_s8(vmovn_high_s16(vmovn_s16(lo),hi));
        uint8x16_t keep=vqtbl4q_u8(a,ix);
        keep=vqtbx4q_u8(keep,b,vsubq_u8(ix,vdupq_n_u8(64)));
        keep=vqtbx4q_u8(keep,c,vsubq_u8(ix,vdupq_n_u8(128)));
        keep=vqtbx4q_u8(keep,d,vsubq_u8(ix,vdupq_n_u8(192)));
        const uint8x16_t valid=vmovn_high_u16(vmovn_u16(vcgezq_s16(lo)),vcgezq_s16(hi));
        keep=vandq_u8(keep,valid);
        count+=vaddvq_u8(keep);
        const uint16x8_t l=vmovl_u8(vget_low_u8(keep)),h=vmovl_high_u8(keep);
        const uint32x4_t zero=vdupq_n_u32(0);
        const uint32x4_t masks[]={vceqq_u32(vmovl_u16(vget_low_u16(l)),zero),vceqq_u32(vmovl_high_u16(l),zero),
                                  vceqq_u32(vmovl_u16(vget_low_u16(h)),zero),vceqq_u32(vmovl_high_u16(h),zero)};
        for(int j=0;j<4;j++)vst1q_s32(map+pos+4*j,vorrq_s32(values.val[j],vreinterpretq_s32_u32(masks[j])));
    }
    for(;pos<slots;++pos){
        const int e=owner[pos];const bool keep=e>=0 && eligible[e];map[pos]=keep?e:-1;count+=keep;
    }
    std::fill(map+slots,map+256,-1);
    return count;
}
