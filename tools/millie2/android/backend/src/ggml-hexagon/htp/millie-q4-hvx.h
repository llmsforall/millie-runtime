// Private compact Millie Q4 GEMV. Reuse the HMX dequantization boundary,
// but accumulate a single activation row with HVX rather than padding to HMX.
// Included after hmx-mm-kernels-tiled.h for millie_q4_half_values.
static void tiled_vec_dot_millie_q4_32x1(
    const uint32_t n, float * restrict s, const void * restrict vx,
    const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict weights = (const uint8_t *) vx;
    const HVX_Vector * restrict act = (const HVX_Vector *) vy;
    const HVX_Vector mask = Q6_Vb_vsplat_R(15);
    HVX_VectorPair acc = Q6_W_vzero();
    for (uint32_t tile = 0; tile < (n + 31) / 32; ++tile) {
        const uint8_t * src = weights + tile * 640;
        HVX_Vector scales = hvx_vmem(src + 512);
        HVX_VectorPair separated = Q6_W_vdeal_VVR(scales, scales, -2);
        HVX_Vector s0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(separated), Q6_V_lo_W(separated), -2));
        HVX_Vector s1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(separated), Q6_V_hi_W(separated), -2));
        for (uint32_t q = 0; q < 4; ++q) {
            HVX_Vector packed = hvx_vmem(src + q * 128);
            HVX_VectorPair bytes = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(packed, 4), Q6_V_vand_VV(packed, mask), -1);
            HVX_VectorPair first = Q6_Wh_vunpack_Vb(Q6_V_lo_W(bytes));
            HVX_VectorPair second = Q6_Wh_vunpack_Vb(Q6_V_hi_W(bytes));
            HVX_Vector scale = q < 2 ? s0 : s1;
            uint32_t i = tile * 16 + q * 4;
            acc = hvx_vec_mpyacc_f32_f16(acc, millie_q4_half_values(Q6_V_lo_W(first), scale), act[i]);
            acc = hvx_vec_mpyacc_f32_f16(acc, millie_q4_half_values(Q6_V_hi_W(first), scale), act[i+1]);
            acc = hvx_vec_mpyacc_f32_f16(acc, millie_q4_half_values(Q6_V_lo_W(second), scale), act[i+2]);
            acc = hvx_vec_mpyacc_f32_f16(acc, millie_q4_half_values(Q6_V_hi_W(second), scale), act[i+3]);
        }
    }
    HVX_Vector sum = hvx_vec_add_f32_f32(Q6_V_lo_W(acc), Q6_V_hi_W(acc));
    // HMX stores FP16 before its output transfer expands to FP32. Match that
    // boundary before any optional residual addition.
    sum = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vec_f32_to_f16(sum, sum)));
    if (sz) sum = hvx_vec_add_f32_f32(sum, hvx_vmemu(sz));
    hvx_vec_store_u(s, valid_rows * sizeof(float), sum);
}

static void tiled_vec_dot_millie_q4_32x2(
    const uint32_t n, float * restrict s0, float * restrict s1,
    const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
    uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict weights = (const uint8_t *) vx;
    const HVX_Vector * restrict act0 = (const HVX_Vector *) vy0;
    const HVX_Vector * restrict act1 = (const HVX_Vector *) vy1;
    const HVX_Vector mask = Q6_Vb_vsplat_R(15);
    HVX_VectorPair acc0 = Q6_W_vzero();
    HVX_VectorPair acc1 = Q6_W_vzero();
    for (uint32_t tile = 0; tile < (n + 31) / 32; ++tile) {
        const uint8_t * src = weights + tile * 640;
        HVX_Vector scales = hvx_vmem(src + 512);
        HVX_VectorPair separated = Q6_W_vdeal_VVR(scales, scales, -2);
        HVX_Vector scale0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(separated), Q6_V_lo_W(separated), -2));
        HVX_Vector scale1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(separated), Q6_V_hi_W(separated), -2));
        for (uint32_t q = 0; q < 4; ++q) {
            HVX_Vector packed = hvx_vmem(src + q * 128);
            HVX_VectorPair bytes = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(packed, 4), Q6_V_vand_VV(packed, mask), -1);
            HVX_VectorPair first = Q6_Wh_vunpack_Vb(Q6_V_lo_W(bytes));
            HVX_VectorPair second = Q6_Wh_vunpack_Vb(Q6_V_hi_W(bytes));
            HVX_Vector scale = q < 2 ? scale0 : scale1;
            uint32_t i = tile * 16 + q * 4;
            // Decode once; retain each row's original accumulation order.
            HVX_Vector value = millie_q4_half_values(Q6_V_lo_W(first), scale);
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, value, act0[i]);
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, value, act1[i]);
            value = millie_q4_half_values(Q6_V_hi_W(first), scale);
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, value, act0[i+1]);
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, value, act1[i+1]);
            value = millie_q4_half_values(Q6_V_lo_W(second), scale);
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, value, act0[i+2]);
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, value, act1[i+2]);
            value = millie_q4_half_values(Q6_V_hi_W(second), scale);
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, value, act0[i+3]);
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, value, act1[i+3]);
        }
    }
    HVX_Vector sum0 = hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0));
    sum0 = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vec_f32_to_f16(sum0, sum0)));
    if (sz0) sum0 = hvx_vec_add_f32_f32(sum0, hvx_vmemu(sz0));
    hvx_vec_store_u(s0, valid_rows * sizeof(float), sum0);
    HVX_Vector sum1 = hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1));
    sum1 = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vec_f32_to_f16(sum1, sum1)));
    if (sz1) sum1 = hvx_vec_add_f32_f32(sum1, hvx_vmemu(sz1));
    hvx_vec_store_u(s1, valid_rows * sizeof(float), sum1);
}

// Approximate GEMV: Q8 activations, integer centered nibbles, independent
// group16 scales. Unlike the exact HMX dequantizer, this factors scales out
// of the dot product and omits per-weight BF16 rounding.
// Interleaved group16 scales map directly to the even/odd FP16 product lanes.
static inline HVX_VectorPair millie_q4_scale_products(HVX_Vector weights, HVX_Vector activation) {
#if __HVX_ARCH__ >= 79
    return Q6_Wsf_vmpy_VhfVhf(weights, activation);
#else
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(weights, activation);
    return Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)));
#endif
}
static void tiled_vec_dot_millie_q4_a8_32x1(
    const uint32_t n, float * restrict s, const void * restrict vx,
    const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict weights = (const uint8_t *) vx;
    const uint8_t * restrict acts = (const uint8_t *) vy;
    HVX_Vector sum = Q6_V_vzero();
    const HVX_Vector mask = Q6_Vb_vsplat_R(15), center = Q6_Vb_vsplat_R(15);
    for (uint32_t tile = 0; tile < n / 32; ++tile) {
        const HVX_Vector *w = (const HVX_Vector *)(weights + tile * 640);
        const HVX_Vector *a = (const HVX_Vector *)(acts + tile * HTP_MM_ACT_TILE_SIZE_Q8_0);
        HVX_Vector sums[2] = {Q6_V_vzero(), Q6_V_vzero()};
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            HVX_VectorPair codes = Q6_W_vcombine_VV(Q6_Vub_vlsr_VubR(w[i], 4), Q6_V_vand_VV(w[i], mask));
            HVX_Vector lo = Q6_V_lo_W(codes), hi = Q6_V_hi_W(codes);
            lo = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(lo, lo), center);
            hi = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(hi, hi), center);
            sums[i/2] = Q6_Vw_vrmpyacc_VwVbVb(sums[i/2], lo, a[i*2]);
            sums[i/2] = Q6_Vw_vrmpyacc_VwVbVb(sums[i/2], hi, a[i*2+1]);
        }
        HVX_VectorPair scales = millie_q4_scale_products(w[4], a[8]);
        HVX_Vector scale0 = Q6_V_lo_W(scales), scale1 = Q6_V_hi_W(scales);
        HVX_Vector part = hvx_vec_add_f32_f32(
            hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums[0]), scale0),
            hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums[1]), scale1));
        sum = hvx_vec_add_f32_f32(sum, part);
    }
    sum = hvx_vec_mul_f32_f32(sum, hvx_vec_splat_f32(0.5f));
    if (sz) sum = hvx_vec_add_f32_f32(sum, hvx_vmemu(sz));
    hvx_vec_store_u(s, valid_rows * sizeof(float), sum);
}
static void tiled_vec_dot_millie_q4_a8_32x2(
    const uint32_t n, float * restrict s0, float * restrict s1,
    const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
    uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict weights=(const uint8_t *)vx;
    const uint8_t * restrict acts0=(const uint8_t *)vy0,* restrict acts1=(const uint8_t *)vy1;
    HVX_Vector total0=Q6_V_vzero(),total1=Q6_V_vzero();
    const HVX_Vector mask=Q6_Vb_vsplat_R(15),center=Q6_Vb_vsplat_R(15);
    #pragma unroll 2
    for(uint32_t tile=0;tile<n/32;tile++){
        const HVX_Vector*w=(const HVX_Vector*)(weights+tile*640);
        const HVX_Vector*a0=(const HVX_Vector*)(acts0+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
        const HVX_Vector*a1=(const HVX_Vector*)(acts1+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
        HVX_Vector sums0[2]={Q6_V_vzero(),Q6_V_vzero()},sums1[2]={Q6_V_vzero(),Q6_V_vzero()};
#pragma unroll
        for(uint32_t i=0;i<4;i++){
            HVX_VectorPair codes=Q6_W_vcombine_VV(Q6_Vub_vlsr_VubR(w[i],4),Q6_V_vand_VV(w[i],mask));
            HVX_Vector lo=Q6_V_lo_W(codes),hi=Q6_V_hi_W(codes);
            lo=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(lo,lo),center);
            hi=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(hi,hi),center);
            sums0[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums0[i/2],lo,a0[i*2]);
            sums0[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums0[i/2],hi,a0[i*2+1]);
            sums1[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums1[i/2],lo,a1[i*2]);
            sums1[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums1[i/2],hi,a1[i*2+1]);
        }
        HVX_VectorPair scales0=millie_q4_scale_products(w[4],a0[8]);
        HVX_VectorPair scales1=millie_q4_scale_products(w[4],a1[8]);
        HVX_Vector scale00=Q6_V_lo_W(scales0),scale01=Q6_V_hi_W(scales0);
        HVX_Vector scale10=Q6_V_lo_W(scales1),scale11=Q6_V_hi_W(scales1);
        HVX_Vector part0=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums0[0]),scale00),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums0[1]),scale01));
        HVX_Vector part1=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums1[0]),scale10),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums1[1]),scale11));
        total0=hvx_vec_add_f32_f32(total0,part0);total1=hvx_vec_add_f32_f32(total1,part1);
    }
    HVX_Vector half=hvx_vec_splat_f32(0.5f);total0=hvx_vec_mul_f32_f32(total0,half);total1=hvx_vec_mul_f32_f32(total1,half);
    if(sz0)total0=hvx_vec_add_f32_f32(total0,hvx_vmemu(sz0));if(sz1)total1=hvx_vec_add_f32_f32(total1,hvx_vmemu(sz1));
    hvx_vec_store_u(s0,valid_rows*sizeof(float),total0);hvx_vec_store_u(s1,valid_rows*sizeof(float),total1);
}

static void tiled_vec_dot_millie_q4_a8_exp_32x1(
    const uint32_t n, float * restrict s, const void * restrict vx,
    const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict weights = (const uint8_t *) vx;
    const uint8_t * restrict acts = (const uint8_t *) vy;
    HVX_Vector sum = Q6_V_vzero();
    for (uint32_t tile = 0; tile < n / 32; ++tile) {
        const HVX_Vector *w = (const HVX_Vector *)(weights + tile * 1152);
        const HVX_Vector *a = (const HVX_Vector *)(acts + tile * HTP_MM_ACT_TILE_SIZE_Q8_0);
        HVX_Vector sums[2] = {Q6_V_vzero(), Q6_V_vzero()};
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            HVX_Vector lo = w[i*2], hi = w[i*2+1];
            sums[i/2] = Q6_Vw_vrmpyacc_VwVbVb(sums[i/2], lo, a[i*2]);
            sums[i/2] = Q6_Vw_vrmpyacc_VwVbVb(sums[i/2], hi, a[i*2+1]);
        }
        HVX_VectorPair scales = Q6_W_vdeal_VVR(w[8], w[8], -2);
        HVX_Vector scale0 = hvx_vec_mul_f16_f16_to_f32_lower32(Q6_V_lo_W(scales), a[8]);
        HVX_Vector scale1 = hvx_vec_mul_f16_f16_to_f32_lower32(Q6_V_hi_W(scales), a[8]);
        HVX_Vector part = hvx_vec_add_f32_f32(
            hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums[0]), scale0),
            hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums[1]), scale1));
        sum = hvx_vec_add_f32_f32(sum, part);
    }
    sum = hvx_vec_mul_f32_f32(sum, hvx_vec_splat_f32(0.5f));
    if (sz) sum = hvx_vec_add_f32_f32(sum, hvx_vmemu(sz));
    hvx_vec_store_u(s, valid_rows * sizeof(float), sum);
}
static void tiled_vec_dot_millie_q4_a8_exp_32x2(const uint32_t n,float*restrict s0,float*restrict s1,const void*restrict vx,const void*restrict vy0,const void*restrict vy1,uint32_t valid_rows,const float*restrict sz0,const float*restrict sz1){
    tiled_vec_dot_millie_q4_a8_exp_32x1(n,s0,vx,vy0,valid_rows,sz0);
    tiled_vec_dot_millie_q4_a8_exp_32x1(n,s1,vx,vy1,valid_rows,sz1);
}

static void tiled_vec_dot_millie_q4_a8_32x4(uint32_t n,uint8_t*dst,size_t dst_stride,const uint8_t*weights,const uint8_t*acts,size_t act_stride,uint32_t valid_rows,const uint8_t*bias,size_t bias_stride) {
const HVX_Vector mask=Q6_Vb_vsplat_R(15),center=Q6_Vb_vsplat_R(15);
HVX_Vector total0=Q6_V_vzero();
HVX_Vector total1=Q6_V_vzero();
HVX_Vector total2=Q6_V_vzero();
HVX_Vector total3=Q6_V_vzero();
for(uint32_t tile=0;tile<n/32;tile++){
const HVX_Vector*w=(const HVX_Vector*)(weights+tile*640);
const HVX_Vector*a0=(const HVX_Vector*)(acts+0*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums0[2]={Q6_V_vzero(),Q6_V_vzero()};
const HVX_Vector*a1=(const HVX_Vector*)(acts+1*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums1[2]={Q6_V_vzero(),Q6_V_vzero()};
const HVX_Vector*a2=(const HVX_Vector*)(acts+2*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums2[2]={Q6_V_vzero(),Q6_V_vzero()};
const HVX_Vector*a3=(const HVX_Vector*)(acts+3*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums3[2]={Q6_V_vzero(),Q6_V_vzero()};
#pragma unroll
for(uint32_t i=0;i<4;i++){
HVX_Vector lo=Q6_V_vand_VV(w[i],mask),hi=Q6_Vub_vlsr_VubR(w[i],4);
lo=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(lo,lo),center);
hi=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(hi,hi),center);
sums0[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums0[i/2],lo,a0[i*2]);
sums0[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums0[i/2],hi,a0[i*2+1]);
sums1[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums1[i/2],lo,a1[i*2]);
sums1[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums1[i/2],hi,a1[i*2+1]);
sums2[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums2[i/2],lo,a2[i*2]);
sums2[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums2[i/2],hi,a2[i*2+1]);
sums3[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums3[i/2],lo,a3[i*2]);
sums3[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums3[i/2],hi,a3[i*2+1]);
}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a0[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums0[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums0[1]),Q6_V_hi_W(scale)));
total0=hvx_vec_add_f32_f32(total0,part);}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a1[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums1[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums1[1]),Q6_V_hi_W(scale)));
total1=hvx_vec_add_f32_f32(total1,part);}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a2[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums2[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums2[1]),Q6_V_hi_W(scale)));
total2=hvx_vec_add_f32_f32(total2,part);}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a3[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums3[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums3[1]),Q6_V_hi_W(scale)));
total3=hvx_vec_add_f32_f32(total3,part);}
}
HVX_Vector half=hvx_vec_splat_f32(0.5f);
total0=hvx_vec_mul_f32_f32(total0,half);if(bias)total0=hvx_vec_add_f32_f32(total0,hvx_vmemu(bias+0*bias_stride));
hvx_vec_store_u(dst+0*dst_stride,valid_rows*sizeof(float),total0);
total1=hvx_vec_mul_f32_f32(total1,half);if(bias)total1=hvx_vec_add_f32_f32(total1,hvx_vmemu(bias+1*bias_stride));
hvx_vec_store_u(dst+1*dst_stride,valid_rows*sizeof(float),total1);
total2=hvx_vec_mul_f32_f32(total2,half);if(bias)total2=hvx_vec_add_f32_f32(total2,hvx_vmemu(bias+2*bias_stride));
hvx_vec_store_u(dst+2*dst_stride,valid_rows*sizeof(float),total2);
total3=hvx_vec_mul_f32_f32(total3,half);if(bias)total3=hvx_vec_add_f32_f32(total3,hvx_vmemu(bias+3*bias_stride));
hvx_vec_store_u(dst+3*dst_stride,valid_rows*sizeof(float),total3);
}
// Preserve each group term separately; reduction retains original FP32 order.
static void millie_q4_b4_terms(uint32_t n,uint8_t *partials,const uint8_t *weights,const uint8_t *acts,size_t act_stride) {
const HVX_Vector mask=Q6_Vb_vsplat_R(15),center=Q6_Vb_vsplat_R(15);
for(uint32_t tile=0;tile<n/32;tile++){
const HVX_Vector*w=(const HVX_Vector*)(weights+tile*640);
const HVX_Vector*a0=(const HVX_Vector*)(acts+0*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums0[2]={Q6_V_vzero(),Q6_V_vzero()};
const HVX_Vector*a1=(const HVX_Vector*)(acts+1*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums1[2]={Q6_V_vzero(),Q6_V_vzero()};
const HVX_Vector*a2=(const HVX_Vector*)(acts+2*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums2[2]={Q6_V_vzero(),Q6_V_vzero()};
const HVX_Vector*a3=(const HVX_Vector*)(acts+3*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums3[2]={Q6_V_vzero(),Q6_V_vzero()};
#pragma unroll
for(uint32_t i=0;i<4;i++){
HVX_Vector lo=Q6_V_vand_VV(w[i],mask),hi=Q6_Vub_vlsr_VubR(w[i],4);
lo=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(lo,lo),center);
hi=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(hi,hi),center);
sums0[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums0[i/2],lo,a0[i*2]);
sums0[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums0[i/2],hi,a0[i*2+1]);
sums1[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums1[i/2],lo,a1[i*2]);
sums1[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums1[i/2],hi,a1[i*2+1]);
sums2[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums2[i/2],lo,a2[i*2]);
sums2[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums2[i/2],hi,a2[i*2+1]);
sums3[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums3[i/2],lo,a3[i*2]);
sums3[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums3[i/2],hi,a3[i*2+1]);
}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a0[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums0[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums0[1]),Q6_V_hi_W(scale)));
*(HVX_Vector *)(partials+tile*640+0*128)=part;}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a1[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums1[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums1[1]),Q6_V_hi_W(scale)));
*(HVX_Vector *)(partials+tile*640+1*128)=part;}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a2[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums2[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums2[1]),Q6_V_hi_W(scale)));
*(HVX_Vector *)(partials+tile*640+2*128)=part;}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a3[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums3[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums3[1]),Q6_V_hi_W(scale)));
*(HVX_Vector *)(partials+tile*640+3*128)=part;}
}
}
static __attribute__((noinline)) void tiled_vec_dot_millie_q4_a8_32x5(uint32_t n,uint8_t*dst,size_t dst_stride,const uint8_t*weights,const uint8_t*acts,size_t act_stride,uint32_t valid_rows,const uint8_t*bias,size_t bias_stride) {
const HVX_Vector mask=Q6_Vb_vsplat_R(15),center=Q6_Vb_vsplat_R(15);
HVX_Vector total0=Q6_V_vzero();
HVX_Vector total1=Q6_V_vzero();
HVX_Vector total2=Q6_V_vzero();
HVX_Vector total3=Q6_V_vzero();
HVX_Vector total4=Q6_V_vzero();
#pragma unroll 2
for(uint32_t tile=0;tile<n/32;tile++){
const HVX_Vector*w=(const HVX_Vector*)(weights+tile*640);
const HVX_Vector*a0=(const HVX_Vector*)(acts+0*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums0[2]={Q6_V_vzero(),Q6_V_vzero()};
const HVX_Vector*a1=(const HVX_Vector*)(acts+1*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums1[2]={Q6_V_vzero(),Q6_V_vzero()};
const HVX_Vector*a2=(const HVX_Vector*)(acts+2*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums2[2]={Q6_V_vzero(),Q6_V_vzero()};
const HVX_Vector*a3=(const HVX_Vector*)(acts+3*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums3[2]={Q6_V_vzero(),Q6_V_vzero()};
const HVX_Vector*a4=(const HVX_Vector*)(acts+4*act_stride+tile*HTP_MM_ACT_TILE_SIZE_Q8_0);
HVX_Vector sums4[2]={Q6_V_vzero(),Q6_V_vzero()};
#pragma unroll
for(uint32_t i=0;i<4;i++){
HVX_Vector lo=Q6_V_vand_VV(w[i],mask),hi=Q6_Vub_vlsr_VubR(w[i],4);
lo=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(lo,lo),center);
hi=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(hi,hi),center);
sums0[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums0[i/2],lo,a0[i*2]);
sums0[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums0[i/2],hi,a0[i*2+1]);
sums1[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums1[i/2],lo,a1[i*2]);
sums1[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums1[i/2],hi,a1[i*2+1]);
sums2[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums2[i/2],lo,a2[i*2]);
sums2[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums2[i/2],hi,a2[i*2+1]);
sums3[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums3[i/2],lo,a3[i*2]);
sums3[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums3[i/2],hi,a3[i*2+1]);
sums4[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums4[i/2],lo,a4[i*2]);
sums4[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums4[i/2],hi,a4[i*2+1]);
}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a0[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums0[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums0[1]),Q6_V_hi_W(scale)));
total0=hvx_vec_add_f32_f32(total0,part);}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a1[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums1[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums1[1]),Q6_V_hi_W(scale)));
total1=hvx_vec_add_f32_f32(total1,part);}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a2[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums2[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums2[1]),Q6_V_hi_W(scale)));
total2=hvx_vec_add_f32_f32(total2,part);}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a3[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums3[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums3[1]),Q6_V_hi_W(scale)));
total3=hvx_vec_add_f32_f32(total3,part);}
{HVX_VectorPair scale=millie_q4_scale_products(w[4],a4[8]);
HVX_Vector part=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums4[0]),Q6_V_lo_W(scale)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums4[1]),Q6_V_hi_W(scale)));
total4=hvx_vec_add_f32_f32(total4,part);}
}
HVX_Vector half=hvx_vec_splat_f32(0.5f);
total0=hvx_vec_mul_f32_f32(total0,half);if(bias)total0=hvx_vec_add_f32_f32(total0,hvx_vmemu(bias+0*bias_stride));
hvx_vec_store_u(dst+0*dst_stride,valid_rows*sizeof(float),total0);
total1=hvx_vec_mul_f32_f32(total1,half);if(bias)total1=hvx_vec_add_f32_f32(total1,hvx_vmemu(bias+1*bias_stride));
hvx_vec_store_u(dst+1*dst_stride,valid_rows*sizeof(float),total1);
total2=hvx_vec_mul_f32_f32(total2,half);if(bias)total2=hvx_vec_add_f32_f32(total2,hvx_vmemu(bias+2*bias_stride));
hvx_vec_store_u(dst+2*dst_stride,valid_rows*sizeof(float),total2);
total3=hvx_vec_mul_f32_f32(total3,half);if(bias)total3=hvx_vec_add_f32_f32(total3,hvx_vmemu(bias+3*bias_stride));
hvx_vec_store_u(dst+3*dst_stride,valid_rows*sizeof(float),total3);
total4=hvx_vec_mul_f32_f32(total4,half);if(bias)total4=hvx_vec_add_f32_f32(total4,hvx_vmemu(bias+4*bias_stride));
hvx_vec_store_u(dst+4*dst_stride,valid_rows*sizeof(float),total4);
}
