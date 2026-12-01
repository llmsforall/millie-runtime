#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-tensor.h"
#include "hvx-utils.h"
#include "hvx-sigmoid.h"
#include "millie-hc-ops.h"
#include <math.h>

#if __HVX_ARCH__ >= 79
#define MILLIE_MUL(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
#define MILLIE_ADD(a, b) Q6_Vsf_vadd_VsfVsf(a, b)
#else
#define MILLIE_MUL(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
#define MILLIE_ADD(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
#endif

static inline HVX_Vector millie_bf_round(HVX_Vector value) {
    HVX_Vector odd = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(value, 16), Q6_V_vsplat_R(1));
    HVX_Vector bias = Q6_Vw_vadd_VwVw(odd, Q6_V_vsplat_R(0x7fff));
    return Q6_V_vand_VV(Q6_Vw_vadd_VwVw(value, bias), Q6_V_vsplat_R(0xffff0000));
}

static void millie_hc_worker(unsigned int nth, unsigned int ith, void *data) {
    struct htp_ops_context *octx = data;
    const struct htp_millie_hc_params *params = (const void *) octx->kernel_params;
    uint8_t *base = (uint8_t *) octx->ctx->vtcm_base + ith * MILLIE_HC_ROW_BYTES;
    float *mix = (float *) base;
    float *input = (float *) (base + 40960);
    float *out = (float *) (base + 81920);
    uint16_t *packed = (uint16_t *) (base + 92160);
    dma_queue *queue = octx->ctx->dma[ith];
    const HVX_Vector one = hvx_vec_splat_f32(1.0f);
    const HVX_Vector upper = hvx_vec_splat_f32(87.0f);
    const HVX_Vector lower = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector quarter = hvx_vec_splat_f32(0.25f);
    const uint32_t split = params->reserved == 6 ? 4 : 1;
    for (uint32_t task = ith; task < params->rows * split; task += nth) {
        const uint32_t row = task / split, first = (task % split) * (2560 / split), end = first + 2560 / split;
        if (split == 1) {
        dma_queue_push(queue, dma_make_data(mix, octx->src[0]->data + (uint64_t) row * 40960), 40960, 40960, 40960, 1);
        dma_queue_push(queue, dma_make_data(input, octx->src[1]->data + (uint64_t) row * 40960), 40960, 40960, 40960, 1);
        } else {
            dma_queue_push(queue, dma_make_data(mix + first, octx->src[0]->data + (uint64_t) row * 40960 + first * 4), 10240, 10240, 2560, 4);
            dma_queue_push(queue, dma_make_data(input + first, octx->src[1]->data + (uint64_t) row * 40960 + first * 4), 10240, 10240, 2560, 4);
        }
        dma_queue_flush(queue);
        for (uint32_t col = first; col < end; col += 32) {
            HVX_Vector sum = Q6_V_vzero();
            for (uint32_t stream = 0; stream < 4; stream++) {
                HVX_Vector gate = millie_bf_round(hvx_vmem(mix + stream * 2560 + col));
                gate = millie_bf_round(hvx_vec_fast_sigmoid_f32_guard(gate, one, upper, lower));
                HVX_Vector value = hvx_vmem(input + stream * 2560 + col);
                value = millie_bf_round(MILLIE_MUL(gate, value));
                sum = MILLIE_ADD(sum, value);
            }
            hvx_vmem(out + col) = millie_bf_round(MILLIE_MUL(sum, quarter));
        }
        for (uint32_t col = first; col < end; col++) {
            uint32_t bits;
            memcpy(&bits, out + col, 4);
            packed[col] = bits >> 16;
        }
        dma_queue_push(queue, dma_make_data(octx->dst->data + (uint64_t) row * 5120 + first * 2, packed + first), (end-first)*2, (end-first)*2, (end-first)*2, 1);
        dma_queue_flush(queue);
    }
}

static void millie_hc_activation_worker(unsigned int nth, unsigned int ith, void *data) {
    struct htp_ops_context *octx = data;
    const struct htp_millie_hc_params *params = (const void *) octx->kernel_params;
    float *input = (float *) ((uint8_t *) octx->ctx->vtcm_base + ith * 2560U);
    float *sigmoid = input + 320;
    dma_queue *queue = octx->ctx->dma[ith];
    const HVX_Vector quarter = hvx_vec_splat_f32(0.25f);
    for (uint32_t row = ith; row < params->rows; row += nth) {
        dma_queue_push(queue, dma_make_data(input, octx->src[0]->data + (uint64_t) row * 1280), 1280, 1280, 1280, 1);
        dma_queue_flush(queue);
        for (uint32_t col = 0; col < 320; col += 32) {
            HVX_Vector d = millie_bf_round(hvx_vmem(input + col));
            hvx_vmem(input + col) = millie_bf_round(MILLIE_MUL(d, quarter));
        }
        hvx_sigmoid_f32_aa((uint8_t *) sigmoid, (const uint8_t *) input, 320);
        for (uint32_t col = 0; col < 320; col += 32) {
            HVX_Vector gate = millie_bf_round(hvx_vmem(sigmoid + col));
            hvx_vmem(input + col) = millie_bf_round(MILLIE_MUL(hvx_vmem(input + col), gate));
        }
        dma_queue_push(queue, dma_make_data(octx->dst->data + (uint64_t) row * 1280, input), 1280, 1280, 1280, 1);
        dma_queue_flush(queue);
    }
}

// Preserve the CPU FP16 sigmoid boundary with a table computed on that CPU.
static void millie_expert_activation_worker(unsigned int nth, unsigned int ith, void *data) {
    struct htp_ops_context *octx=data;
    const struct htp_millie_hc_params *params=(const void *)octx->kernel_params;
    const float *table=(const float *)octx->ctx->vtcm_base;
    float *input=(float *)((uint8_t *)octx->ctx->vtcm_base+262144U+ith*10240U);
    uint16_t *gate=(uint16_t *)(input+1280),*up=gate+640;float *sigmoid=(float *)(up+640);
    dma_queue *queue=octx->ctx->dma[ith];
    for(uint32_t row=ith;row<params->rows;row+=nth){
        dma_queue_push(queue,dma_make_data(input,octx->src[0]->data+(uint64_t)row*5120),5120,5120,5120,1);
        dma_queue_flush(queue);
        for(uint32_t col=0;col<640;col+=64){
            hvx_vmem(gate+col)=hvx_vec_f32_to_f16(hvx_vmem(input+col),hvx_vmem(input+col+32));
            hvx_vmem(up+col)=hvx_vec_f32_to_f16(hvx_vmem(input+640+col),hvx_vmem(input+640+col+32));
        }
        for(uint32_t col=0;col<640;col+=64){
            HVX_VectorPair indices=Q6_Wuw_vunpack_Vuh(hvx_vmem(gate+col));
            Q6_vgather_ARMVw((HVX_Vector *)(sigmoid+col),(size_t)table,262144,Q6_Vw_vasl_VwR(Q6_V_lo_W(indices),2));
            Q6_vgather_ARMVw((HVX_Vector *)(sigmoid+col+32),(size_t)table,262144,Q6_Vw_vasl_VwR(Q6_V_hi_W(indices),2));
        }
        hvx_gather_sync(sigmoid);
        for(uint32_t col=0;col<640;col+=64){
            HVX_Vector product=hvx_vec_mul_f16_f16(hvx_vmem(gate+col),hvx_vec_f32_to_f16(hvx_vmem(sigmoid+col),hvx_vmem(sigmoid+col+32)));
            product=hvx_vec_mul_f16_f16(product,hvx_vmem(up+col));
            HVX_VectorPair expanded=hvx_vec_f16_to_f32(product);
            hvx_vmem(input+col)=Q6_V_lo_W(expanded);hvx_vmem(input+col+32)=Q6_V_hi_W(expanded);
        }
        dma_queue_push(queue,dma_make_data(octx->dst->data+(uint64_t)row*2560,input),2560,2560,2560,1);
        dma_queue_flush(queue);
    }
}

static void millie_shared_activation_worker(unsigned int nth, unsigned int ith, void *data) {
    struct htp_ops_context *octx=data;
    const struct htp_millie_hc_params *params=(const void *)octx->kernel_params;
    float *gate=(float *)((uint8_t *)octx->ctx->vtcm_base+ith*7680U),*up=gate+640,*sigmoid=up+640;
    dma_queue *queue=octx->ctx->dma[ith];
    for(uint32_t row=ith;row<params->rows;row+=nth){
        dma_queue_push(queue,dma_make_data(gate,octx->src[0]->data+(uint64_t)row*2560),2560,2560,2560,1);
        dma_queue_push(queue,dma_make_data(up,octx->src[1]->data+(uint64_t)row*2560),2560,2560,2560,1);
        dma_queue_flush(queue);
        for(uint32_t col=0;col<640;col+=32){hvx_vmem(gate+col)=millie_bf_round(hvx_vmem(gate+col));hvx_vmem(up+col)=millie_bf_round(hvx_vmem(up+col));}
        hvx_sigmoid_f32_aa((uint8_t *)sigmoid,(const uint8_t *)gate,640);
        for(uint32_t col=0;col<640;col+=32){HVX_Vector activated=millie_bf_round(MILLIE_MUL(hvx_vmem(gate+col),millie_bf_round(hvx_vmem(sigmoid+col))));hvx_vmem(gate+col)=millie_bf_round(MILLIE_MUL(activated,hvx_vmem(up+col)));}
        dma_queue_push(queue,dma_make_data(octx->dst->data+(uint64_t)row*2560,gate),2560,2560,2560,1);dma_queue_flush(queue);
    }
}

static bool millie_top10_vector64(const float*,const int32_t*,const int32_t*,uint32_t,int32_t*);
static int millie_resident_topk(struct htp_ops_context *octx,const struct htp_millie_hc_params *params){
    uint8_t*base=(uint8_t*)octx->ctx->vtcm_base;
    float*vtcm_logits=(float*)base;int32_t*vtcm_candidates=(int32_t*)(base+2048),*output=(int32_t*)(base+4096);
    dma_queue*queue=octx->ctx->dma[0];uint32_t bytes=params->rows*4;
    dma_queue_push(queue,dma_make_data(vtcm_logits,octx->src[0]->data),2048,2048,2048,1);
    dma_queue_push(queue,dma_make_data(vtcm_candidates,octx->src[1]->data),bytes,bytes,bytes,1);dma_queue_flush(queue);
    float logits[512] __attribute__((aligned(128)));
    int32_t candidates[512] __attribute__((aligned(128)));
    HVX_Vector bad=Q6_V_vzero(),exponent=Q6_V_vsplat_R(0x7f800000),ones=Q6_V_vsplat_R(1);
    for(uint32_t i=0;i<512;i+=32){HVX_Vector values=hvx_vmem(vtcm_logits+i);hvx_vmem(logits+i)=values;bad=Q6_V_vor_VV(bad,Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(values,exponent),exponent),ones,Q6_V_vzero()));}
    for(uint32_t i=0;i<params->rows;i+=32)hvx_vmem(candidates+i)=hvx_vmem(vtcm_candidates+i);
    for(int shift=64;shift>=4;shift>>=1)bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,shift));
    if(Q6_R_vextract_VR(bad,0))return HTP_STATUS_INVAL_PARAMS;
    int32_t slots[64];for(uint32_t i=0;i<params->rows&&i<64;i++)slots[i]=i;
    if(!(params->rows<=64&&millie_top10_vector64(logits,candidates,slots,params->rows,output))){
    float best_scores[10];int32_t best_ids[10],best_slots[10];uint32_t filled=0;
    for(uint32_t slot=0;slot<params->rows;slot++){
        int32_t id=candidates[slot];if(id<0||id>=512)return HTP_STATUS_INVAL_PARAMS;
        float score=logits[id];uint32_t at=0;
        for(;at<filled;at++)if(score>best_scores[at]||(score==best_scores[at]&&id<best_ids[at]))break;
        if(at<10){uint32_t end=filled<10?filled:9;
            for(uint32_t j=end;j>at;j--){best_scores[j]=best_scores[j-1];best_ids[j]=best_ids[j-1];best_slots[j]=best_slots[j-1];}
            best_scores[at]=score;best_ids[at]=id;best_slots[at]=slot;if(filled<10)filled++;
        }
    }
    if(filled!=10)return HTP_STATUS_INVAL_PARAMS;
    for(uint32_t j=0;j<10;j++)output[j]=best_slots[j];
    }
    dma_queue_push(queue,dma_make_data(octx->dst->data,output),40,40,40,1);dma_queue_flush(queue);return HTP_STATUS_OK;
}

static bool millie_top10_vector64(const float *logits,const int32_t *ids,const int32_t *slots,uint32_t count,int32_t *out){
    uint32_t keys[64] __attribute__((aligned(128))), names[64] __attribute__((aligned(128)));
    int32_t physical[512];uint32_t seen[16]={0};
    for(uint32_t i=0;i<64;i++){keys[i]=0x80000000U;names[i]=0x7fffffffU;}
    for(uint32_t i=0;i<count;i++){
        int32_t id=ids[i],slot=slots[i];if(id<0||id>=512||slot<0||slot>=512)return false;
        uint32_t mask=1U<<(id&31);if(seen[id>>5]&mask)return false;seen[id>>5]|=mask;
        uint32_t bits;memcpy(&bits,logits+id,4);if((bits<<1)==0)bits=0;
        keys[i]=bits^((bits>>31)?0x7fffffffU:0U);names[i]=(uint32_t)id;physical[id]=slot;
    }
    HVX_Vector a=hvx_vmem(keys),b=hvx_vmem(keys+32),ia=hvx_vmem(names),ib=hvx_vmem(names+32);
    HVX_Vector zero=Q6_V_vsplat_R(0x80000000U),invalid=Q6_V_vsplat_R(0x7fffffff);
    for(uint32_t rank=0;rank<10;rank++){
        HVX_Vector largest=Q6_Vw_vmax_VwVw(a,b);
        for(int shift=64;shift>=4;shift>>=1)largest=Q6_Vw_vmax_VwVw(largest,Q6_V_vror_VR(largest,shift));
        HVX_Vector smallest=Q6_Vw_vmin_VwVw(Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a,largest),ia,invalid),Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(b,largest),ib,invalid));
        for(int shift=64;shift>=4;shift>>=1)smallest=Q6_Vw_vmin_VwVw(smallest,Q6_V_vror_VR(smallest,shift));
        uint32_t id=(uint32_t)Q6_R_vextract_VR(smallest,0);out[rank]=physical[id];
        a=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ia,smallest),zero,a);
        b=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ib,smallest),zero,b);
    }
    return true;
}

static int millie_resident_topk_mapped(struct htp_ops_context *octx,const struct htp_millie_hc_params *params){
    uint8_t*base=(uint8_t*)octx->ctx->vtcm_base;
    float*all_logits=(float*)base;
    int32_t*all_candidates=(int32_t*)(base+8192),*all_slots=(int32_t*)(base+16384),*all_best=(int32_t*)(base+24576);
    dma_queue*queue=octx->ctx->dma[0];uint32_t bytes=params->rows*4;
    uint32_t n=octx->src[0]->ne[1],logit_bytes=n*2048,route_bytes=n*bytes;
    dma_queue_push(queue,dma_make_data(all_logits,octx->src[0]->data),logit_bytes,logit_bytes,logit_bytes,1);
    dma_queue_push(queue,dma_make_data(all_candidates,octx->src[1]->data),route_bytes,route_bytes,route_bytes,1);
    dma_queue_push(queue,dma_make_data(all_slots,octx->src[2]->data),route_bytes,route_bytes,route_bytes,1);dma_queue_flush(queue);
    for(uint32_t token=0;token<n;token++){
        // Scalar selection uses cacheable memory, not repeated scalar VTCM reads.
        float logits[512] __attribute__((aligned(128)));
        int32_t candidates[512] __attribute__((aligned(128))),slots[512] __attribute__((aligned(128)));
        int32_t*best=all_best+token*10;
        HVX_Vector bad=Q6_V_vzero(),exponent=Q6_V_vsplat_R(0x7f800000),ones=Q6_V_vsplat_R(1);
        for(uint32_t i=0;i<512;i+=32){
            HVX_Vector values=hvx_vmem(all_logits+token*512+i);hvx_vmem(logits+i)=values;
            HVX_Vector mask=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(values,exponent),exponent),ones,Q6_V_vzero());bad=Q6_V_vor_VV(bad,mask);
        }
        // VTCM regions reserve 8192 bytes each; rounded final loads stay inside.
        for(uint32_t i=0;i<params->rows;i+=32){hvx_vmem(candidates+i)=hvx_vmemu(all_candidates+token*params->rows+i);hvx_vmem(slots+i)=hvx_vmemu(all_slots+token*params->rows+i);}
        for(int shift=64;shift>=4;shift>>=1)bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,shift));
        if(Q6_R_vextract_VR(bad,0))return HTP_STATUS_INVAL_PARAMS;
        if(params->rows<=64&&millie_top10_vector64(logits,candidates,slots,params->rows,best))continue;
        // Keep the ten selection entries in cacheable stack memory. Avoid
        // dependent scalar VTCM loads through best -> candidates -> logits.
        float best_scores[10];int32_t best_ids[10],best_slots[10];uint32_t filled=0;
        for(uint32_t slot=0;slot<params->rows;slot++){
            int32_t id=candidates[slot],physical=slots[slot];if(id<0||id>=512||physical<0||physical>=512)return HTP_STATUS_INVAL_PARAMS;
            float score=logits[id];
            if(filled==10&&(score<best_scores[9]||(score==best_scores[9]&&id>=best_ids[9])))continue;
            uint32_t at=0;
            for(;at<filled;at++)if(score>best_scores[at]||(score==best_scores[at]&&id<best_ids[at]))break;
            if(at<10){
                uint32_t end=filled<10?filled:9;
                for(uint32_t j=end;j>at;j--){best_scores[j]=best_scores[j-1];best_ids[j]=best_ids[j-1];best_slots[j]=best_slots[j-1];}
                best_scores[at]=score;best_ids[at]=id;best_slots[at]=physical;if(filled<10)filled++;
            }
        }
        if(filled!=10)return HTP_STATUS_INVAL_PARAMS;
        for(uint32_t j=0;j<10;j++)best[j]=best_slots[j];

    }
    uint32_t output_bytes=n*40;
    dma_queue_push(queue,dma_make_data(octx->dst->data,all_best),output_bytes,output_bytes,output_bytes,1);dma_queue_flush(queue);
    return HTP_STATUS_OK;
}

// Small-batch injection: preserve every BF16 rounding boundary of the original graph.
static void millie_hc_injection(unsigned int nth, unsigned int ith, void *data) {
    struct htp_ops_context *octx=data;
    const struct htp_millie_hc_params *params=(const void *)octx->kernel_params;
    float *input=(float *)((uint8_t *)octx->ctx->vtcm_base+ith*384U),*sigmoid=input+32;
    uint16_t *packed=(uint16_t *)(input+64);
    dma_queue *queue=octx->ctx->dma[ith];
    for(uint32_t row=ith;row<params->rows;row+=nth){
    dma_queue_push(queue,dma_make_data(input,octx->src[0]->data+(uint64_t)row*128),128,128,128,1);
    dma_queue_flush(queue);
    hvx_vmem(input)=millie_bf_round(MILLIE_MUL(millie_bf_round(hvx_vmem(input)),hvx_vec_splat_f32(0.25f)));
    hvx_sigmoid_f32_aa((uint8_t *)sigmoid,(const uint8_t *)input,4);
    hvx_vmem(input)=millie_bf_round(MILLIE_MUL(millie_bf_round(hvx_vmem(sigmoid)),hvx_vec_splat_f32(2.f)));
    for(uint32_t i=0;i<4;i++){uint32_t bits;memcpy(&bits,input+i,4);packed[i]=bits>>16;}
    dma_queue_push(queue,dma_make_data(octx->dst->data+(uint64_t)row*8,packed),8,8,8,1);dma_queue_flush(queue);
    }
}

// First four lanes accumulate four independent heads in left-to-right
// column order. Other lanes are unused; no reduction tree changes rounding.
static inline HVX_Vector millie_delta_sum8(HVX_Vector sum, HVX_Vector columns) {
#pragma unroll
    for(int j=0;j<8;j++){sum=MILLIE_ADD(sum,columns);columns=Q6_V_vror_VR(columns,16);}
    return sum;
}
static __attribute__((noinline)) void millie_delta_norm4(float *input,float *sums) {
    HVX_Vector total=Q6_V_vzero();
    for(uint32_t j=0;j<128;j+=32){
        HVX_Vector a=millie_bf_round(hvx_vmem(input+j)),b=millie_bf_round(hvx_vmem(input+128+j));
        HVX_Vector c=millie_bf_round(hvx_vmem(input+256+j)),d=millie_bf_round(hvx_vmem(input+384+j));
        hvx_vmem(input+j)=a;hvx_vmem(input+128+j)=b;hvx_vmem(input+256+j)=c;hvx_vmem(input+384+j)=d;
        a=MILLIE_MUL(a,a);b=MILLIE_MUL(b,b);c=MILLIE_MUL(c,c);d=MILLIE_MUL(d,d);
        HVX_VectorPair ab=Q6_W_vshuff_VVR(b,a,-4),cd=Q6_W_vshuff_VVR(d,c,-4);
        HVX_VectorPair first=Q6_W_vshuff_VVR(Q6_V_lo_W(cd),Q6_V_lo_W(ab),-8);
        HVX_VectorPair second=Q6_W_vshuff_VVR(Q6_V_hi_W(cd),Q6_V_hi_W(ab),-8);
        total=millie_delta_sum8(total,Q6_V_lo_W(first));total=millie_delta_sum8(total,Q6_V_hi_W(first));
        total=millie_delta_sum8(total,Q6_V_lo_W(second));total=millie_delta_sum8(total,Q6_V_hi_W(second));
    }
    hvx_vmem(sums)=total;
}
static __attribute__((noinline)) void millie_delta_gate_apply(float *input,const float *z,const float *norm,const float *table,float *sigmoid,float inv) {
    for(uint32_t j=0;j<128;j+=32){
        HVX_Vector offsets=Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(hvx_vmem(z+j),16),2);
        Q6_vgather_ARMVw((HVX_Vector *)(sigmoid+j),(size_t)table,262144,offsets);
    }
    hvx_gather_sync(sigmoid);
    const HVX_Vector inverse=hvx_vec_splat_f32(inv);
    for(uint32_t j=0;j<128;j+=32){
        HVX_Vector value=MILLIE_MUL(hvx_vmem(input+j),inverse);
        value=millie_bf_round(MILLIE_MUL(value,hvx_vmem(norm+j)));
        hvx_vmem(input+j)=millie_bf_round(MILLIE_MUL(value,hvx_vmem(sigmoid+j)));
    }
}
static void millie_delta_gate_worker(unsigned int nth,unsigned int ith,void *data) {
#pragma clang fp contract(off)
    struct htp_ops_context *octx=data;
    const struct htp_millie_hc_params *params=(const void *)octx->kernel_params;
    const float *table=(const float *)octx->ctx->vtcm_base;
    const float *norm=(const float *)((const uint8_t *)octx->ctx->vtcm_base+262144U);
    float *input=(float *)((uint8_t *)octx->ctx->vtcm_base+262656U+ith*6144U);
    float *z=input+512,*sigmoid=input+1024,*sums=input+1152;
    dma_queue *queue=octx->ctx->dma[ith];
    for(uint32_t group=ith;group<params->rows/4;group+=nth){
        dma_queue_push(queue,dma_make_data(input,octx->src[0]->data+(uint64_t)group*2048),2048,2048,2048,1);
        dma_queue_push(queue,dma_make_data(z,octx->src[1]->data+(uint64_t)group*2048),2048,2048,2048,1);
        dma_queue_flush(queue);
        millie_delta_norm4(input,sums);
        for(uint32_t h=0;h<4;h++){
            float inv=1.f/sqrtf(sums[h]/128.f+1e-6f);
            millie_delta_gate_apply(input+h*128,z+h*128,norm,table,sigmoid,inv);
        }
        dma_queue_push(queue,dma_make_data(octx->dst->data+(uint64_t)group*2048,input),2048,2048,2048,1);
        dma_queue_flush(queue);
    }
}

int op_millie_q3_native_probe(struct htp_ops_context *octx);
int op_millie_q4_compact_probe(struct htp_ops_context *octx);
int op_millie_hc_mix(struct htp_ops_context *octx) {
    const struct htp_millie_hc_params *params = (const void *) octx->kernel_params;
    int status = HTP_STATUS_OK;
    if(params->reserved==HTP_MILLIE_Q3_NATIVE_MODE||params->reserved==HTP_MILLIE_Q3_NATIVE_A16_MODE||params->reserved==HTP_MILLIE_Q3_NATIVE_REUSE_MODE||params->reserved==HTP_MILLIE_Q3_NATIVE_CHAIN_MODE||params->reserved==HTP_MILLIE_Q3_NATIVE_PAIR_MODE)return op_millie_q3_native_probe(octx);
    if(params->reserved==8||params->reserved==9)return op_millie_q4_compact_probe(octx);
    if(params->reserved==7){
        if(params->rows<48||params->rows>240||params->rows%48||params->vtcm_bytes!=262656U+6144U*params->n_threads||
           !octx->src[0]||!octx->src[1]||!octx->src[2]||!octx->src[3]||
           octx->src[0]->type!=HTP_TYPE_F32||octx->src[1]->type!=HTP_TYPE_F32||octx->src[2]->type!=HTP_TYPE_F32||octx->src[3]->type!=HTP_TYPE_F32||octx->dst->type!=HTP_TYPE_F32)status=HTP_STATUS_INVAL_PARAMS;
        else if(params->vtcm_bytes>octx->ctx->vtcm_size)status=HTP_STATUS_VTCM_TOO_SMALL;
        else if(!htp_ops_context_set_n_threads(octx,params->n_threads))status=HTP_STATUS_INVAL_PARAMS;
        else{
            dma_queue *queue=octx->ctx->dma[0];
            dma_queue_push(queue,dma_make_data(octx->ctx->vtcm_base,octx->src[3]->data),262144,262144,262144,1);
            dma_queue_push(queue,dma_make_data((uint8_t *)octx->ctx->vtcm_base+262144U,octx->src[2]->data),512,512,512,1);
            dma_queue_flush(queue);
            work_queue_run(octx->ctx->work_queue,millie_delta_gate_worker,octx,params->n_threads);
        }
        htp_ops_context_set_status(octx,status);return status;
    }
    if(params->reserved==5){
        if(!params->rows||params->rows>5||params->vtcm_bytes!=384U*params->n_threads||
           octx->src[0]->type!=HTP_TYPE_F32||octx->dst->type!=HTP_TYPE_BF16)status=HTP_STATUS_INVAL_PARAMS;
        else if(params->vtcm_bytes>octx->ctx->vtcm_size)status=HTP_STATUS_VTCM_TOO_SMALL;
        else if(!htp_ops_context_set_n_threads(octx,params->n_threads))status=HTP_STATUS_INVAL_PARAMS;
        else work_queue_run(octx->ctx->work_queue,millie_hc_injection,octx,params->n_threads);
        htp_ops_context_set_status(octx,status);return status;
    }
    if(params->reserved==10){
        if(params->rows<10||params->rows>512||params->vtcm_bytes!=24832||params->n_threads!=1||
           octx->src[0]->type!=HTP_TYPE_F32||octx->src[1]->type!=HTP_TYPE_I32||octx->src[2]->type!=HTP_TYPE_I32||octx->dst->type!=HTP_TYPE_I32||
           octx->src[0]->ne[0]!=512||octx->src[0]->ne[1]<1||octx->src[0]->ne[1]>5||
           octx->src[1]->ne[0]!=params->rows||octx->src[2]->ne[0]!=params->rows||
           octx->src[1]->ne[1]!=octx->src[0]->ne[1]||octx->src[2]->ne[1]!=octx->src[0]->ne[1]||
           octx->dst->ne[0]!=10||octx->dst->ne[1]!=octx->src[0]->ne[1])status=HTP_STATUS_INVAL_PARAMS;
        else if(params->vtcm_bytes>octx->ctx->vtcm_size)status=HTP_STATUS_VTCM_TOO_SMALL;
        else status=millie_resident_topk_mapped(octx,params);
        htp_ops_context_set_status(octx,status);return status;
    }
    if(params->reserved==4){
        if(params->rows<10||params->rows>512||params->vtcm_bytes!=4352||params->n_threads!=1||
           octx->src[0]->type!=HTP_TYPE_F32||octx->src[1]->type!=HTP_TYPE_I32||octx->dst->type!=HTP_TYPE_I32)status=HTP_STATUS_INVAL_PARAMS;
        else if(params->vtcm_bytes>octx->ctx->vtcm_size)status=HTP_STATUS_VTCM_TOO_SMALL;
        else status=millie_resident_topk(octx,params);
        htp_ops_context_set_status(octx,status);return status;
    }
    if(params->reserved==3){
        if(!params->rows||params->vtcm_bytes!=params->n_threads*7680U||!htp_ops_context_set_n_threads(octx,params->n_threads)||octx->src[0]->type!=HTP_TYPE_F32||octx->src[1]->type!=HTP_TYPE_F32||octx->dst->type!=HTP_TYPE_F32)status=HTP_STATUS_INVAL_PARAMS;
        else if(params->vtcm_bytes>octx->ctx->vtcm_size)status=HTP_STATUS_VTCM_TOO_SMALL;
        else work_queue_run(octx->ctx->work_queue,millie_shared_activation_worker,octx,params->n_threads);
        htp_ops_context_set_status(octx,status);return status;
    }
    if(params->reserved==2){
        if(!params->rows||params->vtcm_bytes!=262144U+params->n_threads*10240U||
           !htp_ops_context_set_n_threads(octx,params->n_threads)||octx->src[0]->type!=HTP_TYPE_F32||
           octx->src[1]->type!=HTP_TYPE_F32||octx->dst->type!=HTP_TYPE_F32)status=HTP_STATUS_INVAL_PARAMS;
        else if(params->vtcm_bytes>octx->ctx->vtcm_size)status=HTP_STATUS_VTCM_TOO_SMALL;
        else{
            dma_queue *queue=octx->ctx->dma[0];
            dma_queue_push(queue,dma_make_data(octx->ctx->vtcm_base,octx->src[1]->data),262144,262144,262144,1);
            dma_queue_flush(queue);
            work_queue_run(octx->ctx->work_queue,millie_expert_activation_worker,octx,params->n_threads);
        }
        htp_ops_context_set_status(octx,status);return status;
    }
    if (params->reserved == 1) {
        if (!params->rows || params->vtcm_bytes != params->n_threads * 2560U ||
            !htp_ops_context_set_n_threads(octx, params->n_threads) ||
            octx->src[0]->type != HTP_TYPE_F32 || octx->dst->type != HTP_TYPE_F32) status = HTP_STATUS_INVAL_PARAMS;
        else if (params->vtcm_bytes > octx->ctx->vtcm_size) status = HTP_STATUS_VTCM_TOO_SMALL;
        else work_queue_run(octx->ctx->work_queue, millie_hc_activation_worker, octx, params->n_threads);
        htp_ops_context_set_status(octx, status);
        return status;
    }
    if ((params->reserved != 0 && params->reserved != 6) || !params->rows || (params->reserved == 6 && params->rows > 5) || params->vtcm_bytes != params->n_threads * MILLIE_HC_ROW_BYTES ||
        !htp_ops_context_set_n_threads(octx, params->n_threads) ||
        octx->src[0]->type != HTP_TYPE_F32 || octx->src[1]->type != HTP_TYPE_F32 || octx->dst->type != HTP_TYPE_BF16) {
        status = HTP_STATUS_INVAL_PARAMS;
    } else if (params->vtcm_bytes > octx->ctx->vtcm_size) {
        status = HTP_STATUS_VTCM_TOO_SMALL;
    } else {
        work_queue_run(octx->ctx->work_queue, millie_hc_worker, octx, params->n_threads);
    }
    htp_ops_context_set_status(octx, status);
    return status;
}
