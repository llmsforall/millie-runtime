// Lossless compact scalar Q4 operator, with optional shared-input dual projections.
static __attribute__((noinline)) void millie_q4_compact_dot(uint32_t cols,float*output,const uint8_t*weights,const uint8_t*acts){
    HVX_Vector sum=Q6_V_vzero(),mask=Q6_Vb_vsplat_R(15),center=Q6_Vb_vsplat_R(15);
    for(uint32_t block=0;block<cols/128;block++){
        const uint8_t*packed=weights+block*2432;
        HVX_Vector base=hvx_vmem(packed+2304);
        base=Q6_V_lo_W(Q6_W_vshuff_VVR(base,base,-2));
#pragma clang loop unroll(disable)
        for(uint32_t part=0;part<4;part++){
            const HVX_Vector*w=(const HVX_Vector*)(packed+part*512);
            const HVX_Vector*a=(const HVX_Vector*)(acts+(block*4+part)*1152);
            HVX_Vector sums[2]={Q6_V_vzero(),Q6_V_vzero()};
#pragma unroll
            for(uint32_t i=0;i<4;i++){
                HVX_Vector lo=Q6_V_vand_VV(w[i],mask),hi=Q6_Vub_vlsr_VubR(w[i],4);
                lo=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(lo,lo),center);
                hi=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(hi,hi),center);
                sums[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums[i/2],lo,a[2*i]);
                sums[i/2]=Q6_Vw_vrmpyacc_VwVbVb(sums[i/2],hi,a[2*i+1]);
            }
            HVX_VectorPair indices=Q6_Wh_vunpack_Vb(hvx_vmem(packed+2048+(part/2)*128));
            HVX_Vector scale_indices=(part&1)?Q6_V_hi_W(indices):Q6_V_lo_W(indices);
            HVX_Vector scales=Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(scale_indices),base));
            HVX_VectorPair products=millie_q4_scale_products(scales,a[8]);
            HVX_Vector value=hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums[0]),Q6_V_lo_W(products)),hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(sums[1]),Q6_V_hi_W(products)));
            sum=hvx_vec_add_f32_f32(sum,value);
        }
    }
    hvx_vmem(output)=hvx_vec_mul_f32_f32(sum,hvx_vec_splat_f32(0.5f));
}
static const struct htp_tensor*millie_q4_compact_input(struct htp_ops_context*octx){const struct htp_millie_hc_params*p=(const void*)octx->kernel_params;return octx->src[p->reserved==9?2:1];}
static dma_addr_t millie_q4_compact_weight_address(struct htp_ops_context*octx,uint32_t tile,size_t row_bytes){
    const uint32_t first=octx->src[0]->ne[1];return tile<first?octx->src[0]->data+tile*row_bytes:octx->src[1]->data+(tile-first)*row_bytes;
}
static void millie_q4_compact_quant(unsigned int nth,unsigned int ith,void*data){
    struct htp_ops_context*octx=data;uint32_t cols=millie_q4_compact_input(octx)->ne[0];
    float*raw=(float*)octx->ctx->vtcm_base;uint8_t*acts=(uint8_t*)raw+cols*4;
    for(uint32_t block=ith;block<cols/128;block+=nth)quantize_block_f32_q8_0_tiled(raw+block*128,acts+block*4608);
}
static void millie_q4_compact_worker(unsigned int nth,unsigned int ith,void*data){
    struct htp_ops_context*octx=data;const struct htp_millie_hc_params*params=(const void*)octx->kernel_params;
    uint32_t cols=millie_q4_compact_input(octx)->ne[0],tiles=params->rows/32,blocks=cols/128;
    size_t row_bytes=(size_t)blocks*2432,source_bytes=(size_t)blocks*2368;
    uint8_t*acts=(uint8_t*)octx->ctx->vtcm_base+cols*4;
    uint8_t*ring=(uint8_t*)octx->ctx->vtcm_base+cols*40+ith*2*row_bytes;
    dma_queue*queue=octx->ctx->dma[ith];
    for(uint32_t slot=0;slot<2&&ith+slot*nth<tiles;slot++)dma_queue_push(queue,dma_make_data(ring+slot*row_bytes,millie_q4_compact_weight_address(octx,ith+slot*nth,source_bytes)),2432,2368,2368,blocks);
    uint32_t iteration=0;
    for(uint32_t tile=ith;tile<tiles;tile+=nth,iteration++){
        uint8_t*weight=ring+(iteration%2)*row_bytes;dma_queue_pop(queue);
        millie_q4_compact_dot(cols,(float*)(uintptr_t)octx->dst->data+tile*32,weight,acts);
        if(tile+2*nth<tiles)dma_queue_push(queue,dma_make_data(weight,millie_q4_compact_weight_address(octx,tile+2*nth,source_bytes)),2432,2368,2368,blocks);
    }
    dma_queue_flush(queue);
}
int op_millie_q4_compact_probe(struct htp_ops_context*octx){
    const struct htp_millie_hc_params*params=(const void*)octx->kernel_params;int status=HTP_STATUS_OK;
    uint32_t cols=millie_q4_compact_input(octx)->ne[0];
    if(octx->src[0]->type!=HTP_TYPE_I32||millie_q4_compact_input(octx)->type!=HTP_TYPE_F32||octx->dst->type!=HTP_TYPE_F32||!params->n_threads||!cols||cols%128||params->vtcm_bytes!=cols*(40U+38U*params->n_threads))status=HTP_STATUS_INVAL_PARAMS;
    else if(params->vtcm_bytes>octx->ctx->vtcm_size)status=HTP_STATUS_VTCM_TOO_SMALL;
    else if(!htp_ops_context_set_n_threads(octx,params->n_threads))status=HTP_STATUS_INVAL_PARAMS;
    else{
        dma_queue*queue=octx->ctx->dma[0];dma_queue_push(queue,dma_make_data(octx->ctx->vtcm_base,millie_q4_compact_input(octx)->data),cols*4,cols*4,cols*4,1);dma_queue_flush(queue);
        work_queue_run(octx->ctx->work_queue,millie_q4_compact_quant,octx,params->n_threads);
        work_queue_run(octx->ctx->work_queue,millie_q4_compact_worker,octx,params->n_threads);
    }
    htp_ops_context_set_status(octx,status);return status;
}
