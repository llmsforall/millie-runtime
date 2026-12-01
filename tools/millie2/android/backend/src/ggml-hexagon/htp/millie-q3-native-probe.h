#include "millie-q3-a16-codec.h"
// Private exact Q3 projection. DDR tiles are1600bytes; VTCM tiles have64bytes padding.
static void millie_q3_native_quant(unsigned nth,unsigned ith,void*data){
    struct htp_ops_context*octx=data;
    const struct htp_tensor*x=octx->src[1];
    uint32_t cols=x->ne[0],input_rows=x->ne[1]*x->ne[2],blocks=cols/128;
    float*raw=(float*)octx->ctx->vtcm_base;
    uint8_t*acts=(uint8_t*)raw+(size_t)cols*input_rows*4;
    for(uint32_t task=ith;task<input_rows*blocks;task+=nth)quantize_block_f32_q8_0_tiled(raw+(size_t)task*128,acts+(size_t)task*4608);
}

static void millie_q3_native_a16_quant(unsigned nth, unsigned ith, void * data) {
    struct htp_ops_context * octx = data;
    const struct htp_tensor * x = octx->src[1];
    uint32_t count = x->ne[0]*x->ne[1]*x->ne[2];
    const float * raw = (const float *) octx->ctx->vtcm_base;
    uint8_t * acts = (uint8_t *) octx->ctx->vtcm_base + (size_t) count*4;
    for (uint32_t group = ith; group < count/32; group += nth) {
        int8_t low[32], high[32];
        float scale = millie_q3_a16_quantize_group(raw + (size_t) group*32, low, high);
        HVX_Vector * target = (HVX_Vector *) (acts + (size_t) group*2176);
        for (unsigned vector = 0; vector < 8; vector++) {
            uint32_t lo, hi;
            memcpy(&lo, low + vector*4, 4);
            memcpy(&hi, high + vector*4, 4);
            target[vector*2] = Q6_V_vsplat_R(lo);
            target[vector*2+1] = Q6_V_vsplat_R(hi);
        }
        uint32_t scale_bits;
        memcpy(&scale_bits, &scale, 4);
        target[16] = Q6_V_vsplat_R(scale_bits);
    }
}

static void millie_q3_native_a16_dot(uint32_t cols, float * output, const uint8_t * weights, const uint8_t * acts) {
    HVX_Vector sum = Q6_V_vzero();
    const HVX_Vector mask3 = Q6_V_vsplat_R(0x03030303), mask1 = Q6_V_vsplat_R(0x01010101);
    const HVX_Vector lut = hvx_vmem(kvalues_q3cb1358_lut);
    const HVX_Vector one = hvx_vec_splat_f16(1.f);
    for (uint32_t block = 0; block < cols/128; block++) {
        const uint8_t * tile = weights + (size_t) block*1664;
        HVX_Vector scales = hvx_vec_mul_f16_f16_to_f32_lower32(hvx_vmem(tile+1536), one);
        for (uint32_t quarter = 0; quarter < 4; quarter++) {
            HVX_Vector lo0 = hvx_vmem(tile+quarter*384), lo1 = hvx_vmem(tile+quarter*384+128), hi = hvx_vmem(tile+quarter*384+256);
            const HVX_Vector * a = (const HVX_Vector *) (acts + (size_t) (block*4+quarter)*2176);
            HVX_Vector low_sum = Q6_V_vzero(), high_sum = Q6_V_vzero();
#pragma unroll
            for (uint32_t vector = 0; vector < 8; vector++) {
                HVX_Vector low = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vector<4?lo0:lo1, 2*(vector%4)), mask3);
                HVX_Vector high = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(hi, vector), mask1);
                HVX_Vector code = Q6_V_vor_VV(low, Q6_Vh_vasl_VhR(high, 2));
                HVX_Vector values = Q6_Vb_vlut32_VbVbI(code, lut, 0);
                low_sum = Q6_Vw_vrmpyacc_VwVbVb(low_sum, values, a[vector*2]);
                high_sum = Q6_Vw_vrmpyacc_VwVbVb(high_sum, values, a[vector*2+1]);
            }
            HVX_Vector integer_sum = Q6_Vw_vadd_VwVw(low_sum, Q6_Vw_vasl_VwR(high_sum, 8));
            HVX_Vector scale_product = hvx_vec_mul_f32_f32(scales, a[16]);
            sum = hvx_vec_add_f32_f32(sum, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(integer_sum), scale_product));
        }
    }
    hvx_vmem(output) = sum;
}

static void millie_q3_native_dot(uint32_t cols,float*output,const uint8_t*weights,const uint8_t*acts){
    HVX_Vector sum=Q6_V_vzero(),mask3=Q6_V_vsplat_R(0x03030303),mask1=Q6_V_vsplat_R(0x01010101);
    HVX_Vector lut=hvx_vmem(kvalues_q3cb1358_lut);
    for(uint32_t block=0;block<cols/128;block++){
        const uint8_t*tile=weights+(size_t)block*1664;
        HVX_Vector scales=hvx_vmem(tile+1536);
        for(uint32_t quarter=0;quarter<4;quarter++){
            HVX_Vector lo0=hvx_vmem(tile+quarter*384),lo1=hvx_vmem(tile+quarter*384+128),hi=hvx_vmem(tile+quarter*384+256);
            const HVX_Vector*a=(const HVX_Vector*)(acts+(size_t)(block*4+quarter)*1152);
            HVX_Vector integer_sum=Q6_V_vzero();
#pragma unroll
            for(uint32_t vector=0;vector<8;vector++){
                HVX_Vector low=Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vector<4?lo0:lo1,2*(vector%4)),mask3);
                HVX_Vector high=Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(hi,vector),mask1);
                HVX_Vector code=Q6_V_vor_VV(low,Q6_Vh_vasl_VhR(high,2));
                HVX_Vector values=Q6_Vb_vlut32_VbVbI(code,lut,0);
                integer_sum=Q6_Vw_vrmpyacc_VwVbVb(integer_sum,values,a[vector]);
            }
            HVX_Vector scale_product=hvx_vec_mul_f16_f16_to_f32_lower32(scales,a[8]);
            sum=hvx_vec_add_f32_f32(sum,hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(integer_sum),scale_product));
        }
    }
    hvx_vmem(output)=sum;
}

static void millie_q3_native_dot_pair(uint32_t cols,float*output0,float*output1,const uint8_t*weights,const uint8_t*acts0,const uint8_t*acts1){
    HVX_Vector sum0=Q6_V_vzero(),sum1=Q6_V_vzero(),mask3=Q6_V_vsplat_R(0x03030303),mask1=Q6_V_vsplat_R(0x01010101);
    HVX_Vector lut=hvx_vmem(kvalues_q3cb1358_lut);
    for(uint32_t block=0;block<cols/128;block++){
        const uint8_t*tile=weights+(size_t)block*1664;
        HVX_Vector scales=hvx_vmem(tile+1536);
        for(uint32_t quarter=0;quarter<4;quarter++){
            HVX_Vector lo0=hvx_vmem(tile+quarter*384),lo1=hvx_vmem(tile+quarter*384+128),hi=hvx_vmem(tile+quarter*384+256);
            const HVX_Vector*a0=(const HVX_Vector*)(acts0+(size_t)(block*4+quarter)*1152);
            const HVX_Vector*a1=(const HVX_Vector*)(acts1+(size_t)(block*4+quarter)*1152);
            HVX_Vector integer_sum0=Q6_V_vzero(),integer_sum1=Q6_V_vzero();
#pragma unroll
            for(uint32_t vector=0;vector<8;vector++){
                HVX_Vector low=Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vector<4?lo0:lo1,2*(vector%4)),mask3);
                HVX_Vector high=Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(hi,vector),mask1);
                HVX_Vector code=Q6_V_vor_VV(low,Q6_Vh_vasl_VhR(high,2));
                HVX_Vector values=Q6_Vb_vlut32_VbVbI(code,lut,0);
                integer_sum0=Q6_Vw_vrmpyacc_VwVbVb(integer_sum0,values,a0[vector]);
                integer_sum1=Q6_Vw_vrmpyacc_VwVbVb(integer_sum1,values,a1[vector]);
            }
            HVX_Vector scale_product0=hvx_vec_mul_f16_f16_to_f32_lower32(scales,a0[8]);
            HVX_Vector scale_product1=hvx_vec_mul_f16_f16_to_f32_lower32(scales,a1[8]);
            sum0=hvx_vec_add_f32_f32(sum0,hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(integer_sum0),scale_product0));
            sum1=hvx_vec_add_f32_f32(sum1,hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(integer_sum1),scale_product1));
        }
    }
    hvx_vmem(output0)=sum0;
    hvx_vmem(output1)=sum1;
}

static dma_addr_t millie_q3_native_weight(struct htp_ops_context*octx,uint32_t task){
    const struct htp_tensor*w=octx->src[0],*ids=octx->src[2];uint32_t tiles=w->ne[1],request=task/tiles,tile=task%tiles;
    uint32_t expert=((const int32_t*)(uintptr_t)ids->data)[request];
    return w->data+(size_t)expert*w->nb[2]+(size_t)tile*w->ne[0]*4;
}

static void millie_q3_native_worker(unsigned nth,unsigned ith,void*data){
    struct htp_ops_context*octx=data;const struct htp_tensor*w=octx->src[0],*x=octx->src[1];
    uint32_t cols=x->ne[0],tokens=x->ne[2],input_rows=x->ne[1]*tokens,blocks=cols/128,tiles=w->ne[1],tasks=tokens*10*tiles;
    const struct htp_millie_hc_params * params = (const void *) octx->kernel_params;
    const bool a16 = params->reserved == HTP_MILLIE_Q3_NATIVE_A16_MODE;
    const size_t act_stride = a16 ? 68 : 36;
    size_t raw_bytes=(size_t)cols*input_rows*4,act_bytes=(size_t)cols*input_rows*act_stride,row_bytes=(size_t)blocks*1664;
    const uint8_t*acts=(const uint8_t*)octx->ctx->vtcm_base+raw_bytes;
    uint8_t*ring=(uint8_t*)octx->ctx->vtcm_base+raw_bytes+act_bytes+ith*2*row_bytes;
    dma_queue*queue=octx->ctx->dma[ith];
    for(uint32_t slot=0;slot<2&&ith+slot*nth<tasks;slot++)dma_queue_push(queue,dma_make_data(ring+slot*row_bytes,millie_q3_native_weight(octx,ith+slot*nth)),1664,1600,1600,blocks);
    uint32_t iteration=0;
    for(uint32_t task=ith;task<tasks;task+=nth,iteration++){
        const uint8_t*weight=ring+(iteration%2)*row_bytes;dma_queue_pop(queue);
        uint32_t request=task/tiles,token=request/10,slot=request%10,input_row=token*x->ne[1]+(x->ne[1]==10?slot:0);
        float*output=(float*)(uintptr_t)octx->dst->data+(size_t)request*tiles*32+(task%tiles)*32;
        if (a16) millie_q3_native_a16_dot(cols,output,weight,acts+(size_t)input_row*cols*act_stride);
        else millie_q3_native_dot(cols,output,weight,acts+(size_t)input_row*cols*act_stride);
        if(task+2*nth<tasks)dma_queue_push(queue,dma_make_data((void*)weight,millie_q3_native_weight(octx,task+2*nth)),1664,1600,1600,blocks);
    }
    dma_queue_flush(queue);
}


// Each physical expert tile is fetched once for all matching token requests.
// Every output keeps the original dot-product operation and accumulation order.
static void millie_q3_native_reuse_worker(unsigned nth,unsigned ith,void*data){
    struct htp_ops_context*octx=data;const struct htp_tensor*w=octx->src[0],*x=octx->src[1];
    uint32_t cols=x->ne[0],tokens=x->ne[2],input_rows=x->ne[1]*tokens,blocks=cols/128,tiles=w->ne[1];
    const int32_t*ids=(const int32_t*)(uintptr_t)octx->src[2]->data;
    uint32_t first[HTP_MILLIE_Q3_NATIVE_MAX_TOKENS*10],unique=0;
    for(uint32_t request=0;request<tokens*10;request++){
        bool found=false;for(uint32_t i=0;i<unique;i++)if(ids[first[i]]==ids[request]){found=true;break;}
        if(!found)first[unique++]=request;
    }
    uint32_t tasks=unique*tiles;size_t raw_bytes=(size_t)cols*input_rows*4,act_bytes=(size_t)cols*input_rows*36,row_bytes=(size_t)blocks*1664;
    const uint8_t*acts=(const uint8_t*)octx->ctx->vtcm_base+raw_bytes;
    uint8_t*ring=(uint8_t*)octx->ctx->vtcm_base+raw_bytes+act_bytes+ith*2*row_bytes;dma_queue*queue=octx->ctx->dma[ith];
    for(uint32_t slot=0;slot<2&&ith+slot*nth<tasks;slot++){
        uint32_t task=ith+slot*nth,source=first[task/tiles]*tiles+task%tiles;
        dma_queue_push(queue,dma_make_data(ring+slot*row_bytes,millie_q3_native_weight(octx,source)),1664,1600,1600,blocks);
    }
    uint32_t iteration=0;
    for(uint32_t task=ith;task<tasks;task+=nth,iteration++){
        const uint8_t*weight=ring+(iteration%2)*row_bytes;dma_queue_pop(queue);uint32_t representative=first[task/tiles];
        for(uint32_t request=representative;request<tokens*10;request++)if(ids[request]==ids[representative]){
            uint32_t token=request/10,slot=request%10,input_row=token*x->ne[1]+(x->ne[1]==10?slot:0);
            float*output=(float*)(uintptr_t)octx->dst->data+(size_t)request*tiles*32+(task%tiles)*32;
            millie_q3_native_dot(cols,output,weight,acts+(size_t)input_row*cols*36);
        }
        if(task+2*nth<tasks){uint32_t next=task+2*nth,source=first[next/tiles]*tiles+next%tiles;
            dma_queue_push(queue,dma_make_data((void*)weight,millie_q3_native_weight(octx,source)),1664,1600,1600,blocks);}
    }
    dma_queue_flush(queue);
}

static void millie_q3_native_chain_worker(unsigned nth,unsigned ith,void*data){
    struct htp_ops_context*octx=data;const struct htp_tensor*w=octx->src[0],*x=octx->src[1];
    uint32_t cols=x->ne[0],tokens=x->ne[2],input_rows=x->ne[1]*tokens,blocks=cols/128,tiles=w->ne[1];
    const int32_t*ids=(const int32_t*)(uintptr_t)octx->src[2]->data;
    const struct htp_millie_hc_params*params=(const void*)octx->kernel_params;
    const bool paired=params->reserved==HTP_MILLIE_Q3_NATIVE_PAIR_MODE;
    uint16_t first[HTP_MILLIE_Q3_NATIVE_MAX_TOKENS*10],next[HTP_MILLIE_Q3_NATIVE_MAX_TOKENS*10],last[512];
    uint32_t unique=0;
    memset(last,0xff,sizeof(last));
    for(uint32_t request=0;request<tokens*10;request++){
        uint32_t expert=(uint32_t)ids[request];
        next[request]=UINT16_MAX;
        if(last[expert]==UINT16_MAX)first[unique++]=(uint16_t)request;
        else next[last[expert]]=(uint16_t)request;
        last[expert]=(uint16_t)request;
    }
    uint32_t tasks=unique*tiles;size_t raw_bytes=(size_t)cols*input_rows*4,act_bytes=(size_t)cols*input_rows*36,row_bytes=(size_t)blocks*1664;
    const uint8_t*acts=(const uint8_t*)octx->ctx->vtcm_base+raw_bytes;
    uint8_t*ring=(uint8_t*)octx->ctx->vtcm_base+raw_bytes+act_bytes+ith*2*row_bytes;dma_queue*queue=octx->ctx->dma[ith];
    for(uint32_t slot=0;slot<2&&ith+slot*nth<tasks;slot++){
        uint32_t task=ith+slot*nth,source=first[task/tiles]*tiles+task%tiles;
        dma_queue_push(queue,dma_make_data(ring+slot*row_bytes,millie_q3_native_weight(octx,source)),1664,1600,1600,blocks);
    }
    uint32_t iteration=0;
    for(uint32_t task=ith;task<tasks;task+=nth,iteration++){
        const uint8_t*weight=ring+(iteration%2)*row_bytes;dma_queue_pop(queue);uint32_t representative=first[task/tiles];
        for(uint32_t request=representative;request!=UINT16_MAX;){
            uint32_t token=request/10,slot=request%10,input_row=token*x->ne[1]+(x->ne[1]==10?slot:0);
            float*output=(float*)(uintptr_t)octx->dst->data+(size_t)request*tiles*32+(task%tiles)*32;
            uint32_t second=next[request];
            if(paired&&second!=UINT16_MAX){
                uint32_t second_row=(second/10)*x->ne[1]+(x->ne[1]==10?second%10:0);
                float*output1=(float*)(uintptr_t)octx->dst->data+(size_t)second*tiles*32+(task%tiles)*32;
                millie_q3_native_dot_pair(cols,output,output1,weight,acts+(size_t)input_row*cols*36,acts+(size_t)second_row*cols*36);
                request=next[second];
            }else{
                millie_q3_native_dot(cols,output,weight,acts+(size_t)input_row*cols*36);
                request=second;
            }
        }
        if(task+2*nth<tasks){uint32_t next=task+2*nth,source=first[next/tiles]*tiles+next%tiles;
            dma_queue_push(queue,dma_make_data((void*)weight,millie_q3_native_weight(octx,source)),1664,1600,1600,blocks);}
    }
    dma_queue_flush(queue);
}

int op_millie_q3_native_probe(struct htp_ops_context*octx){
    const struct htp_millie_hc_params*p=(const void*)octx->kernel_params;
    const struct htp_tensor*w=octx->src[0],*x=octx->src[1],*ids=octx->src[2],*out=octx->dst;
    const bool a16 = p->reserved == HTP_MILLIE_Q3_NATIVE_A16_MODE;
    int status=HTP_STATUS_OK;
    if (p->reserved != HTP_MILLIE_Q3_NATIVE_MODE && p->reserved != HTP_MILLIE_Q3_NATIVE_REUSE_MODE && p->reserved != HTP_MILLIE_Q3_NATIVE_CHAIN_MODE && p->reserved != HTP_MILLIE_Q3_NATIVE_PAIR_MODE && !a16) status=HTP_STATUS_INVAL_PARAMS;
    if(!w||!x||!ids||!out||w->type!=HTP_TYPE_I32||x->type!=HTP_TYPE_F32||ids->type!=HTP_TYPE_I32||out->type!=HTP_TYPE_F32||
       !p->n_threads||p->n_threads>8||!x->ne[0]||x->ne[0]>8192||x->ne[0]%128||(x->ne[1]!=1&&x->ne[1]!=10)||!x->ne[2]||x->ne[2]>(a16?4:HTP_MILLIE_Q3_NATIVE_MAX_TOKENS)||x->ne[3]!=1||
       w->ne[0]!=(x->ne[0]/128)*400||!w->ne[1]||w->ne[1]>128||!w->ne[2]||w->ne[2]>512||w->ne[3]!=1||
       ids->ne[0]!=10||ids->ne[1]!=x->ne[2]||ids->ne[2]!=1||ids->ne[3]!=1||out->ne[0]!=w->ne[1]*32||out->ne[1]!=10||out->ne[2]!=x->ne[2]||out->ne[3]!=1||p->rows!=out->ne[0])status=HTP_STATUS_INVAL_PARAMS;
    if(status==HTP_STATUS_OK){
        if(w->nb[0]!=4||w->nb[1]!=w->ne[0]*4||w->nb[2]!=(uint64_t)w->ne[0]*w->ne[1]*4||
           x->nb[0]!=4||x->nb[1]!=x->ne[0]*4||x->nb[2]!=(uint64_t)x->ne[0]*x->ne[1]*4||
           ids->nb[0]!=4||ids->nb[1]!=40||out->nb[0]!=4||out->nb[1]!=out->ne[0]*4||out->nb[2]!=(uint64_t)out->ne[0]*10*4)status=HTP_STATUS_INVAL_PARAMS;
    }
    if(status==HTP_STATUS_OK){
        uint64_t expected=(uint64_t)x->ne[0]*x->ne[1]*x->ne[2]*(a16?72:40)+(uint64_t)2*p->n_threads*(x->ne[0]/128)*1664;
        if(expected!=p->vtcm_bytes||expected>octx->ctx->vtcm_size)status=HTP_STATUS_VTCM_TOO_SMALL;
        for(unsigned i=0;status==HTP_STATUS_OK&&i<10*x->ne[2];i++){int32_t expert=((const int32_t*)(uintptr_t)ids->data)[i];if(expert<0||expert>=w->ne[2])status=HTP_STATUS_INVAL_PARAMS;}
    }
    if(status==HTP_STATUS_OK&&!htp_ops_context_set_n_threads(octx,p->n_threads))status=HTP_STATUS_INVAL_PARAMS;
    if(status==HTP_STATUS_OK){
        size_t bytes=(size_t)x->ne[0]*x->ne[1]*x->ne[2]*4;dma_queue*queue=octx->ctx->dma[0];
        dma_queue_push(queue,dma_make_data(octx->ctx->vtcm_base,x->data),bytes,bytes,bytes,1);dma_queue_flush(queue);
        if (a16) {
            const float * raw = (const float *) octx->ctx->vtcm_base;
            for (size_t i = 0; i < bytes/4; i++) if (!isfinite(raw[i])) { status=HTP_STATUS_INVAL_PARAMS; break; }
        }
        if (status==HTP_STATUS_OK) {
            work_queue_run(octx->ctx->work_queue,a16?millie_q3_native_a16_quant:millie_q3_native_quant,octx,p->n_threads);
            work_queue_run(octx->ctx->work_queue,(p->reserved==HTP_MILLIE_Q3_NATIVE_CHAIN_MODE||p->reserved==HTP_MILLIE_Q3_NATIVE_PAIR_MODE)?millie_q3_native_chain_worker:(p->reserved==HTP_MILLIE_Q3_NATIVE_REUSE_MODE?millie_q3_native_reuse_worker:millie_q3_native_worker),octx,p->n_threads);
        }
    }
    htp_ops_context_set_status(octx,status);return status;
}
