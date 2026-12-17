#include <numeric>
#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <condition_variable>
#include <mutex>
#include <thread>
#include "ggml-alloc.h"
#include "flash-preview-routing.h"
static ggml_tensor *flash_first_history() {
    static ggml_tensor *tensor=[] {
        auto *ctx=ggml_init({2*ggml_tensor_overhead(),nullptr,true});
        auto *t=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,256,7);
        auto *dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_dev_buffer_type(dev)));
        if(getenv("PHONE_LIVE_FIRST_MASK")){
            const auto &layer=flash_preview::layers()[0];
            ggml_backend_tensor_set(t,layer.age.data(),0,256*sizeof(int));
            const int meta[]={layer.position,0,0};
            ggml_backend_tensor_set(t,meta,6*256*sizeof(int),sizeof(meta));
        }
        return t;
    }();
    return tensor;
}
static bool use_gpu_first_mask(){
    return getenv("PHONE_GPU_FIRST_MASK") && flash_preview::resident_count(64)==64;
}
extern "C" void phone_flash_verify_begin(int pos){
    const bool gpu_first=use_gpu_first_mask();
    if(gpu_first){
        auto *t=flash_first_history();
        auto &layer=flash_preview::layers()[0];
        if(getenv("PHONE_LIVE_FIRST_MASK")){
            ggml_backend_tensor_get(t,layer.age.data(),0,256*sizeof(int));
            ggml_backend_tensor_get(t,&layer.position,6*256*sizeof(int),sizeof(int));
            layer.order_valid=false;
        }else ggml_backend_tensor_set(t,layer.age.data(),0,256*sizeof(int));
        int meta[]={pos,0,1};
        ggml_backend_tensor_set(t,meta,6*256*sizeof(int),sizeof(meta));
    }
    auto &layers=flash_preview::layers();
    const bool lean=getenv("PHONE_ROUTE_UNDO")!=nullptr;
    for(auto &l:layers){
        GGML_ASSERT(l.position==pos);l.history_start=pos;
        l.delta_history=lean && (&l!=&layers[0] || !gpu_first);
        if(!l.delta_history)l.history[0]=l.age;
        l.record_order=lean && getenv("PHONE_VERIFY_ORDERS") && l.delta_history;
        if(l.record_order){
            l.saved_order=l.order_valid?1:0;
            if(l.order_valid)l.recent_history[0]=l.recent;
        }
    }
    static bool seen=false;if(lean && !seen){seen=true;puts("routing_undo_entries=8");}
}
extern "C" void phone_flash_verify_commit(int keep,int width){
    const bool gpu_first=use_gpu_first_mask();
    if(gpu_first){
        auto *t=flash_first_history();
        int ran=0;ggml_backend_tensor_get(t,&ran,(6*256+1)*sizeof(int),sizeof(ran));
        if(ran){
            auto &l=flash_preview::layers()[0];GGML_ASSERT(ran==width);
            ggml_backend_tensor_get(t,l.history.at(keep).data(),keep*256*sizeof(int),256*sizeof(int));
            if(getenv("PHONE_FLASH_HISTORY_AUDIT"))for(int r=1;r<keep;++r)
                ggml_backend_tensor_get(t,l.history.at(r).data(),r*256*sizeof(int),256*sizeof(int));
            if(getenv("PHONE_LIVE_FIRST_MASK")){
                const int meta[]={l.history_start+keep,0,0};
                ggml_backend_tensor_set(t,l.history.at(keep).data(),0,256*sizeof(int));
                ggml_backend_tensor_set(t,meta,6*256*sizeof(int),sizeof(meta));
            }
            l.position=l.history_start+width;
        }
    }
    if(getenv("PHONE_FLASH_HISTORY_AUDIT")){
        for(auto &l:flash_preview::layers())if(l.delta_history){
            l.history.at(width)=l.age;
            for(int r=width-1;r>=0;--r){l.history[r]=l.history[r+1];l.undo_row(l.history[r],r);}
        }
        static uint64_t digest=1469598103934665603ULL;
        for(int r=1;r<=keep;++r){
            for(const auto &layer:flash_preview::layers()){
                for(int age:layer.history.at(r))digest=(digest^uint32_t(age))*1099511628211ULL;
            }
            printf("routing_history_pos=%d digest=%016llx\n",flash_preview::layers()[0].history_start+r,(unsigned long long)digest);
        }
    }
    for(auto &l:flash_preview::layers()){
        GGML_ASSERT(l.position==l.history_start+width && keep<=width);
        if(keep!=width || (&l==&flash_preview::layers()[0] && gpu_first))l.order_valid=false;
        if(l.record_order && keep!=width && (l.saved_order&(1u<<keep))){
            l.recent=l.recent_history.at(keep);l.order_valid=true;
            static bool seen=false;if(!seen){seen=true;printf("restored_resident_order=%d\n",flash_preview::resident_count(64));}
        }
        l.record_order=false;
        if(l.delta_history){
            for(int r=width-1;r>=keep;--r)l.undo_row(l.age,r);
            l.delta_history=false;
        }else l.age=l.history.at(keep);
        l.position=l.history_start+keep;l.history_start=-1;
    }
}
extern "C" void millie_flash_release_router_weights(){flash_preview::release_forecast_tensors();}
extern "C" void millie_flash_reset_router(){flash_preview::layers()=std::move(*flash_preview::load_layers());}
extern "C" void phone_flash_layer_seeds(int layer_index,uint8_t *seeds,int count){
    const auto &layer=flash_preview::layers().at(layer_index);
    GGML_ASSERT(layer.position>0 || getenv("PHONE_FLASH_MTP"));
    std::array<int,256> order;
    std::iota(order.begin(),order.end(),0);
    GGML_ASSERT(count>=0 && count<=int(order.size()));
    std::partial_sort(order.begin(),order.begin()+count,order.end(),[&](int a,int b){return layer.age[a]>layer.age[b];});
    std::copy_n(order.begin(),count,seeds);
}
extern "C" void phone_flash_prompt_seeds(uint8_t *seeds,int count){
    for(int layer=1;layer<40;++layer)phone_flash_layer_seeds(layer,seeds+count*(layer-1),count);
}
const int *flash_advance_ages(int il,const float *prediction,int &cutoff){
    auto &layer=flash_preview::layers().at(il);
    cutoff=flash_preview::advance(layer,prediction);
    return layer.age.data();
}
void flash_resident_mask(int il,const float *prediction,unsigned *mask) {
    auto &layer=flash_preview::layers().at(il);
    int cutoff=flash_preview::advance(layer,prediction);
    for(int e=0;e<256;++e)mask[e]=layer.age[e]>=cutoff;
    if(getenv("PHONE_FLASH_CACHE_TRACE_ACTIVE")){
        char bits[65]={};
        for(int i=0;i<64;++i){
            unsigned v=0;for(int bit=0;bit<4;++bit)v|=mask[i*4+bit]<<bit;
            bits[i]="0123456789abcdef"[v];
        }
        printf("flash_cache_row layer=%d position=%d mask=%s\n",il,layer.position,bits);
    }

}
#ifdef __APPLE__
#include <dispatch/dispatch.h>
bool phone_gather_rows(const void *base,size_t stride,size_t row_bytes,const int32_t *rows,size_t count,void *out);
#endif

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    if (getenv("PHONE_FLASH_ROUTER")) {
        flash_preview::validate_router_layout(hparams.n_expert, hparams.n_expert_used_max());
    }
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { getenv("PHONE_FLASH_ROUTER") ? 40 : hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        const auto dn=tn(LLM_TENSOR_FFN_DOWN_EXPS,"weight",il);
        const auto *wm=ml.get_tensor_meta(dn.str().c_str());
        if(il==n_layer && wm && wm->type==GGML_TYPE_I8 && getenv("PHONE_FLASH_ROUTER")){
            GGML_ASSERT(n_embd%32==0 && n_ff_exp%32==0);
            layer.ffn_down_exps=create_tensor(dn,{n_ff_exp/32*10,n_embd,n_expert},flags);
            layer.ffn_gate_exps=create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,"weight",il),{n_embd/32*10,n_ff_exp,n_expert},flags);
            layer.ffn_up_exps=create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,"weight",il),{n_embd/32*10,n_ff_exp,n_expert},flags);
        }else{
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);
        }

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // RMS per hc stream of the trunk residual, so the gammas load as [n_embd, hc] like the mixer norms
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il, ggml_tensor * normalized, ggml_tensor *paired_down, bool forecast) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * rms=nullptr;
    if (post_source==x && !normalized) {
        for (int i=0;i<2;++i) if (post_gamma[i]==w_norm && post_normalized[i]) normalized=post_normalized[i];
    }
    if (normalized) {
        rms=normalized;
    } else if (getenv("PHONE_POST_RMS") && last_hc_input==x && last_hc_rms) {
        rms=last_hc_rms;
    } else if((std::getenv("PHONE_HC_SHARED_NORM") && nt<=5) || (nt==8 && getenv("PHONE_FUSE_EIGHT"))){
        if(last_hc_input!=x){
            last_hc_input=x;
            last_hc_rms=ggml_rms_norm(ctx0,x,hparams.f_norm_rms_eps);
        }else{
            static bool seen=false;
            if(!seen){seen=true;printf("shared_hc_rms_active=1\n");}
        }
        rms=last_hc_rms;
    }else rms=ggml_rms_norm(ctx0,x,hparams.f_norm_rms_eps);
    ggml_tensor * xn = normalized?normalized:ggml_mul(ctx0,rms,w_norm);
    if(!w_down_inject && w_inject && nt<=5 && loras->empty()){
        auto pair=model.phone_joined.find(w_down);
        if(pair!=model.phone_joined.end())w_down_inject=pair->second;
    }
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    auto planes=model.phone_q8_down_planes.find(w_down);
    if(planes!=model.phone_q8_down_planes.end()){
        GGML_ASSERT(hc==4 && hc_dim==8192 && loras->empty() && ggml_is_contiguous(xn));
        auto *injection=w_inject?model.phone_q8_down_planes.at(w_inject):planes->second;
        ggml_tensor *inputs[]={planes->second,xn,injection};
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            const int nt=dst->ne[1];
            for(int r=ith;r<dst->ne[0];r+=nth){
                const bool inject=r>=256;
                const auto *weights=dst->src[inject?2:0];
                const auto *row=(const uint8_t *)weights->data+(inject?r-256:r)*weights->nb[1];
                for(int t=0;t<nt;++t){
                    const auto *x=(const float *)dst->src[1]->data+8192*t;
                    float sum=0;
                    for(int k=0;k<256;++k){
                        const uint8_t *stripe=row+544*(k/16);
                        const int block=k%16;
                        ggml_fp16_t scale;memcpy(&scale,stripe+512+2*block,2);
                        float dot=0;
                        for(int j=0;j<32;++j)dot+=x[32*k+j]*int8_t(stripe[256*(j/16)+16*block+j%16]);
                        sum+=dot*ggml_fp16_to_fp32(scale);
                    }
                    float v=sum*.25f;
                    ((float *)dst->data)[inject?256*nt+4*t+r-256:256*t+r]=inject?v:v/(1.f+expf(-v));
                }
            }
        };
        auto *joint=ggml_custom_4d(ctx0,GGML_TYPE_F32,w_inject?260:256,nt,1,1,inputs,3,cpu,4,nullptr);
        joint->op_params[10]=1;joint->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51424844;
        lo=ggml_view_2d(ctx0,joint,256,nt,256*sizeof(float),0);
        if(w_inject)inject=ggml_view_2d(ctx0,joint,4,nt,4*sizeof(float),256*nt*sizeof(float));
    }else if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    if(planes==model.phone_q8_down_planes.end())lo = ggml_silu(ctx0, lo);
    if(getenv("PHONE_HC_DOWN") && hc==4 && (nt<=5 || (nt==8 && getenv("PHONE_NATIVE_EIGHT") && w_down && w_down->type==GGML_TYPE_Q8_0)) && loras->empty() && w_down &&
       (w_down->type==GGML_TYPE_Q4_0 ||
        (nt==1 && getenv("PHONE_BF16_HC_PROJECT") && w_down->type==GGML_TYPE_BF16) ||
        (getenv("PHONE_Q8_HC_DOWN") && w_down->type==GGML_TYPE_Q8_0 && (nt<=5 || nt==8))) &&
       w_down->ne[0]==8192 && w_down->ne[1]==256 && ggml_is_contiguous(w_down) && ggml_is_contiguous(xn) &&
       (!w_inject || (w_inject->type==w_down->type && w_inject->ne[0]==8192 && w_inject->ne[1]==4 && ggml_is_contiguous(w_inject))) &&
       !get_weight_scale(w_down) && !get_input_scale(w_down) && build_hadamard_input(w_down,xn)==xn &&
       (!w_inject || (!get_weight_scale(w_inject) && !get_input_scale(w_inject) && build_hadamard_input(w_inject,xn)==xn))){
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            auto *w=dst->src[0],*x=dst->src[1];
            std::vector<float> values(w->ne[0]);
            for(int r=ith;r<dst->ne[0];r+=nth){
                const bool gate=r>=256;
                const auto *src=gate?dst->src[2]:w;
                ggml_get_type_traits(src->type)->to_float((const char *)src->data+(gate?r-256:r)*src->nb[1],values.data(),src->ne[0]);
                for(int t=0;t<dst->ne[1];++t){
                    float acc=0;const auto *input=(const float *)((const char *)x->data+t*x->nb[1]);
                    for(int i=0;i<src->ne[0];++i)acc+=values[i]*input[i];
                    acc*=0.25f;
                    ((float *)dst->data)[gate?256*dst->ne[1]+4*t+r-256:256*t+r]=gate?acc:acc/(1.f+expf(-acc));
                }
            }
        };
        ggml_tensor *args[]={w_down,xn,w_inject?w_inject:w_down};
        auto *joint=ggml_custom_4d(ctx0,GGML_TYPE_F32,w_inject?260:256,nt,1,1,args,3,cpu,1,nullptr);
        joint->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51424844;
        lo=ggml_view_2d(ctx0,joint,256,nt,256*sizeof(float),0);
        if(w_inject)inject=ggml_view_2d(ctx0,joint,4,nt,4*sizeof(float),256*nt*sizeof(float));
    }
    if(paired_down){
        size_t start=forecast?260*nt*sizeof(float):0;
        lo=ggml_view_2d(ctx0,paired_down,256,nt,256*sizeof(float),start);
        if(!forecast)inject=ggml_view_2d(ctx0,paired_down,4,nt,4*sizeof(float),256*nt*sizeof(float));
    }
    auto packed_up=model.phone_q8_hc_tiles.find(w_up);
    ggml_tensor *gate=nullptr;
    if(packed_up==model.phone_q8_hc_tiles.end()){gate=build_lora_mm(w_up,lo);cb(gate,"hc_gate",il);}
    ggml_tensor *mixed=nullptr;
    if(packed_up!=model.phone_q8_hc_tiles.end()){
        GGML_ASSERT(hc==4 && n_embd==2048 && loras->empty() && ggml_is_contiguous(xn) && ggml_is_contiguous(lo));
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            auto *tiles=(const uint8_t *)dst->src[0]->data;
            auto *values=(const float *)dst->src[1]->data,*x=(const float *)dst->src[2]->data;
            for(int t=0;t<dst->ne[1];++t)for(int row=ith;row<2048;row+=nth){
                const auto *tile=tiles+1088*row;float result=0;
                for(int stream=0;stream<4;++stream){
                    float score=0;
                    for(int block=0;block<8;++block){
                        int lane=stream*8+block;ggml_fp16_t scale;memcpy(&scale,tile+1024+2*lane,2);
                        float sum=0;
                        for(int k=0;k<32;++k)sum+=values[256*t+block*32+k]*int8_t(tile[((k/8)*32+lane)*8+k%8]);
                        score+=sum*ggml_fp16_to_fp32(scale);
                    }
                    result+=x[8192*t+2048*stream+row]/(1.f+std::exp(-score));
                }
                ((float *)dst->data)[2048*t+row]=result*.25f;
            }
        };
        ggml_tensor *inputs[]={packed_up->second,lo,xn};
        mixed=ggml_custom_4d(ctx0,GGML_TYPE_F32,2048,nt,1,1,inputs,3,cpu,4,nullptr);
        mixed->op_params[10]=8;mixed->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51424843;
    }else if (std::getenv("PHONE_HC_MIX") && (nt<=5 || (nt==8 && getenv("PHONE_NATIVE_EIGHT") && w_up->type==GGML_TYPE_Q8_0)) && hc==4 && n_embd%4==0 && loras->empty() &&
            (w_up->type==GGML_TYPE_Q4_0 || (getenv("PHONE_Q8_HC_MIX") && w_up->type==GGML_TYPE_Q8_0 && (nt<=5 || nt==8)) || (getenv("PHONE_BF16_HC_MIX") && w_up->type==GGML_TYPE_BF16 && nt==1)) && w_up->ne[0]==256 && w_up->ne[1]==4*n_embd &&
            ggml_is_contiguous(w_up) && ggml_is_contiguous(lo) && ggml_is_contiguous(xn) &&
            lo->type==GGML_TYPE_F32 && xn->type==GGML_TYPE_F32) {
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *) {
            auto *w=dst->src[0]; auto *lo=static_cast<const float *>(dst->src[1]->data);
            auto *x=static_cast<const float *>(dst->src[2]->data);
            auto *out=static_cast<float *>(dst->data);
            const int width=dst->ne[0];
            float row[256];
            for(int t=0;t<dst->ne[1];++t)for(int i=ith;i<width;i+=nth){
                float mix=0;
                for(int c=0;c<4;++c){
                    ggml_get_type_traits(w->type)->to_float(static_cast<const char *>(w->data)+(c*width+i)*w->nb[1],row,256);
                    float v=0;
                    for(int k=0;k<256;++k)v+=lo[256*t+k]*row[k];
                    mix+=x[(4*t+c)*width+i]/(1.f+std::exp(-v));
                }
                out[t*width+i]=mix*0.25f;
            }
        };
        auto tile=model.phone_hc_tiles.find(w_up);
        const bool packed=(nt==1 || nt==4) && tile!=model.phone_hc_tiles.end();
        ggml_tensor *args[]={w_up,lo,xn,packed?tile->second:nullptr};
        mixed=ggml_custom_4d(ctx0,GGML_TYPE_F32,n_embd,nt,1,1,args,packed?4:3,cpu,1,nullptr);
        mixed->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]=0x51424843;
    } else if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!inject && !w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il, ggml_tensor *gamma, ggml_tensor *second_gamma) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    const char *strip_setting=getenv("PHONE_STRIP_MIX");
    const int strip=strip_setting?atoi(strip_setting):0;
    const int strip_groups=strip/10,strip_rows=strip%10;
    if(getenv("PHONE_STRIP_POST") && (strip_groups==2 || strip_groups==4 || strip_groups==8) &&
       (strip_rows==2 || strip_rows==4 || strip_rows==8) && nt==1 && hc==4 && residual->ne[0]==2048 &&
       cparams.fused_dsv4_hc_post && block_out->op==GGML_OP_ADD && block_out->src[0]->op==GGML_OP_CUSTOM &&
       block_out->src[0]->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424438 && block_out->src[1]->type==GGML_TYPE_F32 &&
       ggml_nelements(block_out->src[1])==2048 && ggml_is_contiguous(block_out->src[1]) &&
       inject && inject->type==GGML_TYPE_F32 && inject->nb[0]==4 && inject->ne[0]==4 &&
       residual->type==GGML_TYPE_F32 && ggml_is_contiguous(residual)){
        auto *moe=block_out->src[0];
        ggml_tensor *sources[]={moe->src[0],moe->src[1],moe->src[2],moe->src[3],block_out->src[1],residual,inject};
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            auto *w=dst->src[0],*x=dst->src[1];auto *ids=(const int *)dst->src[2]->data;
            auto *probs=(const float *)dst->src[3]->data,*shared=(const float *)dst->src[4]->data;
            auto *residual=(const float *)dst->src[5]->data,*inject=(const float *)dst->src[6]->data;
            float q[512];int width=dst->ne[0];auto *out=(float *)dst->data;
            for(int r=ith;r<width;r+=nth){
                float v=0;for(int j=0;j<8;++j)if(ids[j]>=0){
                    ggml_get_type_traits(w->type)->to_float((const char *)w->data+ids[j]*w->nb[2]+r*w->nb[1],q,512);
                    auto *a=(const float *)((const char *)x->data+j*x->nb[1]);
                    float dot=0;for(int k=0;k<512;++k)dot+=a[k]*q[k];v+=probs[j]*dot;
                }
                v+=shared[r];
                for(int c=0;c<4;++c)out[c*width+r]=std::fma(2.f/(1.f+expf(-inject[c])),v,residual[c*width+r]);
            }
        };
        auto *out=ggml_custom_4d(ctx0,GGML_TYPE_F32,2048,4,1,1,sources,7,cpu,GGML_N_TASKS_MAX,nullptr);
        out->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51444448;
        cb(out,"hc_combine",il);
        return out;
    }
    auto valid_gamma=[](ggml_tensor *w){ return w && ggml_is_contiguous(w) && w->type==GGML_TYPE_F32 && ggml_nelements(w)==8192; };
    const bool wants_single=getenv("PHONE_POST_SINGLE") && !second_gamma;
    const bool wants_dual=getenv("PHONE_POST_DUAL") && valid_gamma(second_gamma);
    const bool weighted=(getenv("PHONE_POST_GAMMA") || wants_single || wants_dual) && valid_gamma(gamma);
    if ((weighted || getenv("PHONE_POST_RMS")) && cparams.fused_dsv4_hc_post && getenv("PHONE_HC_POST") &&
        nt<=5 && hc==4 && residual->ne[0]==2048 && residual->ne[3]==1 &&
        block_out->ne[0]==2048 && ggml_nelements(block_out)==2048*nt && ggml_is_contiguous(block_out) &&
        inject && inject->ne[0]==4 && inject->nb[0]==sizeof(float) && inject->nb[1]%4==0 &&
        ggml_is_contiguous(residual) && residual->type==GGML_TYPE_F32 && block_out->type==GGML_TYPE_F32 &&
        inject->type==GGML_TYPE_F32){
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void*){
            auto *x=(const float *)dst->src[0]->data,*residual=(const float *)dst->src[1]->data;
            auto *gate=dst->src[2];auto *out=(float *)dst->data;
            int rows=dst->ne[1]*dst->ne[2],width=dst->ne[0];
            float eps;memcpy(&eps,dst->op_params+8,4);
            for(int r=ith;r<rows;r+=nth){
                const float v=((const float *)((const char *)gate->data+(r/4)*gate->nb[1]))[r%4];
                float a=2.f/(1.f+expf(-v)),sum=0;
                for(int i=0;i<width;++i){
                    float z=std::fma(x[(r/4)*width+i],a,residual[r*width+i]);
                    out[r*width+i]=z;sum+=z*z;
                }
                float scale=1.f/sqrtf(sum/width+eps);
                for(int i=0;i<width;++i){
                    const float norm=out[r*width+i]*scale;
                    const auto j=(r%4)*width+i;
                    out[(rows+r)*width+i]=dst->src[3]?norm*((const float*)dst->src[3]->data)[j]:norm;
                    if(dst->src[4])out[(2*rows+r)*width+i]=norm*((const float*)dst->src[4]->data)[j];
                }
            }
        };
        bool dual=weighted && valid_gamma(second_gamma);
        ggml_tensor *args[]={block_out,residual,inject,gamma,second_gamma};
        auto *pair=ggml_custom_4d(ctx0,GGML_TYPE_F32,2048,4,nt,dual?3:2,args,dual?5:weighted?4:3,cpu,GGML_N_TASKS_MAX,nullptr);
        pair->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425052;
        memcpy(pair->op_params+8,&hparams.f_norm_rms_eps,4);
        if(weighted){
            post_source=ggml_view_3d(ctx0,pair,2048,4,nt,pair->nb[1],pair->nb[2],0);
            post_gamma[0]=gamma;post_gamma[1]=dual?second_gamma:nullptr;
            post_normalized[0]=ggml_view_3d(ctx0,pair,2048,4,nt,pair->nb[1],pair->nb[2],pair->nb[3]);
            post_normalized[1]=dual?ggml_view_3d(ctx0,pair,2048,4,nt,pair->nb[1],pair->nb[2],2*pair->nb[3]):nullptr;
            cb(post_source,"hc_combine",il);
            return post_source;
        }
        last_hc_input=ggml_view_3d(ctx0,pair,2048,4,nt,pair->nb[1],pair->nb[2],0);
        last_hc_rms=ggml_view_3d(ctx0,pair,2048,4,nt,pair->nb[1],pair->nb[2],pair->nb[3]);
        cb(last_hc_input,"hc_combine",il);
        return last_hc_input;
    }
    const bool rank_post_four=nt==4 && getenv("PHONE_RANK_POST_FOUR");
    const bool paired_post=(getenv("PHONE_PAIR_RESIDUAL") || rank_post_four) && block_out->op==GGML_OP_ADD &&
        block_out->src[1]->op==GGML_OP_CUSTOM && block_out->src[1]->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425371;
    if ((paired_post || getenv("PHONE_FFN_POST")) && nt<=5 && hc==4 && block_out->op==GGML_OP_ADD &&
        strstr(block_out->name,"ffn_out") && (paired_post || block_out->src[1]->op==GGML_OP_MUL)) {
        auto *moe=block_out->src[0], *weighted=block_out->src[1];
        auto *shared=paired_post?weighted:weighted->src[0], *gate=weighted->src[1];
        const bool separate=!paired_post && gate->op==GGML_OP_UNARY && ggml_get_unary_op(gate)==GGML_UNARY_OP_SIGMOID &&
            ggml_nelements(gate)==nt && (!getenv("PHONE_SHARED_WINDOW") || getenv("PHONE_SHARED_POST"));
        auto *score=paired_post?shared:separate?gate->src[0]:nullptr;
        if(score && ggml_is_contiguous(moe) && ggml_is_contiguous(shared) && ggml_is_contiguous(residual) &&
           ggml_is_contiguous(score) && inject->nb[0]==4 && residual->ne[0]%4==0){
            const bool reduce=(getenv("PHONE_FFN_REDUCE") || rank_post_four) && moe->op==GGML_OP_CUSTOM &&
                moe->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51425338;
            ggml_tensor *args[]={reduce?moe->src[0]:moe,shared,score,residual,inject,reduce?moe->src[1]:nullptr};
            auto cpu=[](ggml_tensor *dst,int ith,int nth,void*){
                auto *m=(float*)dst->src[0]->data,*s=(float*)dst->src[1]->data,*g=(float*)dst->src[2]->data;
                auto *r=(float*)dst->src[3]->data,*out=(float*)dst->data;
                int width=dst->ne[0];
                for(int t=0;t<dst->ne[2];++t)for(int c=0;c<4;++c){
                    auto *inj=(float*)((char*)dst->src[4]->data+t*dst->src[4]->nb[1]);
                    float alpha=2.f/(1.f+std::exp(-inj[c])),beta=dst->op_params[9]?1.f:1.f/(1.f+std::exp(-g[t]));
                    for(int i=ith;i<width;i+=nth){
                        int addr=(t*4+c)*width+i;
                        float value=m[t*width+i];
                        if(dst->src[5]){
                            auto *weights=(float*)dst->src[5]->data+8*t;
                            value=m[8*t*width+i]*weights[0];
                            for(int j=1;j<8;++j)value+=m[(8*t+j)*width+i]*weights[j];
                        }
                        out[addr]=r[addr]+alpha*(value+s[t*width+i]*beta);
                    }
                }
            };
            auto *combined=ggml_custom_4d(ctx0,GGML_TYPE_F32,residual->ne[0],4,nt,1,args,reduce?6:5,cpu,1,nullptr);
            combined->op_params[9]=paired_post;
            combined->op_params[10]=rank_post_four && paired_post && reduce;
            combined->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]=0x51424650;
            return combined;
        }
    }
    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        const bool inline_gate=std::getenv("PHONE_HC_POST") && (nt<=5 || (nt==8 && getenv("PHONE_FUSE_EIGHT")));
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, inline_gate?inject:w, nullptr);
        if(inline_gate)cur->op_params[0]=1;
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    const bool flash=std::getenv("PHONE_FLASH_ROUTER")!=nullptr;
    ggml_tensor *early=nullptr,*forecast=nullptr;
    const bool retain_prompt_routes=flash || (getenv("PHONE_PROMPT_MASS") && ubatch.n_tokens>8) ||
        (getenv("PHONE_PROMPT_LAST") && ubatch.n_tokens>1);

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        if(getenv("PHONE_PAPER_RBA") && (n_tokens==1 || (getenv("PHONE_BATCH_RBA") || getenv("MILLIE_MAC_MTP_BATCH_RBA_ACTIVE"))) && il+1<n_layer && !hparams.is_recr(il+1) &&
           hparams.dsv4_compress_ratios[il+1]>0 && inp_kpool)
            begin_rba(mctx_hyb,inp_kpool,res_hc,inp_pos,il+1);

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        // The Flash DFlash head consumes the learned attention input.
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = ggml_cont(ctx0, cur);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }
        const bool read_hint=getenv("PHONE_CAUSAL_ADVICE")!=nullptr;
        if(const char *trace=getenv("PHONE_EARLIER_TRACE");(trace || read_hint) && flash && getenv("PHONE_RANK8_FORECAST") && ubatch.n_tokens==4){
            for(int distance=read_hint?2:1;distance<=2 && il+distance<n_layer;++distance){
                int to=il+distance;const auto &layer=model.layers[to];
                if(const char *mask=getenv("PHONE_HINT_LAYERS");mask && !(strtoull(mask,nullptr,0)&(UINT64_C(1)<<to)))continue;
                if(!layer.ffn_gate_inp)continue;
                auto *x=cur;
                if(read_hint || atoi(trace)==2)x=build_hc_mix(res_hc,layer.hc_ffn_norm,layer.hc_ffn_down,layer.hc_ffn_up,
                        nullptr,layer.hc_ffn_down_inject,to).cur;
                const auto &adapter=flash_preview::adapter(to);
                auto *score=build_lora_mm(layer.ffn_gate_inp,x);
                if(adapter.a && adapter.b)score=ggml_add(ctx0,score,ggml_mul_mat(ctx0,adapter.b,ggml_mul_mat(ctx0,adapter.a,x)));
                ggml_format_name(score,"readhint_%d_%d",to,distance);
                ggml_set_output(score);
                ggml_build_forward_expand(gf,score);
            }
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids) && !retain_prompt_routes) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        const int ahead=getenv("PHONE_AHEAD")?atoi(getenv("PHONE_AHEAD")):1;
        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il,model.layers[il].hc_ffn_norm,
                il+ahead>=0 && il+ahead<n_layer?model.layers[il+ahead].hc_ffn_norm:nullptr);

        const int distance=std::getenv("PHONE_AHEAD") ? std::atoi(std::getenv("PHONE_AHEAD")) : 1;
        const int dest_layer=il+distance;
        if(getenv("PHONE_SEED_FORECAST") && dest_layer>=0 && dest_layer<n_layer && res_hc->ne[2]>8 &&
           ubatch.n_seqs==1 && res_hc->ne[3]==1 && model.layers[dest_layer].ffn_gate_inp){
            const auto &dest=model.layers[dest_layer];
            const int rows=std::clamp(atoi(getenv("PHONE_SEED_FORECAST")),1,8);
            auto *last=ggml_view_3d(ctx0,res_hc,res_hc->ne[0],res_hc->ne[1],rows,res_hc->nb[1],res_hc->nb[2],(res_hc->ne[2]-rows)*res_hc->nb[2]);
            auto mix=build_hc_mix(last,dest.hc_ffn_norm,dest.hc_ffn_down,dest.hc_ffn_up,nullptr,dest.hc_ffn_down_inject,dest_layer);
            auto *scores=ggml_soft_max(ctx0,build_lora_mm(dest.ffn_gate_inp,mix.cur));
            extern void phone_seed_scores(int,ggml_tensor *);
            phone_seed_scores(dest_layer,scores);
            ggml_build_forward_expand(gf,scores);
        }
        ggml_tensor *norm_actual=nullptr,*norm_forecast=nullptr;
        if (post_source==res_hc && post_gamma[0]==model.layers[il].hc_ffn_norm &&
            dest_layer>=0 && dest_layer<n_layer && post_gamma[1]==model.layers[dest_layer].hc_ffn_norm &&
            post_normalized[0] && post_normalized[1] && !getenv("PHONE_FORECAST_ROW")) {
            norm_actual=post_normalized[0];
            norm_forecast=post_normalized[1];
            static bool seen=false;if(!seen){seen=true;printf("post_norm_shared_actual_forecast=1\n");}
        } else if(getenv("PHONE_DUAL_NORM") && getenv("PHONE_MILLIE_ADMISSION") && dest_layer>=0 && dest_layer<n_layer &&
           !getenv("PHONE_SHARED_LOOKAHEAD") && !getenv("PHONE_FORECAST_ROW") &&
           (res_hc->ne[2]<=5 || (res_hc->ne[2]==8 && getenv("PHONE_EIGHT_ROW_NORMS"))) &&
           res_hc->ne[0]==2048 && res_hc->ne[1]==4 && res_hc->type==GGML_TYPE_F32 && ggml_is_contiguous(res_hc)){
            auto *a=model.layers[il].hc_ffn_norm,*b=model.layers[dest_layer].hc_ffn_norm;
            if(a && b && a->type==GGML_TYPE_F32 && b->type==a->type && ggml_is_contiguous(a) &&
               ggml_is_contiguous(b) && ggml_nelements(a)==8192 && ggml_nelements(b)==8192){
                auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                    auto *x=(const float*)dst->src[0]->data;
                    float eps;memcpy(&eps,dst->op_params+8,sizeof(eps));int rows=dst->ne[2]*4;
                    for(int r=ith;r<rows;r+=nth){
                        float ss=0;for(int i=0;i<2048;++i){float v=x[2048*r+i];ss+=v*v;}
                        float inv=1.f/sqrtf(ss/2048+eps);
                        for(int q=0;q<2;++q)for(int i=0;i<2048;++i){
                            float g=((const float*)dst->src[q+1]->data)[(r%4)*2048+i];
                            ((float*)dst->data)[(q*rows+r)*2048+i]=x[r*2048+i]*inv*g;
                        }
                    }
                };
                ggml_tensor *args[]={res_hc,a,b};
                auto *pair=ggml_custom_4d(ctx0,GGML_TYPE_F32,2048,4,res_hc->ne[2],2,args,3,cpu,1,nullptr);
                memcpy(pair->op_params+8,&hparams.f_norm_rms_eps,sizeof(float));
                pair->op_params[GGML_MAX_OP_PARAMS/4-1]=0x5142444e;
                norm_actual=ggml_view_3d(ctx0,pair,2048,4,pair->ne[2],pair->nb[1],pair->nb[2],0);
                norm_forecast=ggml_view_3d(ctx0,pair,2048,4,pair->ne[2],pair->nb[1],pair->nb[2],pair->nb[3]);
            }
        }
        ggml_tensor *paired_down=nullptr;
        if(getenv("PHONE_PAIRED_HC") && norm_actual && norm_forecast && loras->empty()){
            auto *a=model.layers[il].hc_ffn_down,*b=model.layers[dest_layer].hc_ffn_down;
            auto *inject=model.layers[il].hc_ffn_inject;
            auto usable=[&](ggml_tensor *w,int rows){
                return w && (w->type==GGML_TYPE_Q4_0 || (getenv("PHONE_Q8_HC_DOWN") && w->type==GGML_TYPE_Q8_0 && ubatch.n_tokens<=5)) && w->ne[0]==8192 && w->ne[1]==rows &&
                       ggml_nrows(w)==rows && ggml_is_contiguous(w) && !get_weight_scale(w) && !get_input_scale(w) &&
                       build_hadamard_input(w,norm_actual)==norm_actual;
            };
            if(usable(a,256) && usable(b,256) && usable(inject,4) && a->type==b->type && a->type==inject->type){
                auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                    std::array<float,8192> row;
                    int nt=dst->ne[1];
                    for(int r=ith;r<516;r+=nth){
                        bool second=r>=260,gate=r>=256 && !second;
                        const auto *w=dst->src[second?2:gate?4:0];
                        int y=second?r-260:gate?r-256:r;
                        ggml_get_type_traits(w->type)->to_float((char*)w->data+y*w->nb[1],row.data(),8192);
                        for(int t=0;t<nt;++t){
                            auto *x=(const float*)dst->src[second?3:1]->data+8192*t;
                            float z=0.25f*std::inner_product(row.begin(),row.end(),x,0.f);
                            ((float*)dst->data)[(second?260*nt:gate?256*nt:0)+t*(gate?4:256)+y]=gate?z:z/(1.f+expf(-z));
                        }
                    }
                };
                ggml_tensor *args[]={a,norm_actual,b,norm_forecast,inject};
                paired_down=ggml_custom_4d(ctx0,GGML_TYPE_F32,516,norm_actual->ne[2],1,1,args,5,cpu,4,nullptr);
                paired_down->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425048;
            }
        }
        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il,norm_actual,paired_down);
        cur = ffn_mix.cur;
        ggml_tensor *paired_logits=nullptr;
        const bool flash_pipe=flash && getenv("PHONE_FLASH_PIPE") && (ubatch.n_tokens==1 || (getenv("PHONE_FLASH_MTP") && ubatch.n_tokens<=(getenv("PHONE_PREFILL_EIGHT")?8:5)));
        if ((!flash || flash_pipe) && (ubatch.n_tokens==1 || (std::getenv("PHONE_BLOCK_VERIFY") && ubatch.n_tokens<=8)) && dest_layer<n_layer && std::getenv("PHONE_MILLIE_ADMISSION")) {
            const auto & dest = model.layers[dest_layer];
            if (dest.ffn_gate_inp) {
                auto *forecast_input=res_hc;
                if(std::getenv("PHONE_FORECAST_ROW") && !std::getenv("PHONE_NOMINATE_WIDTH") && res_hc->ne[2]>1){
                    forecast_input=ggml_view_3d(ctx0,res_hc,res_hc->ne[0],res_hc->ne[1],1,res_hc->nb[1],res_hc->nb[2],0);
                }
                ggml_tensor *router_input=ffn_mix.cur;
                if(!std::getenv("PHONE_SHARED_LOOKAHEAD")){
                    router_input=build_hc_mix(forecast_input,dest.hc_ffn_norm,dest.hc_ffn_down,dest.hc_ffn_up,
                                             nullptr,dest.hc_ffn_down_inject,dest_layer,norm_forecast,paired_down,true).cur;
                }else if(router_input->ne[1]>1 && !std::getenv("PHONE_NOMINATE_WIDTH")){
                    router_input=ggml_view_2d(ctx0,router_input,router_input->ne[0],1,router_input->nb[1],0);
                }
                // The trained lookahead and actual router use distinct HC up matrices on this residual.
                auto hc_custom=[](const ggml_tensor *t){return t->op==GGML_OP_CUSTOM && t->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424843 && !t->src[3];};
                if(getenv("PHONE_PAIR_HC_UP") && router_input!=cur && hc_custom(cur) && hc_custom(router_input) && cur->src[0]->type==GGML_TYPE_Q4_0 && router_input->src[0]->type==GGML_TYPE_Q4_0 &&
                   cur->ne[0]==2048 && ggml_are_same_shape(cur,router_input) &&
                   (cur->ne[1]==1 || (cur->ne[1]==4 && getenv("PHONE_HC_SCATTER"))) && !getenv("PHONE_HC_BAND")){
                    ggml_tensor *sources[]={cur->src[0],cur->src[1],cur->src[2],router_input->src[0],router_input->src[1],router_input->src[2]};
                    auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                        for(int bank=0;bank<2;++bank){
                            auto *w=dst->src[bank*3];const float *lo=(const float*)dst->src[bank*3+1]->data;
                            const float *x=(const float*)dst->src[bank*3+2]->data;float weights[256];
                            for(int t=0;t<dst->ne[1];++t)for(int i=ith;i<2048;i+=nth){
                                float total=0;
                                for(int c=0;c<4;++c){
                                    int ch=c*2048+i;ggml_get_type_traits(w->type)->to_float((const char*)w->data+ch*w->nb[1],weights,256);
                                    float dot=std::inner_product(weights,weights+256,lo+t*256,0.f);
                                    total+=x[t*8192+ch]/(1.f+std::exp(-dot));
                                }
                                ((float*)dst->data)[(bank*dst->ne[1]+t)*2048+i]=total*.25f;
                            }
                        }
                    };
                    auto *pair=ggml_custom_4d(ctx0,GGML_TYPE_F32,2048,cur->ne[1],2,1,sources,6,cpu,4,nullptr);
                    pair->op_params[GGML_MAX_OP_PARAMS/4-1]=0x48555050;
                    cur=ggml_view_2d(ctx0,pair,2048,pair->ne[1],pair->nb[1],0);ffn_mix.cur=cur;
                    router_input=ggml_view_2d(ctx0,pair,2048,pair->ne[1],pair->nb[1],pair->nb[2]);
                }
                const bool use_adapter=flash_pipe && getenv("PHONE_RANK8_FORECAST");
                auto * predicted = build_lora_mm(flash_pipe && !use_adapter ? flash_preview::forecast_weight(dest_layer,dest.ffn_gate_inp) : dest.ffn_gate_inp,router_input);
                auto pair_router_logits=[&](){
                const auto positions=cur->ne[1];
                const bool scalar_pair = getenv("PHONE_NATIVE_SCALAR_PAIR") != nullptr;
                const bool four_pair = !scalar_pair || getenv("PHONE_NATIVE_ROUTER_PAIR");
                if(((positions==4 && four_pair) || (positions==1 && scalar_pair)) && loras->empty() && ggml_is_contiguous(cur) &&
                   router_input->ne[1]==positions && ggml_is_contiguous(router_input)){
                    auto *actual=build_lora_mm(model.layers[il].ffn_gate_inp,cur);
                    auto *a=actual->src[0],*b=predicted->src[0];
                    if(actual->op==GGML_OP_MUL_MAT && predicted->op==GGML_OP_MUL_MAT &&
                       actual->src[1]==cur && predicted->src[1]==router_input && !actual->src[2] && !predicted->src[2] &&
                       (a->type==GGML_TYPE_BF16 || a->type==GGML_TYPE_F16 || a->type==GGML_TYPE_F32) &&
                       (b->type==GGML_TYPE_BF16 || b->type==GGML_TYPE_F16 || b->type==GGML_TYPE_F32) &&
                       (positions==4 || (a->type==GGML_TYPE_BF16 && b->type==GGML_TYPE_BF16)) &&
                       ggml_are_same_shape(a,b) && a->ne[0]==2048 && a->ne[1]==256 && ggml_is_contiguous(a) && ggml_is_contiguous(b)){
                        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                            float w[2048];
                            for(int i=ith;i<512;i+=nth){
                                int bank=i/256,row=i%256;auto *weight=dst->src[bank],*act=dst->src[2+bank];
                                auto *bytes=(const char *)weight->data+row*weight->nb[1];
                                if(weight->type==GGML_TYPE_F32)memcpy(w,bytes,sizeof(w));
                                else ggml_get_type_traits(weight->type)->to_float(bytes,w,2048);
                                for(int t=0;t<dst->ne[1];++t){
                                    const auto *x=(const float *)((const char *)act->data+t*act->nb[1]);
                                    ((float *)dst->data)[(bank*dst->ne[1]+t)*256+row]=std::inner_product(w,w+2048,x,0.f);
                                }
                            }
                        };
                        ggml_tensor *inputs[]={a,b,cur,router_input};
                        auto *pair=ggml_custom_4d(ctx0,GGML_TYPE_F32,256,positions,2,1,inputs,4,cpu,1,nullptr);
                        pair->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425234;
                        paired_logits=ggml_view_2d(ctx0,pair,256,positions,pair->nb[1],0);
                        predicted=ggml_view_2d(ctx0,pair,256,positions,pair->nb[1],pair->nb[2]);
                    }
                }
                };
                if(use_adapter && getenv("PHONE_TRAINED_ROUTER_PAIR"))pair_router_logits();
                if(use_adapter){
                    auto &adapter=flash_preview::adapter(dest_layer);
                    if(getenv("PHONE_ROUTER_TILE") && predicted->op==GGML_OP_MUL_MAT && predicted->src[0] &&
                       predicted->src[1]==router_input && !predicted->src[2] && (predicted->src[0]->type==GGML_TYPE_F32 || predicted->src[0]->type==GGML_TYPE_F16 || predicted->src[0]->type==GGML_TYPE_BF16) &&
                       router_input->type==GGML_TYPE_F32 && ggml_is_contiguous(predicted->src[0]) && ggml_is_contiguous(router_input) &&
                       dest.ffn_gate_inp->ne[0]==2048 && dest.ffn_gate_inp->ne[1]==256 && (router_input->ne[1]==1 || router_input->ne[1]==4)){
                        ggml_tensor *sources[]={predicted->src[0],router_input,adapter.a,adapter.b};
                        auto cpu=[](ggml_tensor *dst,int ith,int nth,void*){
                            const float *w=(const float*)dst->src[0]->data,*x=(const float*)dst->src[1]->data;
                            const float *a=(const float*)dst->src[2]->data,*b=(const float*)dst->src[3]->data;
                            for(int t=0;t<dst->ne[1];++t){
                                float h[8];for(int j=0;j<8;++j)h[j]=std::inner_product(x+2048*t,x+2048*(t+1),a+2048*j,0.f);
                                for(int r=ith;r<256;r+=nth){
                                    float tmp[2048];const float *row;
                                    if(dst->src[0]->type==GGML_TYPE_F32)row=w+2048*r;
                                    else{ggml_get_type_traits(dst->src[0]->type)->to_float((const char*)w+r*dst->src[0]->nb[1],tmp,2048);row=tmp;}
                                    ((float*)dst->data)[256*t+r]=std::inner_product(x+2048*t,x+2048*(t+1),row,0.f)+std::inner_product(h,h+8,b+8*r,0.f);
                                }
                            }
                        };
                        predicted=ggml_custom_4d(ctx0,GGML_TYPE_F32,256,router_input->ne[1],1,1,sources,4,cpu,1,nullptr);
                        predicted->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425274;
                    }else if(getenv("PHONE_FUSED_RANK8") && ggml_is_contiguous(router_input) && ggml_is_contiguous(predicted)){
                        ggml_tensor *sources[]={predicted,router_input,adapter.a,adapter.b};
                        predicted=ggml_custom_4d(ctx0,GGML_TYPE_F32,256,router_input->ne[1],1,1,sources,4,
                            [](ggml_tensor *,int,int,void *){GGML_ABORT("GPU forecast adapter required");},1,nullptr);
                        predicted->op_params[GGML_MAX_OP_PARAMS/4-1]=0x46524138;
                    }else{
                        auto *rank8=ggml_mul_mat(ctx0,adapter.a,router_input);
                        predicted=ggml_add(ctx0,predicted,ggml_mul_mat(ctx0,adapter.b,rank8));
                    }
                }
                if(getenv("PHONE_ROUTER_PAIR4") && !(use_adapter && getenv("PHONE_TRAINED_ROUTER_PAIR")))pair_router_logits();
                if(std::getenv("PHONE_EARLY_SIGNAL"))ggml_build_forward_expand(gf,predicted);
                extern ggml_tensor * phone_early_admission(ggml_context *,ggml_tensor *,ggml_tensor *,int,int);
                cur = phone_early_admission(ctx0,cur,predicted,dest_layer,il);
            }
        }

        if (flash && (!flash_pipe || il==0)) {
            auto *raw=build_lora_mm(model.layers[il].ffn_gate_inp,cur);
            const bool live_first=getenv("PHONE_LIVE_FIRST_MASK") && (raw->ne[1]==1 || raw->ne[1]==4);
            if(il==0 && flash_pipe && use_gpu_first_mask() &&
                (live_first || (raw->ne[1]==4 && flash_preview::layers()[0].history_start>=0))){
                auto *hist=flash_first_history();
                ggml_tensor *sources[]={raw,hist};
                paired_logits=ggml_custom_4d(ctx0,GGML_TYPE_F32,256,raw->ne[1],1,1,sources,2,
                    [](ggml_tensor *,int,int,void *){GGML_ABORT("first-layer GPU mask scheduled on CPU");},1,nullptr);
                paired_logits->op_params[GGML_MAX_OP_PARAMS/4-1]=0x464d534b;
            }else paired_logits=flash_preview::masked(ctx0,il,raw,forecast,early);
            if(!flash_pipe && il+1<n_layer) {
                const auto &next=model.layers[il+1];
                early=build_hc_mix(res_hc,next.hc_ffn_norm,next.hc_ffn_down,next.hc_ffn_up,nullptr,next.hc_ffn_down_inject,il+1).cur;
                forecast=build_lora_mm(next.ffn_gate_inp,early);
            }
        }
        cur = build_layer_ffn(cur, il,paired_logits);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il,il+1==n_layer?model.hc_head_norm:
                hparams.is_ple(il+1)?nullptr:model.layers[il+1].hc_attn_norm);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids) || (retain_prompt_routes && crop_before_nextn(inp_out_ids))) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // The checkpoint's pre_fc_norm_hidden spans all hyperconnection streams.
    auto *gamma=ggml_reshape_1d(ctx0,layer.nextn.hnorm,n_embd*hc);
    auto *normalized=build_norm(ggml_reshape_2d(ctx0,h,n_embd*hc,n_tokens),gamma,nullptr,LLM_NORM_RMS,il);
    auto *h_norm=ggml_reshape_3d(ctx0,normalized,n_embd,hc,n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0)); // [n_embd, hc, n_tokens]
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if(std::getenv("PHONE_RECURSIVE_DEVICE") && h_nextn_src){
        // The source owns n_batch+1 rows. The last is the zero seed and the preceding
        // row is unused by the short prompts and verification blocks in this runner.
        // Its previous value is consumed by this graph before the new residual is ready.
        auto *dst=ggml_view_1d(ctx0,h_nextn_src,n_embd*hc,(h_nextn_src->ne[1]-2)*h_nextn_src->nb[1]);
        auto *last=ggml_view_1d(ctx0,flat_out,n_embd*hc,(flat_out->ne[1]-1)*flat_out->nb[1]);
        ggml_build_forward_expand(gf,ggml_cpy(ctx0,last,dst));
    }

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if(const char * configured=std::getenv("PHONE_DRAFT_VOCAB")) {
        const int64_t n=model.output->ne[1];
        const int64_t k=std::atoi(configured);
        GGML_ASSERT(k>=16384 && k<n);
        auto * prefix=ggml_view_2d(ctx0,model.output,model.output->ne[0],k,model.output->nb[1],0);
        auto * shortlisted=build_lora_mm(prefix,cur);
        // Only the draft uses this shortlist. The target still verifies against its full output vocabulary.
        auto * tail=ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,n-k,shortlisted->ne[1]);
        cur=ggml_concat(ctx0,shortlisted,ggml_fill(ctx0,tail,-1e30f),0);
    } else {
        cur = build_lora_mm(model.output, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    auto * joined_wqkv = model.layers[il].wqkv_z;
    if (!joined_wqkv && (ubatch.n_tokens<=5 || (ubatch.n_tokens==8 && getenv("PHONE_STATE_EIGHT"))) && loras->empty()) {
        auto it = model.phone_joined.find(model.layers[il].wqkv);
        if (it != model.phone_joined.end()) joined_wqkv = it->second;
    }
    ggml_tensor *split_qkvz=nullptr;
    if(!joined_wqkv && getenv("PHONE_SPLIT_QKVZ") && (!getenv("PHONE_QKV_NATIVE") || ubatch.n_tokens==1) && (!getenv("PHONE_QKV_DUAL") || ubatch.n_tokens==4) && ubatch.n_tokens<=5 && loras->empty()){
        auto *a=build_lora_mm(model.layers[il].wqkv,input),*b=build_lora_mm(model.layers[il].wqkv_gate,input);
        auto *wa=a->src[0],*wb=b->src[0];
        if(a->op==GGML_OP_MUL_MAT && b->op==GGML_OP_MUL_MAT && a->src[1]==input && b->src[1]==input &&
           !a->src[2] && !b->src[2] && wa->type==GGML_TYPE_Q4_0 && wb->type==GGML_TYPE_Q4_0 &&
           ggml_is_contiguous(wa) && ggml_is_contiguous(wb) && ggml_is_contiguous(input) &&
           wa->ne[0]==wb->ne[0] && input->type==GGML_TYPE_F32 && wa->ne[1]%16==0 && wb->ne[1]%16==0){
            auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                auto *a=dst->src[0],*b=dst->src[1],*x=dst->src[2];
                std::vector<float> row(a->ne[0]);
                for(int r=ith;r<dst->ne[0];r+=nth){
                    auto *w=r<a->ne[1]?a:b;int j=r<a->ne[1]?r:r-a->ne[1];
                    ggml_get_type_traits(w->type)->to_float((const char *)w->data+j*w->nb[1],row.data(),w->ne[0]);
                    for(int t=0;t<dst->ne[1];++t){float sum=0;
                        for(int k=0;k<w->ne[0];++k)sum+=row[k]*((const float *)x->data)[t*x->ne[0]+k];
                        int offset=dst->op_params[8]?(r<a->ne[1]?t*a->ne[1]+j:dst->ne[1]*a->ne[1]+t*b->ne[1]+j):t*dst->ne[0]+r;
                        ((float *)dst->data)[offset]=sum;
                    }
                }
            };
            ggml_tensor *inputs[]={wa,wb,input};
            split_qkvz=ggml_custom_4d(ctx0,GGML_TYPE_F32,wa->ne[1]+wb->ne[1],ubatch.n_tokens,1,1,inputs,3,cpu,1,nullptr);
            split_qkvz->op_params[8]=getenv("PHONE_QKV_DUAL") && atoi(getenv("PHONE_QKV_DUAL"))>=4;
            split_qkvz->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425a50;
        }
    }
    if (joined_wqkv || split_qkvz) {
        if (il == 0 && joined_wqkv != model.layers[il].wqkv_z) { static bool seen=false; if (!seen) { seen=true; printf("joined_wqkv_active=1\n"); } }
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = split_qkvz?split_qkvz:build_lora_mm(joined_wqkv, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        const bool major=split_qkvz && split_qkvz->op_params[8];
        const size_t q_stride=major?ggml_row_size(qkvz->type,n_qkv):qkvz->nb[1];
        const size_t z_stride=major?ggml_row_size(qkvz->type,n_z):qkvz->nb[1];
        ggml_tensor * qkv_mixed=ggml_view_3d(ctx0,qkvz,n_qkv,n_seq_tokens,n_seqs,q_stride,q_stride*n_seq_tokens,0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);
        const size_t z_offset=ggml_row_size(qkvz->type,n_qkv)*(major?ubatch.n_tokens:1);
        ggml_tensor * z=ggml_view_2d(ctx0,qkvz,n_z,n_seq_tokens*n_seqs,z_stride,z_offset);
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    if(std::getenv("PHONE_STATE_GATE") && (ubatch.n_tokens<=5 || (ubatch.n_tokens==8 && getenv("PHONE_STATE_EIGHT"))) && input->type==GGML_TYPE_F32 &&
       gate->type==GGML_TYPE_F32 && weights->type==GGML_TYPE_F32 && input->ne[0]==128 &&
       ggml_nelements(weights)==128 && ggml_are_same_shape(input,gate) && input->ne[3]==1 &&
       input->nb[0]==4 && gate->nb[0]==4 && ggml_is_contiguous(weights)){
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            auto *x=dst->src[0],*g=dst->src[1],*w=dst->src[2];
            float eps;memcpy(&eps,dst->op_params+8,4);
            for(int t=0;t<dst->ne[2];++t)for(int h=ith;h<dst->ne[1];h+=nth){
                auto *v=(float *)((char *)x->data+h*x->nb[1]+t*x->nb[2]);
                auto *z=(float *)((char *)g->data+h*g->nb[1]+t*g->nb[2]);
                auto *out=(float *)((char *)dst->data+h*dst->nb[1]+t*dst->nb[2]);
                float sum=0;for(int j=0;j<128;++j)sum+=v[j]*v[j];
                float inv=1.0f/std::sqrt(sum/128+eps);
                for(int j=0;j<128;++j)out[j]=((v[j]*inv)*((float *)w->data)[j])/(1+std::exp(-z[j]));
            }
        };
        ggml_tensor *args[]={input,gate,weights};
        auto *out=ggml_custom_4d(ctx0,GGML_TYPE_F32,128,input->ne[1],input->ne[2],1,args,3,cpu,GGML_N_TASKS_MAX,nullptr);
        memcpy(out->op_params+8,&hparams.f_norm_rms_eps,4);
        out->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]=0x51425347;
        return out;
    }
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

#include "qwen4-history.inc"
static int phone_history_logical_end(const llama_ubatch &batch){
    const char *shift=getenv("PHONE_HISTORY_OFFSET");
    return batch.pos[batch.n_tokens-1]+1+(shift?atoi(shift):0);
}
static bool phone_use_rba(const llama_ubatch &batch){
    return getenv("PHONE_PAPER_RBA") && getenv("PHONE_GENERATING_RBA") && flash_history::pools &&
           batch.pos && batch.n_tokens==1 && phone_history_logical_end(batch)>2048;
}
static bool phone_use_batch_rba(const llama_ubatch &batch){
    return getenv("PHONE_PAPER_RBA") && getenv("PHONE_GENERATING_RBA") &&
           (getenv("PHONE_BATCH_RBA") || getenv("MILLIE_MAC_MTP_BATCH_RBA_ACTIVE")) && flash_history::pools &&
           batch.pos && batch.n_tokens>1 && batch.n_tokens<=5 &&
           phone_history_logical_end(batch)>2048;
}
static int phone_absolute_kv(const llama_ubatch &batch){
    if(!getenv("PHONE_HISTORY_EXACT") || !batch.pos || !flash_history::pools)return 0;
    const int end=phone_history_logical_end(batch);
    // Graph reservation uses placeholder positions before the live tail is evaluated.
    if (end<=4*flash_history::pools) return 0;
    return (end+255)/256*256;
}
static int phone_absolute_pools(const llama_ubatch &batch){
    if(!getenv("PHONE_HISTORY_EXACT") || !batch.pos || !flash_history::pools)return 0;
    const int end=phone_history_logical_end(batch);
    if (end<=4*flash_history::pools) return 0;
    return std::max(64,((end/4+1+63)/64)*64);
}
// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
        if(const char *shift=getenv("PHONE_HISTORY_OFFSET")){
            auto *positions=(int32_t *)new_pool_pos->data;
            for(int i=0;i<4*new_pool_rep->ne[0];++i)positions[i]+=atoi(shift);
        }
        if(visible_mask){
            const int *members=(const int *)pool_idxs->data,*tail=(const int *)tail_idxs->data;
            const auto *visibility=(const ggml_fp16_t *)pool_mask->data;
            auto fill=[&](auto &out,auto drop){
                using T=typename std::decay_t<decltype(out)>::value_type;
                out.assign(size_t(n_kv)*ubatch->n_tokens,drop);
                for(uint32_t t=0;t<ubatch->n_tokens;++t){
                    T *row=out.data()+size_t(t)*n_kv;
                    for(int p=0;p<pool_cells->ne[0];++p){
                        if(visibility[t*pool_cells->ne[0]+p]!=0)continue;
                        for(uint32_t j=0;j<kpool;++j){
                            const uint32_t cell=members[p*kpool+j];if(cell<n_kv)row[cell]=0;
                        }
                    }
                    for(uint32_t j=0;j<kpool-1;++j){
                        const uint32_t cell=tail[t*(kpool-1)+j];if(cell<n_kv)row[cell]=0;
                    }
                }
                ggml_backend_tensor_set(visible_mask,out.data(),0,out.size()*sizeof(T));
            };
            if(visible_mask->type==GGML_TYPE_F16)fill(visible_f16,ggml_fp32_to_fp16(-INFINITY));
            else fill(visible_f32,-INFINITY);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= archived_pools == flash_history::pools && paper_rba==phone_use_rba(params.ubatch);
        res &= batch_rba==phone_use_batch_rba(params.ubatch);
        res &= absolute_kv==phone_absolute_kv(params.ubatch) && absolute_pools==phone_absolute_pools(params.ubatch);
        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();

        return res;
    }

    int absolute_kv=0,absolute_pools=0;
    int archived_pools=flash_history::pools;
    ggml_tensor *top_history=nullptr;
    bool ordered_history=false,paper_rba=false;
    bool batch_rba=false;
    ggml_tensor *archive_mask=nullptr;
    ggml_tensor *sparse_rows=nullptr;
    ggml_tensor *visible_mask=nullptr;
    ggml_context_ptr mask_scratch_ctx;
    ggml_backend_buffer_ptr mask_scratch_buffer;
    std::vector<ggml_fp16_t> visible_f16;
    std::vector<float> visible_f32;
    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->paper_rba=phone_use_rba(ubatch);
    inp->batch_rba=phone_use_batch_rba(ubatch);
    inp->absolute_kv=phone_absolute_kv(ubatch);inp->absolute_pools=phone_absolute_pools(ubatch);
    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->n_kv = mctx_idx->get_n_kv();
    const bool all_visible = !flash_history::pools && getenv("PHONE_VISIBLE_QSA") &&
            n_pool <= hparams.indexer_top_k / kpool &&
            (n_tokens <= (getenv("PHONE_PREFILL_EIGHT") ? 8 : 5) || getenv("PHONE_WIDE_VISIBLE_QSA"));

    // The dense mask is assembled on the host. Its intermediate arrays have no graph
    // consumers, so the graph allocator cannot determine their overlapping lifetimes.
    auto * pool_ctx = ctx0;
    if (all_visible) {
        inp->mask_scratch_ctx.reset(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
        GGML_ASSERT(inp->mask_scratch_ctx);
        pool_ctx = inp->mask_scratch_ctx.get();
    }
    inp->pool_cells = ggml_new_tensor_1d(pool_ctx, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(pool_ctx, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask  = ggml_new_tensor_2d(pool_ctx, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(pool_ctx, GGML_TYPE_I32, kpool - 1, n_tokens);
    if (all_visible) {
        inp->mask_scratch_buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(pool_ctx, ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(inp->mask_scratch_buffer);
        inp->visible_mask = ggml_new_tensor_2d(ctx0, cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, inp->n_kv, n_tokens);
        ggml_set_input(inp->visible_mask);
        ggml_build_forward_expand(gf, inp->visible_mask);
    } else {
        for (auto * input : {inp->pool_cells, inp->pool_idxs, inp->pool_mask, inp->tail_idxs}) {
            ggml_set_input(input);
            ggml_build_forward_expand(gf, input);
        }
    }
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
static ggml_tensor *flash_chronological_ids(ggml_context *ctx,ggml_tensor *selected){
    GGML_ASSERT(selected->ne[0]<=512 && ggml_is_contiguous(selected));
    ggml_tensor *input[]={selected};
    auto cpu=[](ggml_tensor *dst,int ith,int nth,void*){
        const size_t n=dst->ne[0];
        for(int row=ith;row<dst->ne[1];row+=nth){
            auto *out=(int*)dst->data+n*row;
            std::copy_n((const int*)dst->src[0]->data+n*row,n,out);
            std::sort(out,out+n);
        }
    };
    auto *ordered=ggml_custom_4d(ctx,GGML_TYPE_I32,selected->ne[0],selected->ne[1],1,1,input,1,cpu,GGML_N_TASKS_MAX,nullptr);
    ordered->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51485352;
    return ordered;
}
static ggml_tensor *flash_top_blocks(ggml_context *ctx0,ggml_tensor *all,int keep,bool ordered,bool tiled){
    const auto n_tokens=all->ne[1];
    const int tile=all->ne[0]>=131072?16384:4096;
    auto pick=[&](ggml_tensor *x){
        auto *chosen=ggml_top_k(ctx0,x,keep);
        chosen->op_params[0]=ordered;
        return chosen;
    };
    if(tiled && all->ne[0]>=2*tile && keep<=512){
        // Any global winner is among the best K in its own contiguous tile.
        // Column order within equal scores is preserved at both selections.
        const int tiles=(all->ne[0]+tile-1)/tile;
        const int pad=tiles*tile-all->ne[0];
        if(pad){
            auto *padding=ggml_fill(ctx0,ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,pad,n_tokens),-INFINITY);
            all=ggml_concat(ctx0,all,padding,0);
        }
        auto *columns=ggml_reshape_2d(ctx0,all,tile,tiles*n_tokens);
        // Metal radix selection emits candidates in SIMD lane order except
        // at a clipped tie. Restore ID order before the global tie break.
        auto *local=pick(columns);
        if(!ordered)local=flash_chronological_ids(ctx0,local);
        auto *scores=ggml_get_rows(ctx0,ggml_reshape_3d(ctx0,columns,1,tile,tiles*n_tokens),local);
        auto *winner=pick(ggml_reshape_2d(ctx0,scores,tiles*keep,n_tokens));
        ggml_tensor *sources[]={winner,local};
        auto cpu=[](ggml_tensor *out,int ith,int nth,void*){
            const int k=out->ne[0],blocks=out->src[1]->ne[1]/out->ne[1];
            for(int j=ith;j<ggml_nelements(out);j+=nth){
                const int i=((const int*)out->src[0]->data)[j];
                ((int*)out->data)[j]=(i/k)*out->op_params[8]+((const int*)out->src[1]->data)[(j/k)*blocks*k+i];
            }
        };
        auto *result=ggml_custom_4d(ctx0,GGML_TYPE_I32,keep,n_tokens,1,1,sources,2,cpu,GGML_N_TASKS_MAX,nullptr);
        result->op_params[8]=tile;
        result->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51544b49;
        return result;
    }
    return pick(all);
}

// Split the long archive graph so the score and gather buffers can be reused
// between query groups. Decode and short verification keep their existing graph.
static int flash_archive_prefill_chunk(int64_t tokens, int width) {
    return tokens > width && getenv("PHONE_WIDE_ARCHIVE_PREFILL") ? width : 0;
}

// Merge query-chunk slices in an incremental binary carry tree so wide archive /
// layerArchive prefill executes O(S log2 S) concat bytes instead of quadratic O(S^2)
// copies while keeping <= 1x output tensor live in the graph allocator at every step.
struct phone_concat_tree {
    ggml_tensor * levels[20] = {};
    int dim = 1;
    explicit phone_concat_tree(int d = 1) : dim(d) {}
    void push(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * slice) {
        ggml_tensor * cur = slice;
        for (int lv = 0; lv < 20; ++lv) {
            if (!levels[lv]) {
                levels[lv] = cur;
                return;
            }
            cur = ggml_concat(ctx, levels[lv], cur, dim);
            if (gf) ggml_build_forward_expand(gf, cur);
            levels[lv] = nullptr;
        }
    }
    ggml_tensor * finish(ggml_context * ctx, ggml_cgraph * gf = nullptr) {
        ggml_tensor * acc = nullptr;
        for (int lv = 0; lv < 20; ++lv) {
            if (!levels[lv]) continue;
            acc = acc ? ggml_concat(ctx, levels[lv], acc, dim) : levels[lv];
            if (gf && acc != levels[lv]) ggml_build_forward_expand(gf, acc);
            levels[lv] = nullptr;
        }
        return acc;
    }
};

static ggml_tensor *flash_archive_scores(ggml_context *ctx,ggml_tensor *q,ggml_tensor *index,
        ggml_tensor *weights,ggml_tensor *mask,ggml_tensor *plan=nullptr,ggml_tensor *live=nullptr,
        int64_t max_plan_cols=0){
    if(index->type!=GGML_TYPE_I8)return ggml_lightning_indexer(ctx,q,index,weights,mask);
    const bool appendLive=!plan && live;
    ggml_tensor *inputs[]={q,index,appendLive?live:plan,appendLive?nullptr:live};
    auto metal=[](ggml_tensor*,int,int,void*){GGML_ABORT("packed archive index requires Metal");};
    const int64_t plan_cols=max_plan_cols>0?max_plan_cols:(flash_history::rba_capacity_blocks()+1);
    const int64_t columns=plan?plan_cols:index->ne[2]+(appendLive?live->ne[0]:0);
    auto *score=ggml_custom_4d(ctx,GGML_TYPE_F32,columns,q->ne[2],1,1,inputs,plan?4:appendLive?3:2,metal,1,nullptr);
    score->op_params[8]=appendLive;
    score->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424938;
    return score;
}
static ggml_tensor *flash_live_scores(ggml_context *ctx,ggml_tensor *q,ggml_tensor *keys,ggml_tensor *weights,ggml_tensor *mask){
    if(!getenv("PHONE_PACK_LIVE_SELECTOR"))return ggml_lightning_indexer(ctx,q,keys,weights,mask);
    auto metal=[](ggml_tensor*,int,int,void*){GGML_ABORT("live packed selector requires Metal");};
    ggml_tensor *input[]={keys};
    auto *packed=ggml_custom_4d(ctx,GGML_TYPE_I8,132,1,keys->ne[2],1,input,1,metal,1,nullptr);
    packed->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424950;
    auto *scores=flash_archive_scores(ctx,q,packed,weights,nullptr);
    return ggml_add(ctx,scores,ggml_cast(ctx,mask,GGML_TYPE_F32));
}
void llama_model_qwen4exp::graph::begin_rba(const llama_memory_hybrid_idx_context *memory,
        llm_graph_input_kpool *input,ggml_tensor *entry,ggml_tensor *position,int il){
    if(!input->paper_rba && !input->batch_rba)return;
    const int queries=input->batch_rba?int(n_tokens):1;
    const auto &dest=model.layers[il];
    auto *mixed=build_hc_mix(entry,dest.hc_attn_norm,dest.hc_attn_down,dest.hc_attn_up,
                            nullptr,dest.hc_attn_down_inject,il).cur;
    auto *q=build_lora_mm(dest.index_q_proj,mixed);
    q=ggml_reshape_3d(ctx0,q,hparams.indexer_head_size,hparams.indexer_n_head,queries);
    q=build_rope(build_norm(q,dest.index_q_norm,nullptr,LLM_NORM_RMS,il),position,il);
    auto *weights=ggml_fill(ctx0,ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,hparams.indexer_n_head,queries),
                            1.f/sqrtf(float(hparams.indexer_head_size)));
    auto &hist=flash_history::layers.at(il);
    if(!input->archive_mask)
        input->archive_mask=ggml_fill(ctx0,ggml_new_tensor_2d(ctx0,GGML_TYPE_F16,flash_history::pools,1),0);
    auto *arch=ggml_view_3d(ctx0,hist.pooled,hist.pooled->ne[0],1,flash_history::pools,hist.pooled->nb[1],hist.pooled->nb[2],0);
    auto *arch_score=flash_archive_scores(ctx0,q,arch,weights,input->archive_mask);
    ggml_set_name(arch_score,"flash_archive_index");
    auto *live=memory->get_kpool_access(ctx0,il,128).gather_pooled(input->pool_cells);
    live=ggml_reshape_3d(ctx0,live,128,1,input->pool_cells->ne[0]);
    auto *live_score=flash_live_scores(ctx0,q,live,weights,input->pool_mask);
    auto *all=ggml_concat(ctx0,arch_score,live_score,0);
    if(input->batch_rba){
        auto *unbiased=flash_top_blocks(ctx0,all,512,true,true);
        ggml_tensor *sums=nullptr;
        if(getenv("MILLIE_MTP_BATCH_RBA_GPU_MOMENTS")){
            auto metal=[](ggml_tensor*,int,int,void*){GGML_ABORT("Metal RBA moments required");};
            const int64_t tiles=(all->ne[0]+1023)/1024;
            ggml_tensor *args[]={all,position};
            auto *moments=ggml_custom_4d(ctx0,GGML_TYPE_F32,tiles,2,queries,1,args,2,metal,1,nullptr);
            moments->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424d4d;
            sums=ggml_reshape_2d(ctx0,ggml_sum_rows(ctx0,moments),2,queries);
        }
        const int plan_width=flash_history::rba_capacity_blocks()+3;
        ggml_tensor *sources[]={all,position,unbiased,sums};
        auto *plan=ggml_custom_4d(ctx0,GGML_TYPE_I32,plan_width,queries,1,1,sources,sums?4:3,flash_history::rba_batch_admit,1,&hist);
        // Run the host admission inside the metal archive pipeline so
        // inter-layer expert forecasts stay in the same scheduled graph.
        plan->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424134;
        ggml_set_name(plan,"mtp_rba_provisional_admissions");
        rba_admission[il]=plan;
        ggml_build_forward_expand(gf,plan);
        return;
    }
    ggml_tensor *nominations=nullptr;
    if(getenv("PHONE_RBA_GPU_ADMIT")){
        auto metal=[](ggml_tensor*,int,int,void*){GGML_ABORT("Metal RBA admission required");};
        ggml_tensor *moment_args[]={all,position};
        const int tiles=(all->ne[0]+1023)/1024;
        auto *moments=ggml_custom_4d(ctx0,GGML_TYPE_F32,tiles,2,1,1,moment_args,2,metal,1,nullptr);
        moments->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424d4d;
        auto *sums=ggml_sum_rows(ctx0,moments);
        ggml_tensor *bias_args[]={all,sums,flash_history::rba_mask(hist),position};
        auto *adjusted=ggml_custom_4d(ctx0,GGML_TYPE_F32,all->ne[0],1,1,1,bias_args,4,metal,1,nullptr);
        const float rba_bias=flash_history::rba_bias_sigma();
        memcpy(&adjusted->op_params[0],&rba_bias,sizeof(float));
        adjusted->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424253;
        nominations=flash_top_blocks(ctx0,adjusted,512,true,getenv("PHONE_RBA_TILE_ADMIT")!=nullptr);
    }
    ggml_tensor *args[]={all,position,nominations};
    const int result_size=getenv("PHONE_RBA_CANDIDATES")?(flash_history::rba_capacity_blocks()+3):1;
    auto *admit=ggml_custom_4d(ctx0,GGML_TYPE_I32,result_size,1,1,1,args,nominations?3:2,flash_history::rba_admit,1,&hist);
    admit->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424131;
    rba_admission[il]=admit;
    ggml_build_forward_expand(gf,admit);
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    auto *raw_store=mctx_idx->cpy_k(ctx0,packed,inp_kpool->k_idxs,il);
    auto *target=raw_store->view_src;
    if((getenv("PHONE_HISTORY_TARGET") || getenv("PHONE_HISTORY_WINDOW")) && il>=0 && il<40)flash_history::layers[il].idx=target;
    const char *mode=getenv("PHONE_POOL_WRITE");
    if(mode && raw_store->op==GGML_OP_SET_ROWS && target && idx_dim==128 && target->ne[0]==256 &&
       (target->type==GGML_TYPE_F16 || target->type==GGML_TYPE_F32) && target->nb[0]==ggml_type_size(target->type) &&
       k_raw->type==GGML_TYPE_F32 && k_raw->nb[0]==4 && (n_tokens==1 || n_tokens==4) &&
       inp_kpool->k_idxs->type==GGML_TYPE_I64 && ggml_is_contiguous(inp_kpool->k_idxs)){
        auto *weight=k_raw->src[0],*x=k_raw->src[1];
        const bool native=((atoi(mode)==3 && n_tokens==4) || atoi(mode)==4) && target->type==GGML_TYPE_F16 && weight && weight->type==GGML_TYPE_F32;
        const bool project=(native || atoi(mode)==2) && k_raw->op==GGML_OP_MUL_MAT && weight && x && !k_raw->src[2] &&
            (weight->type==GGML_TYPE_F32 || weight->type==GGML_TYPE_F16 || weight->type==GGML_TYPE_BF16) &&
            weight->ne[0]==2048 && weight->ne[1]==128 && ggml_is_contiguous(weight) && x->type==GGML_TYPE_F32 &&
            x->nb[0]==4 && x->nb[1]%16==0 && x->ne[1]==n_tokens;
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void*){
            const auto *ids=(const int64_t*)dst->src[2]->data;const auto *src=dst->src[1];bool proj=dst->src[3]!=nullptr;
            for(int t=0;t<dst->src[2]->ne[0];++t){
                const auto *v=(const float*)((const char*)src->data+t*src->nb[1]);auto *base=(char*)dst->data+ids[t]*dst->nb[1];
                for(int c=ith;c<128;c+=nth){
                    float val=v[c];
                    if(proj){
                        const auto *w=dst->src[3];const auto *raw=(const char*)w->data+c*w->nb[1];const float *row;float tmp[2048];
                        if(w->type==GGML_TYPE_F32)row=(const float*)raw;
                        else{ggml_get_type_traits(w->type)->to_float(raw,tmp,2048);row=tmp;}
                        val=std::inner_product(v,v+2048,row,0.f);
                    }
                    if(dst->type==GGML_TYPE_F32){((float*)base)[c]=val;((float*)base)[128+c]=0;}
                    else{((ggml_fp16_t*)base)[c]=ggml_fp32_to_fp16(val);((ggml_fp16_t*)base)[128+c]=0;}
                }
            }
        };
        if(project && native){
            auto it=model.phone_index_weights.find(weight);
            if(it!=model.phone_index_weights.end())weight=it->second;
        }
        ggml_tensor *args[]={project?x:k_raw,inp_kpool->k_idxs,project?weight:nullptr};
        raw_store=ggml_custom_inplace(ctx0,target,args,project?3:2,cpu,1,nullptr);
        raw_store->op_params[8]=project && native;
        raw_store->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425077;
    }
    ggml_build_forward_expand(gf,raw_store);

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    bool normalized_pool=false;
    if((getenv("PHONE_QSA_POOL") || getenv("PHONE_POOL_NORM")) && kpool==4 && idx_dim==128 &&
       (rows->src[0]->op==GGML_OP_GET_ROWS || rows->op==GGML_OP_GET_ROWS)){
        auto *gather=rows->op==GGML_OP_GET_ROWS?rows:rows->src[0];
        auto *state=gather->src[0],*ids=gather->src[1];
        if((state->type==GGML_TYPE_F32 || state->type==GGML_TYPE_F16) && state->ne[0]==128 &&
           state->nb[0]==ggml_type_size(state->type) && ids->type==GGML_TYPE_I32 && ggml_is_contiguous(ids)){
            auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                auto *s=dst->src[0];const int *ix=(const int *)dst->src[1]->data;
                for(int row=ith;row<dst->ne[1];row+=nth){float norm=0;auto *out=(float *)dst->data+128*row;
                for(int j=0;j<128;++j){
                    float v=0;
                    for(int i=0;i<4;++i){
                        const char *p=(const char *)s->data+ix[4*row+i]*s->nb[1];
                        v+=s->type==GGML_TYPE_F32?((const float *)p)[j]:ggml_fp16_to_fp32(((const ggml_fp16_t *)p)[j]);
                    }
                    out[j]=v*0.25f;norm+=out[j]*out[j];
                }
                if(dst->src[2]){
                    float eps;memcpy(&eps,dst->op_params+8,4);
                    const auto *weight=(const float *)dst->src[2]->data;
                    const float scale=1.f/std::sqrt(norm/128+eps);
                    for(int j=0;j<128;++j)out[j]=(out[j]*scale)*weight[j];
                }
                }
            };
            auto *norm=model.layers[il].index_k_norm;
            normalized_pool=getenv("PHONE_POOL_NORM") && norm && norm->type==GGML_TYPE_F32 &&
                ggml_nelements(norm)==128 && ggml_is_contiguous(norm);
            ggml_tensor *args[]={state,ids,normalized_pool?norm:nullptr};
            pooled_new=ggml_custom_4d(ctx0,GGML_TYPE_F32,128,n_new,1,1,args,normalized_pool?3:2,cpu,1,nullptr);
            memcpy(pooled_new->op_params+8,&hparams.f_norm_rms_eps,4);
            pooled_new->op_params[GGML_MAX_OP_PARAMS/4-1]=0x5142504b;
        }
    }
    if(!normalized_pool)pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    auto *pool_norm=pooled_new;
    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    auto *pool_rot=pooled_new;
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    auto *scatter=kpool_cache.scatter_pooled(pooled_new,inp_kpool->new_pool_rep);
    if(getenv("PHONE_POOL_CACHE") && normalized_pool && pool_norm->op==GGML_OP_CUSTOM &&
       pool_norm->op_params[GGML_MAX_OP_PARAMS/4-1]==0x5142504b && pool_rot->op==GGML_OP_ROPE &&
       n_new>0 && (n_tokens==1 || n_tokens==4) && scatter->op==GGML_OP_SET_ROWS &&
       scatter->src[2]->type==GGML_TYPE_F16 && scatter->src[2]->nb[0]==2 && scatter->src[2]->nb[1]%8==0 &&
       pool_norm->src[0]->type==GGML_TYPE_F16 && pool_norm->src[0]->nb[1]%8==0 &&
       inp_kpool->new_pool_rep->type==GGML_TYPE_I64 && ggml_is_contiguous(inp_kpool->new_pool_rep)){
        const int mode=pool_rot->op_params[2],dims=pool_rot->op_params[1],off=pool_rot->op_params[15];
        if((mode==GGML_ROPE_TYPE_NEOX || mode==GGML_ROPE_TYPE_MROPE || mode==GGML_ROPE_TYPE_IMROPE) &&
           off>=0 && dims>0 && off+dims<=128 && off%4==0 && dims%8==0){
            if(!pool_rope_pattern || pool_rope_pattern->src[1]!=pool_rot->src[1] ||
               pool_rope_pattern->src[2]!=pool_rot->src[2] || pool_rope_pattern->ne[2]!=n_new ||
               memcmp(pool_rope_pattern->op_params,pool_rot->op_params,16*sizeof(int32_t))){
                auto *zero=ggml_fill(ctx0,ggml_new_tensor_1d(ctx0,GGML_TYPE_F32,128),0.f);
                auto *one=ggml_fill(ctx0,ggml_new_tensor_1d(ctx0,GGML_TYPE_F32,dims/2),1.f);
                auto *basis=ggml_set_1d(ctx0,zero,one,off*sizeof(float));
                basis=ggml_view_3d(ctx0,basis,128,1,n_new,0,0,0);
                pool_rope_coeff=build_rope(basis,inp_kpool->new_pool_pos,il);
                pool_rope_pattern=pool_rot;
            }
            ggml_tensor *args[]={pool_norm->src[0],pool_norm->src[1],pool_norm->src[2],pool_rope_coeff,inp_kpool->new_pool_rep};
            auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                const auto *raw=dst->src[1];const int *ids=(const int *)dst->src[2]->data;
                const float *gamma=(const float *)dst->src[3]->data,*angles=(const float *)dst->src[4]->data;
                const auto *reps=(const int64_t *)dst->src[5]->data;float eps;memcpy(&eps,dst->op_params+8,4);
                int off=dst->op_params[9],dims=dst->op_params[10];
                for(int t=ith;t<dst->src[5]->ne[0];t+=nth){
                    float y[128],sq=0;
                    for(int c=0;c<128;++c){
                        float v=0;for(int j=0;j<4;++j){
                            const auto *r=(const ggml_fp16_t *)((const char *)raw->data+ids[4*t+j]*raw->nb[1]);
                            v+=ggml_fp16_to_fp32(r[c]);
                        }y[c]=v*.25f;sq+=y[c]*y[c];
                    }
                    float scale=1.f/sqrtf(sq/128.f+eps);
                    for(int c=0;c<128;++c)y[c]=(y[c]*scale)*gamma[c];
                    for(int c=off;c<off+dims/2;++c){
                        int k=c+dims/2;float a=y[c],b=y[k],cs=angles[128*t+c],sn=angles[128*t+k];
                        y[c]=a*cs-b*sn;y[k]=a*sn+b*cs;
                    }
                    auto *target=(ggml_fp16_t *)((char *)dst->data+reps[t]*dst->nb[1]);
                    for(int c=0;c<128;++c)target[c]=ggml_fp32_to_fp16(y[c]);
                }
            };
            scatter=ggml_custom_inplace(ctx0,scatter->src[2],args,5,cpu,GGML_N_TASKS_MAX,nullptr);
            scatter->op_params[8]=pool_norm->op_params[8];scatter->op_params[9]=off;scatter->op_params[10]=dims;
            scatter->op_params[GGML_MAX_OP_PARAMS/4-1]=0x50434348;
        }
    }
    ggml_build_forward_expand(gf,scatter);
    if(inp_kpool->visible_mask){
        return inp_kpool->visible_mask;
    }
    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = flash_live_scores(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    if(flash_history::pools){
        auto &hist=flash_history::layers.at(il);
        // All archive entries precede every live query. Share the same read-only
        // zero mask across query rows and all archive-attending layers.
        if(!inp_kpool->archive_mask){
            auto *zero=ggml_fill(ctx0,ggml_new_tensor_1d(ctx0,GGML_TYPE_F16,flash_history::pools),0);
            inp_kpool->archive_mask=ggml_view_2d(ctx0,zero,flash_history::pools,n_tokens,0,0);
        }
        auto *mask=inp_kpool->archive_mask;
        auto *index=ggml_view_3d(ctx0,hist.pooled,hist.pooled->ne[0],1,flash_history::pools,hist.pooled->nb[1],hist.pooled->nb[2],0);
        const int64_t max_rba_cols=std::max<int64_t>(512,
            std::min<int64_t>(flash_history::rba_capacity_blocks()+1,flash_history::pools+n_pool+1));
        if(inp_kpool->batch_rba && rba_admission[il] && index->type==GGML_TYPE_I8){
            auto fallback=[](ggml_tensor *,int,int,void *){GGML_ABORT("Metal speculative RBA ranking required");};
            auto *plans=rba_admission[il];
            auto *candidate_scores=flash_archive_scores(ctx0,q,index,weights,nullptr,plans,score,max_rba_cols);
            const bool tile_batch=!getenv("PHONE_RBA_NARROW_GPU") || max_rba_cols<12288;
            auto *indices=flash_top_blocks(ctx0,candidate_scores,512,true,tile_batch);
            ggml_tensor *inputs[]={plans,indices};
            auto *selected=ggml_custom_4d(ctx0,GGML_TYPE_I32,512,n_tokens,1,1,inputs,2,fallback,1,nullptr);
            selected->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424944;
            inp_kpool->ordered_history=true;
            inp_kpool->top_history=selected;
            return selected;
        }
        if(getenv("PHONE_RBA_CANDIDATES") && rba_admission[il] && n_tokens==1){
            auto *candidate_ids=rba_admission[il];
            ggml_tensor *key_args[]={candidate_ids,index,pooled};
            auto fallback=[](ggml_tensor *,int,int,void *){GGML_ABORT("RBA candidate keys require Metal");};
            ggml_tensor *candidate_scores=nullptr;
            const int score_width=int(max_rba_cols);
            if(index->type==GGML_TYPE_I8){
                candidate_scores=flash_archive_scores(ctx0,q,index,weights,nullptr,candidate_ids,score,max_rba_cols);
            }else if(getenv("PHONE_RBA_FUSED_RANK")){
                ggml_tensor *inputs[]={candidate_ids,index,pooled,q,weights};
                candidate_scores=ggml_custom_4d(ctx0,GGML_TYPE_F32,score_width,1,1,1,inputs,5,fallback,1,nullptr);
                candidate_scores->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424653;
            }else{
            auto *keys=ggml_custom_4d(ctx0,GGML_TYPE_F16,128,1,score_width,1,key_args,3,fallback,1,nullptr);
            keys->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424b56;
            auto *zero=ggml_fill(ctx0,ggml_new_tensor_2d(ctx0,GGML_TYPE_F16,score_width,1),0);
            candidate_scores=ggml_lightning_indexer(ctx0,q,keys,weights,zero);
            ggml_set_name(candidate_scores,"flash_archive_index");
            }
            if(getenv("PHONE_RBA_DEVICE_RERANK")){
                GGML_ASSERT(index->type==GGML_TYPE_I8);
                auto *indices=flash_top_blocks(ctx0,candidate_scores,512,true,true);
                ggml_tensor *inputs[]={candidate_ids,indices};
                auto *active=ggml_custom_4d(ctx0,GGML_TYPE_I32,512,1,1,1,inputs,2,fallback,1,nullptr);
                active->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424944;
                inp_kpool->top_history=active;
                return active;
            }
            auto *reference=getenv("PHONE_CHECK_RBA")?ggml_concat(ctx0,flash_archive_scores(ctx0,q,index,weights,mask),score,0):nullptr;
            ggml_tensor *args[]={candidate_scores,inp_pos,candidate_ids,reference};
            inp_kpool->top_history=ggml_custom_4d(ctx0,GGML_TYPE_I32,512,1,1,1,args,reference?4:3,flash_history::rba_active,1,&hist);
            inp_kpool->top_history->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424132;
            return inp_kpool->top_history;
        }
        const int queryChunk=flash_archive_prefill_chunk(n_tokens,32);
        if (queryChunk && index->type==GGML_TYPE_I8 && !inp_kpool->paper_rba) {
            const int64_t liveColumns=inp_kpool->absolute_pools ?
                inp_kpool->absolute_pools-flash_history::pools : score->ne[0];
            GGML_ASSERT(liveColumns>0);
            const int64_t columns=index->ne[2]+liveColumns;
            const int keep=std::min<int64_t>(columns,hparams.indexer_top_k/kpool);
            inp_kpool->ordered_history=getenv("PHONE_HISTORY_ORDERED_RADIX") && columns>128;
            phone_concat_tree selected_tree(1);
            for (int64_t start=0;start<n_tokens;start+=queryChunk) {
                const int64_t count=std::min<int64_t>(n_tokens-start,queryChunk);
                auto *queries=ggml_view_3d(ctx0,q,q->ne[0],q->ne[1],count,q->nb[1],q->nb[2],start*q->nb[2]);
                auto *live=ggml_view_2d(ctx0,score,std::min(liveColumns,score->ne[0]),count,
                    score->nb[1],start*score->nb[1]);
                if (!ggml_is_contiguous(live))live=ggml_cont(ctx0,live);
                if (liveColumns>live->ne[0]) {
                    auto *pad=ggml_fill(ctx0,ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,liveColumns-live->ne[0],count),-INFINITY);
                    live=ggml_concat(ctx0,live,pad,0);
                }
                auto *archived=flash_archive_scores(ctx0,queries,index,weights,mask,nullptr,live);
                ggml_set_name(archived,"flash_archive_index");
                auto *slice=flash_top_blocks(ctx0,archived,keep,inp_kpool->ordered_history,
                    getenv("PHONE_HISTORY_TILED_SELECTION")!=nullptr);
                ggml_build_forward_expand(gf,slice);
                selected_tree.push(ctx0,gf,slice);
            }
            ggml_tensor *selected=selected_tree.finish(ctx0,gf);
            inp_kpool->top_history=selected;
            return selected;
        }
        auto *old_score=flash_archive_scores(ctx0,q,index,weights,mask);
        ggml_set_name(old_score,"flash_archive_index");
        if(inp_kpool->absolute_pools){
            const int wanted=inp_kpool->absolute_pools-flash_history::pools;
            GGML_ASSERT(wanted>0);
            if(wanted<score->ne[0])score=ggml_cont(ctx0,ggml_view_2d(ctx0,score,wanted,n_tokens,score->nb[1],0));
            else if(wanted>score->ne[0]){
                auto *pad=ggml_fill(ctx0,ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,wanted-score->ne[0],n_tokens),-INFINITY);
                score=ggml_concat(ctx0,score,pad,0);
            }
        }
        auto *all=ggml_concat(ctx0,old_score,score,0);
        if(inp_kpool->paper_rba){
            GGML_ASSERT(rba_admission[il]);
            ggml_tensor *args[]={all,inp_pos,rba_admission[il]};
            inp_kpool->top_history=ggml_custom_4d(ctx0,GGML_TYPE_I32,512,1,1,1,args,3,flash_history::rba_active,1,&hist);
            inp_kpool->top_history->op_params[GGML_MAX_OP_PARAMS/4-1]=0x52424132;
            return inp_kpool->top_history;
        }
        const int keep=std::min<int64_t>(all->ne[0],hparams.indexer_top_k/kpool);
        inp_kpool->ordered_history=getenv("PHONE_HISTORY_ORDERED_RADIX") && all->ne[0]>128;
        inp_kpool->top_history=flash_top_blocks(ctx0,all,keep,inp_kpool->ordered_history,getenv("PHONE_HISTORY_TILED_SELECTION")!=nullptr);
        return inp_kpool->top_history;
    }
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    if(getenv("PHONE_INDEXED_ATTENTION") && cparams.flash_attn && kpool==4 && n_tokens<=5){
        if(getenv("PHONE_INDEXED_ORDER")){
            auto *values=ggml_cast(ctx0,top_k,GGML_TYPE_F32);
            auto *perm=ggml_argsort(ctx0,values,GGML_SORT_ORDER_ASC);
            auto *ordered=ggml_get_rows(ctx0,ggml_reshape_3d(ctx0,values,1,n_top_pool,n_tokens),perm);
            top_k=ggml_cast(ctx0,ggml_reshape_2d(ctx0,ordered,n_top_pool,n_tokens),GGML_TYPE_I32);
        }
        const int slots=(4*n_top_pool+3+63)/64*64;
        ggml_tensor *args[]={top_k,inp_kpool->pool_idxs,inp_kpool->tail_idxs,inp_kpool->pool_mask};
        auto cpu=[](ggml_tensor *out,int ith,int nth,void *){
            const int rows=out->ne[0],nt=out->ne[1],budget=out->src[0]->ne[0],np=out->src[1]->ne[1];
            for(int i=ith;i<rows*nt;i+=nth){
                int t=i/rows,j=i%rows,cell=-1;
                if(j<4*budget){
                    int p=((const int*)out->src[0]->data)[t*budget+j/4];
                    if(((const ggml_fp16_t *)out->src[3]->data)[t*np+p]==0)
                        cell=((const int*)out->src[1]->data)[4*p+j%4];
                }else if(j<4*budget+3)cell=((const int*)out->src[2]->data)[3*t+j-4*budget];
                if(cell>=out->op_params[8])cell=-1;
                ((int*)out->data)[i]=cell;
                ((int*)out->data)[rows*nt+i]=cell>=0?0:-100000;
            }
        };
        auto *table=ggml_custom_4d(ctx0,GGML_TYPE_I32,slots,n_tokens,2,1,args,4,cpu,GGML_N_TASKS_MAX,nullptr);
        table->op_params[8]=inp_kpool->n_kv;table->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51415257;
        inp_kpool->sparse_rows=ggml_view_2d(ctx0,table,slots,n_tokens,slots*4,0);
        auto *bias=ggml_view_2d(ctx0,table,slots,n_tokens,slots*4,table->nb[2]);
        return ggml_reshape_4d(ctx0,ggml_cast(ctx0,ggml_cast(ctx0,bias,GGML_TYPE_F32),GGML_TYPE_F16),slots,1,1,n_tokens);
    }
    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il, llm_graph_input_kpool *pools) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    if((getenv("PHONE_HISTORY_TARGET") || getenv("PHONE_HISTORY_WINDOW")) && !flash_history::pools && il>=0 && il<40){
        auto &hist=flash_history::layers[il];hist.k=k->view_src;hist.v=v->view_src;
    }
    if(flash_history::pools && pools && sel==pools->top_history){
        GGML_ASSERT(q->ne[3]==1 && k->ne[3]==1 && k->nb[2]==v->nb[2]);
        auto &archive=flash_history::layers.at(il);
        auto attendArchive=[&](ggml_tensor *q,ggml_tensor *sel,ggml_tensor *tails,ggml_tensor *visible,bool sliced){
        if(archive.gpu_kv && !archive.metal_prefix_pools && cparams.flash_attn && (!getenv("PHONE_HISTORY_GPU_DECODE_ONLY") || q->ne[2]==1)){
            // Chronological order gives the sparse attention kernel the same
            // floating-point reduction order as the in-memory masked path.
            ggml_tensor *ids;
            if(pools->ordered_history){
                ids=sel;
            }else if(getenv("PHONE_HISTORY_SORT_IDS") && sel->ne[0]<=512){
                ids=flash_chronological_ids(ctx0,sel);
            }else{
                auto *values=ggml_cast(ctx0,sel,GGML_TYPE_F32);
                auto *perm=ggml_argsort(ctx0,values,GGML_SORT_ORDER_ASC);
                auto *sorted=ggml_get_rows(ctx0,ggml_reshape_3d(ctx0,values,1,sel->ne[0],sel->ne[1]),perm);
                ids=ggml_cast(ctx0,ggml_reshape_2d(ctx0,sorted,sel->ne[0],sel->ne[1]),GGML_TYPE_I32);
            }
            int cells=(4*sel->ne[0]+3+31)/32*32,features=k->ne[0]*k->ne[1];
            int packed_rows=2*cells+(cells+features-1)/features;
            ggml_tensor *inputs[]={ids,k,v,pools->pool_idxs,tails,visible,archive.gpu_kv};
            auto cpu=[](ggml_tensor *o,int ith,int nth,void*){
                const int cells=o->op_params[8],old=o->op_params[9],b=o->nb[1],budget=o->src[0]->ne[0];
                auto *k=o->src[1],*v=o->src[2],*members=o->src[3],*tails=o->src[4],*mask=o->src[5];
                for(int i=ith;i<cells*o->ne[3];i+=nth){
                    int t=i/cells,j=i%cells,c=-1;const char *kp=nullptr,*vp=nullptr;
                    if(j<4*budget){
                        int id=((const int*)o->src[0]->data)[t*budget+j/4];
                        if(id<old && o->src[6]->type==GGML_TYPE_I8){
                            const int width=o->ne[0];
                            const size_t encoded=ggml_row_size(GGML_TYPE_Q6_K,width);
                            const char *source=(const char*)o->src[6]->data+(size_t(8)*id+j%4)*encoded;
                            auto *out=(ggml_fp16_t*)((char*)o->data+t*o->nb[3]);
                            thread_local std::vector<float> f;f.resize(width);
                            for(int plane=0;plane<2;++plane){
                                ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(source+plane*4*encoded,f.data(),width);
                                ggml_fp32_to_fp16_row(f.data(),out+(plane*cells+j)*width,width);
                            }
                            out[2*cells*width+j]=0;
                            continue;
                        }else if(id<old){
                            kp=(const char*)o->src[6]->data+(8*id+j%4)*size_t(b);vp=kp+4*b;
                        }else if(((const ggml_fp16_t*)mask->data)[t*mask->ne[0]+id-old]==0){
                            c=((const int*)members->data)[4*(id-old)+j%4];
                        }
                    }else if(j<4*budget+3)c=((const int*)tails->data)[3*t+2-(j-4*budget)];
                    if(c>=0 && c<k->ne[2]){kp=(const char*)k->data+c*k->nb[2];vp=(const char*)v->data+c*v->nb[2];}
                    char *out=(char*)o->data+t*o->nb[3];
                    if(kp){memcpy(out+j*b,kp,b);memcpy(out+(cells+j)*b,vp,b);}
                    ((ggml_fp16_t*)(out+2*cells*b))[j]=kp?0:ggml_fp32_to_fp16(-INFINITY);
                }
            };
            auto *packed=ggml_custom_4d(ctx0,GGML_TYPE_F16,features,packed_rows,1,q->ne[2],inputs,7,cpu,GGML_N_TASKS_MAX,nullptr);
            packed->op_params[8]=cells;packed->op_params[9]=flash_history::pools;
            packed->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51484b56;
            size_t plane=cells*packed->nb[1];
            auto kv=[&](size_t off){return ggml_view_4d(ctx0,packed,k->ne[0],k->ne[1],cells,q->ne[2],
                k->nb[1],packed->nb[1],packed->nb[3],off);};
            auto *mask=ggml_cont(ctx0,ggml_view_4d(ctx0,packed,cells,1,1,q->ne[2],cells*2,cells*2,packed->nb[3],2*plane));
            auto *cur=build_attn_mha(q,kv(0),kv(plane),mask,nullptr,nullptr,nullptr,nullptr,nullptr,4*sel->ne[0]+3,kq_scale,il);
            if(inp->self_v_rot[il])cur=llama_mul_mat_hadamard(ctx0,cur,inp->self_v_rot[il]);
            return cur;
        }
        int cells=(4*sel->ne[0]+3+63)/64*64;
        bool shared=getenv("PHONE_HISTORY_UNION")!=nullptr;
        if(shared){
            auto max_groups=std::min<int64_t>(sel->ne[0]*q->ne[2]+q->ne[2],flash_history::pools+pools->pool_idxs->ne[1]+1);
            cells=(4*max_groups+255)/256*256;
        }
        bool absolute=shared && pools->absolute_kv && pools->absolute_kv<=8192;
        if(absolute)cells=pools->absolute_kv;
        ggml_tensor *sources[]={sel,k,v,pools->pool_idxs,tails,visible};
        const int64_t features=k->ne[0]*k->ne[1];
        const bool listed=shared && cparams.flash_attn && getenv("PHONE_HISTORY_ROW_LIST");
        const int max_visible=4*sel->ne[0]+3;
        const int list_stride=listed?(max_visible+31)/32*32:0;
        if(pools->paper_rba && getenv("PHONE_RBA_DIRECT_VIEW") && listed && q->ne[2]==1){
            GGML_ASSERT(getenv("PHONE_RBA_DEVICE_RERANK") && getenv("PHONE_RBA_RECORD_BANK") && k->type==GGML_TYPE_Q8_0);
            const int rows=flash_history::resident_view_rows();
            auto *bank=flash_history::rba_device_bank(archive,features);
            auto *side=ggml_custom_4d(ctx0,GGML_TYPE_F16,rows+2*list_stride,1,1,1,sources,6,flash_history::gather,1,&archive);
            side->op_params[8]=rows;side->op_params[9]=-1;side->op_params[10]=list_stride;
            if(getenv("PHONE_RBA_LIST_MASK") && getenv("PHONE_RBA_FLAT_ROWS"))side->op_params[12]=3;
            side->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51414852;
            auto *mask=ggml_view_f16_plane(ctx0,side,rows,1,0);
            auto kv=[&](size_t off){return ggml_view_4d(ctx0,bank,k->ne[0],k->ne[1],rows,1,k->nb[1],bank->nb[1],rows*bank->nb[1],off);};
            auto *cur=build_attn_mha(q,kv(0),kv(4*bank->nb[1]),mask,nullptr,nullptr,nullptr,nullptr,nullptr,max_visible,kq_scale,il);
            if(inp->self_v_rot[il])cur=llama_mul_mat_hadamard(ctx0,cur,inp->self_v_rot[il]);
            static bool seen=false;if(!seen){seen=true;puts("attention_reads_packed_resident_slots=1");}
            return cur;
        }
        const bool gpu_unpack=shared && archive.disk_record_bytes && (archive.metal_prefix_pools || getenv("PHONE_HISTORY_GPU_Q6")) &&
            features%256==0 && features<=1024;
        const bool partial_gpu_copy=getenv("PHONE_PARTIAL_ARCHIVE_GPU_COPY") && getenv("PHONE_GENERATING_RBA") &&
            archive.metal_prefix_pools>0 && archive.mapped_kv!=MAP_FAILED && !getenv("PHONE_HISTORY_STAGED_COPY");
        const bool gpu_copy=shared && q->ne[2]>1 && k->type==GGML_TYPE_Q8_0 && !archive.disk_record_bytes &&
            archive.gpu_kv && archive.gpu_kv->type==GGML_TYPE_I8 &&
            (archive.metal_prefix_pools>=flash_history::pools || partial_gpu_copy) &&
            !archive.sets && !getenv("PHONE_GROUP_ARCHIVE_PREFILL");
        const int grouped_width=getenv("PHONE_BATCH_RBA_WIDTH_FIVE")?5:4;
        const bool grouped_verification=pools->batch_rba && q->ne[2]>=2 && q->ne[2]<=grouped_width &&
            getenv("PHONE_BATCH_RBA_GROUPED_KV");
        const bool prefill_bank=grouped_verification || getenv("PHONE_STABLE_ARCHIVE_PREFILL");
        const bool stable=!sliced && (grouped_verification || getenv("PHONE_STABLE_ARCHIVE_BANK")) &&
                          listed && (!gpu_unpack || archive.metal_prefix_pools) &&
                          (grouped_verification || q->ne[2]==1 || (prefill_bank && q->ne[2]==4)) &&
                          sel->ne[0]==512 && k->ne[0]==256 && v->ne[0]==256 && k->type==v->type &&
                          (k->type==GGML_TYPE_F16 || k->type==GGML_TYPE_Q8_0);
        if(stable){
            // Adaptive verification keeps the same slots as its width changes.
            // Size the persistent decode bank to hold the configured RBA resident set.
            const int min_cells=prefill_bank?(grouped_verification && grouped_width==5?10496:8448):2304;
            cells=min_cells;
            if(const char *records=getenv("PHONE_STABLE_ARCHIVE_RECORDS")){
                cells=std::max(min_cells,4*atoi(records));
            }else if(grouped_verification){
                cells=std::max(min_cells,4*flash_history::rba_capacity_blocks()+2560);
            }
            absolute=false;
        }
        const bool interleaved_bank=stable && prefill_bank && k->type==GGML_TYPE_Q8_0 &&
            (grouped_verification || getenv("PHONE_INTERLEAVED_ARCHIVE_BANK"));
        const bool prefer_interleaved=interleaved_bank || getenv("PHONE_HISTORY_INTERLEAVED") ||
            (q->ne[2]>1 && getenv("PHONE_INTERLEAVED_ARCHIVE_PREFILL") && k->type==GGML_TYPE_Q8_0);
        const bool interleaved=prefer_interleaved && listed && !absolute && (!stable || interleaved_bank) && !gpu_unpack && !gpu_copy &&
            !archive.disk_record_bytes && !archive.sets && !flash_history::use_selected_cache(q->ne[2]) &&
            archive.mapped_kv!=MAP_FAILED && !getenv("PHONE_HISTORY_STAGED_COPY");
        const int attention_rows=interleaved?2*cells:cells;
        const int data_rows=2*cells+(interleaved?4:0);
        const int flag_offset=(attention_rows+2*list_stride)*q->ne[2]*sizeof(ggml_fp16_t);
        // Reuse the same KV planes between four-row prefill and scalar decode.
        // Each operation lays out only its own mask, row list, and unpack flags.
        const int64_t sidecar_rows=stable && prefill_bank?(grouped_verification?grouped_width:4):q->ne[2];
        const int64_t sidecar_halves=(attention_rows+2*list_stride)*sidecar_rows+((gpu_unpack || gpu_copy)?cells/2:0);
        const size_t kv_stride=ggml_row_size(k->type,features);
        const int64_t storage_rows=shared?data_rows+(2*sidecar_halves+kv_stride-1)/kv_stride:cells;
        if(k->type==GGML_TYPE_Q8_0)GGML_ASSERT(shared && !gpu_unpack && v->type==k->type &&
            (!interleaved || ((q->ne[2]>1 || interleaved_bank) && (interleaved_bank || getenv("PHONE_HISTORY_METAL_IO")) &&
                !getenv("PHONE_GROUP_ARCHIVE_PREFILL"))));
        auto *packed=stable
            ?ggml_custom_inplace(ctx0,flash_history::decode_rows(archive,features,storage_rows),sources,6,
                                 flash_history::gather,GGML_N_TASKS_MAX,&archive)
            :ggml_custom_4d(ctx0,k->type,features,storage_rows,shared?1:3,shared?1:q->ne[2],
                            sources,6,flash_history::gather,GGML_N_TASKS_MAX,&archive);
        packed->op_params[13]=stable;
        packed->op_params[14]=interleaved;
        packed->op_params[8]=cells;
        packed->op_params[9]=absolute;
        packed->op_params[10]=list_stride;
        if(listed && (k->ne[0]==128 || k->ne[0]==256) && k->ne[0]==v->ne[0] &&
           max_visible<=4096 && getenv("PHONE_ARCHIVE_SPARSE_PADDING")){
            packed->op_params[12]=atoi(getenv("PHONE_ARCHIVE_SPARSE_PADDING"));
        }
        if(listed && !absolute && !(gpu_unpack || gpu_copy) && k->type==GGML_TYPE_Q8_0 &&
           k->ne[0]==256 && v->ne[0]==256 && max_visible<=4096 && getenv("PHONE_ARCHIVE_LIST_MASK"))
            packed->op_params[12]=3;
        packed->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51414852;
        if(gpu_unpack || gpu_copy){
            const int flags=2*cells*packed->nb[1]+flag_offset;
            packed->op_params[11]=flags;
            // The gather supplies a source record for each selected group.
            // Q8 copies the stored rows verbatim. Q6 expands each selected row.
            auto cpu=[](ggml_tensor *out,int ith,int nth,void*){
                const int cells=out->op_params[8],width=out->ne[0];
                auto *flags=(const int*)((const char*)out->data+out->op_params[11]);
                std::vector<float> values(out->type==GGML_TYPE_Q8_0?0:width);
                for(int row=ith;row<2*cells;row+=nth)if(flags[(row%cells)/4]){
                    auto *data=(char*)out->data+row*out->nb[1];
                    const void *source=data;
                    if(out->src[1]){
                        auto *mapped=out->src[1];
                        const int pool=flags[(row%cells)/4]-1;
                        const int plane=row/cells;
                        source=(const char*)mapped->data+pool*mapped->nb[1]+(plane*4+row%4)*(mapped->nb[1]/8);
                    }
                    if(out->type==GGML_TYPE_Q8_0){memcpy(data,source,out->nb[1]);continue;}
                    ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(source,values.data(),width);
                    ggml_fp32_to_fp16_row(values.data(),(ggml_fp16_t*)data,width);
                }
            };
            ggml_tensor *prefix[]={archive.gpu_kv};
            packed=ggml_custom_inplace(ctx0,packed,prefix,archive.metal_prefix_pools?1:0,cpu,GGML_N_TASKS_MAX,nullptr);
            packed->op_params[8]=cells;packed->op_params[10]=list_stride;packed->op_params[11]=flags;
            packed->op_params[13]=stable;
            packed->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51483655;
        }
        if(shared){
            const size_t plane_bytes=cells*packed->nb[1];
            auto kv=[&](size_t off){return ggml_view_4d(ctx0,packed,k->ne[0],k->ne[1],attention_rows,1,k->nb[1],packed->nb[1],attention_rows*packed->nb[1],off);};
            auto *mask=ggml_view_f16_plane(ctx0,packed,attention_rows,q->ne[2],data_rows*packed->nb[1]);
            if(!cparams.flash_attn)mask=ggml_cast(ctx0,mask,GGML_TYPE_F32);
            auto *cur=build_attn_mha(q,kv(0),kv(interleaved?4*packed->nb[1]:plane_bytes),mask,nullptr,nullptr,nullptr,nullptr,nullptr,(listed || pools->absolute_pools)?max_visible:0,kq_scale,il);
            if(inp->self_v_rot[il])cur=llama_mul_mat_hadamard(ctx0,cur,inp->self_v_rot[il]);
            return cur;
        }
        ggml_tensor *result=nullptr;
        for(int t=0;t<q->ne[2];++t){
            size_t start=t*packed->nb[3];
            auto kv=[&](size_t offset){return ggml_view_4d(ctx0,packed,k->ne[0],k->ne[1],cells,1,
                k->nb[1],packed->nb[1],packed->nb[2],start+offset);};
            auto *mask=ggml_view_2d(ctx0,packed,cells,1,cells*2,start+2*packed->nb[2]);
            if(!cparams.flash_attn)mask=ggml_cast(ctx0,mask,GGML_TYPE_F32);
            auto *query=ggml_view_3d(ctx0,q,q->ne[0],q->ne[1],1,q->nb[1],q->nb[2],t*q->nb[2]);
            auto *row=build_attn_mha(query,kv(0),kv(packed->nb[2]),mask,nullptr,nullptr,nullptr,nullptr,nullptr,cells,kq_scale,il);
            result=result?ggml_concat(ctx0,result,row,1):row;
        }
        if(inp->self_v_rot[il])result=llama_mul_mat_hadamard(ctx0,result,inp->self_v_rot[il]);
        return result;
        };
        const int queryChunk=flash_archive_prefill_chunk(q->ne[2],TARGET_OS_IOS?24:16);
        if (!queryChunk)return attendArchive(q,sel,pools->tail_idxs,pools->pool_mask,false);
        ggml_tensor *result=nullptr;
        if(getenv("PHONE_PREFILL_LAYER_ARCHIVE")){
            if(cparams.flash_attn && getenv("PHONE_HISTORY_ROW_LIST") && k->type==GGML_TYPE_Q8_0 &&
               v->type==GGML_TYPE_Q8_0 && k->ne[0]==256 && sel->ne[0]<=512 &&
               !archive.disk_record_bytes && (!archive.physical_pools || archive.physical_pools==flash_history::pools)){
                constexpr int mask_rows=32;
                const int budget=4*sel->ne[0]+pools->tail_idxs->ne[0];
                const int list_stride=(budget+31)/32*32;
                // Size against the context's live cache capacity so the bank can be
                // reused by every layer even when their live pool extents differ.
                const int rows=8*(flash_history::pools+int(pools->pool_idxs->ne[1])+(int(k->ne[2])+3)/4);
                const int capacity=8*(flash_history::pools+2*int(k->ne[2])+4);
                GGML_ASSERT(rows<=capacity);
                auto *bank=flash_history::prefill_archive_bank(k->ne[0]*k->ne[1],capacity);
                ggml_tensor *sources[]={sel,k,v,pools->pool_idxs,pools->tail_idxs,pools->pool_mask};
                auto *side=ggml_custom_4d(ctx0,GGML_TYPE_F16,(mask_rows+2*list_stride)*q->ne[2],1,1,1,
                    sources,6,flash_history::prepare_prefill_layer_archive,1,&archive);
                side->op_params[7]=mask_rows;
                side->op_params[8]=queryChunk;
                side->op_params[10]=list_stride;
                side->op_params[12]=3;
                side->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51414852;
                const size_t stride=bank->nb[1];
                auto kv=[&](size_t off){return ggml_view_4d(ctx0,bank,k->ne[0],k->ne[1],rows,1,k->nb[1],stride,rows*stride,off);};
                auto *keys=kv(0);
                auto *values=kv(4*stride);
                phone_concat_tree result_tree(1);
                for(int64_t start=0;start<q->ne[2];start+=queryChunk){
                    const auto count=std::min<int64_t>(queryChunk,q->ne[2]-start);
                    auto *queries=ggml_view_3d(ctx0,q,q->ne[0],q->ne[1],count,q->nb[1],q->nb[2],start*q->nb[2]);
                    auto *mask=ggml_view_f16_plane(ctx0,side,mask_rows,count,2*start*(mask_rows+2*list_stride));
                    auto *slice=build_attn_mha(queries,keys,values,mask,nullptr,nullptr,nullptr,nullptr,nullptr,budget,kq_scale,il);
                    if(inp->self_v_rot[il])slice=llama_mul_mat_hadamard(ctx0,slice,inp->self_v_rot[il]);
                    ggml_build_forward_expand(gf,slice);
                    result_tree.push(ctx0,gf,slice);
                }
                return result_tree.finish(ctx0,gf);
            }
        }
        phone_concat_tree result_tree(1);
        for (int64_t start=0;start<q->ne[2];start+=queryChunk) {
            const int64_t count=std::min<int64_t>(queryChunk,q->ne[2]-start);
            auto rows=[&](ggml_tensor *tensor){
                return ggml_view_2d(ctx0,tensor,tensor->ne[0],count,tensor->nb[1],start*tensor->nb[1]);
            };
            auto *queries=ggml_view_3d(ctx0,q,q->ne[0],q->ne[1],count,q->nb[1],q->nb[2],start*q->nb[2]);
            auto *slice=attendArchive(queries,rows(sel),rows(pools->tail_idxs),rows(pools->pool_mask),true);
            ggml_build_forward_expand(gf,slice);
            result_tree.push(ctx0,gf,slice);
        }
        return result_tree.finish(ctx0,gf);
    }
    if(pools && pools->sparse_rows){
        auto *cur=build_attn_mha(q,k,v,sel,pools->sparse_rows,nullptr,nullptr,nullptr,nullptr,0,kq_scale,il);
        if(inp->self_v_rot[il])cur=llama_mul_mat_hadamard(ctx0,cur,inp->self_v_rot[il]);
        return cur;
    }
    // the selection replaces the kq_mask: split it into the streams of the K view
    const int64_t n_stream = k->ne[3];
    GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
    sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
    cb(sel, "kq_mask_qsa", il);

    // A wide batch attends through the dense kernels: they skip the masked keys at the
    // cost of scoring them, and the tensor-core path outruns the sparse vector kernels.
    const bool dense = n_tokens > 8 && getenv("PHONE_WIDE_DENSE_ATTN");
    ggml_tensor * cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, dense ? 0 : n_sel, kq_scale, il);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, il) : nullptr;

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor *Qcur_full=nullptr,*Kcur=nullptr,*Vcur=nullptr;
    if(getenv("PHONE_GQA_QKV") && (n_tokens==1 || n_tokens==4) && cur->type==GGML_TYPE_F32 &&
       cur->nb[0]==4 && cur->nb[1]%16==0 && cur->ne[2]==1 && cur->ne[3]==1 && loras->empty()){
        auto *q=model.layers[il].wq,*k=model.layers[il].wk,*v=model.layers[il].wv;
        auto usable=[&](ggml_tensor *w){
            return w && w->type==GGML_TYPE_Q4_0 && w->ne[0]==cur->ne[0] && w->ne[0]%256==0 &&
                w->ne[1]%32==0 && w->ne[2]==1 && w->ne[3]==1 && ggml_is_contiguous(w) &&
                !get_weight_scale(w) && !get_input_scale(w) && build_hadamard_input(w,cur)==cur;
        };
        if(usable(q) && usable(k) && usable(v)){
            auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                const auto *x=dst->src[3];int nt=dst->ne[1],before=0;
                std::vector<float> row(x->ne[0]);
                for(int z=0;z<3;++z){
                    auto *w=dst->src[z];
                    for(int r=ith;r<w->ne[1];r+=nth){
                        ggml_get_type_traits(w->type)->to_float((char *)w->data+r*w->nb[1],row.data(),row.size());
                        for(int t=0;t<nt;++t){
                            const auto *a=(const float *)((char *)x->data+t*x->nb[1]);
                            ((float *)dst->data)[before*nt+t*w->ne[1]+r]=std::inner_product(row.begin(),row.end(),a,0.f);
                        }
                    }
                    before+=w->ne[1];
                }
            };
            ggml_tensor *args[]={q,k,v,cur};
            auto *all=ggml_custom_4d(ctx0,GGML_TYPE_F32,q->ne[1]+k->ne[1]+v->ne[1],n_tokens,1,1,args,4,cpu,4,nullptr);
            all->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51424751;
            auto view=[&](ggml_tensor *w,int64_t offset){return ggml_view_2d(ctx0,all,w->ne[1],n_tokens,w->ne[1]*4,offset*n_tokens*4);};
            Qcur_full=view(q,0);Kcur=view(k,q->ne[1]);Vcur=view(v,q->ne[1]+k->ne[1]);
        }
    }
    if(!Qcur_full)Qcur_full=build_lora_mm(model.layers[il].wq,cur);
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    if(!Kcur)Kcur=build_lora_mm(model.layers[il].wk,cur);
    cb(Kcur, "Kcur", il);

    if(!Vcur)Vcur=build_lora_mm(model.layers[il].wv,cur);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    auto *strided_gate=gate;
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    auto normalize_and_rotate=[&](ggml_tensor *normalized){
        auto *rot=build_rope(normalized,inp_pos,il);
        if(!getenv("PHONE_QSA_NORM_ROTATE") || (n_tokens!=1 && n_tokens!=4) || rot->op!=GGML_OP_ROPE ||
           normalized->op!=GGML_OP_MUL || normalized->src[0]->op!=GGML_OP_RMS_NORM)return rot;
        auto *norm=normalized->src[0],*raw=norm->src[0],*gamma=normalized->src[1];
        const int mode=rot->op_params[2],dims=rot->op_params[1],off=rot->op_params[15];
        if((mode!=GGML_ROPE_TYPE_NEOX && mode!=GGML_ROPE_TYPE_IMROPE && mode!=GGML_ROPE_TYPE_MROPE) ||
           raw->type!=GGML_TYPE_F32 || raw->ne[0]!=256 || raw->ne[2]!=n_tokens || raw->ne[3]!=1 ||
           raw->nb[0]!=4 || raw->nb[1]%16 || raw->nb[2]%16 || dims<=0 || dims%8 || off<0 || off%4 ||
           off+dims>256 || gamma->type!=GGML_TYPE_F32 || !ggml_is_contiguous(gamma) || ggml_nelements(gamma)!=256)return rot;
        if(!qsa_rope_pattern || qsa_rope_pattern->src[1]!=rot->src[1] || qsa_rope_pattern->src[2]!=rot->src[2] ||
           qsa_rope_pattern->ne[2]!=n_tokens || memcmp(qsa_rope_pattern->op_params,rot->op_params,16*sizeof(int32_t))){
            // Rotating (1,0) with the standard position operator gives exactly its
            // cosine and sine, including multi-axis positions and frequency factors.
            auto *zero=ggml_fill(ctx0,ggml_new_tensor_1d(ctx0,GGML_TYPE_F32,256),0.f);
            auto *one=ggml_fill(ctx0,ggml_new_tensor_1d(ctx0,GGML_TYPE_F32,dims/2),1.f);
            auto *basis=ggml_set_1d(ctx0,zero,one,off*sizeof(float));
            basis=ggml_view_3d(ctx0,basis,256,1,n_tokens,0,0,0);
            qsa_rope_coeff=build_rope(basis,inp_pos,il);
            qsa_rope_pattern=rot;
        }
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void*){
            const auto *raw=dst->src[0],*gamma=(const ggml_tensor *)dst->src[1];
            const float *g=(const float *)gamma->data,*c=(const float *)dst->src[2]->data;
            const int heads=raw->ne[1],off=dst->op_params[9],dims=dst->op_params[10];
            float eps;memcpy(&eps,dst->op_params+8,4);
            for(int row=ith;row<heads*dst->ne[2];row+=nth){
                int t=row/heads,h=row%heads;const float *x=(const float *)((const char*)raw->data+h*raw->nb[1]+t*raw->nb[2]);
                float inv=1.f/sqrtf(std::inner_product(x,x+256,x,0.f)/256.f+eps);float *out=(float *)dst->data+256*row;
                for(int i=0;i<256;++i)out[i]=x[i]*inv*g[i];
                for(int j=off;j<off+dims/2;++j){
                    int k=j+dims/2;float a=out[j],b=out[k],cs=c[256*t+j],sn=c[256*t+k];
                    out[j]=a*cs-b*sn;out[k]=a*sn+b*cs;
                }
            }
        };
        ggml_tensor *args[]={raw,gamma,qsa_rope_coeff};
        auto *out=ggml_custom_4d(ctx0,GGML_TYPE_F32,256,raw->ne[1],n_tokens,1,args,3,cpu,GGML_N_TASKS_MAX,nullptr);
        out->op_params[8]=norm->op_params[0];out->op_params[9]=off;out->op_params[10]=dims;
        out->op_params[GGML_MAX_OP_PARAMS/4-1]=0x514e5250;
        return out;
    };
    Qcur=normalize_and_rotate(Qcur);
    Kcur=normalize_and_rotate(Kcur);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, inp_kpool->n_sel, kq_scale, il, inp_kpool);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    if(((getenv("PHONE_GQA_GATE") && n_tokens<=5) || (n_tokens==8 && getenv("PHONE_FUSE_EIGHT"))) && cur->type==GGML_TYPE_F32 && strided_gate->type==GGML_TYPE_F32 &&
       ggml_is_contiguous(cur) && strided_gate->nb[0]==4 && n_embd_head%4==0){
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            auto *a=dst->src[0],*g=dst->src[1];
            for(int t=0;t<g->ne[2];++t)for(int h=0;h<g->ne[1];++h){
                const float *raw=(const float *)((char *)g->data+t*g->nb[2]+h*g->nb[1]);
                int base=(t*g->ne[1]+h)*g->ne[0];
                for(int j=ith;j<g->ne[0];j+=nth)((float *)dst->data)[base+j]=((float *)a->data)[base+j]*(1.f/(1.f+expf(-raw[j])));
            }
        };
        ggml_tensor *args[]={cur,strided_gate};
        cur=ggml_custom_4d(ctx0,GGML_TYPE_F32,cur->ne[0],cur->ne[1],cur->ne[2],cur->ne[3],args,2,cpu,1,nullptr);
        cur->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51424759;
    }else cur=ggml_mul(ctx0,cur,gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    auto * joined_ssm_beta = model.layers[il].ssm_beta_alpha_cat;
    if (!joined_ssm_beta && (ubatch.n_tokens<=5 || (ubatch.n_tokens==8 && getenv("PHONE_STATE_EIGHT"))) && loras->empty()) {
        auto it = model.phone_joined.find(model.layers[il].ssm_beta);
        if (it != model.phone_joined.end()) joined_ssm_beta = it->second;
    }
    if (joined_ssm_beta) {
        if (il == 0 && joined_ssm_beta != model.layers[il].ssm_beta_alpha_cat) { static bool seen=false; if (!seen) { seen=true; printf("joined_ssm_beta_active=1\n"); } }
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(joined_ssm_beta, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    const bool fused_ssm_width=n_seq_tokens<=5 || (n_seq_tokens==8 && getenv("PHONE_SSM_GATES_EIGHT"));
    if(getenv("PHONE_SSM_GATES") && n_seqs==1 && fused_ssm_width && num_v_heads%4==0 && !joined_ssm_beta &&
       loras->empty() && cur->type==GGML_TYPE_F32 && ggml_is_contiguous(cur)){
        auto *a=model.layers[il].ssm_alpha,*b=model.layers[il].ssm_beta,*dt=model.layers[il].ssm_dt,*aw=model.layers[il].ssm_a;
        if((a->type==GGML_TYPE_Q4_0 || (a->type==GGML_TYPE_F32 && a->ne[0]%4==0)) && b->type==a->type && ggml_are_same_shape(a,b) && a->ne[1]==num_v_heads &&
           ggml_is_contiguous(a) && ggml_is_contiguous(b) && dt->type==GGML_TYPE_F32 && aw->type==GGML_TYPE_F32 &&
           ggml_nelements(dt)==num_v_heads && ggml_nelements(aw)==num_v_heads &&
           !get_weight_scale(a) && !get_weight_scale(b) && !get_input_scale(a) && !get_input_scale(b) &&
           build_hadamard_input(a,cur)==cur && build_hadamard_input(b,cur)==cur){
            auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                auto *a=dst->src[0],*b=dst->src[1];int h=a->ne[1],k=a->ne[0];std::vector<float> row(k);
                for(int j=ith;j<2*h;j+=nth){
                    auto *w=j<h?b:a;int c=j%h;
                    const char *rw=(const char*)w->data+c*w->nb[1];
                    if(w->type==GGML_TYPE_F32)memcpy(row.data(),rw,k*sizeof(float));
                    else ggml_get_type_traits(w->type)->to_float(rw,row.data(),k);
                    for(int t=0;t<dst->ne[1];++t){float z=0;
                        for(int i=0;i<k;++i)z+=row[i]*((const float *)dst->src[2]->data)[t*k+i];
                        if(j<h)z=1.f/(1.f+expf(-z));
                        else{z+=((const float *)dst->src[3]->data)[c];z=(z>20?z:log1pf(expf(z)))*((const float *)dst->src[4]->data)[c];}
                        ((float*)dst->data)[(j<h?0:dst->ne[1]*h)+t*h+c]=z;
                    }
                }
            };
            auto packed=model.phone_packed_gates.find(a);
            bool use_pair=packed!=model.phone_packed_gates.end() && n_seq_tokens>=1 && n_seq_tokens<=5;
            ggml_tensor *args[]={a,b,cur,dt,aw,use_pair?packed->second:nullptr};
            auto *ba=ggml_custom_4d(ctx0,GGML_TYPE_F32,2*num_v_heads,n_seq_tokens,1,1,args,use_pair?6:5,cpu,1,nullptr);
            ba->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425342;
            beta=ggml_view_4d(ctx0,ba,1,num_v_heads,n_seq_tokens,1,4,4*num_v_heads,4*num_v_heads*n_seq_tokens,0);
            gate=ggml_view_4d(ctx0,ba,1,num_v_heads,n_seq_tokens,1,4,4*num_v_heads,4*num_v_heads*n_seq_tokens,4*num_v_heads*n_seq_tokens);
        }
    }
    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    const bool direct_conv=getenv("PHONE_CONV_STEP") && n_seq_tokens==1 && n_seqs==1 && inp->rs_in_place &&
        !cparams.n_rs_seq && !cparams.rs_replay && head_k_dim==128 && head_v_dim==128 && conv_kernel_size==4 &&
        conv_states_all->type==GGML_TYPE_F32 && conv_kernel->type==GGML_TYPE_F32 &&
        qkv_mixed->type==GGML_TYPE_F32 && qkv_mixed->nb[0]==4 && ggml_is_contiguous(conv_kernel);
    const bool replay_five=n_seq_tokens==5 && cparams.n_rs_seq>=4 &&
        getenv("PHONE_GENERATING_RBA") && getenv("PHONE_DFLASH_REPLAY_CONV");
    const bool replay_conv=(replay_five || (getenv("PHONE_CONV_REPLAY") && n_seq_tokens==4 && cparams.n_rs_seq>=3) ||
                            (getenv("PHONE_SCALAR_REPLAY") && n_seq_tokens==1)) && cparams.rs_replay && n_seqs==1 && head_k_dim==128 && head_v_dim==128 && conv_kernel_size==4 &&
        conv_kernel->type==GGML_TYPE_F32 && ggml_is_contiguous(conv_kernel) && conv_states_all->type==GGML_TYPE_F32 &&
        conv_states_all->ne[0]==conv_channels*(4+cparams.n_rs_seq) && qkv_mixed->type==GGML_TYPE_F32 && qkv_mixed->nb[0]==4;
    ggml_tensor *conv_input=(direct_conv || replay_conv)?nullptr:build_conv_state_at(inp,conv_states_all,qkv_mixed,conv_kernel_size-1,conv_channels,il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor *conv_qkv_mix=nullptr;
    bool fused_conv=false;
    if(replay_conv){
        auto *history=build_rs(inp,conv_states_all,conv_states_all->ne[0],1);
        auto *indices=inp->rep_cols_r->ne[0]==3?inp->rep_cols_r:inp->rep_cols_p;
        GGML_ASSERT(indices && indices->type==GGML_TYPE_I32 && indices->ne[0]==3);
        auto *cell=ggml_view_1d(ctx0,conv_states_all,(n_seq_tokens==1?3:3+n_seq_tokens)*conv_channels,inp->mctx->get_head()*conv_states_all->nb[1]);
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void*){
            const float *hist=(const float *)dst->src[0]->data,*input=(const float *)dst->src[1]->data;
            const float *weights=(const float *)dst->src[2]->data;
            const int *idx=(const int *)dst->src[3]->data;
            float *pending=(float *)dst->src[4]->data,*out=(float *)dst->data;
            const int tokens=dst->ne[1],channels=dst->ne[0],stride=dst->src[1]->nb[1]/sizeof(float);
            float eps;memcpy(&eps,dst->op_params+9,sizeof(eps));
            for(int h=ith;h<channels/128;h+=nth){
                float norms[5]={};
                for(int j=0;j<128;++j){
                    int c=h*128+j;float cols[8];
                    for(int k=0;k<3;++k)cols[k]=hist[idx[k]*channels+c];
                    for(int k=0;k<tokens;++k)cols[k+3]=input[k*stride+c];
                    for(int k=0;k<(tokens==1?3:3+tokens);++k)pending[k*channels+c]=cols[k+(tokens==1)];
                    for(int t=0;t<tokens;++t){
                        float z=0;
                        for(int k=0;k<4;++k)z+=cols[t+k]*weights[4*c+k];
                        out[t*channels+c]=z/(1.f+expf(-z));
                        norms[t]+=out[t*channels+c]*out[t*channels+c];
                    }
                }
                if(h<dst->op_params[8])for(int t=0;t<tokens;++t){
                    float inv=1.f/sqrtf(norms[t]+eps);
                    for(int j=0;j<128;++j)out[t*channels+h*128+j]*=inv;
                }
            }
        };
        ggml_tensor *args[]={history,qkv_mixed,conv_kernel,indices,cell};
        conv_qkv_mix=ggml_custom_4d(ctx0,GGML_TYPE_F32,conv_channels,n_seq_tokens,1,1,args,5,cpu,1,nullptr);
        conv_qkv_mix->op_params[8]=2*num_k_heads;
        memcpy(conv_qkv_mix->op_params+9,&hparams.f_norm_rms_eps,4);
        conv_qkv_mix->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51424351;
    }else if(direct_conv){
        auto *old=build_rs(inp,conv_states_all,3*conv_channels,1);
        auto *cell=ggml_view_1d(ctx0,conv_states_all,3*conv_channels,inp->mctx->get_head()*conv_states_all->nb[1]);
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void*){
            const auto *old=(const float *)dst->src[0]->data,*x=(const float *)dst->src[1]->data;
            const auto *w=(const float *)dst->src[2]->data;
            auto *state=(float *)dst->src[3]->data,*out=(float *)dst->data;
            float eps;memcpy(&eps,dst->op_params+9,4);
            for(int h=ith;h<dst->ne[0]/128;h+=nth){
                float sum=0;
                for(int j=0;j<128;++j){
                    const int c=h*128+j;float a=old[3*c],b=old[3*c+1],d=old[3*c+2],e=x[c];
                    const float *k=w+4*c;float z=a*k[0]+b*k[1]+d*k[2]+e*k[3];
                    out[c]=z/(1.f+expf(-z));sum+=out[c]*out[c];
                    state[3*c]=b;state[3*c+1]=d;state[3*c+2]=e;
                }
                if(h<dst->op_params[8])for(int j=0;j<128;++j)out[h*128+j]/=sqrtf(sum+eps);
            }
        };
        ggml_tensor *args[]={old,qkv_mixed,conv_kernel,cell};
        conv_qkv_mix=ggml_custom_4d(ctx0,GGML_TYPE_F32,conv_channels,1,1,1,args,4,cpu,1,nullptr);
        conv_qkv_mix->op_params[8]=2*num_k_heads;
        memcpy(conv_qkv_mix->op_params+9,&hparams.f_norm_rms_eps,4);
        conv_qkv_mix->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51424353;
    }else{
    const bool is_replay_transpose = n_seq_tokens>8 && conv_input && conv_input->op==GGML_OP_CONT &&
        conv_input->src[0] && conv_input->src[0]->op==GGML_OP_TRANSPOSE &&
        conv_input->src[0]->nb[1]==sizeof(float) &&
        conv_input->src[0]->nb[0]==size_t(conv_channels)*sizeof(float);
    fused_conv=!direct_conv && !replay_conv && getenv("PHONE_CONV_QK") && n_seqs==1 &&
        (n_seq_tokens<=5 || (n_seq_tokens==8 && getenv("PHONE_EIGHT_ROW_NORMS")) || n_seq_tokens>8) && head_k_dim==128 &&
        head_v_dim==128 && conv_kernel_size==4 && conv_input->type==GGML_TYPE_F32 &&
        conv_kernel->type==GGML_TYPE_F32 && (conv_input->nb[0]==4 || is_replay_transpose) && ggml_is_contiguous(conv_kernel);
    if(fused_conv){
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void*){
            auto *input=dst->src[0];auto *kernel=(const float*)dst->src[1]->data;auto *out=(float*)dst->data;
            const int groups=dst->ne[0]/128;
            const int normalized=dst->op_params[8];
            float eps;memcpy(&eps,dst->op_params+9,4);
            for(int t=0;t<dst->ne[1];++t)for(int h=ith;h<groups;h+=nth){
                float sum=0;
                auto *o=out+(t*groups+h)*128;
                for(int i=0;i<128;++i){
                    int c=h*128+i;
                    auto *x=(const float*)((const char*)input->data+c*input->nb[1]+t*input->nb[0]);
                    float z=0;for(int j=0;j<4;++j)z+=x[j*(input->nb[0]/sizeof(float))]*kernel[c*4+j];
                    o[i]=z/(1.f+std::exp(-z));sum+=o[i]*o[i];
                }
                if(h<normalized)for(int i=0;i<128;++i)o[i]/=std::sqrt(sum+eps);
            }
        };

        // Replay already owns the channels-first [history|new] buffer used
        // for rollback. Read its transpose view directly in the Metal kernel.
        if(is_replay_transpose || (getenv("PHONE_CONV_VIEW") && n_seq_tokens==4 && conv_input->op==GGML_OP_CONT &&
           conv_input->src[0] && conv_input->src[0]->op==GGML_OP_TRANSPOSE && conv_input->src[0]->nb[1]==sizeof(float) &&
           conv_input->src[0]->nb[0]==size_t(conv_channels)*sizeof(float))){
            conv_input=conv_input->src[0];
        }
        ggml_tensor *args[]={conv_input,conv_kernel};
        conv_qkv_mix=ggml_custom_4d(ctx0,GGML_TYPE_F32,conv_channels,n_seq_tokens,1,1,args,2,cpu,1,nullptr);
        conv_qkv_mix->op_params[8]=2*num_k_heads;
        memcpy(conv_qkv_mix->op_params+9,&hparams.f_norm_rms_eps,4);
        conv_qkv_mix->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]=0x51424351;
    }else{
        ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
        cb(conv_output_proper, "conv_output_raw", il);

        ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
        cb(conv_output_silu, "conv_output_silu", il);

        conv_qkv_mix = conv_output_silu;
    }
    }

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    if(!fused_conv && !direct_conv && !replay_conv){
    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor *attn_out_norm=nullptr;
    auto *gamma=model.layers[il].ssm_norm;
    if(getenv("PHONE_GDN_NORM") && n_seq_tokens==1 && n_seqs==1 && inp->rs_in_place && !cparams.n_rs_seq && !cparams.rs_replay &&
       head_k_dim==128 && head_v_dim==128 && gate->ne[0]==1 && q_conv->nb[0]==4 && k_conv->nb[0]==4 && v_conv->nb[0]==4 &&
       ggml_is_contiguous(state) && state->type==GGML_TYPE_F32 && z->type==GGML_TYPE_F32 && z->nb[0]==4 &&
       gamma->type==GGML_TYPE_F32 && ggml_nelements(gamma)==128 && ggml_is_contiguous(gamma) &&
       ggml_is_contiguous(gate) && ggml_is_contiguous(beta)){
        auto *cell=ggml_view_1d(ctx0,ssm_states_all,hparams.n_embd_s(),inp->mctx->get_head()*ssm_states_all->nb[1]);
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            auto in=[&](int i){return (const float *)dst->src[i]->data;};
            auto *cell=(float *)dst->src[8]->data,*out=(float *)dst->data;float eps;
            memcpy(&eps,dst->op_params+8,4);
            for(int h=ith;h<dst->ne[1];h+=nth){
                const float *q=in(0)+(h%dst->src[0]->ne[1])*dst->src[0]->nb[1]/4;
                const float *k=in(1)+(h%dst->src[1]->ne[1])*dst->src[1]->nb[1]/4;
                const float *v=in(2)+h*dst->src[2]->nb[1]/4;
                float decay=expf(in(3)[h]),sq=0;
                for(int r=0;r<128;++r){
                    int o=(h*128+r)*128;float prev[128],dot=0,res=0;
                    for(int j=0;j<128;++j){prev[j]=in(5)[o+j]*decay;dot+=prev[j]*k[j];}
                    float delta=(v[r]-dot)*in(4)[h];
                    for(int j=0;j<128;++j){float next=prev[j]+k[j]*delta;cell[o+j]=next;res+=next*q[j];}
                    float y=res/sqrtf(128.f);out[h*128+r]=y;sq+=y*y;
                }
                float inv=1.f/sqrtf(sq/128.f+eps);
                for(int j=0;j<128;++j)out[128*h+j]=(out[128*h+j]*inv)*in(7)[j]/(1.f+expf(-in(6)[128*h+j]));
            }
        };
        ggml_tensor *args[]={q_conv,k_conv,v_conv,gate,beta,state,z,gamma,cell};
        attn_out_norm=ggml_custom_4d(ctx0,GGML_TYPE_F32,128,num_v_heads,1,1,args,9,cpu,GGML_N_TASKS_MAX,nullptr);
        memcpy(attn_out_norm->op_params+8,&eps_norm,4);
        attn_out_norm->op_params[GGML_MAX_OP_PARAMS/4-1]=0x5142534e;
    }else{
        auto *output=build_recurrent_attn(inp,ssm_states_all,q_conv,k_conv,v_conv,gate,beta,state,il);
        auto *z_2d=ggml_view_4d(ctx0,z,head_v_dim,num_v_heads,n_seq_tokens,n_seqs,
                ggml_row_size(z->type,head_v_dim),z->nb[1],z->nb[1]*n_seq_tokens,0);
        attn_out_norm=build_norm_gated(output,gamma,z_2d,il);
    }

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il,ggml_tensor *router_logits) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    auto shared_expert=[&](){
        ggml_tensor *ffn_shexp;
        auto joined=model.phone_joined.find(model.layers[il].ffn_gate_shexp);
        auto *g=model.layers[il].ffn_gate_shexp,*u=model.layers[il].ffn_up_shexp;
        auto *down=model.layers[il].ffn_down_shexp,*score=model.layers[il].ffn_gate_inp_shexp;
        const char *pair_width=getenv("PHONE_SHARED_PAIR_WIDTH");
        if(getenv("PHONE_SHARED_PAIR") && (!pair_width || cur->ne[1]==atoi(pair_width)) && cur->ne[1]<=5 && cur->type==GGML_TYPE_F32 &&
           loras->empty() && g && u && down && score && g->type==GGML_TYPE_Q4_0 && u->type==g->type && down->type==g->type &&
           score->type==GGML_TYPE_F32 && ggml_nelements(score)==2048 && g->ne[0]==2048 && g->ne[1]==512 &&
           ggml_are_same_shape(g,u) && down->ne[0]==512 && down->ne[1]==2048 && ggml_is_contiguous(cur) &&
           ggml_is_contiguous(g) && ggml_is_contiguous(u) && ggml_is_contiguous(down) && ggml_is_contiguous(score) &&
           hparams.swiglu_clamp_shexp[il]<=1e-6f && !get_weight_scale(g) && !get_weight_scale(u) && !get_weight_scale(down) &&
           !get_weight_scale(score) && !get_input_scale(g) && !get_input_scale(u) && !get_input_scale(score) &&
           !get_input_scale(down) && build_hadamard_input(g,cur)==cur && build_hadamard_input(u,cur)==cur &&
           build_hadamard_input(score,cur)==cur){
            auto cpu_glu=[](ggml_tensor *dst,int ith,int nth,void*){
                float gate_row[2048],up_row[2048];const auto unpack=ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float;
                for(int r=ith;r<=512;r+=nth){
                    if(r<512){
                        unpack((const char *)dst->src[0]->data+r*dst->src[0]->nb[1],gate_row,2048);
                        unpack((const char *)dst->src[1]->data+r*dst->src[1]->nb[1],up_row,2048);
                    }
                    for(int t=0;t<dst->ne[1];++t){
                        const auto *x=(const float*)dst->src[2]->data+2048*t;
                        float g=0,u=0;
                        if(r==512){
                            const auto *w=(const float*)dst->src[3]->data;
                            for(int k=0;k<2048;++k)g+=w[k]*x[k];
                            ((float*)dst->data)[512*dst->ne[1]+t]=1.f/(1.f+expf(-g));
                        }else{
                            for(int k=0;k<2048;++k){g+=gate_row[k]*x[k];u+=up_row[k]*x[k];}
                            ((float*)dst->data)[512*t+r]=u*(g/(1.f+expf(-g)));
                        }
                    }
                }
            };
            ggml_tensor *input[]={g,u,cur,score};
            auto *joint=ggml_custom_4d(ctx0,GGML_TYPE_F32,513,cur->ne[1],1,1,input,4,cpu_glu,1,nullptr);
            joint->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425370;
            auto *act=ggml_view_2d(ctx0,joint,512,cur->ne[1],512*sizeof(float),0);
            if(const char *mode=getenv("PHONE_SHARED_HYBRID");mode && cur->ne[1]==4){
                auto *projection=build_lora_mm(down,act);
                auto *gain=atoi(mode)==1?ggml_view_2d(ctx0,joint,1,cur->ne[1],sizeof(float),512*cur->ne[1]*sizeof(float)):
                            ggml_sigmoid(ctx0,build_lora_mm(score,cur));
                auto *out=ggml_mul(ctx0,projection,gain);
                cb(out,"ffn_shexp_gated",il);return out;
            }
            if(build_hadamard_input(down,act)==act){
                auto cpu_down=[](ggml_tensor *dst,int ith,int nth,void*){
                    float w[512];auto *bank=dst->src[0];auto *act=(const float *)dst->src[1]->data;
                    for(int r=ith;r<2048;r+=nth){
                        ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float((const char *)bank->data+r*bank->nb[1],w,512);
                        for(int t=0;t<dst->ne[1];++t){
                            float v=0;for(int k=0;k<512;++k)v+=w[k]*act[512*t+k];
                            ((float*)dst->data)[2048*t+r]=v*act[512*dst->ne[1]+t];
                        }
                    }
                };
                const bool exact=getenv("PHONE_SHARED_EXACT") && cur->ne[1]==4;
                ggml_tensor *params[]={down,joint,act};
                auto *out=ggml_custom_4d(ctx0,GGML_TYPE_F32,2048,cur->ne[1],1,1,params,exact?3:2,cpu_down,1,nullptr);
                out->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425371;
                cb(out,"ffn_shexp_gated",il);return out;
            }
        }
        if((getenv("PHONE_SHARED_GLU") || (getenv("PHONE_SHARED_GLU_FOUR") && cur->ne[1]>=2 && cur->ne[1]<=5 && g && g->ne[1]==512)) && cur->ne[1]<=5 && loras->empty() && cur->type==GGML_TYPE_F32 &&
           ggml_is_contiguous(cur) && g && u && ggml_are_same_shape(g,u) && g->type==GGML_TYPE_Q4_0 && u->type==g->type &&
           g->ne[0]==2048 && g->ne[1]%4==0 && ggml_is_contiguous(g) && ggml_is_contiguous(u) && hparams.swiglu_clamp_shexp[il]<=1e-6f &&
           !get_weight_scale(g) && !get_weight_scale(u) && !get_input_scale(g) && !get_input_scale(u) &&
           build_hadamard_input(g,cur)==cur && build_hadamard_input(u,cur)==cur){
            auto cpu=[](ggml_tensor *dst,int ith,int nth,void*){
                float gv[2048],uv[2048];const auto unpack=ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float;
                for(int r=ith;r<dst->ne[0];r+=nth){
                    unpack((const char *)dst->src[0]->data+r*dst->src[0]->nb[1],gv,2048);
                    unpack((const char *)dst->src[1]->data+r*dst->src[1]->nb[1],uv,2048);
                    for(int t=0;t<dst->ne[1];++t){
                        auto *v=(const float *)((const char *)dst->src[2]->data+t*dst->src[2]->nb[1]);
                        float gate=0,up=0;for(int k=0;k<2048;++k){gate+=gv[k]*v[k];up+=uv[k]*v[k];}
                        ((float*)dst->data)[t*dst->ne[0]+r]=up*(gate/(1.f+expf(-gate)));
                    }
                }
            };
            ggml_tensor *args[]={g,u,cur};
            auto *act=ggml_custom_4d(ctx0,GGML_TYPE_F32,g->ne[1],cur->ne[1],1,1,args,3,cpu,1,nullptr);
            act->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425355;
            ffn_shexp=build_lora_mm(model.layers[il].ffn_down_shexp,act);
        }else if (cur->ne[1]<=5 && loras->empty() && joined!=model.phone_joined.end() && hparams.swiglu_clamp_shexp[il]<=1e-6f) {
            auto *gate_up=build_lora_mm(joined->second,cur);
            auto *activated=ggml_swiglu(ctx0,gate_up);
            ffn_shexp=build_lora_mm(model.layers[il].ffn_down_shexp,activated);
            static bool seen=false;
            if(!seen){seen=true;printf("shared_gate_up_active=1\n");}
        } else ffn_shexp=build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        return ffn_shexp;
    };
    bool overlap=std::getenv("PHONE_SHARED_WINDOW") && std::getenv("PHONE_PIPE") && cur->ne[1]<=(getenv("PHONE_PREFILL_EIGHT")?8:5) &&
                 model.layers[il].ffn_up_shexp!=nullptr;
    ggml_tensor *shared=nullptr;
    if(overlap){
        shared=shared_expert();
        extern void phone_router_shared_work(int,ggml_tensor *);
        phone_router_shared_work(il,shared);
    }
    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            router_logits, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    if(model.layers[il].ffn_up_shexp){
        cur=ggml_add(ctx0,moe_out,shared?shared:shared_expert());
        cb(cur,"ffn_out",il);
    }else cur=moe_out;
    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        const int64_t count=(int64_t)model.hparams.ple_n_heads*params.ubatch.n_tokens;
        return gathered?gathered->ne[1]==count:rows->ne[0]==count;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    ggml_tensor *gathered=nullptr;
    std::vector<float> row_values;
    std::vector<uint8_t> raw_rows;

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

// The PLE rows of one token: hash its n-gram context into one row per head.
// prev(s) is the token s positions back, or a negative id when there is none.
template <class Prev>
static void qwen4exp_ple_rows(const llama_hparams & hparams, llama_token token, Prev prev, int32_t * out) {
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    // an EOS in the window resets everything at or before it
    // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
    // the EOS of the token itself does not cut its own context, as in the reference
    std::array<int64_t, LLAMA_MAX_PLE_NGRAM> ctx{};
    ctx[0] = token;
    bool cut = false;
    for (int64_t s = 1; s < n_gram; ++s) {
        const llama_token t = cut ? LLAMA_TOKEN_NULL : prev(s);
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int64_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
        for (int64_t j = 1; j < n; ++j) {
            mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
        }
        const int64_t base = (n - 2) * per_gram;
        for (int64_t g = 0; g < per_gram; ++g) {
            const int64_t h_i = base + g;
            out[h_i] = (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
        }
    }
}

#ifdef __APPLE__
// Bounded rolling background PLE prefetcher (<= 8,192 tokens = 5.24 MB ring buffer) so
// both live prefill and multi-window layerArchive prefill (33.6K..1M) stream PLE rows
// asynchronously in the background while Metal executes earlier batches/windows.
namespace {
struct ple_prefetch {
    static constexpr int64_t kRingCap = 8192;

    std::mutex lock;
    std::condition_variable ready;
    std::condition_variable space;
    std::thread worker;
    std::atomic<bool> stop{false};
    const llama_model * model = nullptr;
    int64_t first = 0, count = 0, done = 0, consumed = 0, ring_cap = 0, heads = 0, tok_base = 0;
    size_t row_bytes = 0;
    bool failed = false;
    std::vector<int32_t> tokens;
    std::vector<int32_t> idx;
    std::vector<uint8_t> rows;

    ~ple_prefetch() { cancel(); }

    void cancel() {
        {
            std::lock_guard<std::mutex> hold(lock);
            stop.store(true, std::memory_order_relaxed);
        }
        space.notify_all();
        if (worker.joinable()) worker.join();
        std::lock_guard<std::mutex> hold(lock);
        stop.store(false, std::memory_order_relaxed);
        model = nullptr;
        first = count = done = consumed = ring_cap = heads = tok_base = 0;
        row_bytes = 0;
        failed = false;
        std::vector<int32_t>().swap(tokens);
        std::vector<int32_t>().swap(idx);
        std::vector<uint8_t>().swap(rows);
    }

    void copy_batch(const llama_model & m, const llama_pos * pos_arr, int64_t n_tokens,
                    const int32_t * want_idx, uint8_t * dst_raw,
                    std::vector<int32_t> & missing_rows, std::vector<size_t> & missing_at) {
        std::unique_lock<std::mutex> hold(lock);
        if (model != &m || count <= 0 || ring_cap <= 0 || !pos_arr) {
            const int64_t h_cnt = m.hparams.ple_n_heads;
            hold.unlock();
            for (int64_t i = 0; i < n_tokens * h_cnt; ++i) {
                missing_rows.push_back(want_idx[i]);
                missing_at.push_back(size_t(i));
            }
            return;
        }
        int64_t max_retired = consumed;
        for (int64_t i = 0; i < n_tokens; ++i) {
            const int64_t j = int64_t(pos_arr[i]) - first;
            if (j < consumed || j >= count) {
                for (int64_t h = 0; h < heads; ++h) {
                    const size_t at = size_t(i * heads + h);
                    missing_rows.push_back(want_idx[at]);
                    missing_at.push_back(at);
                }
                continue;
            }
            if (j >= consumed + ring_cap) {
                consumed = j - ring_cap + 1;
                max_retired = std::max(max_retired, consumed);
                space.notify_one();
            }
            if (done <= j && !failed) {
                const int64_t last_j = int64_t(pos_arr[n_tokens - 1]) - first + 1;
                const int64_t wait_for = std::max(j + 1, std::min({count, consumed + ring_cap, last_j}));
                ready.wait(hold, [&] { return done >= wait_for || failed; });
            }
            const int64_t slot = j % ring_cap;
            if (!failed) {
                const int32_t * got = idx.data() + slot * heads;
                const int32_t * want = want_idx + i * heads;
                bool all_match = true;
                for (int64_t h = 0; h < heads; ++h) {
                    if (got[h] != want[h]) { all_match = false; break; }
                }
                if (all_match) {
                    memcpy(dst_raw + size_t(i * heads) * row_bytes,
                           rows.data() + size_t(slot * heads) * row_bytes,
                           size_t(heads) * row_bytes);
                } else {
                    for (int64_t h = 0; h < heads; ++h) {
                        const size_t at = size_t(i * heads + h);
                        if (got[h] == want[h]) {
                            memcpy(dst_raw + at * row_bytes,
                                   rows.data() + size_t(slot * heads + h) * row_bytes,
                                   row_bytes);
                        } else {
                            missing_rows.push_back(want[h]);
                            missing_at.push_back(at);
                        }
                    }
                }
            } else {
                for (int64_t h = 0; h < heads; ++h) {
                    const size_t at = size_t(i * heads + h);
                    missing_rows.push_back(want_idx[at]);
                    missing_at.push_back(at);
                }
            }
            max_retired = std::max(max_retired, j + 1);
        }
        if (max_retired > consumed) {
            consumed = max_retired;
            hold.unlock();
            space.notify_one();
        }
    }
};
ple_prefetch & ple_prefetcher() {
    static ple_prefetch state;
    return state;
}
}

extern "C" void millie_flash_cancel_ple() { ple_prefetcher().cancel(); }

extern "C" void millie_flash_prefetch_ple(const llama_model * model, const int32_t * ids, int n_ids, int first) {
    auto & state = ple_prefetcher();
    state.cancel();
    const auto & hparams = model->hparams;
    const ggml_tensor * table = model->per_layer_tok_embd;
    if (!table || !table->data || hparams.ple_n_heads <= 0 || first >= n_ids) return;
    const int64_t heads = hparams.ple_n_heads;
    const int64_t n_prev = std::max<int64_t>(2, int64_t(hparams.ple_ngram_size) - 1);
    const int64_t tok_base = std::max<int64_t>(0, int64_t(first) - n_prev);
    state.model = model;
    state.first = first;
    state.count = n_ids - first;
    state.done = 0;
    state.consumed = 0;
    state.ring_cap = std::min<int64_t>(state.count, ple_prefetch::kRingCap);
    state.heads = heads;
    state.tok_base = tok_base;
    state.row_bytes = ggml_row_size(table->type, table->ne[0]);
    state.tokens.assign(ids + tok_base, ids + n_ids);
    state.idx.resize(state.ring_cap * heads);
    state.rows.resize(state.idx.size() * state.row_bytes);
    state.worker = std::thread([&state, table, &hparams] {
        constexpr int64_t chunk = 128;
        for (int64_t start = 0; start < state.count; ) {
            const int64_t slot = start % state.ring_cap;
            const int64_t n = std::min({chunk, state.count - start, state.ring_cap - slot});
            {
                std::unique_lock<std::mutex> hold(state.lock);
                state.space.wait(hold, [&] {
                    return state.stop.load(std::memory_order_relaxed) || (start + n - state.consumed <= state.ring_cap);
                });
                if (state.stop.load(std::memory_order_relaxed)) return;
            }
            int32_t * dst_idx = state.idx.data() + slot * state.heads;
            for (int64_t k = 0; k < n; ++k) {
                const int64_t pos = state.first + start + k;
                qwen4exp_ple_rows(hparams, state.tokens[pos - state.tok_base],
                                  [&](int64_t s) { return pos - s >= state.tok_base ? state.tokens[pos - s - state.tok_base] : LLAMA_TOKEN_NULL; },
                                  dst_idx + k * state.heads);
            }
            const bool ok = phone_gather_rows(table->data, table->nb[1], state.row_bytes, dst_idx,
                                              n * state.heads, state.rows.data() + size_t(slot * state.heads) * state.row_bytes);
            {
                std::lock_guard<std::mutex> hold(state.lock);
                if (!ok) { state.failed = true; state.ready.notify_all(); return; }
                state.done = start + n;
            }
            state.ready.notify_all();
            start += n;
        }
    });
}
// Wait until the rows of the first count prompt tokens are in, so that the expert seed
// reads queued next do not compete with the first batch's PLE reads.
extern "C" void millie_flash_wait_ple(int count) {
    auto & state = ple_prefetcher();
    std::unique_lock<std::mutex> hold(state.lock);
    const int64_t limit = std::min<int64_t>({int64_t(count), state.count, state.consumed + state.ring_cap});
    state.ready.wait(hold, [&] { return state.failed || state.done >= limit; });
}
#endif

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
        qwen4exp_ple_rows(hparams, tok_of(i), [&](int64_t s) { return prev[i*n_prev + (n_prev - s)]; }, idx.data() + i*n_heads);
    }

    // A wide batch reads its rows with concurrent aligned reads. Faulting thousands of
    // random rows of the mapped table one by one waits on each SSD request in turn.
    const char *read_rows=nullptr;
#ifdef __APPLE__
    if(gathered && n_tokens>8 && getenv("PHONE_WIDE_PLE_PREFETCH")){
        auto *table=model.per_layer_tok_embd;
        const size_t row_bytes=ggml_row_size(table->type,table->ne[0]);
        raw_rows.resize(row_bytes*idx.size());
        std::vector<int32_t> missing_rows;
        std::vector<size_t> missing_at;
        ple_prefetcher().copy_batch(model,ubatch->pos,n_tokens,idx.data(),raw_rows.data(),missing_rows,missing_at);
        std::vector<uint8_t> fetched(missing_rows.size()*row_bytes);
        if(missing_rows.empty() || phone_gather_rows(table->data,table->nb[1],row_bytes,missing_rows.data(),missing_rows.size(),fetched.data())){
            for(size_t k=0;k<missing_at.size();++k)memcpy(raw_rows.data()+missing_at[k]*row_bytes,fetched.data()+k*row_bytes,row_bytes);
            read_rows=reinterpret_cast<const char *>(raw_rows.data());
        }
    }
#endif
    if(!read_rows){
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    if(gathered){
        auto *table=model.per_layer_tok_embd;
        auto convert=ggml_get_type_traits(table->type)->to_float;
        const bool q2=table->type==GGML_TYPE_I8 && table->ne[0]==40 && getenv("PHONE_FLASH_ROUTER");
        GGML_ASSERT(table->data && (q2 || (convert && table->ne[0]==gathered->ne[0])));
        const size_t dim=gathered->ne[0];
        const size_t row_bytes=ggml_row_size(table->type,table->ne[0]);
        row_values.resize(dim*idx.size());
        auto fetch=[&](size_t i){
            GGML_ASSERT(idx[i]>=0 && idx[i]<table->ne[1]);
            const auto *src=read_rows?read_rows+i*row_bytes:(const char *)table->data+idx[i]*table->nb[1];
            if(q2) {
                const auto *codes=reinterpret_cast<const uint8_t *>(src);
                float *dst_row=row_values.data()+i*dim;
#if defined(__aarch64__)
                const uint8x8_t m3=vdup_n_u8(3);
                const float32x4_t v_off=vdupq_n_f32(-1.5f);
                for(size_t group=0;group<4;++group) {
                    ggml_fp16_t half;memcpy(&half,src+32+2*group,2);
                    const float32x4_t v_scale=vdupq_n_f32(ggml_fp16_to_fp32(half));
                    const uint8x8_t raw=vld1_u8(codes+8*group);
                    const uint8x8_t c0=vand_u8(raw,m3);
                    const uint8x8_t c1=vand_u8(vshr_n_u8(raw,2),m3);
                    const uint8x8_t c2=vand_u8(vshr_n_u8(raw,4),m3);
                    const uint8x8_t c3=vshr_n_u8(raw,6);
                    const uint8x8x2_t z01=vzip_u8(c0,c1);
                    const uint8x8x2_t z23=vzip_u8(c2,c3);
                    const uint16x4x2_t q0=vzip_u16(vreinterpret_u16_u8(z01.val[0]),vreinterpret_u16_u8(z23.val[0]));
                    const uint16x4x2_t q1=vzip_u16(vreinterpret_u16_u8(z01.val[1]),vreinterpret_u16_u8(z23.val[1]));
                    auto store8=[&](float *out,uint8x8_t blk){
                        const uint16x8_t u16=vmovl_u8(blk);
                        const float32x4_t f0=vmulq_f32(vaddq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))),v_off),v_scale);
                        const float32x4_t f1=vmulq_f32(vaddq_f32(vcvtq_f32_u32(vmovl_high_u16(u16)),v_off),v_scale);
                        vst1q_f32(out,f0);
                        vst1q_f32(out+4,f1);
                    };
                    float *g_out=dst_row+32*group;
                    store8(g_out+ 0,vreinterpret_u8_u16(q0.val[0]));
                    store8(g_out+ 8,vreinterpret_u8_u16(q0.val[1]));
                    store8(g_out+16,vreinterpret_u8_u16(q1.val[0]));
                    store8(g_out+24,vreinterpret_u8_u16(q1.val[1]));
                }
#else
                for(size_t group=0;group<4;++group) {
                    ggml_fp16_t half;memcpy(&half,src+32+2*group,2);
                    float scale=ggml_fp16_to_fp32(half);
                    for(size_t j=0;j<32;++j) {
                        size_t col=group*32+j;
                        dst_row[col]=(((codes[col/4]>>(2*(col%4)))&3)-1.5f)*scale;
                    }
                }
#endif
            } else convert(src,row_values.data()+dim*i,dim);
        };
#ifdef __APPLE__
        if(idx.size()>=1024 || std::getenv("PHONE_PLE_PARALLEL")){
            constexpr size_t lanes=4;
            struct unpack_ctx { const decltype(fetch) * fn; size_t total; };
            unpack_ctx uctx{&fetch, idx.size()};
            dispatch_apply_f(lanes,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&uctx,
                [](void *p,size_t lane){
                    const auto &c=*static_cast<const unpack_ctx *>(p);
                    const size_t b0=(c.total*lane)/lanes, b1=(c.total*(lane+1))/lanes;
                    for(size_t i=b0;i<b1;++i)(*c.fn)(i);
                });
        }else
#endif
        for(size_t i=0;i<idx.size();++i)fetch(i);
        ggml_backend_tensor_set(gathered,row_values.data(),0,row_values.size()*sizeof(float));
        return;
    }
    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    ggml_tensor *emb=nullptr;
    if(getenv("PHONE_FLASH_ROUTER") || (std::getenv("PHONE_PLE_GATHER") && model.per_layer_tok_embd->type==GGML_TYPE_Q4_0 && n_tokens<=5)){
        emb=ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,hparams.ple_head_dim,n_heads*n_tokens);
        ple_inp->gathered=emb;
        ggml_set_input(emb);
    }else{
        ple_inp->rows=ggml_new_tensor_1d(ctx0,GGML_TYPE_I32,n_heads*n_tokens);
        ggml_set_input(ple_inp->rows);
        emb=ggml_get_rows(ctx0,model.per_layer_tok_embd,ple_inp->rows);
    }
    res->add_input(std::move(ple_inp));
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    auto *gamma=model.layers[il].ple_norm_conv;
    if(((getenv("PHONE_PLE_PREP") && n_tokens<=5) || (n_tokens==8 && getenv("PHONE_FUSE_EIGHT"))) && n_embd==2048 && hc==4 &&
       key->type==GGML_TYPE_F32 && query->type==GGML_TYPE_F32 && value->type==GGML_TYPE_F32 &&
       gamma->type==GGML_TYPE_F32 && ggml_nelements(gamma)==hc_dim && ggml_is_contiguous(gamma) &&
       ggml_is_contiguous(key) && ggml_is_contiguous(query) && ggml_is_contiguous(value)){
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            const auto *k=(const float *)dst->src[0]->data,*q=(const float *)dst->src[1]->data;
            const auto *v=(const float *)dst->src[2]->data,*w=(const float *)dst->src[3]->data;
            float *raw=(float *)dst->data,*norm=raw+8192*dst->ne[2];float eps;
            memcpy(&eps,dst->op_params+8,sizeof(eps));
            for(int row=ith;row<4*dst->ne[2];row+=nth){
                float sum=0;int offset=row*2048;
                for(int c=0;c<2048;++c)sum+=k[offset+c]*q[offset+c];
                sum*=1.f/sqrtf(2048.f);
                float signed_root=(sum>0?1.f:sum<0?-1.f:0.f)*sqrtf(std::max(1e-6f,fabsf(sum)));
                float gate=1.f/(1.f+expf(-signed_root)),sq=0;
                for(int c=0;c<2048;++c){float y=gate*v[row/4*2048+c];raw[offset+c]=y;sq+=y*y;}
                float scale=1.f/sqrtf(sq/2048.f+eps);
                for(int c=0;c<2048;++c)norm[offset+c]=(raw[offset+c]*scale)*w[row%4*2048+c];
            }
        };
        ggml_tensor *args[]={key,query,value,gamma};
        auto *pair=ggml_custom_4d(ctx0,GGML_TYPE_F32,n_embd,hc,n_tokens,2,args,4,cpu,1,nullptr);
        memcpy(pair->op_params+8,&hparams.f_norm_rms_eps,sizeof(float));
        pair->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425047;
        gated=ggml_view_3d(ctx0,pair,n_embd,hc,n_tokens,pair->nb[1],pair->nb[2],0);
        normalized=ggml_view_2d(ctx0,pair,hc_dim,n_tokens,hc_dim*sizeof(float),pair->nb[3]);
    }

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    auto *ple_state=inp->mctx->get_p_l(il);
    auto *ple_w=model.layers[il].ple_conv1d;
    const bool replay=cparams.rs_replay;
    const int64_t capacity=hist+(replay?cparams.n_rs_seq+1:0);
    if(getenv("PHONE_PLE_DIRECT") && n_seqs==1 && (n_seq_tokens==1 || (replay && n_seq_tokens==4 && cparams.n_rs_seq>=3)) &&
       hist>0 && hist<=28 && ple_state->ne[0]==hc_dim*capacity && ple_state->type==GGML_TYPE_F32 &&
       normalized->type==GGML_TYPE_F32 && hidden->type==GGML_TYPE_F32 && gated->type==GGML_TYPE_F32 &&
       (ple_w->type==GGML_TYPE_F32 || ple_w->type==GGML_TYPE_F16) && ggml_is_contiguous(ple_w) &&
       ggml_is_contiguous(normalized) && ggml_is_contiguous(hidden) && ggml_is_contiguous(gated)){
        const int64_t written=hist+(n_seq_tokens==4?4:0);
        auto *old=build_rs(inp,ple_state,ple_state->ne[0],1);
        auto *cell=ggml_view_1d(ctx0,ple_state,written*hc_dim,inp->mctx->get_head()*ple_state->nb[1]);
        auto *idx=replay?(inp->rep_cols_r->ne[0]==hist?inp->rep_cols_r:inp->rep_cols_p):nullptr;
        GGML_ASSERT(!replay || (idx && idx->type==GGML_TYPE_I32 && idx->ne[0]==hist));
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            const float *old=(const float *)dst->src[0]->data,*x=(const float *)dst->src[1]->data;
            const auto *w=dst->src[2];
            const float *hidden=(const float *)dst->src[3]->data,*gated=(const float *)dst->src[4]->data;
            float *cell=(float *)dst->src[5]->data,*out=(float *)dst->data;
            const int *idx=dst->src[6]?(const int *)dst->src[6]->data:nullptr;
            int width=dst->ne[0]*dst->ne[1],tokens=dst->ne[2],hist=dst->op_params[8],dil=dst->op_params[9];
            int written=hist+(tokens==4?4:0);
            for(int c=ith;c<width;c+=nth){
                float cols[32];
                for(int j=0;j<hist;++j)cols[j]=old[idx?idx[j]*width+c:c*hist+j];
                for(int t=0;t<tokens;++t)cols[hist+t]=x[t*width+c];
                for(int j=0;j<written;++j)cell[idx?j*width+c:c*hist+j]=cols[hist+tokens-written+j];
                for(int t=0;t<tokens;++t){
                    float v=0;
                    for(int k=0;k<w->ne[0];++k){
                        int i=c*w->ne[0]+k;
                        float weight=w->type==GGML_TYPE_F32?((const float *)w->data)[i]:ggml_fp16_to_fp32(((const ggml_fp16_t *)w->data)[i]);
                        v+=weight*cols[t+k*dil];
                    }
                    int i=t*width+c;out[i]=hidden[i]+(gated[i]+v/(1.f+expf(-v)));
                }
            }
        };
        ggml_tensor *args[]={old,normalized,ple_w,hidden,gated,cell,idx};
        auto *result=ggml_custom_4d(ctx0,GGML_TYPE_F32,n_embd,hc,n_tokens,1,args,replay?7:6,cpu,1,nullptr);
        result->op_params[8]=hist;result->op_params[9]=dil;result->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425044;
        return result;
    }
    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    const bool ple_view=getenv("PHONE_PLE_VIEW") && padded->op==GGML_OP_CONT &&
        padded->src[0]->op==GGML_OP_TRANSPOSE && padded->src[0]->nb[1]==sizeof(float) &&
        padded->src[0]->nb[0]==hc_dim*sizeof(float);
    if(getenv("PHONE_PLE_CONV") && n_seqs==1 && (n_tokens<=5 || (n_tokens==8 && getenv("PHONE_STATE_EIGHT"))) && ggml_is_contiguous(padded) &&
       ggml_is_contiguous(w) && ggml_is_contiguous(gated) && ggml_is_contiguous(hidden) &&
       (w->type==GGML_TYPE_F32 || w->type==GGML_TYPE_F16) && padded->type==GGML_TYPE_F32 &&
       gated->type==GGML_TYPE_F32 && hidden->type==GGML_TYPE_F32){
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            const auto *a=dst->src[0],*w=dst->src[1];
            const float *p=(const float *)a->data,*h=(const float *)dst->src[2]->data,*g=(const float *)dst->src[3]->data;
            float *out=(float *)dst->data;const int width=dst->ne[0]*dst->ne[1];
            const int dilation=dst->op_params[8];
            for(int t=0;t<dst->ne[2];++t)for(int c=ith;c<width;c+=nth){
                float v=0;
                for(int k=0;k<w->ne[0];++k){
                    int i=c*w->ne[0]+k;
                    float weight=w->type==GGML_TYPE_F32?((const float *)w->data)[i]:ggml_fp16_to_fp32(((const ggml_fp16_t *)w->data)[i]);
                    v+=weight*p[(c*a->nb[1]+(t+k*dilation)*a->nb[0])/sizeof(float)];
                }
                int i=t*width+c;out[i]=h[i]+(g[i]+v/(1.f+expf(-v)));
            }
        };
        ggml_tensor *inputs[]={ple_view?padded->src[0]:padded,w,hidden,gated};
        auto *residual=ggml_custom_4d(ctx0,GGML_TYPE_F32,n_embd,hc,n_tokens,1,inputs,4,cpu,1,nullptr);
        residual->op_params[8]=dil;residual->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51425043;return residual;
    }
    ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
    ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
    ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
    ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
    ggml_tensor * conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
