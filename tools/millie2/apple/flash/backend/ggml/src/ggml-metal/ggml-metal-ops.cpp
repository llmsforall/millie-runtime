#include <atomic>
#include "ggml-metal-ops.h"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-metal-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-fusion.h"
#include "ggml-metal-tuning.h"

#include <cassert>
#include <algorithm>
#include <limits>
#include <cmath>

// Cached per graph, see ggml_metal_env.
#define getenv(name) ggml_metal_env(name)

// threadgroups needed to fill the GPU
// TODO: dedup
static constexpr int64_t GGML_METAL_MIN_THREADGROUPS = 128;

static thread_local const ggml_tensor *phone_output_tensor;
static thread_local ggml_metal_buffer_id phone_output_buffer;
static thread_local bool phone_output_bound;
extern "C" void phone_begin_direct_output(const ggml_tensor *t,ggml_metal_buffer_id buffer){
    phone_output_tensor=t;phone_output_buffer=buffer;phone_output_bound=false;
}
extern "C" bool phone_end_direct_output(){
    phone_output_tensor=nullptr;phone_output_buffer={};return phone_output_bound;
}
static const ggml_tensor *phone_prefill_ring_tensor=nullptr;
static ggml_metal_buffer_id phone_prefill_ring_buffer={nullptr,0};
static int phone_prefill_ring_slot=-1;
static bool phone_prefill_ring_consumed=false;
extern "C" void phone_bind_prefill_ring_buffer(const ggml_tensor *dst,ggml_backend_buffer_t ring_buf,int slot){
    if(!dst || !ring_buf || slot<0){
        phone_prefill_ring_tensor=nullptr;
        phone_prefill_ring_buffer={nullptr,0};
        phone_prefill_ring_slot=-1;
        phone_prefill_ring_consumed=false;
        return;
    }
    ggml_tensor dummy{};
    dummy.buffer=ring_buf;
    dummy.data=ggml_backend_buffer_get_base(ring_buf);
    ggml_metal_buffer_t ctx=(ggml_metal_buffer_t)ring_buf->context;
    phone_prefill_ring_tensor=dst;
    phone_prefill_ring_buffer=ggml_metal_buffer_get_id(ctx,&dummy);
    phone_prefill_ring_slot=slot;
    phone_prefill_ring_consumed=false;
}
extern "C" int phone_take_consumed_prefill_ring_slot(){
    if(!phone_prefill_ring_consumed || phone_prefill_ring_slot<0)return -1;
    const int s=phone_prefill_ring_slot;
    phone_prefill_ring_tensor=nullptr;
    phone_prefill_ring_buffer={nullptr,0};
    phone_prefill_ring_slot=-1;
    phone_prefill_ring_consumed=false;
    return s;
}
static ggml_metal_buffer_id ggml_metal_get_buffer_id(const ggml_tensor * t) {
    if (!t) {
        return { nullptr, 0 };
    }

    if(t==phone_output_tensor){phone_output_bound=true;return phone_output_buffer;}
    if(t==phone_prefill_ring_tensor){phone_prefill_ring_consumed=true;return phone_prefill_ring_buffer;}
    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t) buffer->context;

    auto bid=ggml_metal_buffer_get_id(ctx,t);
    static const int mode=getenv("PHONE_PRIVATE_WEIGHTS")?atoi(getenv("PHONE_PRIVATE_WEIGHTS")):0;
    if(mode && t->op==GGML_OP_NONE && !t->view_src && (t->type==GGML_TYPE_Q4_0 || t->type==GGML_TYPE_Q3_K) &&
       t->ne[2]==1 && t->ne[3]==1 && ggml_is_contiguous(t) && ggml_backend_buffer_get_usage(buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS){
        const bool head=(mode&1) && strcmp(t->name,"output.weight")==0;
        const bool recurrent=(mode&2) && (strstr(t->name,".attn_qkv.weight") || strstr(t->name,".attn_gate.weight") || strstr(t->name,".ssm_out.weight"));
        if(head || recurrent)return phone_private_weight(bid,t);
    }
    return bid;
}

struct ggml_metal_op {
    ggml_metal_op(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        ggml_metal_fusion_info * finfo,
        int  idx_start,
        int  idx_end,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph) {
        this->dev             = dev;
        this->lib             = ggml_metal_device_get_library(dev);
        this->enc             = ggml_metal_encoder_init(cmd_buf, use_concurrency);
        this->mem_ranges      = ggml_mem_ranges_init(debug_graph);
        this->finfo           = finfo;
        this->idx_start       = idx_start;
        this->idx_end         = idx_end;
        this->use_concurrency = use_concurrency;
        this->use_capture     = use_capture;
        this->debug_graph     = debug_graph;
        this->gf              = gf;

        idxs.reserve(gf->n_nodes);

        // filter empty nodes
        // TODO: this can be removed when the allocator starts filtering them earlier
        //       https://github.com/ggml-org/llama.cpp/pull/16130#issuecomment-3327905830
        for (int i = idx_start; i < idx_end; i++) {
            if (!ggml_op_is_empty(gf->nodes[i]->op) && !ggml_is_empty(gf->nodes[i])) {
                idxs.push_back(i);
            }
        }
    }

    ~ggml_metal_op() {
        ggml_metal_encoder_end_encoding(this->enc);
        ggml_metal_encoder_free(this->enc);
        ggml_mem_ranges_free(this->mem_ranges);
    }

    int full_index(int i) const {return i<n_nodes()?idxs.at(i):idx_end;}

    ggml_tensor * next_gf_node(int i) const {
        for (int k = full_index(i) + 1; k < gf->n_nodes; ++k) {
            if (!ggml_op_is_empty(gf->nodes[k]->op) && !ggml_is_empty(gf->nodes[k])) {
                return gf->nodes[k];
            }
        }
        return nullptr;
    }

    ggml_tensor * prev_gf_node(int i) const {
        for (int k = full_index(i) - 1; k >= 0; --k) {
            if (!ggml_op_is_empty(gf->nodes[k]->op) && !ggml_is_empty(gf->nodes[k])) {
                return gf->nodes[k];
            }
        }
        return nullptr;
    }

    int n_nodes() const {
        return idxs.size();
    }

    ggml_tensor * node(int i) const {
        assert(i >= 0 && i < (int) idxs.size());
        return ggml_graph_node(gf, idxs[i]);
    }

    // consult the fusion table for the longest pattern starting at i0
    // returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes
    const ggml_metal_fusion * can_fuse(int i0, enum ggml_metal_fusion_mode mode, int * n_out) const {
        assert(use_fusion());
        assert(i0 >= 0 && i0 < n_nodes());

        return ggml_metal_fusion_next(gf, idxs.data(), (int) idxs.size(), i0, mode, n_out);
    }

    // whether to attempt fusion; the toggle lives in the shared fusion debugging context owned
    // by the device (initialized from GGML_METAL_FUSION_DISABLE, overridable by the test)
    bool use_fusion() const {
        return ggml_metal_fusion_info_enabled(finfo);
    }

    // record that a fusion fired, indexed by the matching table entry
    void count_fusions(const ggml_metal_fusion * fusion) const {
        ggml_metal_fusion_info_count_fusion(finfo, fusion);
    }

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;
    ggml_metal_encoder_t enc;
    ggml_mem_ranges_t    mem_ranges;

    // shared fusion debugging context
    ggml_metal_fusion_info * finfo;

    int gate_phase=0;
    int down_phase=0;
    void *down_buffer=nullptr;
    bool use_concurrency;
    bool use_capture;

    int debug_graph;

private:
    ggml_cgraph * gf;

    int idx_start;
    int idx_end;

    // non-empty node indices
    std::vector<int> idxs;
};

ggml_metal_op_t ggml_metal_op_init(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        ggml_metal_fusion_info * finfo,
        int idx_start,
        int idx_end,
        bool use_concurrency,
        bool use_capture,
        int debug_graph) {
    ggml_metal_op_t res = new ggml_metal_op(
        dev,
        cmd_buf,
        gf,
        finfo,
        idx_start,
        idx_end,
        use_concurrency,
        use_capture,
        debug_graph);

    return res;
}

static std::atomic<const ggml_tensor *> g_phone_prev_split_tail{nullptr};

void phone_note_metal_split_tail(const struct ggml_cgraph * gf) {
    if (!gf || gf->n_nodes <= 0) {
        g_phone_prev_split_tail.store(nullptr, std::memory_order_relaxed);
        return;
    }
    for (int k = gf->n_nodes - 1; k >= 0; --k) {
        const ggml_tensor * t = gf->nodes[k];
        if (t && !ggml_op_is_empty(t->op) && !ggml_is_empty(t)) {
            g_phone_prev_split_tail.store(t, std::memory_order_relaxed);
            return;
        }
    }
    g_phone_prev_split_tail.store(nullptr, std::memory_order_relaxed);
}

void phone_set_down_phase(ggml_metal_op_t ctx,int phase,void *buffer){ctx->down_phase=phase;ctx->down_buffer=buffer;}
void phone_record_commands(ggml_metal_op_t op,void *program){phone_encoder_record(op->enc,program);}
void phone_set_gate_phase(ggml_metal_op_t ctx,int phase){ctx->gate_phase=phase;}
int phone_fused_index(ggml_metal_op_t ctx,int offset){
    return ctx->full_index(offset);
}
void ggml_metal_op_free(ggml_metal_op_t ctx) {
    delete ctx;
}

int ggml_metal_op_n_nodes(ggml_metal_op_t ctx) {
    return ctx->n_nodes();
}

static bool ggml_metal_op_concurrency_reset(ggml_metal_op_t ctx) {
    if (!ctx->mem_ranges) {
        return true;
    }

    ggml_metal_encoder_memory_barrier(ctx->enc);

    ggml_mem_ranges_reset(ctx->mem_ranges);

    return true;
}

static bool ggml_metal_op_concurrency_check(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return false;
    }

    return ggml_mem_ranges_check(ctx->mem_ranges, node);
}

static bool ggml_metal_op_concurrency_add(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return true;
    }

    return ggml_mem_ranges_add(ctx->mem_ranges, node);
}

static ggml_metal_pipeline_with_params phone_kernel(ggml_metal_library_t,const char *);
static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {
    struct ggml_tensor * node = ctx->node(idx);

    //GGML_LOG_INFO("%s: encoding node %3d, op = %8s\n", __func__, idx, ggml_op_name(node->op));

    if (ggml_is_empty(node)) {
        return 1;
    }

    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            {
                // noop -> next node
                if (ctx->debug_graph > 0) {
                    GGML_LOG_DEBUG("%s: node[%5d] - %-12s %s\n", __func__, idx, ggml_op_name(node->op), "(noop)");
                }
            } return 1;
        default:
            {
            } break;
    }

    if (!ggml_metal_device_supports_op(ctx->dev, node)) {
        GGML_LOG_ERROR("%s: error: unsupported op '%s'\n", __func__, ggml_op_desc(node));
        GGML_ABORT("unsupported op");
    }

    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 1;
    }

    int n_fuse = 1;

    // check if the current node can run concurrently with other nodes before it
    // the condition is that:
    //  - the current node cannot write to any previous src or dst ranges
    //  - the current node cannot read from any previous dst ranges
    //
    // if the condition is not satisfied, we put a memory barrier and clear all ranges
    // otherwise, we add the new ranges to the encoding context and process the node concurrently
    //
    {
        bool is_concurrent = ggml_metal_op_concurrency_check(ctx, node);

        if (is_concurrent && ctx->use_fusion()) {
            int n_fuse = 1;
            const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
            if (fusion) {
                // every node of the group contributes sources and destinations, check all of them
                for (int j = 0; j < n_fuse; ++j) {
                    if (!ggml_mem_ranges_check(ctx->mem_ranges, ctx->node(idx + j))) {
                        is_concurrent = false;
                        break;
                    }
                }
            }
        }

        if (!is_concurrent) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        if (ctx->debug_graph > 0) {
            GGML_LOG_DEBUG("%s: node[%5d] - %-12s %-12s %s\n", __func__, idx, ggml_op_name(node->op), ggml_get_name(node), is_concurrent ? "(concurrent)" : "");
        }
        if (ctx->debug_graph > 1) {
            GGML_TENSOR_LOCALS( int64_t, ne0, node->src[0], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb0, node->src[0], nb);
            GGML_TENSOR_LOCALS( int64_t, ne1, node->src[1], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb1, node->src[1], nb);
            GGML_TENSOR_LOCALS( int64_t, ne2, node->src[2], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb2, node->src[2], nb);
            GGML_TENSOR_LOCALS( int64_t, ne3, node->src[3], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb3, node->src[3], nb);
            GGML_TENSOR_LOCALS( int64_t, ne,  node,         ne);
            GGML_TENSOR_LOCALS(uint64_t, nb,  node,         nb);

            if (node->src[0]) {
                GGML_LOG_DEBUG("%s: src0 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[0]->type), ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03,
                        ggml_is_contiguous(node->src[0]), node->src[0]->name);
            }
            if (node->src[1]) {
                GGML_LOG_DEBUG("%s: src1 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[1]->type), ne10, ne11, ne12, ne13, nb10, nb11, nb12, nb13,
                        ggml_is_contiguous(node->src[1]), node->src[1]->name);
            }
            if (node->src[2]) {
                GGML_LOG_DEBUG("%s: src2 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[2]->type), ne20, ne21, ne22, ne23, nb20, nb21, nb22, nb23,
                        ggml_is_contiguous(node->src[2]), node->src[2]->name);
            }
            if (node->src[3]) {
                GGML_LOG_DEBUG("%s: src3 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[3]->type), ne30, ne31, ne32, ne33, nb30, nb31, nb32, nb33,
                        ggml_is_contiguous(node->src[3]), node->src[3]->name);
            }
            if (node) {
                GGML_LOG_DEBUG("%s: node - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], 1, %s\n", __func__, ggml_type_name(node->type), ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3,
                        node->name);
            }
        }
    }

    switch (node->op) {
        case GGML_OP_CONCAT:
            {
                n_fuse = ggml_metal_op_concat(ctx, idx);
            } break;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            {
                n_fuse = ggml_metal_op_bin(ctx, idx);
            } break;
        case GGML_OP_ADD_ID:
            {
                n_fuse = ggml_metal_op_add_id(ctx, idx);
            } break;
        case GGML_OP_REPEAT:
            {
                n_fuse = ggml_metal_op_repeat(ctx, idx);
            } break;
        case GGML_OP_ACC:
            {
                n_fuse = ggml_metal_op_acc(ctx, idx);
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_FILL:
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
            {
                n_fuse = ggml_metal_op_unary(ctx, idx);
            } break;
        case GGML_OP_SILU_BACK:
            {
                n_fuse = ggml_metal_op_silu_back(ctx, idx);
            } break;
        case GGML_OP_GLU:
            {
                n_fuse = ggml_metal_op_glu(ctx, idx);
            } break;
        case GGML_OP_SUM:
            {
                n_fuse = ggml_metal_op_sum(ctx, idx);
            } break;
        case GGML_OP_CUSTOM: {
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51483655){
                uint32_t cfg[]={uint32_t(node->op_params[8]),uint32_t(node->ne[0]),uint32_t(node->op_params[11])};
                if(node->type==GGML_TYPE_Q8_0){
                    cfg[1]=uint32_t(node->nb[1]);
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_copy_archive_q8"));
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),0);
                    ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),1);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[1]),2);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(2*cfg[0]+3)/4,1,1,128,1,1);
                    static bool seen=false;if(!seen){seen=true;puts("archive_metal_q8_copy=1");}
                    break;
                }
                const bool prefix=node->src[1]!=nullptr;
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,prefix?"phone_read_archive_prefix_q6":"phone_unpack_archive_q6"));
                if(prefix)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[1]),2);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),0);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),1);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,2*cfg[0],1,1,128,1,1);
                static bool seen[2]={};if(!seen[prefix]){seen[prefix]=true;puts(prefix?"archive_q6_prefix_gather=1":"archive_q6_metal_unpack=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51544b49){
                uint32_t cfg[]={uint32_t(node->ne[0]),uint32_t(node->src[1]->ne[1]/node->ne[1]),uint32_t(node->op_params[8])};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_tile_winner_ids"));
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[0]),0);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[1]),1);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),3);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(cfg[0]+127)/128,node->ne[1],1,128,1,1);
                static bool once=false;if(!once){once=true;puts("archive_tiled_selection=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51485352){
                uint32_t cols=node->ne[0];
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_order_pools"));
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[0]),0);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),1);
                ggml_metal_encoder_set_bytes(ctx->enc,&cols,sizeof(cols),2);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[1],1,1,256,1,1);
                static bool seen=false;if(!seen){seen=true;puts("archive_gpu_ordered_ids=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x52424d4d){
                GGML_ASSERT(node->src[0]->nb[0]==sizeof(float) && node->src[1]->nb[0]==sizeof(int32_t));
                struct { uint32_t tiles; uint32_t score_stride; } cfg{
                    uint32_t(node->ne[0]),
                    uint32_t(node->src[0]->nb[1]/sizeof(float))
                };
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_rba_moments"));
                for(int j=0;j<2;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
                ggml_metal_encoder_set_bytes(ctx->enc,&cfg,sizeof(cfg),3);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,cfg.tiles,node->ne[2],1,256,1,1);break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x52424253){
                struct { uint32_t cols; float bias; } cfg{uint32_t(node->ne[0]), 0.5f};
                if(node->op_params[0])memcpy(&cfg.bias,&node->op_params[0],sizeof(float));
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_rba_bonus"));
                for(int j=0;j<4;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_set_bytes(ctx->enc,&cfg,sizeof(cfg),5);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(cfg.cols+255)/256,1,1,256,1,1);
                static bool seen=false;if(!seen){seen=true;puts("rba_gpu_admission_bias=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x52424944){
                GGML_ASSERT(node->ne[0]==512 && node->src[0]->nb[0]==sizeof(int32_t) && node->src[1]->ne[0]==512 &&
                            node->src[0]->ne[1]==node->ne[1] && node->src[1]->ne[1]==node->ne[1]);
                uint32_t plan_stride=uint32_t(node->src[0]->nb[1]/sizeof(int32_t));
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_rba_active_ids"));
                for(int j=0;j<2;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
                ggml_metal_encoder_set_bytes(ctx->enc,&plan_stride,sizeof(plan_stride),3);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,8,node->ne[1],1,64,1,1);
                static bool seen=false;if(!seen){seen=true;puts("device_rba_rerank=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x52424950){
                auto *keys=node->src[0];
                GGML_ASSERT(keys->ne[0]==128 && (keys->type==GGML_TYPE_F32 || keys->type==GGML_TYPE_F16));
                uint32_t cfg[]={uint32_t(keys->nb[2]),uint32_t(keys->type==GGML_TYPE_F32)};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_pack_live_selector"));
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(keys),0);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),1);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),2);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[2],1,1,32,1,1);
                static bool seen=false;if(!seen){seen=true;puts("live_completed_selector_q8=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x52424938){
                const bool append_live=node->op_params[8]!=0;
                auto *q=node->src[0],*index=node->src[1],*plan=node->src[2],*live=node->src[3];
                if (append_live) {
                    live=plan;
                    plan=nullptr;
                    GGML_ASSERT(live && live->type==GGML_TYPE_F32 && live->nb[0]==sizeof(float) &&
                            live->ne[1]==q->ne[2] && node->ne[0]==index->ne[2]+live->ne[0]);
                }
                GGML_ASSERT(q->type==GGML_TYPE_F32 && q->ne[0]==128 && q->ne[1]==4 && index->type==GGML_TYPE_I8);
                const auto *props=ggml_metal_device_get_props(ctx->dev);
                const bool tensor_selector=append_live && index->ne[2]>=16384 && q->ne[2]%8==0 &&
                    q->nb[2]==q->ne[1]*q->nb[1] && props->has_tensor && props->has_bfloat;
                const bool wide_tensor=tensor_selector && q->ne[2]%32==0;
                const uint32_t groups=getenv("PHONE_WIDE_ARCHIVE_INDEX")?8:1;
                const bool three=!plan && !append_live && q->ne[2]==3 && index->ne[2]>=512 &&
                    getenv("PHONE_BATCH_RBA_GROUPED_KV");
                const bool four=three || (!plan && q->ne[2]%4==0 && (append_live || getenv("PHONE_FOUR_SELECTOR_QUERIES")));
                const bool paired=getenv("PHONE_Q8_PAIR_INDEX") && !plan &&
                    (q->ne[2]%2==0 || (!append_live && q->ne[2]==5 && index->ne[2]>=512));
                const uint32_t queries=four?4:paired?2:1;
                GGML_ASSERT(!plan || (plan->type==GGML_TYPE_I32 && plan->nb[0]==sizeof(int32_t) && plan->ne[1]==q->ne[2]));
                GGML_ASSERT(!plan || !live || (live->type==GGML_TYPE_F32 && live->nb[0]==sizeof(float) && live->ne[1]==q->ne[2]));
                uint32_t cfg[]={uint32_t(index->ne[2]),uint32_t(node->ne[0]),uint32_t(q->nb[2]/4),uint32_t(q->nb[1]/4),
                               uint32_t(plan!=nullptr),uint32_t(plan?plan->nb[1]/sizeof(int32_t):0),uint32_t(live && live->type==GGML_TYPE_F32),groups,queries,
                               uint32_t((append_live || plan) && live?live->nb[1]/sizeof(float):0),uint32_t(q->ne[2])};
                const bool native_round=!append_live && getenv("PHONE_NATIVE_SELECTOR_ROUND") && ggml_metal_device_get_props(ctx->dev)->has_bfloat;
                const bool staged=!plan && !append_live && !four && index->ne[2]>=512 && getenv("PHONE_STAGE_SELECTOR_KEYS");
                const char *kernel=four?(native_round?"phone_archive_score_q8_bfloat_four":"phone_archive_score_q8_four"):
                    (native_round?"phone_archive_score_q8_bfloat":"phone_archive_score_q8");
                if(staged)kernel=native_round?"phone_archive_score_q8_bfloat_staged":"phone_archive_score_q8_staged";
                const bool words=!plan && !append_live && !four && index->ne[2]>=512 && getenv("PHONE_WORD_SELECTOR_KEYS");
                if(words)kernel=native_round?"phone_archive_score_q8_bfloat_words":"phone_archive_score_q8_words";
                if(three)kernel=native_round?"phone_archive_score_q8_bfloat_three":"phone_archive_score_q8_three";
                if(append_live)kernel=four?"phone_archive_score_q8_append_four":"phone_archive_score_q8_append";
                if(tensor_selector)kernel=wide_tensor?"phone_archive_score_tensor_append_wide":"phone_archive_score_tensor_append";
                if(native_round && !plan && !append_live && !staged && !words && q->ne[2]==1 &&
                   index->ne[2]>=512 && getenv("PHONE_RBA_PRIORITY_READS"))
                    kernel="phone_archive_score_q8_bfloat_full_single";
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,kernel));
                if(staged){static bool seen=false;if(!seen){seen=true;puts("staged_full_selector_q8=1");}}
                if(words){static bool seen=false;if(!seen){seen=true;puts("word_full_selector_q8=1");}}
                if(four){static bool seen=false;if(!seen){seen=true;puts("q8_archive_score_queries_per_tile=4");}}
                if(native_round){static bool seen=false;if(!seen){seen=true;puts("native_bfloat_index_round=1");}}
                ggml_tensor *inputs[]={q,index,plan?plan:index,live?live:index};
                for(int j=0;j<4;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(inputs[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),5);
                if(tensor_selector) {
                    const int keys=wide_tensor?16:32;
                    const int queries=wide_tensor?32:8;
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(node->ne[0]+keys-1)/keys,node->ne[1]/queries,1,128,1,1);
                } else {
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(node->ne[0]+8*groups-1)/(8*groups),(node->ne[1]+queries-1)/queries,1,32*groups,1,1);
                }
                if(queries==2){static bool pair_seen=false;if(!pair_seen){pair_seen=true;puts("q8_archive_score_queries_per_tile=2");}}
                static bool seen[2]={};if(!seen[!!plan]){seen[!!plan]=true;printf("packed_archive_selector_q8=%s\n",plan?"residents":"full");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x52424653){
                const ggml_tensor *arch=node->src[1],*live=node->src[2],*q=node->src[3];
                GGML_ASSERT(arch->type==GGML_TYPE_F16 && (live->type==GGML_TYPE_F16 || live->type==GGML_TYPE_F32));
                uint32_t cfg[]={uint32_t(arch->ne[2]),uint32_t(live->nb[2]),uint32_t(live->type==GGML_TYPE_F32),uint32_t(q->nb[1])};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_rba_score_residents"));
                for(int j=0;j<5;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),5);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),6);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(node->ne[0]+31)/32,1,1,128,1,1);
                static bool seen=false;if(!seen){seen=true;puts("rba_fused_candidate_scores=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x52424b56){
                const ggml_tensor *arch=node->src[1],*live=node->src[2];
                GGML_ASSERT(arch->type==GGML_TYPE_F16 && (live->type==GGML_TYPE_F16 || live->type==GGML_TYPE_F32));
                uint32_t cfg[]={uint32_t(arch->ne[2]),uint32_t(live->ne[2]),uint32_t(live->nb[2]),uint32_t(live->type==GGML_TYPE_F32)};
                uint32_t max_rows=uint32_t(node->ne[2]);
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_rba_candidate_keys"));
                for(int j=0;j<3;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                ggml_metal_encoder_set_bytes(ctx->enc,&max_rows,sizeof(max_rows),5);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(node->ne[2]+7)/8,1,1,256,1,1);
                static bool seen=false;if(!seen){seen=true;puts("rba_candidate_only_index=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51484b56){
                uint32_t cfg[]={uint32_t(node->op_params[8]),uint32_t(node->op_params[9]),uint32_t(node->src[0]->ne[0]),
                    uint32_t(node->src[1]->ne[2]),uint32_t(node->src[3]->ne[1]),uint32_t(node->ne[0]),uint32_t(node->nb[3]/2),uint32_t(node->src[6]->type==GGML_TYPE_I8)};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_archive_gather"));
                if(cfg[7]){static bool once=false;if(!once){once=true;puts("archive_q6_mapped_gather=1");}}
                for(int j=0;j<7;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),7);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),8);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(cfg[0]+3)/4,node->ne[3],1,128,1,1);
                static bool logged=false;if(!logged){logged=true;puts("archive_gather_on_gpu=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51415257){
                uint32_t dims[]={uint32_t(node->ne[0]),uint32_t(node->ne[1]),uint32_t(node->src[0]->ne[0]),
                    uint32_t(node->src[1]->ne[1]),uint32_t(node->op_params[8])};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_indexed_attention_rows"));
                for(int j=0;j<4;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_set_bytes(ctx->enc,dims,sizeof(dims),5);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(dims[0]+63)/64,dims[1],1,64,1,1);
                static bool logged=false;if(!logged){logged=true;puts("indexed_attention_rows=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424248){
                const uint32_t rows=uint32_t(node->src[0]->ne[1]);
                auto w=ggml_metal_get_buffer_id(node->src[0]),x=ggml_metal_get_buffer_id(node->src[1]);
                auto dst=ggml_metal_get_buffer_id(node),norm=phone_head_suffix(w,rows);
                for(int pass=0;pass<3;++pass){
                    const int head_rows=getenv("PHONE_HEAD_ROWS")?atoi(getenv("PHONE_HEAD_ROWS")):1;
                    GGML_ASSERT(head_rows==1 || head_rows==2 || head_rows==4);
                    bool four=node->src[1]->ne[1]==4;
                    if(four){
                        static bool seen=false;if(!seen){seen=true;printf("four_position_bound_head=1\n");}
                        ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,pass==0?"phone_four_seed":pass==1?"phone_four_cut":"phone_four_bound"));
                    }else ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,pass==0?"phone_head_seed":pass==1?"phone_head_cut":head_rows==4?"phone_head_rows4":head_rows==2?"phone_head_rows2":getenv("PHONE_STAGED_HEAD")?"phone_head_staged":"phone_head_bound"));
                    ggml_metal_encoder_set_buffer(ctx->enc,w,0);ggml_metal_encoder_set_buffer(ctx->enc,x,1);
                    ggml_metal_encoder_set_buffer(ctx->enc,dst,2);ggml_metal_encoder_set_buffer(ctx->enc,norm,3);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,pass==0?4096/4:pass==1?(four?4:1):(rows-4096)/(4*(four?1:head_rows)),1,1,128,1,1);
                    ggml_metal_op_concurrency_reset(ctx);
                }
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51424650){
                uint32_t cfg[]={uint32_t(node->ne[0]/4),uint32_t(node->src[4]->nb[1]/4),uint32_t(getenv("PHONE_RANK_FMA")!=nullptr)};
                bool reduce=node->src[5]!=nullptr;
                const bool paired=node->op_params[9];
                const char *name=paired?(reduce?"phone_pair_residual_reduce":"phone_pair_residual"):(reduce?"phone_ffn_reduce":"phone_ffn_post");
                if(node->op_params[10]){
                    if(cfg[2]){static bool seen=false;if(!seen){seen=true;puts("ordered_rank_fma=1");}}
                    name="phone_rank_post_four";
                    static bool seen=false;if(!seen){seen=true;puts("rank_post_four=1");}
                }
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                if(paired){static int seen=0;if(!(seen&node->ne[2])){seen|=node->ne[2];printf("pair_residual_positions=%d reduce=%d\n",int(node->ne[2]),int(reduce));}}
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(reduce?node->src[5]:node->src[2]),7);
                if(reduce){static bool seen=false;if(!seen){seen=true;printf("ffn_reduce_active=1\n");}}
                for(int i=0;i<5;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),5);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),6);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(cfg[0]+63)/64,node->ne[2],1,64,1,1);
                static bool seen=false;if(!seen){seen=true;printf("ffn_post_active=1\n");}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425a50){

                if(const char *option=getenv("PHONE_QKV_NATIVE"); option && node->ne[1]==1) {
                    auto *a=node->src[0],*b=node->src[1],*x=node->src[2];
                    const int shape=atoi(option),groups=shape/10,rows=shape%10;
                    if((groups==1 || groups==2 || groups==4 || groups==8) && (rows==2 || rows==4 || rows==8) &&
                       a->ne[0]%2048==0 && a->ne[1]%(groups*rows)==0 && b->ne[1]%(groups*rows)==0){
                        auto dst=ggml_metal_get_buffer_id(node),scratch=dst;scratch.offs+=ggml_nbytes(node);
                        uint32_t dims[]={uint32_t(a->ne[0]),uint32_t(a->ne[1])};
                        ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_prepare_native_mv"));
                        ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(x),0);
                        ggml_metal_encoder_set_buffer(ctx->enc,scratch,1);ggml_metal_encoder_set_bytes(ctx->enc,dims,sizeof(uint32_t),2);
                        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,dims[0]/2048,1,1,128,1,1);
                        ggml_metal_op_concurrency_reset(ctx);
                        char name[64];snprintf(name,sizeof(name),"phone_paired_native_mv_%d",rows);
                        ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                        ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(a),0);
                        ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(b),1);
                        ggml_metal_encoder_set_buffer(ctx->enc,scratch,2);ggml_metal_encoder_set_buffer(ctx->enc,dst,3);
                        ggml_metal_encoder_set_bytes(ctx->enc,dims,sizeof(dims),4);
                        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0]/(groups*rows),1,1,32*groups,1,1);
                        static bool once=false;if(!once){once=true;printf("paired_native_projection=%d\n",shape);}
                        break;
                    }
                }
                if(const char *mode=getenv("PHONE_QKV_DUAL");mode && node->ne[1]==4){
                    auto *first=node->src[0],*second=node->src[1],*x=node->src[2];
                    const int variant=atoi(mode);
                    bool hetero=variant==3 || variant==4 || variant==6 || variant==7 || variant==8;
                    if(hetero){
                        ggml_tensor probe=*node;probe.op=GGML_OP_MUL_MAT;probe.src[0]=first;probe.src[1]=x;probe.src[2]=nullptr;
                        probe.op_params[GGML_MAX_OP_PARAMS/4-1]=0;
                        auto a=ggml_metal_library_get_pipeline_mul_mv_mma_auto(ctx->lib,&probe,false);
                        probe.src[0]=second;auto b=ggml_metal_library_get_pipeline_mul_mv_mma_auto(ctx->lib,&probe,false);
                        hetero=a.nsg*2==b.nsg && a.nr0==b.nr0 && first->ne[1]%(2*a.nr0)==0;
                    }
                    const bool joint=variant==2 || hetero;
                    const bool major=node->op_params[8];
                    auto activation=ggml_metal_get_buffer_id(x);
                    if(variant==8){
                        GGML_ASSERT(x->ne[0]%256==0);
                        uint32_t stride=x->nb[1]/sizeof(float);
                        auto prepared=ggml_metal_get_buffer_id(node);prepared.offs+=ggml_nbytes(node);
                        ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_prepare_mma_four"));
                        ggml_metal_encoder_set_buffer(ctx->enc,activation,0);
                        ggml_metal_encoder_set_buffer(ctx->enc,prepared,1);
                        ggml_metal_encoder_set_bytes(ctx->enc,&stride,sizeof(stride),2);
                        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,x->ne[0]/256,1,1,128,1,1);
                        ggml_metal_op_concurrency_reset(ctx);
                        activation=prepared;
                        static bool once=false;if(!once){once=true;printf("shared_mma_activation=1 joint=%d\n",int(hetero));}
                    }
                    for(int bank=0;bank<(joint?1:2);++bank){
                        auto *w=bank?second:first;
                        ggml_tensor mat=*node;mat.op=GGML_OP_MUL_MAT;mat.src[0]=w;mat.src[1]=x;mat.src[2]=nullptr;
                        mat.op_params[GGML_MAX_OP_PARAMS/4-1]=variant==8?(hetero?0x51424d55:0x51424d54):hetero?(variant==7?0x51424d53:variant==6?0x51424d52:0x51424d51):joint?0x51424d50:0;
                        if(hetero)mat.src[0]=second;
                        auto pipe=ggml_metal_library_get_pipeline_mul_mv_mma_auto(ctx->lib,&mat,false);
                        ggml_metal_kargs_mul_mv_ext args={};
                        args.ne00=w->ne[0];args.ne01=joint?node->ne[0]:w->ne[1];args.ne02=1;args.nb00=w->nb[0];args.nb01=w->nb[1];args.nb02=w->nb[2];args.nb03=w->nb[3];
                        args.ne10=x->ne[0];args.ne11=4;args.ne12=1;args.nb10=x->nb[0];args.nb11=x->nb[1];args.nb12=x->nb[2];args.nb13=x->nb[3];
                        args.ne0=node->ne[0];args.ne1=4;args.r2=1;args.r3=1;args.first_bank_rows=first->ne[1];args.bank_major=major;
                        if(major && !joint)args.ne0=w->ne[1];
                        GGML_ASSERT(first->ne[1]%pipe.nr0==0 && second->ne[1]%pipe.nr0==0);
                        auto dst=ggml_metal_get_buffer_id(node);if(bank)dst.offs+=first->ne[1]*(major?4:1)*sizeof(float);
                        ggml_metal_encoder_set_pipeline(ctx->enc,pipe);ggml_metal_encoder_set_bytes(ctx->enc,&args,sizeof(args),0);
                        ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(w),1);ggml_metal_encoder_set_buffer(ctx->enc,activation,2);
                        ggml_metal_encoder_set_buffer(ctx->enc,dst,3);ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(second),4);
                        ggml_metal_encoder_set_threadgroup_memory_size(ctx->enc,pipe.smem,0);
                        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(args.ne01-(hetero?first->ne[1]/2:0))/pipe.nr0,1,1,32,pipe.nsg,1);
                        static int seen=0;if(!(seen&(1<<bank))){seen|=1<<bank;printf("dual_qkv_mma=%d bank=%d rows=%d tile=%d groups=%d\n",atoi(mode),bank,args.ne01,pipe.nr0,pipe.nsg);}
                    }
                    break;
                }
                if(const char *setting=getenv("PHONE_QKV_PREPARED");setting && (node->ne[1]==1 || node->ne[1]==4) && node->src[0]->ne[0]==2048){
                    int option=atoi(setting),groups=option/10,rows=option%10;
                    if((groups==1||groups==2||groups==4||groups==8) && (rows==1||rows==2||rows==4||rows==8) &&
                       node->src[0]->ne[1]%rows==0 && node->ne[0]%(groups*rows)==0){
                        auto scratch=ggml_metal_get_buffer_id(node);scratch.offs+=ggml_nbytes(node);
                        const bool direct_words=getenv("PHONE_QKV_WORDS")!=nullptr;
                        if(direct_words){
                            scratch=ggml_metal_get_buffer_id(node->src[2]);
                        }else{
                        uint32_t stride=node->src[2]->nb[1]/sizeof(float);
                        ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_gate_pack4"));
                        ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[2]),0);
                        ggml_metal_encoder_set_buffer(ctx->enc,scratch,1);
                        ggml_metal_encoder_set_bytes(ctx->enc,&stride,sizeof(stride),2);
                        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[1],1,1,128,1,1);
                        ggml_metal_op_concurrency_reset(ctx);
                        }
                        char kernel[48];snprintf(kernel,sizeof(kernel),direct_words?"phone_proj_wordpair_%d_%d":"phone_proj_prepared_%d_%d",int(node->ne[1]),rows);
                        if(direct_words){static int seen=0;if(!(seen&node->ne[1])){seen|=node->ne[1];printf("wordpair_projection_width=%d shape=%d\n",int(node->ne[1]),option);}}

                        uint32_t shape[]={uint32_t(node->src[0]->ne[1]),uint32_t(node->ne[0])};
                        ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,kernel));
                        for(int i=0;i<2;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                        ggml_metal_encoder_set_buffer(ctx->enc,scratch,2);
                        ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                        ggml_metal_encoder_set_bytes(ctx->enc,shape,sizeof(shape),4);
                        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0]/(groups*rows),1,1,groups*32,1,1);
                        static int seen=0;if(!(seen&node->ne[1])){seen|=node->ne[1];printf("prepared_projection_width=%d shape=%d\n",int(node->ne[1]),option);}
                        break;
                    }
                }
                if(const char *setting=getenv("PHONE_QKV_BATCH");setting && (node->ne[1]==1 || node->ne[1]==4)){
                    const int option=atoi(setting), groups=option/10, rows=option%10;
                    const auto *w=node->src[0], *x=node->src[2];
                    if((groups==1 || groups==2 || groups==4 || groups==8) && (rows==1 || rows==2 || rows==4 || rows==8) &&
                       w->ne[0]%256==0 && w->ne[1]%rows==0 && node->ne[0]%(rows*groups)==0){
                        uint32_t cfg[]={uint32_t(w->ne[0]),uint32_t(w->nb[1]),0,0,uint32_t(x->nb[1]/4),0,0,
                                        uint32_t(node->ne[0]),8,uint32_t(node->ne[1]),1,uint32_t(w->ne[1])};
                        char kernel[40];
                        if(node->ne[1]==4 && getenv("PHONE_QKV_SCATTER")){
                            snprintf(kernel,sizeof(kernel),"phone_qkv_scatter_%d",rows);
                            static bool logged=false;if(!logged){logged=true;printf("qkv_scatter_four=%d\n",option);}
                        }else snprintf(kernel,sizeof(kernel),"phone_qkv_batch_%d_%d",int(node->ne[1]),rows);
                        ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,kernel));
                        for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                        ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                        ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0]/(groups*rows),1,1,32*groups,1,1);
                        static int seen=0; if(!(seen&node->ne[1])){seen|=node->ne[1];printf("qkv_batch_positions=%d shape=%d\n",int(node->ne[1]),option);}
                        break;
                    }
                }
                uint32_t cfg[]={uint32_t(node->src[0]->ne[0]),uint32_t(node->src[0]->ne[1]),uint32_t(node->ne[0])};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_qkvz"));
                for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,cfg[2]/16,node->ne[1],1,128,1,1);
                static bool seen=false;if(!seen){seen=true;printf("separate_qkvz_gpu=1\n");}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424353){
                const bool parallel=getenv("PHONE_PARALLEL_CONV") && !getenv("PHONE_SCALAR_CONV_ORDER");
                if(parallel){static bool once=false;if(!once){once=true;puts("parallel_conv_rows=1");}}
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,parallel?"phone_conv_parallel_one":getenv("PHONE_SCALAR_CONV_ORDER")?"phone_conv_scalar_striped":"phone_conv_step"));
                for(int i=0;i<4;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+8,4,5);
                ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+9,4,6);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0]/128,1,1,parallel?128:32,1,1);
                static bool seen=false;if(!seen){seen=true;printf("conv_step_active=1\n");}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51455450){
                auto *g=node->src[0],*down=node->src[2],*x=node->src[3];
                uint32_t cfg[]={uint32_t(g->nb[1]),uint32_t(g->nb[2]),uint32_t(down->nb[1]),uint32_t(down->nb[2]),
                                uint32_t(x->nb[1]/4),uint32_t(x->ne[1]),uint32_t(node->op_params[8]?512*g->nb[1]:0),uint32_t(node->op_params[9]==2),uint32_t(x->nb[2]/4)};
                bool four=node->ne[2]==4;int width=atoi(getenv(four?"PHONE_EXPERT_BLOCK":"PHONE_EXPERT_TILES"))==4?4:1;
                const bool packed=node->op_params[9];
                const char *fn=packed?(width==4?"phone_expert_packed_tile4":"phone_expert_packed_tile1"):(width==4?"phone_expert_tile4":"phone_expert_tile1");
                int slab=16/node->ne[3];
                if(slab>1){fn=packed?(slab==2?"phone_slab_p2":"phone_slab_p4"):(slab==2?"phone_slab_r2":"phone_slab_r4");
                    static bool seen=false;if(!seen){seen=true;printf("expert_slab_groups=%d\n",slab);}}
                if(!four && slab==1 && getenv("PHONE_GATE_PART")){
                    bool two=atoi(getenv("PHONE_GATE_PART"))==2;
                    fn=packed?(two?"phone_gatepart_p2":"phone_gatepart_p1"):(two?"phone_gatepart_r2":"phone_gatepart_r1");
                    static bool logged=false;if(!logged){logged=true;printf("expert_gate_lanes=%d\n",two?2:1);}
                }
                if(four)fn=packed?(width==4?"phone_four_packed4":"phone_four_packed1"):(width==4?"phone_four_raw4":"phone_four_raw1");
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                if(packed){static bool seen=false;if(!seen){seen=true;printf("expert_tile_packed_width=%d major=%d\n",width,node->op_params[9]==2);}}
                for(int i=0;i<4;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                auto map=ggml_metal_get_buffer_id(node->src[4]);if(four)map.offs+=4*16*sizeof(float);
                ggml_metal_encoder_set_buffer(ctx->enc,map,4);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),5);ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),6);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[3],four?32:8,1,256,1,1);
                if(four){static bool logged=false;if(!logged){logged=true;printf("four_group_expert_tile=%d packed=%d\n",width,int(packed));}}
                static bool seen=false;if(!seen){seen=true;printf("expert_hidden_tile=32 down_lanes=%d\n",width);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51455453){
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_expert_tile_sum"));
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[0]),0);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),1);
                uint32_t stride=4096*node->ne[2];uint32_t cfg[]={stride,uint32_t(node->src[0]->ne[3])};ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),2);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,stride/128,1,1,128,1,1);break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x514e5250){
                auto *raw=node->src[0];uint32_t cfg[]={uint32_t(raw->nb[1]/16),uint32_t(raw->nb[2]/16),uint32_t(raw->ne[1]),
                    uint32_t(node->op_params[9]/4),uint32_t(node->op_params[10]/4),uint32_t(raw->ne[0])};
                const bool rounded=getenv("PHONE_QSA_ROUND")!=nullptr;
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,rounded?"phone_qsa_norm_rotate_rounded":"phone_qsa_norm_rotate"));
                static bool used=false;if(rounded && !used){used=true;puts("rounded_attention_rotation=1");}
                for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+8,4,5);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,raw->ne[1],raw->ne[2],1,64,1,1);
                static int seen=0;if(!(seen&raw->ne[2])){seen|=raw->ne[2];printf("qsa_fused_norm_rotary_positions=%d dims=%d offset=%d\n",int(raw->ne[2]),node->op_params[10],node->op_params[9]);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425052){
                uint32_t cfg[]={uint32_t(4*node->ne[2]),uint32_t(node->src[2]->nb[1]/4),uint32_t(node->ne[0])};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,node->src[4]?"phone_post_rms_two":node->src[3]?"phone_post_rms_one":"phone_post_rms"));
                for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+8,4,5);
                if(node->src[3])ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[3]),6);
                if(node->src[4])ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[4]),7);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,cfg[0],1,1,node->src[4]?256:512,1,1);
                static int seen=0;if(!(seen&node->ne[2])){seen|=node->ne[2];printf("post_rms_positions=%d learned_gammas=%d\n",int(node->ne[2]),int(bool(node->src[3]))+int(bool(node->src[4])));}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x5142444e){
                uint32_t rows=4*node->ne[2];
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_dual_norm"));
                for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+8,4,4);
                ggml_metal_encoder_set_bytes(ctx->enc,&rows,4,5);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,rows,1,1,256,1,1);
                static bool seen[9]={};if(!seen[node->ne[2]]){seen[node->ne[2]]=true;printf("dual_norm_active=1 rows=%d\n",int(node->ne[2]));}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x50434348){
                uint32_t cfg[]={uint32_t(node->src[1]->nb[1]/8),uint32_t(node->nb[1]/8),
                                uint32_t(node->op_params[9]/4),uint32_t(node->op_params[10]/4)};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_pool_cache"));
                for(int i=0;i<5;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i+1]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),5);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),6);
                ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+8,4,7);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->src[5]->ne[0],1,1,32,1,1);
                static bool used=false;if(!used){used=true;printf("fused_pool_cache_dims=%u\n",4*cfg[3]);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425077){
                auto *src=node->src[1],*ids=node->src[2],*w=node->src[3];
                const int nt=ids->ne[0];char fn[48];
                uint32_t cfg[]={uint32_t(src->nb[1]/4),uint32_t(node->nb[1]/ggml_type_size(node->type))};
                const bool native=w && node->op_params[8];
                if(native){
                    snprintf(fn,sizeof(fn),"phone_index_%s_%s",nt==1?"scalar":"native",w->type==GGML_TYPE_BF16?"bf16":"f32");
                    static unsigned seen=0;if(!(seen&nt)){seen|=nt;printf("native_index_projection=%d packed=%d\n",nt,w->type==GGML_TYPE_BF16);}
                }else if(w)snprintf(fn,sizeof(fn),"phone_pool_project_%d_%d_%d",nt,w->type==GGML_TYPE_F32?0:w->type==GGML_TYPE_F16?1:2,node->type==GGML_TYPE_F16?1:0);
                else snprintf(fn,sizeof(fn),"phone_pool_write_%d",node->type==GGML_TYPE_F16?1:0);
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(src),0);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(ids),1);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),3);
                if(w)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(w),4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,native?(nt==1?64:16):w?32:nt,1,1,(native && nt==4)?64:128,1,1);
                static unsigned seen=0;if(!(seen&nt)){seen|=nt;printf("index_write_positions=%d projected=%d\n",nt,w!=nullptr);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425274){
                const int nt=node->ne[1];int rows=atoi(getenv("PHONE_ROUTER_TILE"));
                if(rows!=2 && rows!=4)rows=1;
                char name[48];snprintf(name,sizeof(name),"phone_router_tile_%d_%d_%d",nt,rows,node->src[0]->type==GGML_TYPE_F32?0:node->src[0]->type==GGML_TYPE_F16?1:2);
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                for(int i=0;i<4;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,256/(rows*8),1,1,256,1,1);
                static int seen=0;if(!(seen&nt)){seen|=nt;printf("router_tile_positions=%d rows=%d\n",nt,rows);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x46524138){
                const bool fixed=getenv("PHONE_FIXED_FORECAST")!=nullptr;
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fixed?"phone_rank8_fixed":"phone_rank8_forecast"));
                static bool used=false;if(fixed && !used){used=true;puts("fixed_forecast_steps=16");}
                for(int i=0;i<4;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[1],1,1,256,1,1);
                static bool seen=false;if(!seen){seen=true;printf("fused_rank8_forecast=1\n");}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x464d534b){
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,getenv("PHONE_FIRST_SORT")?"phone_first_sort":"phone_first_mask"));
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[0]),0);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[1]),1);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
                uint32_t steps=node->ne[1];
                ggml_metal_encoder_set_bytes(ctx->enc,&steps,sizeof(steps),3);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,1,1,1,256,1,1);
                static bool seen_sort[5]={};if(getenv("PHONE_FIRST_SORT") && !seen_sort[steps]){seen_sort[steps]=true;printf("sorted_first_rows=%u\n",steps);}
                static bool seen_scalar=false;if(steps==1 && !seen_scalar){seen_scalar=true;printf("gpu_first_scalar=1\n");}
                static bool seen=false;if(!seen){seen=true;printf("gpu_first_mask=1\n");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425234){
                auto router_type=[](ggml_type type)->uint32_t { return type==GGML_TYPE_BF16 ? 0 : type==GGML_TYPE_F16 ? 1 : 2; };
                uint32_t type=router_type(node->src[0]->type) | (router_type(node->src[1]->type)<<2);
                const bool one=node->ne[1]==1;
                const bool native=type==0 && (one?getenv("PHONE_NATIVE_SCALAR_PAIR"):getenv("PHONE_NATIVE_ROUTER_PAIR"));
                GGML_ASSERT(!one || native);
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,one?"phone_router_pair_native_one":native?"phone_router_pair_native_four":"phone_router_pair_four"));
                for(int i=0;i<4;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_set_bytes(ctx->enc,&type,4,5);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,one?128:native?32:64,2,1,one?128:native?64:128,1,1);
                static unsigned exact=0;if(native && !(exact&node->ne[1])){exact|=unsigned(node->ne[1]);printf("native_router_pair_positions=%u\n",unsigned(node->ne[1]));}
                static bool seen=false;if(!seen){seen=true;printf("four_paired_routers=1 type=%s\n",ggml_type_name(node->src[0]->type));}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425370){
                const int nt=node->ne[1];char name[48];snprintf(name,sizeof(name),"phone_shared_pair_%d",nt);
                if(nt==1 && getenv("PHONE_SHARED_SCALAR_EXACT"))strcpy(name,"phone_shared_one_scores");
                if(nt==4 && getenv("PHONE_SHARED_REFERENCE"))strcpy(name,"phone_shared_ref_scores");
                uint32_t cfg[]={uint32_t(node->src[0]->nb[1]),0,0,2048,0,1};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                for(int i=0;i<4;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),5);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,65,1,1,128,1,1);
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425371){
                if(node->src[2] && getenv("PHONE_SHARED_EXACT")){
                    auto *w=node->src[0],*x=node->src[2];
                    ggml_tensor mat=*node;mat.op=GGML_OP_MUL_MAT;mat.src[0]=w;mat.src[1]=x;mat.src[2]=nullptr;
                    auto pipe=ggml_metal_library_get_pipeline_mul_mv_mma_auto(ctx->lib,&mat,true);
                    ggml_metal_kargs_mul_mv_ext args={};
                    args.ne00=w->ne[0];args.ne01=w->ne[1];args.ne02=1;args.nb00=w->nb[0];args.nb01=w->nb[1];args.nb02=w->nb[2];args.nb03=w->nb[3];
                    args.ne10=x->ne[0];args.ne11=x->ne[1];args.ne12=1;args.nb10=x->nb[0];args.nb11=x->nb[1];args.nb12=x->nb[2];args.nb13=x->nb[3];
                    args.ne0=node->ne[0];args.ne1=node->ne[1];args.r2=1;args.r3=1;args.token_gain=1;
                    auto gain=ggml_metal_get_buffer_id(node->src[1]);gain.offs+=512*4*sizeof(float);
                    ggml_metal_encoder_set_pipeline(ctx->enc,pipe);ggml_metal_encoder_set_bytes(ctx->enc,&args,sizeof(args),0);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(w),1);ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(x),2);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);ggml_metal_encoder_set_buffer(ctx->enc,gain,4);
                    ggml_metal_encoder_set_threadgroup_memory_size(ctx->enc,pipe.smem,0);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(args.ne01+pipe.nr0-1)/pipe.nr0,(4+pipe.nr1-1)/pipe.nr1,1,32,pipe.nsg,1);
                    static bool noted=false;if(!noted){noted=true;puts("shared_mma_gate_store=1");}break;
                }
                const int nt=node->ne[1];int width=atoi(getenv("PHONE_SHARED_PAIR"));if(width!=8 && width!=16)width=32;
                char name[48];snprintf(name,sizeof(name),"phone_shared_pair_down_%d_%d",nt,width);
                const bool exact=nt==4 && getenv("PHONE_SHARED_REFERENCE");
                bool scalar=nt==1 && getenv("PHONE_SHARED_SCALAR_EXACT");
                if(scalar)strcpy(name,"phone_shared_one_down");
                if(exact)strcpy(name,"phone_shared_ref_down");
                uint32_t cfg[]={512,uint32_t(node->src[0]->nb[1]),0,0,512,0,0,2048,8,uint32_t(nt),1};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                for(int i=0;i<2;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),3);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,scalar?128:exact?256:2048*width/128,1,1,exact?64:128,1,1);
                if(scalar){static bool seen=false;if(!seen){seen=true;puts("scalar_two_dispatch_shared=1");}}
                static int seen=0;if(!(seen&nt)){seen|=nt;printf("shared_pair_positions=%d width=%d\n",nt,width);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425355){
                uint32_t width=node->ne[0];
                const int nt=int(node->ne[1]);
                const bool batched=getenv("PHONE_SHARED_GLU_FOUR") && width==512 && nt>=2 && nt<=5;
                const char *glu_fn=nt==5?"phone_shared_glu_five":nt==4?"phone_shared_glu_four":nt==3?"phone_shared_glu_three":"phone_shared_glu_two";
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,batched?glu_fn:"phone_shared_glu"));
                for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                if(batched){
                    uint32_t cfg[]={uint32_t(node->src[0]->nb[1]),0,0,uint32_t(node->src[2]->nb[1]/4),0,1};
                    ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,width/8,1,1,128,1,1);
                    static unsigned logged=0;if(!(logged&(1u<<nt))){logged|=1u<<nt;printf("shared_glu_batch=%d\n",nt);}
                }else{
                    ggml_metal_encoder_set_bytes(ctx->enc,&width,4,4);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,width/4,node->ne[1],1,128,1,1);
                }
                static bool seen=false;if(!seen){seen=true;printf("shared_glu_active=1\n");}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425048){
                uint32_t nt=node->ne[1];
                if(node->src[0]->type==GGML_TYPE_Q8_0 && getenv("PHONE_HC_KSPLIT") && (nt==1 || nt==3 || nt==4 || nt==5)){
                    const bool wide=getenv("PHONE_HC_WIDE")!=nullptr;
                    char fn[40];snprintf(fn,sizeof(fn),wide?"phone_q8_pair_w_%u":"phone_q8_pair_ksplit_%u_10",nt);
                    const uint32_t split=26;
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                    for(int i=0;i<5;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),5);
                    ggml_metal_encoder_set_bytes(ctx->enc,(void *)&split,sizeof(split),6);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,2*split,1,1,wide?512:1024,1,1);
                    static unsigned seen=0;if(!(seen&(1<<nt))){seen|=1<<nt;printf("q8_pair_ksplit_positions=%u wide=%d\n",nt,int(wide));}
                    break;
                }
                if(node->src[0]->type==GGML_TYPE_Q8_0){
                    GGML_ASSERT(nt>=1 && nt<=5);
                    char pair_fn[32];snprintf(pair_fn,sizeof(pair_fn),"phone_q8_pair_down_%u",nt);
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,pair_fn));
                    for(int i=0;i<5;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),5);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,516,1,1,64,1,1);
                    static unsigned seen=0;if(!(seen&(1u<<nt))){seen|=1u<<nt;printf("q8_paired_down_width=%u\n",nt);}
                    break;
                }
                const char *setting=getenv("PHONE_PAIRED_HC_BLOCK");
                const int groups=setting?atoi(setting):0;
                const bool batch=(groups==2 || groups==4 || groups==8) && (nt==1 || nt==4);
                char fn[48]="phone_hc_paired";
                const bool dual=getenv("PHONE_PAIRED_DUAL") && (nt==1 || nt==4);
                if(dual)snprintf(fn,sizeof(fn),"phone_hc_paired_dual_%u",nt);
                else if(batch)snprintf(fn,sizeof(fn),"phone_hc_paired_project_%d_%u",groups,nt);
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                for(int i=0;i<5;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),5);
                ggml_metal_encoder_set_bytes(ctx->enc,&nt,sizeof(nt),6);
                if(dual){
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,130,2,1,128,1,1);
                    static unsigned seen=0;if(!(seen&nt)){seen|=nt;printf("paired_dual_hc_positions=%u\n",nt);}
                }else ggml_metal_encoder_dispatch_threadgroups(ctx->enc,516,batch?1:nt,1,batch?32*groups:128,1,1);
                static bool logged[5]={};
                if(batch && !logged[nt]){logged[nt]=true;printf("paired_hc_block=%d rows=%u\n",groups,nt);}
                static bool seen=false;if(!seen){seen=true;printf("paired_hc_projection=1\n");}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51423253){
                const auto *x=node->src[1],*ids=node->src[2];
                uint32_t cfg[]={uint32_t(x->ne[0]),uint32_t(node->ne[0]),uint32_t(node->ne[1]),uint32_t(x->ne[1]),uint32_t(x->nb[1]/4),uint32_t(x->nb[2]/4),uint32_t(ids->nb[1]/4)};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_mtp_q2_sym32"));
                for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0]/4,node->ne[1],node->ne[2],128,1,1);
                static bool seen=false;if(!seen){seen=true;printf("mtp_native_q2_sym32=1\n");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424844){
                uint32_t nt=node->ne[1];
                if (node->src[0]->type == GGML_TYPE_BF16) {
                    GGML_ASSERT(nt == 1 && node->ne[0] % 2 == 0);
                    ggml_metal_encoder_set_pipeline(ctx->enc, phone_kernel(ctx->lib, "flash_bf16_hc_project"));
                    for (int i = 0; i < 3; ++i) {
                        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(node->src[i]), i);
                    }
                    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(node), 3);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, node->ne[0]/2, 1, 1, 128, 1, 1);
                    break;
                }

                if(node->src[0]->type==GGML_TYPE_I8 && node->op_params[10]==1){
                    uint32_t width=nt%4==0?4:1;
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,width==4?"phone_hcd_planes_four":"phone_hcd_planes_one"));
                    for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_set_bytes(ctx->enc,&nt,sizeof(nt),4);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0],nt/width,1,64,1,1);
                    static bool seen[2]={};if(!seen[width==4]){seen[width==4]=true;printf("q8_down_plane_width=%u\n",width);}
                    break;
                }
                if(const char *opt=getenv("PHONE_HC_KSPLIT");opt && node->src[0]->type==GGML_TYPE_Q8_0 &&
                   (nt==1 || nt==3 || nt==4 || nt==5) && node->src[1]->ne[0]==8192){
                    int rows=atoi(opt);
                    if(nt!=4 || (rows!=5 && rows!=20))rows=10;
                    const bool wide=getenv("PHONE_HC_WIDE")!=nullptr;
                    if(wide)rows=10;
                    char fn[48];
                    if(wide)snprintf(fn,sizeof(fn),"phone_q8_hcd_w_%u",nt);
                    else snprintf(fn,sizeof(fn),"phone_q8_hcd_ksplit_%u_%d",nt,rows);
                    const uint32_t total=node->ne[0];
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                    for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_set_bytes(ctx->enc,(void *)&total,sizeof(total),4);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(total+rows-1)/rows,1,1,wide?512:1024,1,1);
                    static int seen=0;if(!(seen&(1<<nt))){seen|=1<<nt;printf("hc_down_ksplit positions=%u rows=%d wide=%d\n",nt,rows,int(wide));}
                    break;
                }
                if(node->src[0]->type==GGML_TYPE_Q8_0){
                    GGML_ASSERT((nt>=1 && nt<=5) || nt==8);
                    const bool wide=nt==8 || getenv("PHONE_Q8_HC_WIDE")!=nullptr;
                    const bool reg=wide && (nt==1 || nt==4) && getenv("PHONE_Q8_REGISTER_DOWN");
                    const bool two_rows=wide && !reg && (nt==1 || nt==4) && getenv("PHONE_Q8_DOWN_TWO_ROWS") && node->ne[0]%2==0;
                    static const char *const hcd_words[6]={nullptr,"one","two","three","four","five"};
                    char hcd_name[40];
                    const char *fn="phone_q8_hcd_eight";
                    if(nt<=5){
                        snprintf(hcd_name,sizeof(hcd_name),wide?"phone_q8_hcd_%s_wide":"phone_q8_hcd_%s",hcd_words[nt]);
                        fn=hcd_name;
                    }
                    if(two_rows)fn=nt==1?"phone_q8_hcd_two_rows_one":"phone_q8_hcd_two_rows_four";
                    if(reg){fn=nt==1?"phone_q8_register_down_1":"phone_q8_register_down_4";static bool log=false;if(!log){log=true;puts("register_hc_down=1");}}
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                    for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0]/(reg?4:two_rows?2:1),1,1,wide && !two_rows && !reg?64:128,1,1);
                    static unsigned seen=0;if(!(seen&(1u<<nt))){seen|=1u<<nt;printf("q8_hc_down_width=%u lanes=%d rows_per_group=%d\n",nt,wide?4:8,two_rows?2:1);}
                    break;
                }
                int groups=getenv("PHONE_HC_LANES")?atoi(getenv("PHONE_HC_LANES")):0;
                bool tune=(groups==2 || groups==4 || groups==8);
                uint32_t count=tune && (nt==4 || nt==5)?nt:1;
                char fn[40]="phone_hc_down";
                if(tune)snprintf(fn,sizeof(fn),"phone_hc_project_%d_%u",groups,count);
                int band=1;
                if(const char *arg=getenv("PHONE_PROJECT_BAND");arg && (nt==1 || nt==4)){
                    const int shape=atoi(arg),g=shape/10,r=shape%10;
                    if((g==2 || g==4 || g==8) && (r==2 || r==4) && node->ne[0]%r==0){
                        groups=g;count=nt;band=r;tune=true;
                        snprintf(fn,sizeof(fn),"phone_hcp_band_%d_%u_%d",groups,nt,band);
                        static int seen=0;if(!(seen&nt)){seen|=nt;printf("hc_project_band_positions=%u shape=%d\n",nt,shape);}
                    }
                }
                if(const char *opt=getenv("PHONE_HC_UNPACK");opt && (nt==1 || nt==4)){
                    const int mode=atoi(opt);
                    if(mode>=1 && mode<=3){
                        groups=4;count=nt;band=1;tune=true;
                        snprintf(fn,sizeof(fn),"phone_hcp_unpack_%u_%d",nt,mode);
                        static int seen=0;if(!(seen&nt)){seen|=nt;printf("hc_unpack_positions=%u mode=%d\n",nt,mode);}
                    }
                }
                if(getenv("PHONE_HC_DUAL") && (nt==1 || nt==4) && node->ne[0]==260){
                    groups=4;count=nt;band=2;tune=true;snprintf(fn,sizeof(fn),"phone_hc_dual_%u",nt);
                    static unsigned shown=0;if(!(shown&nt)){shown|=nt;printf("hc_dual_positions=%u\n",nt);}
                }
                bool matrix=getenv("PHONE_HC_MATRIX") && nt==4;
                if(matrix){
                    groups=atoi(getenv("PHONE_HC_MATRIX"))==8?8:4;count=nt;band=8;tune=true;
                    snprintf(fn,sizeof(fn),"phone_hc_down_matrix_%d",groups);
                    static bool seen=false;if(!seen){seen=true;printf("hc_down_matrix_groups=%d\n",groups);}
                }
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,&nt,sizeof(nt),4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(node->ne[0]+band-1)/band,nt/count,1,tune?32*groups:128,1,1);
                static bool seen=false;if(!seen){seen=true;printf("hc_down_active=1\n");}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425342){
                uint32_t cfg[]={uint32_t(node->src[0]->ne[0]),uint32_t(node->src[0]->ne[1]),uint32_t(node->ne[1])};
                if(node->src[5]){
                    const uint32_t tile=(cfg[2]>=2 && cfg[2]<=5 && atoi(getenv("PHONE_LOSSLESS_SSM"))==2) ? cfg[2] : 1;
                    char state_fn[32];snprintf(state_fn,sizeof(state_fn),"phone_lossless_state_%u",tile);
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,state_fn));
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[5]),0);
                    for(int j=2;j<=4;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j-1);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                    ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),5);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,cfg[1]/4,cfg[2]/tile,1,128,1,1);
                    static unsigned seen=0;if(!(seen&(1u<<cfg[2]))){seen|=1u<<cfg[2];printf("lossless_state_positions=%u tile=%u\n",cfg[2],tile);}
                    break;
                }
                const bool batched_ssm=cfg[2]>=2 && cfg[2]<=5;
                char ssm_fn[40]="phone_ssm_gates";
                if(node->src[0]->type==GGML_TYPE_F32){
                    if(batched_ssm)snprintf(ssm_fn,sizeof(ssm_fn),"phone_ssm_gates_f32_batch_%u",cfg[2]);
                    else strcpy(ssm_fn,"phone_ssm_gates_f32");
                }else if(batched_ssm)snprintf(ssm_fn,sizeof(ssm_fn),"phone_ssm_gates_batch_%u",cfg[2]);
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,ssm_fn));
                for(int i=0;i<5;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),5);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),6);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,cfg[1]/4,batched_ssm?1:node->ne[1],1,128,1,1);
                static unsigned widths=0;
                if(!(widths&(1u<<cfg[2]))){widths|=1u<<cfg[2];printf("ssm_gates_active=1 rows=%u batched=%d\n",cfg[2],int(batched_ssm));}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424759){
                auto *g=node->src[1];
                uint32_t shape[]={uint32_t(g->ne[0]/4),uint32_t(g->ne[1]),uint32_t(g->nb[1]/16),uint32_t(g->nb[2]/16)};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_gqa_strided_gate"));
                for(int j=0;j<2;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
                ggml_metal_encoder_set_bytes(ctx->enc,shape,sizeof(shape),3);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(shape[0]*shape[1]+127)/128,g->ne[2],1,128,1,1);
                static bool seen=false;if(!seen){seen=true;puts("gqa_strided_gate=1");}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424751){
                const int shape=atoi(getenv("PHONE_GQA_QKV")),groups=shape/10,rows=shape%10,nt=node->ne[1];
                GGML_ASSERT((groups==1 || groups==2 || groups==4 || groups==8) && (rows==1 || rows==2 || rows==4));
                uint32_t cfg[3][11]={};
                for(int j=0;j<3;++j){
                    cfg[j][0]=node->src[j]->ne[0];cfg[j][1]=node->src[j]->nb[1];cfg[j][4]=node->src[3]->nb[1]/4;
                    cfg[j][7]=node->src[j]->ne[1];cfg[j][10]=1;
                }
                char fn[40];snprintf(fn,sizeof(fn),"phone_gqa_qkv_%d_%d",nt,rows);
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                for(int j=0;j<4;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),5);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0]/(groups*rows),1,1,groups*32,1,1);
                static bool seen[5]={};if(!seen[nt]){seen[nt]=true;printf("gqa_project_rows=%d shape=%d\n",nt,shape);}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x5142504b){
                uint32_t stride=node->src[0]->nb[1]/ggml_type_size(node->src[0]->type);
                const bool norm=node->src[2]!=nullptr;
                const char *name=node->src[0]->type==GGML_TYPE_F32?(norm?"phone_pool_norm_f32":"phone_qsa_pool_f32"):(norm?"phone_pool_norm_f16":"phone_qsa_pool_f16");
                if(norm && getenv("PHONE_POOL_STAGE"))name=node->src[0]->type==GGML_TYPE_F32?"phone_pool_stage_f32":"phone_pool_stage_f16";
                if(norm && getenv("PHONE_POOL_ROUNDED")){
                    name=node->src[0]->type==GGML_TYPE_F32?"phone_pool_rounded_f32":"phone_pool_rounded_f16";
                    static bool used=false;if(!used){used=true;puts("rounded_pool_normalization=1");}
                }
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                if(norm){
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[2]),4);
                    ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+8,4,5);
                    static bool logged=false;if(!logged){logged=true;puts("fused_qsa_pool_norm=1");}
                }
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[0]),0);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[1]),1);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
                ggml_metal_encoder_set_bytes(ctx->enc,&stride,sizeof(stride),3);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,1,node->ne[1],1,32,1,1);
                static bool seen=false;if(!seen){seen=true;printf("qsa_pool_keys=4 stride=%u\n",stride);}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x5142534e){
                uint32_t cfg[]={uint32_t(node->src[0]->ne[1]),uint32_t(node->src[1]->ne[1]),uint32_t(node->src[0]->nb[1]/16),
                    uint32_t(node->src[1]->nb[1]/16),uint32_t(node->src[2]->nb[1]/4)};
                int groups=atoi(getenv("PHONE_GDN_NORM"));if(groups!=4 && groups!=8 && groups!=16 && groups!=32)groups=16;
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_gdn_norm"));
                for(int j=0;j<9;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),9);ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),10);
                ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+8,4,11);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[1],1,1,groups*32,1,1);
                static bool used=false;if(!used){used=true;printf("gdn_head_norm_groups=%d\n",groups);}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425047){
                uint32_t rows=node->ne[1]*node->ne[2];
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_ple_prepare"));
                for(int j=0;j<4;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_set_bytes(ctx->enc,&rows,sizeof(rows),5);ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+8,sizeof(float),6);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,rows,1,1,512,1,1);
                static bool used=false;if(!used){used=true;puts("ple_prepare_fused=1");}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425044){
                uint32_t cfg[]={uint32_t(node->ne[0]*node->ne[1]),uint32_t(node->ne[2]),uint32_t(node->src[2]->ne[0]),
                                uint32_t(node->op_params[8]),uint32_t(node->op_params[9]),uint32_t(node->src[6]!=nullptr)};
                const bool fp32=node->src[2]->type==GGML_TYPE_F32;
                const bool quad=getenv("PHONE_PLE_QUAD") && cfg[0]%4==0 && cfg[2]==4 &&
                                cfg[3]==9 && cfg[4]==3 && cfg[5] && (cfg[1]==1 || cfg[1]==4);
                const char *name=fp32?"phone_ple_direct_f32":"phone_ple_direct_f16";
                if(quad)name=fp32?(cfg[1]==4?"phone_ple_quad_f32_4":"phone_ple_quad_f32_1"):
                                  (cfg[1]==4?"phone_ple_quad_f16_4":"phone_ple_quad_f16_1");
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                for(int i=0;i<6;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[6]?node->src[6]:node->src[0]),6);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),7);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),8);
                const uint32_t channels=quad?cfg[0]/4:cfg[0];
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(channels+127)/128,1,1,128,1,1);
                static bool used_quad[5]={};
                if(quad && !used_quad[cfg[1]]){used_quad[cfg[1]]=true;printf("ple_quad_rows=%u\n",cfg[1]);}
                static bool seen[5]={};if(!seen[cfg[1]]){seen[cfg[1]]=true;printf("ple_direct_rows=%u history=%u replay=%u\n",cfg[1],cfg[3],cfg[5]);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51425043){
                uint32_t cfg[]={uint32_t(node->ne[0]*node->ne[1]),uint32_t(node->src[0]->ne[0]),
                                uint32_t(node->src[1]->ne[0]),uint32_t(node->op_params[8]),uint32_t(node->src[0]->nb[0]/4),uint32_t(node->src[0]->nb[1]/4)};
                static bool seen_view=false;if(cfg[5]==1 && !seen_view){seen_view=true;printf("ple_strided_view=1\n");}
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,node->src[1]->type==GGML_TYPE_F32?"phone_ple_conv_f32":"phone_ple_conv_f16"));
                for(int i=0;i<4;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),5);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(cfg[0]+127)/128,node->ne[2],1,128,1,1);
                static unsigned seen=0;unsigned bit=1u<<node->ne[2];if(!(seen&bit)){seen|=bit;printf("ple_conv_active=1 rows=%lld\n",(long long)node->ne[2]);}break;
            }

            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x46505334){
                auto *k=node->src[0],*v=node->src[1],*g=node->src[2],*b=node->src[3];
                uint32_t shape[]={uint32_t(k->ne[1]),uint32_t(v->ne[1]),
                    uint32_t(k->nb[1]/4),uint32_t(k->nb[2]/4),uint32_t(v->nb[1]/4),uint32_t(v->nb[2]/4),
                    uint32_t(g->nb[1]/4),uint32_t(g->nb[2]/4),uint32_t(b->nb[1]/4),uint32_t(b->nb[2]/4),uint32_t(node->op_params[8]),uint32_t(node->op_params[9])};
                ggml_metal_op_concurrency_reset(ctx);
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_pending_store"));
                for(int i=0;i<7;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_bytes(ctx->enc,shape,sizeof(shape),7);
                int n=shape[11]*(128*(shape[0]+shape[1])+shape[1]);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(n+127)/128,1,1,128,1,1);
                ggml_metal_op_concurrency_reset(ctx);
                static unsigned seen=0;
                if (!(seen&(1u<<shape[11]))) {
                    seen|=1u<<shape[11];
                    printf("pending_store_rows=%u\n",shape[11]);
                }
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51424351){
                if(node->src[4]){
                    uint32_t dims[]={uint32_t(node->ne[0]),uint32_t(node->src[1]->nb[1]/4),uint32_t(node->op_params[8])};
                    const bool parallel=getenv("PHONE_PARALLEL_CONV") && node->ne[1]==4;
                    if(parallel){static bool once=false;if(!once){once=true;puts("parallel_conv_rows=4");}}
                    const char *kernel=node->ne[1]==5?"phone_conv_replay_five":
                        parallel?"phone_conv_parallel_four":node->ne[1]==1?"phone_scalar_conv_replay":"phone_conv_replay";
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,kernel));
                    for(int i=0;i<5;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),5);
                    ggml_metal_encoder_set_bytes(ctx->enc,dims,sizeof(dims),6);
                    ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+9,4,7);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0]/128,1,1,parallel?128:32,1,1);
                    static int seen=0;if(!(seen&node->ne[1])){seen|=node->ne[1];printf("replay_convolution_rows=%d\n",int(node->ne[1]));}
                    break;
                }
                uint32_t cfg[]={uint32_t(node->src[0]->nb[1]/4),uint32_t(node->ne[0]),uint32_t(node->op_params[8])};

                int tokens=1;
                const char *fn="phone_conv_qk";
                if(node->src[0]->nb[0]!=4){
                    GGML_ASSERT(node->src[0]->nb[1]==4 && node->src[0]->nb[0]==4*node->ne[0]);
                    if(const char *cv=getenv("PHONE_CONV_VIEW"); cv && node->ne[1]==4){
                        tokens=atoi(cv);
                    }else{
                        tokens=(node->ne[1]%4==0)?4:((node->ne[1]%2==0)?2:1);
                    }
                    GGML_ASSERT((tokens==1 || tokens==2 || tokens==4) && node->ne[1]%tokens==0);
                    fn=tokens==1?"phone_conv_view_1":tokens==2?"phone_conv_view_2":"phone_conv_view_4";
                    static bool seen=false;if(!seen){seen=true;printf("replay_conv_view_rows=%d\n",tokens);}
                }
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                for(int i=0;i<2;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),3);
                ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+9,4,4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0]/128,node->ne[1]/tokens,1,32,1,1);
                static bool seen[9]={};if(node->ne[1]<9 && !seen[node->ne[1]]){seen[node->ne[1]]=true;printf("conv_qk_active=1 rows=%d\n",int(node->ne[1]));}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x44464356){
                auto *h=node->src[0],*d=node->src[1],*b=node->src[2];
                uint32_t cfg[]={uint32_t(node->ne[0]),uint32_t(node->op_params[8]),uint32_t(node->op_params[9]),
                                uint32_t(node->op_params[10]),uint32_t(node->op_params[11]),
                                uint32_t(h->nb[1]/sizeof(float)),uint32_t(d->nb[1]/sizeof(float)),uint32_t(node->op_params[12])};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_dflash2_conv"));
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(h),0);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(d),1);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(b),2);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(cfg[0]+127)/128,node->ne[1],1,128,1,1);
                static bool seen=false;if(!seen){seen=true;puts("dflash2_fused_conv=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x4446534c){
                auto *logits=node->src[0],*gate=node->src[3];
                uint32_t softcap_bits=0;
                memcpy(&softcap_bits,&node->op_params[9],sizeof(uint32_t));
                uint32_t cfg[]={
                    uint32_t(node->ne[0]),uint32_t(node->ne[1]),uint32_t(node->op_params[8]),
                    uint32_t(logits->nb[1]/sizeof(float)),uint32_t(gate->nb[1]/sizeof(float)),softcap_bits
                };
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_dflash2_selector"));
                for(int i=0;i<6;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),6);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),7);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[1],1,1,256,1,1);
                static bool seen=false;if(!seen){seen=true;puts("dflash2_fused_selector=1");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51425347){
                auto *x=node->src[0],*g=node->src[1];
                uint32_t cfg[]={uint32_t(x->nb[1]/4),uint32_t(x->nb[2]/4),uint32_t(g->nb[1]/4),uint32_t(g->nb[2]/4),uint32_t(node->ne[1])};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_state_gate"));
                for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+8,4,5);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(cfg[4]+3)/4,node->ne[2],1,128,1,1);
                static unsigned seen=0;unsigned bit=1u<<node->ne[2];if(!(seen&bit)){seen|=bit;printf("state_gate_active=1 rows=%lld\n",(long long)node->ne[2]);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51424744){
                auto *w=node->src[0],*x=node->src[1],*ids=node->src[2];
                uint32_t cfg[]={uint32_t(w->nb[1]),uint32_t(w->nb[2]),uint32_t(x->nb[1]/4),uint32_t(x->nb[2]/4),
                                uint32_t(ids->nb[1]/4),uint32_t(x->ne[1])};
                const bool split=node->src[3]!=nullptr;
                int rows=atoi(getenv(split?"PHONE_DIRECT_GATE":"PHONE_GATE_DOT"))==4?4:2;
                if(getenv("PHONE_GATE_GROUP") && getenv("PHONE_ROUTE_GROUP_MAP") && ids->view_src &&
                   ids->view_src->op_params[10]==0x51425450 && ids->view_offs==0 && ggml_is_contiguous(ids) && node->ne[2]>1){
                    if(node->ne[2]==8){GGML_ASSERT(getenv("PHONE_EXPERT_EIGHT"));static bool seen=false;if(!seen){seen=true;puts("eight_tiled_expert_gate=1");}}
                    auto gate=ggml_metal_get_buffer_id(w), up=split?ggml_metal_get_buffer_id(node->src[3]):gate;
                    if(!split)up.offs+=512*w->nb[1];
                    auto map=ggml_metal_get_buffer_id(ids);const bool compact=getenv("PHONE_INDIRECT_GROUPS");
                    int map_stride=ctx->gate_phase==1?64:ctx->gate_phase==2?80:compact?32:16;
                    map.offs+=node->ne[2]*map_stride*sizeof(float);
                    if(getenv("PHONE_GATE_VECTOR_SINGLE") && node->ne[2]<=5 && !ctx->gate_phase && !compact){
                        ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_gate_vector_single_group"));
                        ggml_metal_encoder_set_buffer(ctx->enc,gate,0);
                        ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(x),1);
                        ggml_metal_encoder_set_buffer(ctx->enc,map,2);
                        ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                        ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                        ggml_metal_encoder_set_buffer(ctx->enc,up,5);
                        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,64,32,1,128,1,1);
                        static bool seen=false;if(!seen){seen=true;puts("gate_vector_single_group=4");}
                        break;
                    }
                    if(getenv("PHONE_MIXED_GATE") && node->ne[2]==4 && x->ne[0]==2048 && !ctx->gate_phase){
                        const bool first=w->ne[2]==256;
                        const char *name=first?"phone_gate_k_strip_4_2_2":"phone_mixed_gate_2_2";
                        const int groups=first?8:2,tiles=512/(2*groups);
                        ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                        ggml_metal_encoder_set_buffer(ctx->enc,gate,0);ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(x),1);
                        ggml_metal_encoder_set_buffer(ctx->enc,map,2);ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                        ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);ggml_metal_encoder_set_buffer(ctx->enc,up,5);
                        if(compact)phone_dispatch_expert_width(ctx->enc,ggml_metal_get_buffer_id(ids),4,tiles,32*groups);
                        else ggml_metal_encoder_dispatch_threadgroups(ctx->enc,tiles,32,1,32*groups,1,1);
                        static bool seen[2]={};if(!seen[first]){seen[first]=true;printf("mixed_gate_positions=4 bank=%lld kernel=%s\n",(long long)w->ne[2],name);}
                        break;
                    }
                    if((getenv("PHONE_GATE_K_STRIP") || getenv("PHONE_GATE_HALF")) && node->ne[2]==4 && x->ne[0]==2048 && !compact && !ctx->gate_phase){
                        const bool halves=getenv("PHONE_GATE_HALF")!=nullptr;
                        const int shape=halves?410:atoi(getenv("PHONE_GATE_K_STRIP")),rows=halves?1:2,groups=halves?4:8;
                        if(halves || shape==822){
                            const char *name=halves?"phone_gate_half_4":"phone_gate_k_strip_4_2_2";
                            ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                            ggml_metal_encoder_set_buffer(ctx->enc,gate,0);
                            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(x),1);
                            ggml_metal_encoder_set_buffer(ctx->enc,map,2);
                            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                            ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);ggml_metal_encoder_set_buffer(ctx->enc,up,5);
                            ggml_metal_encoder_dispatch_threadgroups(ctx->enc,512/(rows*groups),32,1,32*groups,1,1);
                            static bool once[2]={};if(!once[halves]){once[halves]=true;printf(halves?"half_simd_gate_positions=4 shape=%d\n":"k_strip_gate_positions=4 shape=%d\n",shape);}
                            break;
                        }
                    }
                    if(const char *option=getenv("PHONE_GATE_SIMD_PAIR");option && node->ne[2]==4 && x->ne[0]==2048 && !compact && !ctx->gate_phase){
                        const int shape=atoi(option),rows=shape%10,groups=shape/10;
                        if((rows==2 || rows==4 || rows==8) && (groups==2 || groups==4 || groups==8)){
                            char name[48];snprintf(name,sizeof(name),"phone_gate_simdpair_4_%d",rows);
                            ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                            ggml_metal_encoder_set_buffer(ctx->enc,gate,0);
                            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(x),1);
                            ggml_metal_encoder_set_buffer(ctx->enc,map,2);
                            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                            ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);ggml_metal_encoder_set_buffer(ctx->enc,up,5);
                            ggml_metal_encoder_dispatch_threadgroups(ctx->enc,1024/(rows*groups),32,1,32*groups,1,1);
                            static bool once=false;if(!once){once=true;printf("split_simd_gate_positions=4 shape=%d\n",shape);}
                            break;
                        }
                    }
                    if(const char *option=getenv("PHONE_GATE_STAGE");option && node->ne[2]==4 && x->ne[0]==2048 && !compact && !ctx->gate_phase){
                        int shape=atoi(option),strip=shape%10,groups=shape/10%10,tile=shape/100;
                        if((strip==2 || strip==4) && (tile==8 || tile==16 || tile==32) && (groups==2 || groups==4 || groups==8)){
                            char name[48];snprintf(name,sizeof(name),"phone_stage_gate_4_%d_%d",strip,tile);
                            ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                            ggml_metal_encoder_set_buffer(ctx->enc,gate,0);
                            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(x),1);
                            ggml_metal_encoder_set_buffer(ctx->enc,map,2);
                            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                            ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                            ggml_metal_encoder_set_buffer(ctx->enc,up,5);
                            ggml_metal_encoder_dispatch_threadgroups(ctx->enc,512/(strip*groups),32,1,32*groups,1,1);
                            static bool seen=false;if(!seen){seen=true;printf("gate_stage_positions=4 shape=%d\n",shape);}
                            break;
                        }
                    }
                    if(const char *option=getenv("PHONE_GATE_BITS")?getenv("PHONE_GATE_BITS"):getenv("PHONE_GATE_WORDS")?getenv("PHONE_GATE_WORDS"):getenv("PHONE_GATE_SCATTER");option && node->ne[2]==4 && x->ne[0]==2048 && (!compact || getenv("PHONE_COMPACT_BALLOT")) && !ctx->gate_phase){
                        int shape=atoi(option),strip=shape%10,groups=shape/10;
                        if((strip==1 || strip==2 || strip==4 || strip==8) && (groups==2 || groups==4 || groups==8)){
                            char name[48];snprintf(name,sizeof(name),getenv("PHONE_GATE_BITS")?"phone_gate_bits_4_%d":getenv("PHONE_GATE_WORDS")?"phone_gate_words_4_%d":"phone_gate_scatter_4_%d",strip);
                            ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                            ggml_metal_encoder_set_buffer(ctx->enc,gate,0);
                            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(x),1);
                            ggml_metal_encoder_set_buffer(ctx->enc,map,2);
                            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                            ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                            ggml_metal_encoder_set_buffer(ctx->enc,up,5);
                            if(compact)phone_dispatch_expert_width(ctx->enc,ggml_metal_get_buffer_id(ids),4,512/(strip*groups),32*groups);
                            else ggml_metal_encoder_dispatch_threadgroups(ctx->enc,512/(strip*groups),32,1,32*groups,1,1);
                            static bool seen=false;if(!seen){seen=true;printf(getenv("PHONE_GATE_BITS")?"gate_bits_positions=4 shape=%d\n":getenv("PHONE_GATE_WORDS")?"gate_word_positions=4 shape=%d\n":"gate_scatter_four=%d\n",shape);}
                            break;
                        }
                    }
                    if(const char *option=getenv("PHONE_WARP_GATE");option && node->ne[2]==4 && x->ne[0]==2048 && !compact && !ctx->gate_phase){
                        int shape=atoi(option),width=shape%100,groups=shape/100;
                        if((width==4 || width==8 || width==16 || width==32) && (groups==2 || groups==4 || groups==8)){
                            char name[48];snprintf(name,sizeof(name),"phone_warp_gate_%d",width);
                            ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                            ggml_metal_encoder_set_buffer(ctx->enc,gate,0);
                            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(x),1);
                            ggml_metal_encoder_set_buffer(ctx->enc,map,2);
                            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                            ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                            ggml_metal_encoder_set_buffer(ctx->enc,up,5);
                            ggml_metal_encoder_dispatch_threadgroups(ctx->enc,512*width/(32*groups),32,1,32*groups,1,1);
                            static bool seen=false;if(!seen){seen=true;printf("warp_gate_shape=%d\n",shape);}
                            break;
                        }
                    }
                    int kparts=1;
                    const char *fn=rows==4?"phone_gate_group_4":"phone_gate_group_2";
                    if(getenv("PHONE_GATE_HALF4") && node->ne[2]==4){
                        fn=rows==4?"phone_gate_f16_r4":"phone_gate_f16_r2";
                        static bool seen=false;if(!seen){seen=true;printf("four_gate_half_dot_rows=%d\n",rows);}
                    }
                    if(const char *mode=getenv("PHONE_GATE_LANES")){
                        int lanes=atoi(mode);
                        GGML_ASSERT(lanes==1 || lanes==2);
                        fn=lanes==1?(rows==4?"phone_gate_l1_r4":"phone_gate_l1_r2"):(rows==4?"phone_gate_l2_r4":"phone_gate_l2_r2");
                        static bool seen=false;if(!seen){seen=true;printf("four_gate_lanes=%d rows=%d\n",lanes,rows);}
                    }
                    if(const char *mode=getenv("PHONE_GATE_MMA")){
                        const int select=atoi(mode);rows=select%10==8?8:4;
                        fn=rows==8?(select>=10?"phone_gate_mma8_single":"phone_gate_mma8"):
                                (select>=10?"phone_gate_mma4_single":"phone_gate_mma4");
                        if(select/10==2 || select/10==4){
                            kparts=select/10;
                            fn=rows==8?(kparts==2?"phone_gate_mma8_k2":"phone_gate_mma8_k4"):
                                       (kparts==2?"phone_gate_mma4_k2":"phone_gate_mma4_k4");
                        }
                        static bool seen=false;if(!seen){seen=true;printf("matrix_swiglu=%d\n",select);}
                    }
                    if(const char *mode=getenv("PHONE_GATE_WORD_MMA");mode && node->ne[2]==4){
                        int config=atoi(mode);
                        rows=config%10;kparts=config/10;
                        GGML_ASSERT(config==18 || config==24 || config==28 || config==48);
                        fn=config==24?"phone_gate_word4_k2":config==28?"phone_gate_word8_k2":config==48?"phone_gate_word8_k4":"phone_gate_word8";
                        static bool seen=false;if(!seen){seen=true;printf("gate_word_mma=%d\n",config);}
                    }
                    if(const char *mode=getenv("PHONE_GATE_SINGLE_WIDTH");mode && node->ne[2]<=5){
                        int width=atoi(mode);GGML_ASSERT(width==8 || width==16);
                        fn=width==8?"phone_gate_single8":"phone_gate_single16";rows=32/width;kparts=1;
                        static bool seen=false;if(!seen){seen=true;printf("gate_single_width=%d\n",width);}
                    }

                    char scaled_kernel[48];
                    if(const char *opt=getenv("PHONE_GATE_SCALED");opt && node->ne[2]==4){
                        int value=atoi(opt);
                        if(value==4 || value==8 || value==14 || value==18 || value==24 || value==28 || value==44 || value==48){
                            rows=value%10;kparts=std::max(1,value/10);
                            snprintf(scaled_kernel,sizeof(scaled_kernel),"phone_gate_scaled_%d",value);
                            fn=scaled_kernel;
                            static bool seen=false;if(!seen){seen=true;printf("gate_scaled_shape=%d\n",value);}
                        }
                    }
                    auto input=ggml_metal_get_buffer_id(x);
                    if(getenv("PHONE_GATE_PACK4") && node->ne[2]==4 && x->ne[0]==2048 && x->ne[1]==1 && x->nb[0]==4){
                        auto scratch=ggml_metal_get_buffer_id(node);scratch.offs+=ggml_nbytes(node);
                        ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_gate_pack4"));
                        ggml_metal_encoder_set_buffer(ctx->enc,input,0);ggml_metal_encoder_set_buffer(ctx->enc,scratch,1);
                        ggml_metal_encoder_set_bytes(ctx->enc,cfg+3,sizeof(uint32_t),2);
                        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,4,1,1,128,1,1);
                        ggml_metal_op_concurrency_reset(ctx);
                        fn=rows==4?"phone_gate_packed4":"phone_gate_packed2";kparts=1;input=scratch;
                        static bool seen=false;if(!seen){seen=true;printf("four_gate_pack_rows=%d\n",rows);}
                    }
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                    ggml_metal_encoder_set_buffer(ctx->enc,gate,0);
                    ggml_metal_encoder_set_buffer(ctx->enc,input,1);
                    ggml_metal_encoder_set_buffer(ctx->enc,map,2);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                    ggml_metal_encoder_set_buffer(ctx->enc,up,5);
                    if(ctx->gate_phase && getenv("PHONE_COMPACT_HOT_GATE")){
                        auto args=ggml_metal_get_buffer_id(ids);
                        args.offs+=(ctx->gate_phase==1?48:64)*node->ne[2]*sizeof(float);
                        phone_dispatch_expert_groups(ctx->enc,args,node->ne[2],512*kparts/(4*rows));
                        static bool logged=false;if(!logged){logged=true;printf("compact_hot_gate_groups=1\n");}
                    }else if(compact)phone_dispatch_expert_groups(ctx->enc,ggml_metal_get_buffer_id(ids),node->ne[2],512*kparts/(4*rows));
                    else ggml_metal_encoder_dispatch_threadgroups(ctx->enc,512*kparts/(4*rows),8*node->ne[2],1,128,1,1);
                    static bool seen=false;if(!seen){seen=true;printf("grouped_swiglu=1 fused_expert_gate_rows=%d\n",rows);}
                    break;
                }
                if(const char *mode=getenv("PHONE_SCALAR_PACK");mode && node->ne[2]==1 && x->ne[0]==2048 && x->ne[1]==1 && x->nb[0]==4){
                    const int option=atoi(mode),r=option/100==4?4:2,width=option%100==16?16:32;
                    auto scratch=ggml_metal_get_buffer_id(node);scratch.offs+=ggml_nbytes(node);
                    uint32_t stride=x->nb[2]/4;
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_gate_pack4"));
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(x),0);ggml_metal_encoder_set_buffer(ctx->enc,scratch,1);
                    ggml_metal_encoder_set_bytes(ctx->enc,&stride,4,2);ggml_metal_encoder_dispatch_threadgroups(ctx->enc,1,1,1,128,1,1);
                    ggml_metal_op_concurrency_reset(ctx);
                    char fn[48];snprintf(fn,sizeof(fn),"phone_scalar_packed_%d_%d",r,width);
                    auto up=ggml_metal_get_buffer_id(split?node->src[3]:w);if(!split)up.offs+=512*w->nb[1];
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(w),0);ggml_metal_encoder_set_buffer(ctx->enc,scratch,1);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(ids),2);ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);ggml_metal_encoder_set_buffer(ctx->enc,up,5);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,512/(4*r),8,1,128,1,1);
                    static bool seen=false;if(!seen){seen=true;printf("scalar_packed_gate_shape=%d\n",option);}break;
                }
                const char *name=split?(rows==4?"phone_gate_split_4":"phone_gate_split_2"):
                    (rows==4?"phone_gate_dot_4":"phone_gate_dot_2");
                auto up_bid=ggml_metal_get_buffer_id(split?node->src[3]:w);
                int simd_groups=4;
                if(const char *mode=getenv("PHONE_WHOLE_GATE")){
                    rows=atoi(mode);if(rows!=1 && rows!=2 && rows!=4)rows=2;
                    name=rows==1?"phone_gate_whole_1":rows==2?"phone_gate_whole_2":"phone_gate_whole_4";
                    if(!split)up_bid.offs+=512*w->nb[1];
                    static bool shown=false;if(!shown){shown=true;printf("whole_gate_rows=%d\n",rows);}
                }

                char scalar_name[48];
                if(const char *mode=getenv("PHONE_SCALAR_GATE");mode && node->ne[2]==1 && x->ne[0]==2048) {
                    const int option=atoi(mode), width=option%100, groups=option/100;
                    if((width==4 || width==8 || width==16 || width==32) && (groups==1 || groups==2 || groups==4 || groups==8)) {
                        snprintf(scalar_name,sizeof(scalar_name),"phone_scalar_gate_%d",width);
                        name=scalar_name; rows=32/width; simd_groups=groups;
                        up_bid=ggml_metal_get_buffer_id(split?node->src[3]:w);
                        if(!split)up_bid.offs+=512*w->nb[1];
                        static bool seen=false;if(!seen){seen=true;printf("scalar_gate_shape=%d\n",option);}
                    }
                }
                if(const char *mode=getenv("PHONE_GATE_STAGE");mode && node->ne[2]==1 && x->ne[0]==2048){
                    const int shape=atoi(mode),strip=shape%10,groups=shape/10%10,tile=shape/100;
                    if((strip==2 || strip==4) && (tile==8 || tile==16 || tile==32) && (groups==2 || groups==4 || groups==8)){
                        snprintf(scalar_name,sizeof(scalar_name),"phone_stage_gate_1_%d_%d",strip,tile);
                        name=scalar_name;rows=strip;simd_groups=groups;
                        up_bid=ggml_metal_get_buffer_id(split?node->src[3]:w);
                        if(!split)up_bid.offs+=512*w->nb[1];
                        static bool seen=false;if(!seen){seen=true;printf("gate_stage_positions=1 shape=%d\n",shape);}
                    }
                }
                if(const char *mode=getenv("PHONE_GATE_BITS")?getenv("PHONE_GATE_BITS"):getenv("PHONE_GATE_WORDS")?getenv("PHONE_GATE_WORDS"):getenv("PHONE_GATE_SCATTER");mode && node->ne[2]==1 && x->ne[0]==2048){
                    const int shape=atoi(mode),strip=shape%10,groups=shape/10;
                    if((strip==1 || strip==2 || strip==4 || strip==8) && (groups==2 || groups==4 || groups==8)){
                        snprintf(scalar_name,sizeof(scalar_name),getenv("PHONE_GATE_BITS")?"phone_gate_bits_1_%d":getenv("PHONE_GATE_WORDS")?"phone_gate_words_1_%d":"phone_gate_scatter_1_%d",strip);
                        name=scalar_name;rows=strip;simd_groups=groups;
                        up_bid=ggml_metal_get_buffer_id(split?node->src[3]:w);
                        if(!split)up_bid.offs+=512*w->nb[1];
                        static bool seen=false;if(!seen){seen=true;printf(getenv("PHONE_GATE_BITS")?"gate_bits_positions=1 shape=%d\n":getenv("PHONE_GATE_WORDS")?"gate_word_positions=1 shape=%d\n":"gate_scatter_scalar=%d\n",shape);}
                    }
                }
                if(const char *option=getenv("PHONE_GATE_SIMD_PAIR");option && node->ne[2]==1 && x->ne[0]==2048){
                    const int shape=atoi(option),strip=shape%10,groups=shape/10;
                    if((strip==2 || strip==4 || strip==8) && (groups==2 || groups==4 || groups==8)){
                        snprintf(scalar_name,sizeof(scalar_name),"phone_gate_simdpair_1_%d",strip);
                        name=scalar_name;rows=strip/2;simd_groups=groups;
                        up_bid=ggml_metal_get_buffer_id(split?node->src[3]:w);
                        if(!split)up_bid.offs+=512*w->nb[1];
                        static bool once=false;if(!once){once=true;printf("split_simd_gate_positions=1 shape=%d\n",shape);}
                    }
                }
                if((getenv("PHONE_GATE_K_STRIP") || getenv("PHONE_GATE_HALF")) && node->ne[2]==1 && x->ne[0]==2048){
                    const bool halves=getenv("PHONE_GATE_HALF")!=nullptr;
                    const int shape=halves?241:atoi(getenv("PHONE_GATE_K_STRIP")),strip=(shape/10)%10,groups=shape/100;
                    if(halves || shape==242 || shape==224){
                        snprintf(scalar_name,sizeof(scalar_name),"phone_gate_k_strip_1_%d_%d",strip,shape%10);
                        name=halves?"phone_gate_half_1":scalar_name;rows=strip;simd_groups=groups;
                        up_bid=ggml_metal_get_buffer_id(split?node->src[3]:w);
                        if(!split)up_bid.offs+=512*w->nb[1];
                        static bool once[2]={};if(!once[halves]){once[halves]=true;printf(halves?"half_simd_gate_positions=1 shape=%d\n":"k_strip_gate_positions=1 shape=%d\n",shape);}
                    }
                }
                if(getenv("PHONE_ROW_VECTOR_GATE") && node->ne[2]==1 && x->ne[0]==2048){
                    name="phone_row_vector_gate_one";rows=2;simd_groups=2;
                    up_bid=ggml_metal_get_buffer_id(split?node->src[3]:w);
                    if(!split)up_bid.offs+=512*w->nb[1];
                    static bool seen=false;if(!seen){seen=true;puts("row_vector_gate_positions=1");}
                }
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                ggml_metal_encoder_set_buffer(ctx->enc,up_bid,5);
                if(split){static bool logged=false;if(!logged){logged=true;printf("direct_gate_rows=%d\n",rows);}}
                for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,512/(simd_groups*rows),8,node->ne[2],simd_groups*32,1,1);
                static bool seen=false;if(!seen){seen=true;printf("fused_expert_gate_rows=%d\n",rows);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51425238){
                auto *src=node->src[0];
                uint32_t cfg[4]={uint32_t(src->ne[0]),uint32_t(src->nb[1]/4),uint32_t(node->ne[1]),0};
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,node->op_params[9]?"phone_selected_routes":"phone_top_routes"));
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(src),0);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),1);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),2);
                ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+8,sizeof(float),3);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,cfg[2],1,1,32,1,1);
                static bool seen[2]={};const int mode=node->op_params[9]!=0;
                if(!seen[mode]){seen[mode]=true;printf("top_routes_active=1 winner_ids=%d\n",mode);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x48555050){
                uint32_t width=node->ne[0],nt=node->ne[1];
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,nt==1?"phone_hc_up_pair_1":"phone_hc_up_pair_4"));
                for(int j=0;j<6;++j)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),6);
                ggml_metal_encoder_set_bytes(ctx->enc,&width,4,7);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,width/4,2,1,128,1,1);
                static unsigned seen=0;if(!(seen&nt)){seen|=nt;printf("paired_hc_up_positions=%u\n",nt);}break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51424843){
                uint32_t width=node->ne[0];
                if(node->op_params[10]==8){
                    const unsigned nt=node->ne[1];const bool four=nt%4==0;
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,four?"phone_q8_tile_4_8":"phone_q8_tile_1_8"));
                    for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,512,four?nt/4:nt,1,128,1,1);
                    static bool seen[2]={};if(!seen[four]){seen[four]=true;printf("q8_tiled_mix_rows=%u\n",four?4:1);}
                    break;
                }
                if(const char *opt=getenv("PHONE_HC_ROWS");opt && node->src[0]->type==GGML_TYPE_Q8_0 && width==2048 &&
                   node->ne[1]>=1 && node->ne[1]<=5){
                    const int positions=node->ne[1];
                    int rows=atoi(opt);
                    if(positions==4){if(rows!=2 && rows!=8)rows=4;}
                    else if(positions==1){if(rows!=2)rows=4;}
                    else rows=4;
                    char name[48];snprintf(name,sizeof(name),"phone_q8_hc_rows_%d_%d",positions,rows);
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                    for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,width/(8*rows),1,1,256,1,1);
                    static int seen=0;if(!(seen&(1<<positions))){seen|=1<<positions;printf("hc_mix_rows positions=%d rows=%d\n",positions,rows);}
                    break;
                }
                if(node->src[0]->type==GGML_TYPE_Q8_0 && getenv("PHONE_HC_CHANNEL") && width==2048 &&
                   (node->ne[1]==1 || node->ne[1]==3 || node->ne[1]==4 || node->ne[1]==5)){
                    const int positions=node->ne[1];
                    char name[48];snprintf(name,sizeof(name),"phone_q8_hc_channel_%d",positions);
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                    for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,width/64,1,1,256,1,1);
                    static int seen=0;if(!(seen&(1<<positions))){seen|=1<<positions;printf("hc_mix_channel positions=%d\n",positions);}
                    break;
                }
                if(node->src[0]->type==GGML_TYPE_Q8_0){
                    const int positions=node->ne[1];
                    GGML_ASSERT(((positions>=1 && positions<=5) || positions==8) && width==2048);
                    static const char *const hc_words[6]={nullptr,"one","two","three","four","five"};
                    char name[48];
                    snprintf(name,sizeof(name),"phone_q8_hc_%s",positions==8?"eight":hc_words[positions]);
                    if(getenv("PHONE_Q8_LANE_SIGMOID") && (positions==1 || positions==4)){
                        snprintf(name,sizeof(name),"%s",positions==1?"phone_q8_hc_lane_one":"phone_q8_hc_lane_four");
                        static int logged=0;if(!(logged&positions)){logged|=positions;printf("q8_lane_sigmoid_positions=%d\n",positions);}
                    }
                    if(const char *opt=getenv("PHONE_Q8_HC_SPLIT");opt && (positions==1 || positions==4)){
                        const int shape=atoi(opt);
                        GGML_ASSERT(shape==22 || shape==41 || shape==48);
                        snprintf(name,sizeof(name),"phone_q8_split_%d_%d",positions,shape);
                        static int seen=0;if(!(seen&positions)){seen|=positions;printf("q8_hc_split_width=%d shape=%d\n",positions,shape);}
                    }
                    const bool matrix=positions==4 && getenv("PHONE_Q8_HC_MMA");
                    if(matrix){
                        snprintf(name,sizeof(name),"phone_q8_up_matrix_four");
                        static bool logged=false;if(!logged){logged=true;puts("q8_matrix_mix_width=4");}
                    }
                    const bool cached=!matrix && getenv("PHONE_Q8_CACHED_MIX");
                    if(cached){
                        snprintf(name,sizeof(name),"phone_q8_cached_mix_%d",positions);
                        static unsigned seen=0;
                        if(!(seen&(1u<<positions))){seen|=1u<<positions;printf("cached_hc_mix=%d\n",positions);}
                    }
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                    for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,width/((matrix || cached)?8:4),1,1,cached?256:128,1,1);
                    static unsigned seen=0;if(!(seen&(1u<<positions))){seen|=1u<<positions;printf("q8_hc_mix_width=%d\n",positions);}
                    break;
                }
                if(node->src[0]->type==GGML_TYPE_BF16){
                    GGML_ASSERT(node->ne[1]==1 && width==2048);
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_bf16_hc_mix_one"));
                    for(int i=0;i<3;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,width/4,1,1,128,1,1);
                    static bool seen=false;if(!seen){seen=true;puts("bf16_hc_mix_width=1");}
                    break;
                }
                if(node->src[3] && getenv("PHONE_HC_TILES")){
                    const int nt=node->ne[1];int rows=atoi(getenv("PHONE_HC_TILES"));if(rows!=2 && rows!=4)rows=1;
                    char fn[48];snprintf(fn,sizeof(fn),"phone_hc_tiles_%d_%d",nt,rows);
                    ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,fn));
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[3]),0);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[1]),1);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[2]),2);
                    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,width/(4*rows),1,1,128,1,1);
                    static int seen=0;if(!(seen&nt)){seen|=nt;printf("hc_tile_positions=%d rows=%d\n",nt,rows);}
                    break;
                }
                const int mode=atoi(getenv("PHONE_HC_MIX"));
                const bool together=mode==5 && (node->ne[1]==4 || node->ne[1]==5);
                const char *kernel=together?(node->ne[1]==4?"phone_hc_positions_4":"phone_hc_positions_5"):
                    mode==4?"phone_hc_four":mode==2?"phone_hc_wide":mode>=3?"phone_hc_subgroup":"phone_hc_mix";

                int tiles=width/(mode==4?16:mode==2?8:4), grid_y=together?1:node->ne[1];
                char streams_name[48];
                if(const char *opt=getenv("PHONE_HC_STREAMS");opt && (node->ne[1]==1 || node->ne[1]==4)){
                    const int rows=atoi(opt);
                    if((rows==1 || rows==2 || rows==4 || rows==8) && width%rows==0) {
                        snprintf(streams_name,sizeof(streams_name),"phone_hc_streams_%d_%d",int(node->ne[1]),rows);
                        kernel=streams_name;tiles=width/rows;grid_y=1;
                        static int seen=0;if(!(seen&node->ne[1])){seen|=node->ne[1];printf("hc_stream_positions=%d rows=%d\n",int(node->ne[1]),rows);}
                    }
                }
                if(getenv("PHONE_HC_SCATTER") && node->ne[1]==4){
                    kernel="phone_hc_reduce_scatter";tiles=width/4;grid_y=1;
                    static bool seen=false;if(!seen){seen=true;puts("hc_reduce_scatter_positions=4");}
                }
                int threads=128;
                if(const char *arg=getenv("PHONE_HC_BAND");arg && (node->ne[1]==1 || node->ne[1]==4)){
                    const int shape=atoi(arg), groups=shape/10,rows=shape%10;
                    if((groups==2 || groups==4 || groups==8) && (rows==1 || rows==2 || rows==4) &&
                       (node->ne[1]==4 || rows==4) && width%(groups*rows)==0){
                        snprintf(streams_name,sizeof(streams_name),"phone_hc_band_%d_%d",int(node->ne[1]),rows);
                        kernel=streams_name;tiles=width/(groups*rows);grid_y=1;threads=groups*32;
                        static int seen=0;if(!(seen&node->ne[1])){seen|=node->ne[1];printf("hc_band_positions=%d shape=%d\n",int(node->ne[1]),shape);}
                    }
                }
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,kernel));
                for(int i=0;i<3;++i) ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),3);
                ggml_metal_encoder_set_bytes(ctx->enc,&width,sizeof(width),4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,tiles,grid_y,1,threads,1,1);
                static bool reported=false;
                if(!reported){reported=true;printf("hc_mix_kernel_active=1 mode=%d\n",mode);}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51425434){
                uint32_t shape[]={uint32_t(node->src[1]->ne[0]/32),uint32_t(node->ne[0]),uint32_t(node->ne[1])};
                const char *name=shape[2]==1?"phone_dense_tile_1":shape[2]==4?"phone_dense_tile_4":shape[2]==5?"phone_dense_tile_5":"phone_dense_tile_var";
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[0]),0);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[1]),1);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
                ggml_metal_encoder_set_bytes(ctx->enc,shape,sizeof(shape),3);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,shape[1]/16,1,1,128,1,1);
                static bool reported=false;
                if(!reported){reported=true;printf("dense_tile_kernel_active=1\n");}
                break;
            }
            if(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51424438 || node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51444448){
                const bool combine=node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51444448;
                auto *w=node->src[0],*x=node->src[1],*ids=node->src[2];
                uint32_t cfg[]={uint32_t(w->nb[1]),uint32_t(w->nb[2]),uint32_t(x->nb[1]/4),uint32_t(x->nb[2]/4),uint32_t(ids->nb[1]/4),uint32_t(node->ne[0]),uint32_t(getenv("PHONE_RANK_FMA")!=nullptr)};
                int rows=4,threads=256;char name[40]="phone_down_reduce8";
                if(const char *setting=getenv("PHONE_MIX_DOWN")){
                    const int mode=atoi(setting),wins=mode/10,band=mode%10;
                    if((wins==4 || wins==8 || wins==16) && (band==2 || band==4 || band==8) && node->ne[0]%band==0){
                        rows=band;threads=8*wins;
                        snprintf(name,sizeof(name),"phone_mix_down_%d_%d",wins,band);
                        static int seen=0;const int pos=int(node->ne[1]);
                        if(!(seen&(1<<pos))){seen|=1<<pos;printf("mix_down_positions=%d shape=%d\n",pos,mode);}
                    }
                }
                if(const char *setting=getenv("PHONE_STRIP_MIX");setting && (combine || node->ne[1]==1)){
                    int mode=atoi(setting),groups=mode/10,band=mode%10;
                    if((groups==2 || groups==4 || groups==8) && (band==2 || band==4 || band==8) && node->ne[0]%(2*band)==0){
                        if(cfg[6]){static bool seen=false;if(!seen){seen=true;puts("ordered_rank_fma=1");}}
                        rows=2*band;threads=32*groups;snprintf(name,sizeof(name),combine?"phone_strip_post_%d_%d":"phone_strip_mix_%d_%d",groups,band);
                        static bool logged=false;if(!logged){logged=true;printf("scalar_weighted_strip=%d\n",mode);}
                    }
                }
                ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,name));
                for(int i=0;i<4;++i)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[i]),i);
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),4);
                ggml_metal_encoder_set_bytes(ctx->enc,cfg,sizeof(cfg),5);
                if(combine){
                    for(int k=0;k<3;k++)ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[4+k]),6+k);
                    static bool seen=false;if(!seen){seen=true;puts("weighted_strip_hc_residual=1");}
                }
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc,node->ne[0]/rows,combine?1:node->ne[1],1,threads,1,1);
                static bool reported=false;
                if(!reported){reported=true;printf("down_reduce8_active=1\n");}
                break;
            }
            GGML_ASSERT(node->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51425338);
            uint32_t width=node->ne[0]/4;
            ggml_metal_encoder_set_pipeline(ctx->enc,phone_kernel(ctx->lib,"phone_weighted_sum8"));
            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[0]),0);
            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[1]),1);
            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),2);
            ggml_metal_encoder_set_bytes(ctx->enc,&width,sizeof(width),3);
            ggml_metal_encoder_dispatch_threadgroups(ctx->enc,(width+63)/64,node->ne[1],1,64,1,1);
            static bool reported=false;
            if(!reported){reported=true;printf("weighted_sum8_active=1\n");}
        } break;
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            {
                n_fuse = ggml_metal_op_sum_rows(ctx, idx);
            } break;
        case GGML_OP_CUMSUM:
            {
                n_fuse = ggml_metal_op_cumsum(ctx, idx);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_fuse = ggml_metal_op_lightning_indexer(ctx, idx);
            } break;
        case GGML_OP_TOP_K_MASK:
            {
                n_fuse = ggml_metal_op_top_k_mask(ctx, idx);
            } break;
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_fuse = ggml_metal_op_dsv4_hc(ctx, idx);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_fuse = ggml_metal_op_soft_max(ctx, idx);
            } break;
        case GGML_OP_SSM_CONV:
            {
                n_fuse = ggml_metal_op_ssm_conv(ctx, idx);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                n_fuse = ggml_metal_op_ssm_scan(ctx, idx);
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
            {
                n_fuse = ggml_metal_op_rwkv(ctx, idx);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                n_fuse = ggml_metal_op_gated_delta_net(ctx, idx);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                n_fuse = ggml_metal_op_solve_tri(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT:
            {
                n_fuse = ggml_metal_op_mul_mat(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_mul_mat_id(ctx, idx);
            } break;
        case GGML_OP_GET_ROWS:
            {
                n_fuse = ggml_metal_op_get_rows(ctx, idx);
            } break;
        case GGML_OP_SET_ROWS:
            {
                n_fuse = ggml_metal_op_set_rows(ctx, idx);
            } break;
        case GGML_OP_DIAG:
            {
                n_fuse = ggml_metal_op_diag(ctx, idx);
            } break;
        case GGML_OP_L2_NORM:
            {
                n_fuse = ggml_metal_op_l2_norm(ctx, idx);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                n_fuse = ggml_metal_op_group_norm(ctx, idx);
            } break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
            {
                n_fuse = ggml_metal_op_norm(ctx, idx);
            } break;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            {
                n_fuse = ggml_metal_op_rope(ctx, idx);
            } break;
        case GGML_OP_IM2COL:
            {
                n_fuse = ggml_metal_op_im2col(ctx, idx);
            } break;
        case GGML_OP_CONV_2D:
            {
                n_fuse = ggml_metal_op_conv_2d(ctx, idx);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                n_fuse = ggml_metal_op_conv_2d_dw(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                n_fuse = ggml_metal_op_conv_transpose_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_fuse = ggml_metal_op_conv_transpose_2d(ctx, idx);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                n_fuse = ggml_metal_op_col2im_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_3D:
            {
                n_fuse = ggml_metal_op_conv_3d(ctx, idx);
            } break;
        case GGML_OP_UPSCALE:
            {
                n_fuse = ggml_metal_op_upscale(ctx, idx);
            } break;
        case GGML_OP_PAD:
            {
                n_fuse = ggml_metal_op_pad(ctx, idx);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                n_fuse = ggml_metal_op_pad_reflect_1d(ctx, idx);
            } break;
        case GGML_OP_ROLL:
            {
                n_fuse = ggml_metal_op_roll(ctx, idx);
            } break;
        case GGML_OP_ARANGE:
            {
                n_fuse = ggml_metal_op_arange(ctx, idx);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                n_fuse = ggml_metal_op_timestep_embedding(ctx, idx);
            } break;
        case GGML_OP_ARGSORT:
            {
                n_fuse = ggml_metal_op_argsort(ctx, idx);
            } break;
        case GGML_OP_TOP_K:
            {
                n_fuse = ggml_metal_op_top_k(ctx, idx);
            } break;
        case GGML_OP_TRI:
            {
                n_fuse = ggml_metal_op_tri(ctx, idx);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                n_fuse = ggml_metal_op_flash_attn_ext(ctx, idx);
            } break;
        case GGML_OP_SET:
            {
                n_fuse = ggml_metal_op_set(ctx, idx);
            } break;
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT:
            {
                n_fuse = ggml_metal_op_cpy(ctx, idx);
            } break;
        case GGML_OP_POOL_1D:
            {
                n_fuse = ggml_metal_op_pool_1d(ctx, idx);
            } break;
        case GGML_OP_POOL_2D:
            {
                n_fuse = ggml_metal_op_pool_2d(ctx, idx);
            } break;
        case GGML_OP_ARGMAX:
            {
                n_fuse = ggml_metal_op_argmax(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                n_fuse = ggml_metal_op_opt_step_adamw(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_SGD:
            {
                n_fuse = ggml_metal_op_opt_step_sgd(ctx, idx);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                n_fuse = ggml_metal_op_count_equal(ctx, idx);
            } break;
        default:
            {
                GGML_LOG_ERROR("%s: error: node %3d, op = %8s not implemented\n", __func__, idx, ggml_op_name(node->op));
                GGML_ABORT("fatal error");
            }
    }

    if (ctx->debug_graph > 0) {
        if (n_fuse > 1) {
            GGML_LOG_DEBUG("%s:               fuse %d ops\n", __func__, n_fuse);
        }
    }

    // update the mem ranges in the encoding context
    for (int i = 0; i < n_fuse; ++i) {
        if (!ggml_metal_op_concurrency_add(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);
        }
    }

    return n_fuse;
}

int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_capture) {
        ggml_metal_encoder_debug_group_push(ctx->enc, ggml_op_desc(ctx->node(idx)));
    }

    int res = ggml_metal_op_encode_impl(ctx, idx);
    if (idx + res > ctx->n_nodes()) {
        GGML_ABORT("fusion error: nodes spanning multiple encoders have been fused. this indicates a bug in the fusion logic %s",
                "https://github.com/ggml-org/llama.cpp/pull/14849");
    }

    if (ctx->use_capture) {
        ggml_metal_encoder_debug_group_pop(ctx->enc);
    }

    return res;
}

int ggml_metal_op_concat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t dim = ((const int32_t *) op->op_params)[0];

    const bool is_q = ggml_is_quantized(op->type);

    // for quantized types, concat is done at the block level (nb0 == type_size == block size)
    int32_t ne00_arg = ne00;
    int32_t ne10_arg = ne10;
    int32_t ne0_arg  = ne0;
    if (is_q) {
        const int32_t blck = ggml_blck_size(op->type);
        GGML_ASSERT(ne00 % blck == 0);
        GGML_ASSERT(ne10 % blck == 0);
        GGML_ASSERT(ne0  % blck == 0);
        ne00_arg = ne00/blck;
        ne10_arg = ne10/blck;
        ne0_arg  = ne0/blck;
    }

    int nth = std::min(256, ne0_arg);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;
    if (nth < 256) {
        nrptg = std::min((256 + nth - 1) / nth, ne1);
        if (nrptg * nth > 256) {
            nrptg = 256 / nth;
        }
    }

    const int nw0 = (ne1 + nrptg - 1) / nrptg;

    // split long rows across threadgroups when there are too few rows to fill the GPU
    const int64_t n_rows = (int64_t) nw0*ne2*ne3;

    int nc0 = 1;
    if (nrptg == 1) {
        nc0 = (int) std::max<int64_t>(1, std::min<int64_t>((ne0_arg + nth - 1)/nth, (GGML_METAL_MIN_THREADGROUPS + n_rows - 1)/n_rows));
    }

    ggml_metal_kargs_concat args = {
        /*.ne00 =*/ ne00_arg,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10_arg,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0_arg,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.dim  =*/ dim,
        /*.nc0  =*/ nc0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_concat(lib, op->type);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*nc0, ne2, ne3, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_repeat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // TODO: optimize for degenerate cases such as ggml_nelements(op->src[0]) == 1 and others

    auto pipeline = ggml_metal_library_get_pipeline_repeat(lib, op->type);

    ggml_metal_kargs_repeat args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_acc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ pnb1,
        /*.nb02 =*/ pnb2,
        /*.nb03 =*/ pnb3,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
        /*.offs =*/ offs,
        /*.o1   =*/ { 0 },
    };

    auto pipeline = ggml_metal_library_get_pipeline_bin_one(lib, GGML_OP_ADD);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    int nth = 1;

    while (2*nth < args.ne0 && nth < nth_max) {
        nth *= 2;
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, ne11, ne12, ne13, nth, 1, 1);

    return 1;
}

int ggml_metal_op_unary(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    // the sigmoid and sqrt(softplus) TOPK_MOE fusions anchor at the gating unary node
    if (op->op == GGML_OP_UNARY && ctx->use_fusion() &&
        (ggml_get_unary_op(op) == GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID)) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_unary args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.slope =*/ 0.0,
        /*.scale =*/ 0.0,
        /*.bias  =*/ 0.0,
        /*.val   =*/ 0.0,
        /*.min   =*/ 0.0,
        /*.max   =*/ 0.0,
    };

    if (op->op == GGML_OP_LEAKY_RELU) {
        args.slope = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_SCALE) {
        args.scale = ggml_get_op_params_f32(op, 0);
        args.bias  = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_FILL) {
        args.val = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_CLAMP) {
        args.min = ggml_get_op_params_f32(op, 0);
        args.max = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
        args.slope = ggml_get_op_params_f32(op, 1); // alpha_n
        args.scale = ggml_get_op_params_f32(op, 2); // alpha_p
        args.bias  = ggml_get_op_params_f32(op, 3); // beta
        args.val   = ggml_get_op_params_f32(op, 4); // eps
    }

    auto pipeline = ggml_metal_library_get_pipeline_unary(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    if (pipeline.cnt) {
        const int n = pipeline.c4 ? ggml_nelements(op)/4 : ggml_nelements(op);

        const int nth = MIN(256, n);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n + nth - 1)/nth, 1, 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        const int nth = MIN(args.ne00, nth_max);
        const int nk0 = (args.ne00 + nth - 1)/nth;

        ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}

int ggml_metal_op_glu(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    if (op->src[1]) {
        GGML_ASSERT(ggml_are_same_shape(op->src[0], op->src[1]));
    }

    auto pipeline = ggml_metal_library_get_pipeline_glu(lib, op);

    const int32_t swp = ggml_get_op_params_i32(op, 1);
    const float alpha = ggml_get_op_params_f32(op, 2);
    const float limit = ggml_get_op_params_f32(op, 3);

    const int32_t i00 = swp ? ne0 : 0;
    const int32_t i10 = swp ? 0 : ne0;

    ggml_metal_kargs_glu args = {
        /*.ne00 =*/ ne00,
        /*.nb01 =*/ nb01,
        /*.ne10 =*/ op->src[1] ? ne10 : ne00,
        /*.nb11 =*/ op->src[1] ? nb11 : nb01,
        /*.ne0  =*/ ne0,
        /*.nb1  =*/ nb1,
        /*.i00  =*/ op->src[1] ? 0 : i00,
        /*.i10  =*/ op->src[1] ? 0 : i10,
        /*.alpha=*/ alpha,
        /*.limit=*/ limit
    };

    const int64_t nrows = ggml_nrows(op->src[0]);

    // split each row over several threadgroups: with a single row (decode) one threadgroup would run on one GPU core
    const int32_t nth = std::max(1, std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), std::min(256, ne0)));
    const int32_t nk  = (ne0 + nth - 1)/nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk, nrows, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op  = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const uint64_t n = (uint64_t) ggml_nelements(op->src[0]);

    ggml_metal_kargs_sum args = {
        /*.np =*/ n,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum(lib, op);

    int nth = 32; // SIMD width

    while (nth < (int) n && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) n);

    const int nsg = (nth + 31) / 32;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(nsg * sizeof(float), 16), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_sum_rows args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum_rows(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < args.ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) args.ne00);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    if (ne00 <= N_SHORT_ROW_NCOLS) {
        const int nth = 256;

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01*ne02 + nth - 1)/nth, 1, ne03, nth, 1, 1);

        return 1;
    }

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_cumsum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline_blk = ggml_metal_library_get_pipeline_cumsum_blk(lib, op);

    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_blk)) {
        nth *= 2;
    }

    GGML_ASSERT(ne00 <= nth*nth);

    const int64_t net0 = (ne00 + nth - 1) / nth;
    const int64_t net1 = ne01;
    const int64_t net2 = ne02;
    const int64_t net3 = ne03;

    const uint64_t nbt0 = sizeof(float);
    const uint64_t nbt1 = net0*nbt0;
    const uint64_t nbt2 = net1*nbt1;
    const uint64_t nbt3 = net2*nbt2;

    const size_t smem = GGML_PAD(32*sizeof(float), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    {
        ggml_metal_kargs_cumsum_blk args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.net0 =*/ net0,
            /*.net1 =*/ net1,
            /*.net2 =*/ net2,
            /*.net3 =*/ net3,
            /*.nbt0 =*/ nbt0,
            /*.nbt1 =*/ nbt1,
            /*.nbt2 =*/ nbt2,
            /*.nbt3 =*/ nbt3,
            /*.outb =*/ ne00 > nth,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
    }

    if (ne00 > nth) {
        ggml_metal_op_concurrency_reset(ctx);

        {
            ggml_metal_kargs_cumsum_blk args = {
                /*.ne00 =*/ net0,
                /*.ne01 =*/ net1,
                /*.ne02 =*/ net2,
                /*.ne03 =*/ net3,
                /*.nb00 =*/ nbt0,
                /*.nb01 =*/ nbt1,
                /*.nb02 =*/ nbt2,
                /*.nb03 =*/ nbt3,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
                /*.outb =*/ false,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, net1, net2, net3, nth, 1, 1);
        }

        ggml_metal_op_concurrency_reset(ctx);

        {
            auto pipeline_add = ggml_metal_library_get_pipeline_cumsum_add(lib, op);

            ggml_metal_kargs_cumsum_add args = {
                /*.ne00 =*/ ne00,
                /*.ne01 =*/ ne01,
                /*.ne02 =*/ ne02,
                /*.ne03 =*/ ne03,
                /*.nb00 =*/ nb00,
                /*.nb01 =*/ nb01,
                /*.nb02 =*/ nb02,
                /*.nb03 =*/ nb03,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_add);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
        }
    }

    return 1;
}

int ggml_metal_op_get_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_get_rows(lib, op->src[0]->type);

    ggml_metal_kargs_get_rows args = {
        /*.ne00t =*/ ggml_is_quantized(op->src[0]->type) ? ne00/16 : ne00,
        /*.ne00  =*/ ne00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    const int nth = std::min(args.ne00t, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const int nw0 = (args.ne00t + nth - 1)/nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne10, ne11, ne12, nth, 1, 1);

    return 1;
}

int ggml_metal_op_set_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_set_rows(lib, op);

    const int32_t nk0 = ne0/ggml_blck_size(op->type);

    int nth = 32; // SIMD width

    while (nth < nk0 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    int nrptg = 1;
    if (nth > nk0) {
        nrptg = (nth + nk0 - 1)/nk0;
        nth   = nk0;

        if (nrptg*nth > ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nrptg--;
        }
    }

    nth = std::min(nth, nk0);

    ggml_metal_kargs_set_rows args = {
        /*.nk0  =*/ nk0,
        /*.ne01 =*/ ne01,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nrptg - 1)/nrptg, ne02, ne03, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_diag(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(int32_t,  ne, op, ne);
    GGML_TENSOR_LOCALS(uint64_t, nb, op, nb);

    ggml_metal_kargs_diag args = {
        /*.ne00 =*/ne00,
        /*.ne01 =*/ne01,
        /*.ne02 =*/ne02,
        /*.ne03 =*/ne03,
        /*.nb00 =*/nb00,
        /*.nb01 =*/nb01,
        /*.nb02 =*/nb02,
        /*.nb03 =*/nb03,
        /*.ne0  =*/ne0,
        /*.ne1  =*/ne1,
        /*.ne2  =*/ne2,
        /*.ne3  =*/ne3,
        /*.nb0  =*/nb0,
        /*.nb1  =*/nb1,
        /*.nb2  =*/nb2,
        /*.nb3  =*/nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_diag(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, 32, 1, 1);

    return 1;
}

int ggml_metal_op_lightning_indexer(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(op->op == GGML_OP_LIGHTNING_INDEXER);

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * w = op->src[2];
    const ggml_tensor * m = op->src[3];

    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(k->type == GGML_TYPE_F32  ||
                k->type == GGML_TYPE_F16  ||
                k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q4_0 ||
                k->type == GGML_TYPE_Q4_1 ||
                k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q5_1 ||
                k->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(w->type == GGML_TYPE_F32);
    GGML_ASSERT(m->type == GGML_TYPE_F16);
    GGML_ASSERT(op->type == GGML_TYPE_F32);

    GGML_ASSERT(q->ne[0] == OP_LIGHTNING_INDEXER_DK);

    const bool batched_archive=getenv("PHONE_BATCH_ARCHIVE_INDEX") && (q->ne[2]==4 || q->ne[2]==8);
    const bool wide_archive=getenv("PHONE_WIDE_ARCHIVE_INDEX") && (q->ne[2]==1 || q->ne[2]==4);
    if((wide_archive || batched_archive || getenv("PHONE_ARCHIVE_INDEX")) && !strcmp(op->name,"flash_archive_index") &&
       k->type==GGML_TYPE_F16 && k->ne[2]>=8 && k->nb[2]==256 && q->ne[1]==4 && (q->ne[2]<=5 || batched_archive) &&
       ggml_is_contiguous(w) && ggml_is_contiguous(op)){
        uint32_t shape[]={uint32_t(k->ne[2]),uint32_t(q->ne[2]),uint32_t(q->nb[1]),uint32_t(q->nb[2])};
        const char *kernel=wide_archive?(q->ne[2]==1?"phone_archive_wide_index1":"phone_archive_wide_index4"):batched_archive?(q->ne[2]==8?"phone_archive_index8":"phone_archive_index4"):"phone_archive_index";
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(ctx->lib,kernel));
        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(q),0);ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(k),1);
        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),2);ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),3);
        ggml_metal_encoder_set_bytes(enc,shape,sizeof(shape),4);
        const unsigned groups=wide_archive?8:4;
        ggml_metal_encoder_dispatch_threadgroups(enc,(shape[0]+8*groups-1)/(8*groups),1,1,32*groups,1,1);
        static unsigned seen=0;
        const auto bit=1u<<shape[1];
        if(!(seen&bit)){seen|=bit;printf("archive_index_simdgroup=1 rows=%u batched=%d groups=%u\n",shape[1],int(batched_archive),groups);}
        return 1;
    }
    ggml_metal_kargs_lightning_indexer args = {
        /*.n_kv      =*/ (int32_t) k->ne[2],
        /*.n_batch   =*/ (int32_t) q->ne[2],
        /*.mask_ne3  =*/ (int32_t) m->ne[3],
        /*.nb1       =*/ op->nb[1],
        /*.nb3       =*/ op->nb[3],
        /*.nbq1      =*/ q->nb[1],
        /*.nbq2      =*/ q->nb[2],
        /*.nbq3      =*/ q->nb[3],
        /*.nbk2      =*/ k->nb[2],
        /*.nbk3      =*/ k->nb[3],
        /*.nbw1      =*/ w->nb[1],
        /*.nbw3      =*/ w->nb[3],
        /*.nbm1      =*/ m->nb[1],
        /*.nbm3      =*/ m->nb[3],
    };

    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(q),  1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k),  2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w),  3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(m),  4);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 5);

    const int nsg   = OP_LIGHTNING_INDEXER_NSG;
    const int nkptg = OP_LIGHTNING_INDEXER_NKPSG*nsg;
    const int nbptg = OP_LIGHTNING_INDEXER_NBPTG;

    auto pipeline = ggml_metal_library_get_pipeline_lightning_indexer(ctx->lib, op);
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_dispatch_threadgroups(enc,
            (k->ne[2] + nkptg - 1)/nkptg,
            (q->ne[2] + nbptg - 1)/nbptg,
            q->ne[3], 32, nsg, 1);

    return 1;
}

int ggml_metal_op_top_k_mask(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mask   = op->src[0];
    const ggml_tensor * top_k  = op->src[1];
    const ggml_tensor * score  = op->src[2];
    const ggml_tensor * blocks = op->src[3];
    const ggml_tensor * extra  = op->src[4];

    GGML_ASSERT(op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
    GGML_ASSERT(mask->type == op->type);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32);
    GGML_ASSERT(!score  || score->type  == GGML_TYPE_F32);
    GGML_ASSERT(!blocks || blocks->type == GGML_TYPE_I32);
    GGML_ASSERT(!extra  || extra->type  == GGML_TYPE_I32);

    const int32_t n_kv    = mask->ne[0];
    const int32_t n_top   = (int32_t) top_k->ne[0];
    const int32_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int32_t n_blk   = blocks ? blocks->ne[0] : 0;
    const int32_t n_extra = extra  ? extra->ne[0]  : 0;

    const ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(op);

    // the vector fill stores 4 elements at a time
    const int32_t ts      = ggml_type_size(op->type);
    const int64_t n_elems = ggml_nelements(op);

    const bool has_score  = score  != NULL;
    const bool has_blocks = blocks != NULL;
    const bool has_extra  = extra  != NULL;

    const bool vec = n_elems % 4 == 0 && bid.offs % (4*ts) == 0;

    ggml_metal_kargs_top_k_mask args = {
        /*.n_kv    =*/ n_kv,
        /*.m1      =*/ (int32_t) mask->ne[1],
        /*.m2      =*/ (int32_t) mask->ne[2],
        /*.m3      =*/ (int32_t) mask->ne[3],
        /*.n_top   =*/ n_top,
        /*.n_pick  =*/ n_pick,
        /*.n_blk   =*/ n_blk,
        /*.n_extra =*/ n_extra,
        /*.n_elems =*/ n_elems,
        /*.nb1     =*/ op->nb[1],
        /*.nb2     =*/ op->nb[2],
        /*.nb3     =*/ op->nb[3],
        /*.nbm1    =*/ mask->nb[1],
        /*.nbm2    =*/ mask->nb[2],
        /*.nbm3    =*/ mask->nb[3],
        /*.nbk0    =*/ top_k->nb[0],
        /*.nbk1    =*/ top_k->nb[1],
        /*.nbk2    =*/ top_k->nb[2],
        /*.nbk3    =*/ top_k->nb[3],
        /*.nbs0    =*/ score  ? score->nb[0]  : 0,
        /*.nbs1    =*/ score  ? score->nb[1]  : 0,
        /*.nbs2    =*/ score  ? score->nb[2]  : 0,
        /*.nbs3    =*/ score  ? score->nb[3]  : 0,
        /*.nbb0    =*/ blocks ? blocks->nb[0] : 0,
        /*.nbb1    =*/ blocks ? blocks->nb[1] : 0,
        /*.nbe0    =*/ extra  ? extra->nb[0]  : 0,
        /*.nbe1    =*/ extra  ? extra->nb[1]  : 0,
        /*.nbe2    =*/ extra  ? extra->nb[2]  : 0,
        /*.nbe3    =*/ extra  ? extra->nb[3]  : 0,
    };

    // the fill covers the whole dst, the scatter overwrites the kept cells with the mask values
    {
        auto pipeline_fill = ggml_metal_library_get_pipeline_top_k_mask(lib, op, true, false, false, false, vec);

        const int64_t n_fill  = n_elems/(vec ? 4 : 1);
        const int32_t nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_fill);

        int nth = 32; // SIMD width

        while (nth < nth_max && nth < n_fill) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline_fill);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid, 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n_fill + nth - 1)/nth, 1, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    {
        auto pipeline = ggml_metal_library_get_pipeline_top_k_mask(lib, op, false, has_score, has_blocks, has_extra, false);

        const int32_t n_max   = n_top + n_extra;
        const int32_t nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);

        int nth = 32; // SIMD width

        while (nth < nth_max && nth < n_max) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mask),  1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(top_k), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(score  ? score  : mask), 3);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(blocks ? blocks : mask), 4);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(extra  ? extra  : mask), 5);
        ggml_metal_encoder_set_buffer(enc, bid, 6);

        ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2], op->ne[3], nth, 1, 1);
    }

    return 1;
}

int ggml_metal_op_dsv4_hc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_encoder_t enc = ctx->enc;
    auto pipeline = ggml_metal_library_get_pipeline_dsv4_hc(ctx->lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);

    switch (op->op) {
        case GGML_OP_DSV4_HC_COMB:
            {
                const ggml_tensor * mixes = op->src[0];
                const ggml_tensor * scale = op->src[1];
                const ggml_tensor * base  = op->src[2];

                GGML_ASSERT(mixes->type == GGML_TYPE_F32);
                GGML_ASSERT(scale->type == GGML_TYPE_F32);
                GGML_ASSERT(base->type  == GGML_TYPE_F32);
                GGML_ASSERT(op->type    == GGML_TYPE_F32);
                GGML_ASSERT(mixes->ne[0] == 24);
                GGML_ASSERT(op->ne[0] == 4 && op->ne[1] == 4);

                ggml_metal_kargs_dsv4_hc_comb args = {
                    /*.n_tokens =*/ (int32_t) mixes->ne[1],
                    /*.n_iter   =*/ ggml_get_op_params_i32(op, 1),
                    /*.nb_m0    =*/ mixes->nb[0],
                    /*.nb_m1    =*/ mixes->nb[1],
                    /*.nb_s0    =*/ scale->nb[0],
                    /*.nb_b0    =*/ base->nb[0],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                    /*.eps      =*/ ggml_get_op_params_f32(op, 0),
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mixes), 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(scale), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(base),  3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),    4);

                // One SIMDgroup owns one 4x4 Sinkhorn matrix. Packing up to four
                // independent tokens per threadgroup keeps both decode and prompt
                // dispatches compact without any threadgroup-memory synchronization.
                const int nsg = std::min(4, args.n_tokens);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (args.n_tokens + nsg - 1)/nsg, 1, 1, 32, nsg, 1);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                const ggml_tensor * x       = op->src[0];
                const ggml_tensor * weights = op->src[1];

                GGML_ASSERT(x->type       == GGML_TYPE_F32);
                GGML_ASSERT(weights->type == GGML_TYPE_F32);
                GGML_ASSERT(op->type      == GGML_TYPE_F32);

                ggml_metal_kargs_dsv4_hc_pre args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[2],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_x2    =*/ x->nb[2],
                    /*.nb_w0    =*/ weights->nb[0],
                    /*.nb_w1    =*/ weights->nb[1],
                    /*.nb_w2    =*/ weights->nb[2],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.scale    =*/ ggml_get_op_params_f32(op, 0),
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),       1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(weights), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),      3);

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                const ggml_tensor * x        = op->src[0];
                const ggml_tensor * residual = op->src[1];
                const ggml_tensor * post     = op->src[2];
                const ggml_tensor * comb     = op->src[3];

                GGML_ASSERT(x->type        == GGML_TYPE_F32);
                GGML_ASSERT(residual->type == GGML_TYPE_F32);
                GGML_ASSERT(post->type     == GGML_TYPE_F32);
                GGML_ASSERT(op->type       == GGML_TYPE_F32);
                GGML_ASSERT(residual->ne[1] == 4);

                if(op->op_params[0]){
                    static bool seen=false;
                    if(!seen){seen=true;printf("hc_post_gate_active=1\n");}
                }
                ggml_metal_kargs_dsv4_hc_post args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[1],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_r0    =*/ residual->nb[0],
                    /*.nb_r1    =*/ residual->nb[1],
                    /*.nb_r2    =*/ residual->nb[2],
                    /*.nb_p0    =*/ post->nb[0],
                    /*.nb_p1    =*/ post->nb[1],
                    /*.nb_c0    =*/ comb ? comb->nb[0] : 0,
                    /*.nb_c1    =*/ comb ? comb->nb[1] : 0,
                    /*.nb_c2    =*/ comb ? comb->nb[2] : 0,
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                    op->op_params[0],
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),        1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(residual), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(post),     3);
                if (comb) {
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(comb), 4);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   5);
                } else {
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   4);
                }

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    return 1;
}

int ggml_metal_op_soft_max(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float scale;
    float max_bias;

    memcpy(&scale,    ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(max_bias));

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // softmax

    ggml_metal_kargs_soft_max args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne11        =*/ ne11,
        /*.ne12        =*/ ne12,
        /*.ne13        =*/ ne13,
        /*.nb11        =*/ nb11,
        /*.nb12        =*/ nb12,
        /*.nb13        =*/ nb13,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.scale       =*/ scale,
        /*.max_bias    =*/ max_bias,
        /*.m0          =*/ m0,
        /*.m1          =*/ m1,
        /*.n_head_log2 =*/ n_head_log2,
    };

    auto pipeline = ggml_metal_library_get_pipeline_soft_max(lib, op);

    int nth = 32; // SIMD width

    if (ne00%4 == 0) {
        while (nth < ne00/4 && nth*ne01*ne02*ne03 < 256) {
            nth *= 2;
        }
    } else {
        while (nth < ne00 && nth*ne01*ne02*ne03 < 256) {
            nth *= 2;
        }
    }

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 4);

    if (ne00 <= N_SHORT_ROW_NCOLS) {
        const int nth = 256;

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01*ne02 + nth - 1)/nth, 1, ne03, nth, 1, 1);

        return 1;
    }

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_ssm_conv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    int n_fuse = 1;
    bool use_silu = false;

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_SILU) {
            n_fuse = n;
            use_silu = true;

            ctx->count_fusions(fusion);
        }
    }

    ggml_metal_kargs_ssm_conv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.ne11 =*/ ne11,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
    };

    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(n_fuse > 1 ? ctx->node(idx + n_fuse - 1) : op);

    // Use batched kernel for prefill (ne1 > 1) to reduce threadgroup dispatch overhead
    const bool use_batched = (ne1 > 1);

    if (use_batched) {
        // Determine the smallest power of 2 that's >= ne1, but <= 256
        int BATCH_SIZE;
        if      (ne1 > 128) BATCH_SIZE = 256;
        else if (ne1 > 64 ) BATCH_SIZE = 128;
        else if (ne1 > 32 ) BATCH_SIZE = 64;
        else if (ne1 > 16 ) BATCH_SIZE = 32;
        else if (ne1 > 8  ) BATCH_SIZE = 16;
        else if (ne1 > 4  ) BATCH_SIZE = 8;
        else                BATCH_SIZE = 2;

        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_batched(lib, op, BATCH_SIZE, (int32_t) ne10, use_silu);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);

        // Dispatch: ne01 rows, ceil(ne1/BATCH_SIZE) token batches, ne02 sequences
        // Each threadgroup has BATCH_SIZE threads, each handling one token
        const int n_token_batches = (ne1 + BATCH_SIZE - 1) / BATCH_SIZE;
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, n_token_batches, ne02, BATCH_SIZE, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv(lib, op, (int32_t) ne10, use_silu);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne1, ne02, 1, 1, 1);
    }

    if (n_fuse > 1 && ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: SSM_CONV + UNARY\n", __func__);
    }

    return n_fuse;
}

int ggml_metal_op_ssm_scan(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne4, op->src[4], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb4, op->src[4], nb);
    GGML_TENSOR_LOCALS( int32_t, ne5, op->src[5], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb5, op->src[5], nb);
    GGML_TENSOR_LOCALS( int32_t, ne6, op->src[6], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb6, op->src[6], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const ggml_tensor * src3 = op->src[3];
    const ggml_tensor * src4 = op->src[4];
    const ggml_tensor * src5 = op->src[5];
    const ggml_tensor * src6 = op->src[6];

    GGML_ASSERT(src3);
    GGML_ASSERT(src4);
    GGML_ASSERT(src5);
    GGML_ASSERT(src6);

    const int64_t d_state      = ne00;
    const int64_t d_inner      = ne01;
    const int64_t n_head       = ne02;
    const int64_t n_group      = ne41;
    const int64_t n_seq_tokens = ne12;
    const int64_t n_seqs       = ne13;
    const int64_t K            = ggml_get_op_params_i32(op, 0);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(op->src[1]) + K*d_state*d_inner*n_head*n_seqs == ggml_nelements(op));

    ggml_metal_kargs_ssm_scan args = {
        /*.d_state      =*/ d_state,
        /*.d_inner      =*/ d_inner,
        /*.n_head       =*/ n_head,
        /*.n_group      =*/ n_group,
        /*.n_seq_tokens =*/ n_seq_tokens,
        /*.n_seq_tokens_total =*/ n_seq_tokens,
        /*.token_offset =*/ 0,
        /*.n_seqs       =*/ n_seqs,
        /*.K            =*/ K,
        /*.s_off        =*/ ggml_nelements(op->src[1]) * sizeof(float),
        /*.nb00         =*/ nb00,
        /*.nb01         =*/ nb01,
        /*.nb02         =*/ nb02,
        /*.nb03         =*/ nb03,
        /*.nb10         =*/ nb10,
        /*.nb11         =*/ nb11,
        /*.nb12         =*/ nb12,
        /*.ns12         =*/ nb12/nb10,
        /*.nb13         =*/ nb13,
        /*.nb20         =*/ nb20,
        /*.nb21         =*/ nb21,
        /*.ns21         =*/ nb21/nb20,
        /*.nb22         =*/ nb22,
        /*.ne30         =*/ ne30,
        /*.nb31         =*/ nb31,
        /*.nb41         =*/ nb41,
        /*.nb42         =*/ nb42,
        /*.ns42         =*/ nb42/nb40,
        /*.nb43         =*/ nb43,
        /*.nb51         =*/ nb51,
        /*.nb52         =*/ nb52,
        /*.ns52         =*/ nb52/nb50,
        /*.nb53         =*/ nb53,
        /*.nb0          =*/ nb0,
    };

    constexpr int64_t CHUNK = OP_SSM_SCAN_SSD_CS;

    const int64_t snap_reserve = K > 1 ? K : 0; // tokens reserved for sequential kernel rollback snapshots
    const int64_t mma_tokens = ((n_seq_tokens - snap_reserve) / CHUNK) * CHUNK; // largest multiple of CHUNK that leaves snap_reserve for the tail
    const bool use_mma =
        mma_tokens > 0 &&
        ne30 == 1 && // checks that A tensor is set to scalar decay per head (A shape {1, n_head})
        props_dev->has_simdgroup_mm && // hardware check for M1 or newer
        d_state % 8 == 0 && // d_state must be multiple of 8 to align with simdgroup_float 8x8 tiles
        d_inner == OP_SSM_SCAN_SSD_HD; // mma kernel is specialized for the Mamba-2 head dim; this checks it

    const auto dispatch = [&](ggml_metal_pipeline_with_params pipeline, int64_t nth, int64_t n_tg_x) {
        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(pipeline.smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), 5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), 6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), 7);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         8);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, n_tg_x, n_head, n_seqs, nth, 1, 1);
    };

    if (!use_mma) {
        dispatch(ggml_metal_library_get_pipeline_ssm_scan(lib, op, false), d_state, d_inner);
        return 1;
    }

    args.n_seq_tokens = mma_tokens;
    dispatch(
        ggml_metal_library_get_pipeline_ssm_scan_ssd_mma(lib, op),
        OP_SSM_SCAN_SSD_NSG*32,
        1);

    if (mma_tokens < n_seq_tokens) {
        ggml_metal_op_concurrency_reset(ctx);

        args.n_seq_tokens = n_seq_tokens - mma_tokens;
        args.token_offset = mma_tokens;
        dispatch(ggml_metal_library_get_pipeline_ssm_scan(lib, op, true), d_state, d_inner);
    }

    return 1;
}

int ggml_metal_op_rwkv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t B = op->op == GGML_OP_RWKV_WKV6 ? op->src[5]->ne[1] : op->src[6]->ne[1];
    const int64_t T = op->src[0]->ne[2];
    const int64_t C = op->ne[0];
    const int64_t H = op->src[0]->ne[1];

    auto pipeline = ggml_metal_library_get_pipeline_rwkv(lib, op);

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++);
    if (op->op == GGML_OP_RWKV_WKV7) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), ida++);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &B, sizeof(B), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &T, sizeof(T), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &C, sizeof(C), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &H, sizeof(H), ida++);

    ggml_metal_encoder_dispatch_threadgroups(enc, B * H, 1, 1, C/H, 1, 1);

    return 1;
}

int ggml_metal_op_gated_delta_net(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion();
    const int  debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_gated_delta_net(lib, op);

    // when fused with the trailing cache cpy, the snapshots are written straight into the
    // recurrent cache and the cpy is skipped (see GGML_METAL_FUSION_GDN_CACHE)
    ggml_metal_buffer_id bid_out = ggml_metal_get_buffer_id(op);
    uint64_t nb_out = 0;
    int n_fuse = 1;

    if (use_fusion) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_CACHE) {
            const ggml_tensor * dst_cache = ctx->node(idx + 1)->src[1]; // cache view

            bid_out = ggml_metal_get_buffer_id(dst_cache);
            nb_out  = dst_cache->nb[2]/sizeof(float);
            n_fuse = 2;

            ctx->count_fusions(fusion);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: GATED_DELTA_NET + CPY\n", __func__);
            }
        }
    }

    if(getenv("PHONE_LAYER_STATS") && ne22<=5){
        static bool seen[6][2]={};
        if(!seen[ne22][nb_out!=0]){
            seen[ne22][nb_out!=0]=true;
            printf("state_width=%d cache_fused=%d replay=%d vec=%d gate_dim=%lld\n",ne22,nb_out!=0,op->src[6]!=nullptr,
                   getenv("PHONE_STATE_VEC") && ne20==128 && op->src[3]->ne[0]==1 && !getenv("PHONE_STATE_LANES"),(long long)op->src[3]->ne[0]);
        }
    }
    // replay of pending tokens, see ggml_gated_delta_net_ext
    const ggml_tensor * pk  = op->src[6];
    const ggml_tensor * pv  = op->src[7];
    const ggml_tensor * pgb = op->src[8];
    const ggml_tensor * rep = op->src[9];

    int ida = 0;

    ggml_metal_kargs_gated_delta_net args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne20 =*/ ne20,
        /*.ne21 =*/ ne21,
        /*.ne22 =*/ ne22,
        /*.ne23 =*/ ne23,
        /*.nb20 =*/ nb20,
        /*.nb21 =*/ nb21,
        /*.nb22 =*/ nb22,
        /*.nb23 =*/ nb23,
        /*.ns02 =*/ (int32_t) (nb02/sizeof(float)),
        /*.ns12 =*/ (int32_t) (nb12/sizeof(float)),
        /*.ns22 =*/ (int32_t) (nb22/sizeof(float)),
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.nb_out =*/ nb_out,
        /*.n_pend =*/ pk  ? ggml_get_op_params_i32(op, 1) : 0,
        /*.keep   =*/ pk  ? ggml_get_op_params_i32(op, 2) : 0,
        /*.nb61   =*/ pk  ? pk->nb[1]  : 0,
        /*.nb62   =*/ pk  ? pk->nb[2]  : 0,
        /*.nb63   =*/ pk  ? pk->nb[3]  : 0,
        /*.nb71   =*/ pv  ? pv->nb[1]  : 0,
        /*.nb72   =*/ pv  ? pv->nb[2]  : 0,
        /*.nb73   =*/ pv  ? pv->nb[3]  : 0,
        /*.nb81   =*/ pgb ? pgb->nb[1] : 0,
        /*.nb82   =*/ pgb ? pgb->nb[2] : 0,
        /*.nb83   =*/ pgb ? pgb->nb[3] : 0,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args),                  ida++); // args
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++); // q
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++); // k
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++); // v
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++); // gate
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++); // beta
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++); // state
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++); // dst (attn)
    ggml_metal_encoder_set_buffer  (enc, bid_out,                              ida++); // state_out
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pk  ? pk  : op->src[0]), ida++); // pend_k
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pv  ? pv  : op->src[0]), ida++); // pend_v
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pgb ? pgb : op->src[0]), ida++); // pend_gb
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rep ? rep : op->src[0]), ida++); // n_rep

    if(op->op_params[3]>0){
        auto aux=ggml_metal_get_buffer_id(pv->view_src);aux.offs+=size_t(op->op_params[3])*sizeof(float);
        ggml_metal_encoder_set_buffer(enc,aux,ida++);
        static bool seen=false;if(!seen){seen=true;printf("gdn_saved_residual_positions=4 auxiliary_bytes=%zu\n",size_t(5)*op->src[2]->ne[0]*op->src[2]->ne[1]*sizeof(float));}
        if(getenv("PHONE_DELTA_AUDIT")){
            const uint32_t *tickets=(const uint32_t *)rep->data;
            const uint32_t *tag=(const uint32_t *)pv->view_src->data+op->op_params[3]+4*op->src[2]->ne[0]*op->src[2]->ne[1];
            static int reported=0;if(reported<8 && tickets && tickets[1] && tag[0]==tickets[1]){
                ++reported;printf("gdn_saved_residual_replay=%u previous=%u\n",tickets[0],tickets[1]);}
        }
    }
    const int nsg = pipeline.nsg;

    const char *lanes=getenv("PHONE_STATE_LANES");
    int group_rows=nsg==4 && lanes && atoi(lanes)==8?16:nsg==4 && lanes && atoi(lanes)==16?8:nsg;
    if(nsg==4 && op->src[3]->ne[0]==1 && op->src[2]->ne[2]<=5 && getenv("PHONE_STATE_ROWS")){
        const int rows=atoi(getenv("PHONE_STATE_ROWS"))==4?4:2;group_rows=nsg*rows;
        static bool seen=false;if(!seen){seen=true;printf("gdn_rows_active=%d\n",rows);}
    }
    if(int width=ggml_metal_tuning::ordered_state_width(op);width && nsg==4)group_rows=nsg*32/width*((getenv("PHONE_DUAL_STRIPES") || getenv("PHONE_ZIPPED_STATE"))?2:1);
    if (ggml_metal_tuning::paired_state_rows(op)) group_rows = 2*nsg;
    if(getenv("PHONE_DUAL_REPLAY") && op->op_params[3]>0 && pk && nsg==4 && op->src[3]->ne[0]==1 &&
       op->src[2]->ne[2]==4 && !getenv("PHONE_DELTA_CHECKPOINT"))group_rows=(getenv("PHONE_QUAD_REPLAY")?8:4)*nsg;
    int threads_y=nsg;
    if(const char *stage=getenv("PHONE_STATE_STAGE");stage && !lanes && !getenv("PHONE_STATE_ROWS") && nsg==4 && op->src[3]->ne[0]==1 &&
       (op->src[2]->ne[2]==1 || op->src[2]->ne[2]==4) && (!op->src[6] || op->src[6]->ne[2]<=5)){
        threads_y=atoi(stage);if(threads_y!=2 && threads_y!=4 && threads_y!=8 && threads_y!=16)threads_y=4;
        group_rows=threads_y;
        const int nt=op->src[2]->ne[2];static int seen=0;if(!(seen&nt)){seen|=nt;printf("staged_state_positions=%d groups=%d\n",nt,threads_y);}
    }
    const bool chunk16 = op->src[0]->type == GGML_TYPE_F32 && nsg == 4 && ne20 == 128 && op->src[3]->ne[0] == 1 &&
        ggml_get_op_params_i32(op, 0) == 1 && ggml_get_op_params_i32(op, 2) == 0 && op->src[2]->ne[2] >= 16 &&
        op->op_params[3] == 0 && !getenv("PHONE_DISABLE_CHUNK_GDN");
    if (chunk16) {
        group_rows = 32;
        threads_y  = 4;
    }
    ggml_metal_encoder_dispatch_threadgroups(enc, op->src[2]->ne[0]/group_rows, op->src[2]->ne[1], op->src[2]->ne[3], 32, threads_y, 1);

    return n_fuse;
}

int ggml_metal_op_solve_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_solve_tri args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_solve_tri(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nsg = pipeline.nsg;

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne10 + nsg - 1)/nsg, ne02, ne03, 32, nsg, 1);

    return 1;
}

int ggml_metal_op_set(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[1]->type, op->type);

    GGML_ASSERT(ne10 % ggml_blck_size(op->src[1]->type) == 0);

    int64_t nk0 = ne10;
    if (ggml_is_quantized(op->src[1]->type)) {
        nk0 = ne10/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne10/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0*ne11, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[1]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb10,
        /*.nb01 =*/ nb11,
        /*.nb02 =*/ nb12,
        /*.nb03 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ ggml_element_size(op),
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    bid_dst.offs += offs;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne11 + nrptg - 1)/nrptg, ne12, ne13, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_cpy(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

    GGML_ASSERT(ne00 % ggml_blck_size(op->src[0]->type) == 0);

    int64_t nk0 = ne00;
    if (ggml_is_quantized(op->src[0]->type)) {
        nk0 = ne00/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne00/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0*ne01, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[0]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne01 + nrptg - 1)/nrptg, ne02, ne03, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_pool_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t s0 = opts[2];
    const int32_t p0 = opts[3];

    const int64_t IW = op->src[0]->ne[0];
    const int64_t OW = op->ne[0];

    const int64_t np = ggml_nelements(op);

    ggml_metal_kargs_pool_1d args_pool_1d = {
        /* .k0 = */  k0,
        /* .s0 = */  s0,
        /* .p0 = */  p0,
        /* .IW = */  IW,
        /* .OW = */  OW,
        /* .np = */  np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_1d(lib, op, op_pool);

    const int nth = std::min(256, std::max(1, k0));
    const int ntg = (int) np;

    const size_t smem = op_pool == GGML_OP_POOL_AVG ?
        2*32*sizeof(float) :
        32*sizeof(float);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_1d, sizeof(args_pool_1d),  0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_fwht(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_tensor * src1 = op->src[1];

    const int64_t n = src1->ne[0];
    const int64_t nrows = ggml_nrows(src1);

    ggml_metal_kargs_fwht args = {
        /*.nrows = */ (int32_t) nrows,
    };

    auto pipeline = ggml_metal_library_get_pipeline_fwht(lib, n, src1->type);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src1), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 2);

    const int th_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    const int simd_size = 32;

    if (n >= GGML_METAL_FWHT_TG_MIN_N) {
        GGML_ASSERT(th_max >= GGML_METAL_FWHT_TG_NT);
        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, GGML_METAL_FWHT_TG_NT, 1, 1);

        return 1;
    }

    int sg_per_tg = 2;
    sg_per_tg = std::min(sg_per_tg, th_max/simd_size);
    sg_per_tg = std::max(sg_per_tg, 1);

    const int64_t n_tg = (nrows + sg_per_tg - 1) / sg_per_tg;
    ggml_metal_encoder_dispatch_threadgroups(enc, n_tg, 1, 1, 32*sg_per_tg, 1, 1);

    return 1;
}

int ggml_metal_op_pool_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t k1 = opts[2];
    const int32_t s0 = opts[3];
    const int32_t s1 = opts[4];
    const int32_t p0 = opts[5];
    const int32_t p1 = opts[6];

    const int64_t IH = op->src[0]->ne[1];
    const int64_t IW = op->src[0]->ne[0];

    const int64_t N  = op->ne[3];
    const int64_t OC = op->ne[2];
    const int64_t OH = op->ne[1];
    const int64_t OW = op->ne[0];

    const int64_t np = N * OC * OH * OW;

    ggml_metal_kargs_pool_2d args_pool_2d = {
        /* .k0 = */ k0,
        /* .k1 = */ k1,
        /* .s0 = */ s0,
        /* .s1 = */ s1,
        /* .p0 = */ p0,
        /* .p1 = */ p1,
        /* .IH = */ IH,
        /* .IW = */ IW,
        /* .OH = */ OH,
        /* .OW = */ OW,
        /* .np = */ np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_2d(lib, op, op_pool);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), (int) np);
    const int ntg = (np + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_2d, sizeof(args_pool_2d), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// the number of nodes from idx on that the fusion table fuses as pattern id into one dispatch, 1 if it fuses none
static int ggml_metal_op_try_fusion(ggml_metal_op_t ctx, int idx, ggml_metal_fusion_id id) {
    if (!ctx->use_fusion()) {
        return 1;
    }

    int n = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
    if (fusion == nullptr || ggml_metal_fusion_get_id(fusion) != id) {
        return 1;
    }

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: %s to %s, %d nodes\n", __func__, ggml_op_name(ctx->node(idx)->op), ggml_op_name(ctx->node(idx + n - 1)->op), n);
    }

    return n;
}

size_t phone_mma_activation_scratch(const ggml_tensor *op) {
    const auto *w = op->src[0], *x = op->src[1];
    if (w->type != GGML_TYPE_Q4_0 || x->type != GGML_TYPE_F32 || x->ne[1] != 4 ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] % 256 || w->ne[1] % 32 || w->ne[1] < 512 ||
        x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != 4 || x->nb[1] % 8) return 0;
    const char *setting = getenv("PHONE_MMA_ACTIVATION");
    if (!setting) setting = getenv("PHONE_RESERVE_MMA_ACTIVATION");
    if (!setting || !ggml_is_contiguous(op)) return 0;
    const auto *root = w->view_src ? w->view_src : w;
    const int family = strstr(root->name, "output.weight") && w->ne[1] > 32000 ? 1 :
        (strstr(root->name, "attn_qkv") || strstr(root->name, "attn_gate") || strstr(root->name, "ssm_out")) ? 2 : 4;
    return (atoi(setting) & family) ? 4*x->ne[0]*sizeof(float) : 0;
}

static int ggml_metal_op_mul_mat_mma(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    // the MMA store adds the residual when the table fuses the ADD after this mat-mul
    const int  n_fuse   = ggml_metal_op_try_fusion(ctx, idx, GGML_METAL_FUSION_MUL_MAT_ADD);
    const bool fuse_add = n_fuse > 1;

    const ggml_tensor * dst = op;
    const ggml_tensor * res = dst;

    if (fuse_add) {
        dst = ctx->node(idx + n_fuse - 1);
        // the residual is the other operand of the ADD, by identity: it can itself be a MUL_MAT output
        res = dst->src[0] == op ? dst->src[1] : dst->src[0];
    }

    auto activation = ggml_metal_get_buffer_id(op->src[1]);
    const bool prepare = !fuse_add && getenv("PHONE_MMA_ACTIVATION") && phone_mma_activation_scratch(op);
    ggml_tensor projected;
    if (prepare) {
        auto scratch=ggml_metal_get_buffer_id(op);scratch.offs+=ggml_nbytes(op);
        uint32_t stride=nb11/sizeof(float);
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_prepare_mma_four"));
        ggml_metal_encoder_set_buffer(enc,activation,0);
        ggml_metal_encoder_set_buffer(enc,scratch,1);
        ggml_metal_encoder_set_bytes(enc,&stride,sizeof(stride),2);
        ggml_metal_encoder_dispatch_threadgroups(enc,ne00/256,1,1,128,1,1);
        ggml_metal_op_concurrency_reset(ctx);
        projected=*op;
        projected.op_params[GGML_MAX_OP_PARAMS/4-1]=0x51424d54;
        activation=scratch;
        static bool once=false;if(!once){once=true;printf("prepared_mma_activation=%s rows=%d dim=%d\n",getenv("PHONE_MMA_ACTIVATION"),ne01,ne00);}
    }
    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_auto(lib, prepare?&projected:op, fuse_add);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ (int16_t) (ne12/ne02),
        /*.r3    =*/ (int16_t) (ne13/ne03),
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, activation, 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),        3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(res),        4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    const int rows0 = pipeline.nr0;
    const int rows1 = pipeline.nr1;

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + rows0 - 1)/rows0, (ne11 + rows1 - 1)/rows1, ne12*ne13, 32, pipeline.nsg, 1);

    return n_fuse;
}

// the generic mat-vec kernel, or its 2-row Q4_0 variant if nc
static std::atomic<unsigned> phone_a4_calls{0};
extern "C" unsigned phone_a4_dispatches(){return phone_a4_calls.load();}
size_t phone_a4_scratch(const struct ggml_tensor *op) {
    const auto *w = op->src[0], *x = op->src[1];
    if (w->type != GGML_TYPE_Q4_0 || x->type != GGML_TYPE_F32 || ggml_nrows(x) != 1 ||
        w->ne[1] % 16 || w->ne[0] % 32 || w->ne[2] != 1 || w->ne[3] != 1) return 0;
    const char *mode = getenv("PHONE_A4_DENSE");
    if (!mode || w->ne[1] < atoi(mode) || !ggml_is_contiguous(x)) return 0;
    return (w->ne[0]/32)*20;
}

static ggml_metal_pipeline_with_params phone_kernel(ggml_metal_library_t lib,const char *name){
    auto pipeline=ggml_metal_library_get_pipeline(lib,name);
    if(!pipeline.pipeline)pipeline=ggml_metal_library_compile_pipeline(lib,name,name,nullptr);
    return pipeline;
}
static int ggml_metal_op_mul_mat_mv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    if(phone_a4_scratch(op)){
        auto out=ggml_metal_get_buffer_id(op);
        auto scratch=out;scratch.offs+=ggml_nbytes(op);
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_pack_a4"));
        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[1]),0);
        ggml_metal_encoder_set_buffer(enc,scratch,1);
        ggml_metal_encoder_dispatch_threadgroups(enc,ne00/32,1,1,32,1,1);
        ggml_metal_op_concurrency_reset(ctx);
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_mul_w4a4"));
        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[0]),0);
        ggml_metal_encoder_set_buffer(enc,scratch,1);
        ggml_metal_encoder_set_buffer(enc,out,2);
        uint32_t blocks=ne00/32;
        ggml_metal_encoder_set_bytes(enc,&blocks,sizeof(blocks),3);
        ggml_metal_encoder_dispatch_threadgroups(enc,ne01/16,1,1,128,1,1);
        ggml_metal_op_concurrency_reset(ctx);
        ++phone_a4_calls;
        return 1;
    }
    auto pipeline = ggml_metal_library_get_pipeline_mul_mv(lib, op);

    const int nr0 = pipeline.nr0;
    const int nr1 = pipeline.nr1;
    const int nsg = pipeline.nsg;

    const size_t smem = pipeline.smem;

    ggml_metal_kargs_mul_mv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nr0  =*/ nr0,
        /*.r2   =*/ r2,
        /*.r3   =*/ r3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    if (op->src[0]->type == GGML_TYPE_F32 ||
        op->src[0]->type == GGML_TYPE_F16 ||
        op->src[0]->type == GGML_TYPE_BF16 ||
        op->src[0]->type == GGML_TYPE_Q8_0) {
        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0 - 1)/(nr0)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0*nsg - 1)/(nr0*nsg)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
    }

    return 1;
}

// apply the weight scale of a MUL_MAT or MUL_MAT_ID built by ggml_mul_mat_ext / ggml_mul_mat_id_ext
// the matmul kernels write the unscaled result, so this pass runs after them with a barrier
static void ggml_metal_op_mul_mat_scale(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const ggml_tensor * scale = ggml_get_src_scale(op, 0);
    if (scale == nullptr) {
        return;
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type    == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(op));

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * ids  = op->op == GGML_OP_MUL_MAT_ID ? op->src[2] : nullptr;

    const bool has_ids            = ids != nullptr;
    const bool per_channel_expert = has_ids && scale->ne[0] == op->ne[0] && scale->ne[1] == src0->ne[2];
    const bool per_expert         = has_ids && (ggml_nelements(scale) == src0->ne[2] || per_channel_expert);
    const bool per_channel        = per_expert ? per_channel_expert : scale->ne[0] == op->ne[0] && ggml_nelements(scale) > 1;

    ggml_metal_kargs_mul_mat_scale args = {
        /*.ne0     =*/ op->ne[0],
        /*.ne2     =*/ op->ne[2],
        /*.nb1     =*/ op->nb[1],
        /*.nb2     =*/ op->nb[2],
        /*.nb3     =*/ op->nb[3],
        /*.s_nb0   =*/ per_channel ? scale->nb[0] : 0,
        /*.s_nb1   =*/ per_expert ? (per_channel_expert ? scale->nb[1] : scale->nb[0]) : 0,
        /*.ids_nb0 =*/ has_ids ? ids->nb[0] : 0,
        /*.ids_nb1 =*/ has_ids ? ids->nb[1] : 0,
        /*.use_ids =*/ per_expert,
        /*.has_ids =*/ has_ids,
    };

    ggml_metal_op_concurrency_reset(ctx);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mat_scale(lib);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(scale),                 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(has_ids ? ids : scale), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),                    3);

    const int nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), op->ne[0]);

    ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2]*op->ne[3], 1, nth, 1, 1);
}

size_t phone_interleave_scratch(const ggml_tensor *op) {
    const auto *w = op->src[0], *x = op->src[1];
    if (w->type != GGML_TYPE_Q4_0 || x->type != GGML_TYPE_F32 || (x->ne[1] != 1 && x->ne[1] != 4) ||
        w->ne[0] % 256 || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        x->nb[0] != 4) return 0;
    const char *setting = getenv("PHONE_DENSE_INTERLEAVE");
    if (!setting) return 0;
    const int mode = atoi(setting), family = mode/100, groups = (mode/10)%10, rows = mode%10;
    if ((groups != 1 && groups != 2 && groups != 4 && groups != 8) || (rows != 1 && rows != 2 && rows != 4) ||
        w->ne[1] % (groups*rows) || !ggml_is_contiguous(w) || !ggml_is_contiguous(op)) return 0;
    const auto *root = w->view_src ? w->view_src : w;
    const int kind = strstr(root->name,"output.weight") && w->ne[1] >= 32000 ? 1 : strstr(root->name,"ssm_out") ? 2 :
        (strstr(root->name,"attn_qkv") || strstr(root->name,"attn_gate")) ? 4 : 8;
    return (family & kind) ? size_t(w->ne[0]/8)*9*x->ne[1]*sizeof(float) : 0;
}
size_t phone_native_scratch(const ggml_tensor *op) {
    const auto *w = op->src[0], *x = op->src[1];
    if (w->type != GGML_TYPE_Q4_0 || x->type != GGML_TYPE_F32 || w->ne[0] != 2048 ||
        w->ne[1] % 32 || w->ne[2] != 1 || w->view_offs || x->nb[0] != 4 ||
        x->ne[1] > 8 || x->ne[2] != 1 || x->ne[3] != 1) return 0;
    const auto *root = w->view_src ? w->view_src : w;
    if (!strstr(root->name,"output.weight")) return 0;
    if (getenv("PHONE_INT4_GROUP_HEAD")) return (x->ne[1] == 1 || x->ne[1] == 4) ? 8*2048*2+8*64*4 : 0;
    if (!getenv("PHONE_NATIVE_HEAD")) return 0;
    return 8*2048*2+8*w->ne[1]*4;
}

static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;


    if(getenv("PHONE_FIXED_PROJECTION")){
        const auto *w=op->src[0],*x=op->src[1],*root=w->view_src?w->view_src:w;
        if((strstr(root->name,"attn_qkv") || strstr(root->name,"attn_gate") || strstr(root->name,"ssm_out")) &&
           w->type==GGML_TYPE_Q4_0 && (w->ne[0]==2048 || w->ne[0]==4096) && w->ne[1]%16==0 &&
           w->ne[2]==1 && w->ne[3]==1 && x->type==GGML_TYPE_F32 && ggml_nrows(x)==1 &&
           x->nb[0]==4 && ggml_is_contiguous(w) && ggml_is_contiguous(op)){
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,w->ne[0]==2048?"phone_fixed_projection_64":"phone_fixed_projection_128"));
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),0);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),2);
            ggml_metal_encoder_dispatch_threadgroups(enc,w->ne[1]/16,1,1,128,1,1);
            static unsigned seen=0;unsigned bit=unsigned(w->ne[0]/2048);
            if(!(seen&bit)){seen|=bit;printf("fixed_q4_projection_k=%lld\n",(long long)w->ne[0]);}
            return 1;
        }
    }
    if(getenv("PHONE_INT4_GROUP_HEAD") && phone_native_scratch(op)){
            auto *w=op->src[0],*x=op->src[1];uint32_t width=w->ne[1],cfg[]={uint32_t(x->ne[1]),uint32_t(x->nb[1]/4)};
            auto dst=ggml_metal_get_buffer_id(op),pack=dst;pack.offs+=ggml_nbytes(op);
            auto sums=pack;sums.offs+=8*2048*2;
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_native_group_pack"));
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),0);ggml_metal_encoder_set_buffer(enc,pack,1);
            ggml_metal_encoder_set_buffer(enc,sums,2);ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,64,8,1,32,1,1);ggml_metal_op_concurrency_reset(ctx);
            cfg[0]=width;cfg[1]=x->ne[1];
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_native_group_project"));
            ggml_metal_encoder_set_buffer(enc,pack,0);ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),1);
            ggml_metal_encoder_set_buffer(enc,dst,2);ggml_metal_encoder_set_buffer(enc,sums,3);ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),4);
            ggml_metal_encoder_dispatch_threadgroups(enc,width/32,1,1,128,1,1);ggml_metal_op_concurrency_reset(ctx);
            static int seen=0;if(!(seen&cfg[1])){seen|=cfg[1];printf("native_integer_group32=%u preserved_scale=fp16\n",cfg[1]);}
            return 1;
        }
    if(const char *k=getenv("PHONE_NATIVE_GROUP_FLOAT")){
        auto *w=op->src[0],*x=op->src[1],*original=w->view_src?w->view_src:w;
        if(w->type==GGML_TYPE_Q4_0 && x->type==GGML_TYPE_F32 && !strcmp(original->name,"output.weight") &&
           w->ne[0]==2048 && w->ne[1]%16==0 && w->ne[2]==1 && w->ne[3]==1 && ggml_is_contiguous(w) &&
           (x->ne[1]==1 || x->ne[1]==4) && x->ne[2]==1 && x->ne[3]==1 && x->nb[0]==4 && ggml_is_contiguous(op)){
            uint32_t cfg[]={uint32_t(w->ne[1]),uint32_t(x->ne[1]),uint32_t(x->nb[1]/4),0};
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,atoi(k)==256?"phone_native_group_float256":"phone_native_group_float128"));
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),0);ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),2);ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,w->ne[1]/16,1,1,128,1,1);ggml_metal_op_concurrency_reset(ctx);
            static int seen=0;if(!(seen&cfg[1])){seen|=cfg[1];printf("native_group_float_positions=%u k=%s\n",cfg[1],k);}
            return 1;
        }
    }
    const char *packed_words=getenv("PHONE_WORD_PAIRS");
    if(const char *setting=packed_words?packed_words:getenv("PHONE_SCATTER_DOT")){
        const auto *w=op->src[0],*x=op->src[1],*orig=w->view_src?w->view_src:w;
        const int val=atoi(setting),families=val/100,groups=(val/10)%10,rows=val%10,nt=x->ne[1];
        const int family=strstr(orig->name,"output.weight") && w->ne[1]>=32000?1:
            (strstr(orig->name,"attn_qkv") || strstr(orig->name,"attn_gate"))?2:strstr(orig->name,"ssm_out")?4:8;
        if((groups==2 || groups==4 || groups==8) && (rows==1 || rows==2 || rows==4 || rows==8) &&
           (families&family) && (nt==4 || (packed_words && nt==1)) && (!packed_words || ggml_metal_get_buffer_id(w).offs%4==0) && w->type==GGML_TYPE_Q4_0 && x->type==GGML_TYPE_F32 &&
           w->ne[0]%256==0 && w->ne[2]==1 && w->ne[3]==1 && x->ne[2]==1 && x->ne[3]==1 &&
           w->ne[1]%(groups*rows)==0 && ggml_is_contiguous(w) && x->nb[0]==4 &&
           x->nb[1]%16==0 && ggml_is_contiguous(op)){
            uint32_t cfg[]={uint32_t(w->ne[0]/32),uint32_t(x->nb[1]/16),uint32_t(op->nb[1]/4)};
            char fn[48];
            if(packed_words)snprintf(fn,sizeof(fn),"phone_word_pairs_%d_%d",nt,rows);
            else snprintf(fn,sizeof(fn),"phone_dense_scatter_%d",rows);
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,fn));
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),0);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),2);
            ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,w->ne[1]/(groups*rows),1,1,groups*32,1,1);
            ggml_metal_op_concurrency_reset(ctx);
            if(packed_words){static int logged[5]={};if(!(logged[nt]&family)){logged[nt]|=family;printf("paired_q4_words_positions=%d setting=%d family=%d\n",nt,val,family);}}
            static int seen[5]={};if(!(seen[nt]&family)){seen[nt]|=family;printf("scatter_dot_positions=%d setting=%d family=%d\n",nt,val,family);}
            return 1;
        }
    }
    if(const char *setting=getenv("PHONE_TOKEN_STRIPE")){
        const auto *w=op->src[0],*x=op->src[1],*orig=w->view_src?w->view_src:w;
        const int val=atoi(setting),families=val/100,groups=(val/10)%10,rows=val%10,nt=x->ne[1];
        const int family=strstr(orig->name,"output.weight") && w->ne[1]>=32000?1:
            (strstr(orig->name,"attn_qkv") || strstr(orig->name,"attn_gate"))?2:strstr(orig->name,"ssm_out")?4:8;
        if((groups==2 || groups==4 || groups==8) && (rows==1 || rows==2 || rows==4 || rows==8) &&
           (families&family) && (nt==1 || nt==4) && w->type==GGML_TYPE_Q4_0 && x->type==GGML_TYPE_F32 &&
           w->ne[0]%256==0 && w->ne[2]==1 && w->ne[3]==1 && x->ne[2]==1 && x->ne[3]==1 &&
           w->ne[1]%(groups*rows*(nt==1?4:1))==0 && ggml_is_contiguous(w) && x->nb[0]==4 &&
           x->nb[1]%16==0 && ggml_is_contiguous(op)){
            uint32_t cfg[]={uint32_t(w->ne[0]/32),uint32_t(x->nb[1]/16),uint32_t(op->nb[1]/4)};
            char fn[48];snprintf(fn,sizeof(fn),"phone_token_stripe_%d_%d",nt,rows);
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,fn));
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),0);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),2);
            ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,w->ne[1]/(groups*rows*(nt==1?4:1)),1,1,groups*32,1,1);
            ggml_metal_op_concurrency_reset(ctx);
            static int seen[5]={};if(!(seen[nt]&family)){seen[nt]|=family;printf("token_stripe_positions=%d setting=%d family=%d\n",nt,val,family);}
            return 1;
        }
    }
    if(phone_interleave_scratch(op)){
        const auto *w=op->src[0],*x=op->src[1];
        int mode=atoi(getenv("PHONE_DENSE_INTERLEAVE")),groups=mode/10%10,rows=mode%10;
        uint32_t cfg[]={uint32_t(w->ne[0]/32),uint32_t(x->nb[1]/4),uint32_t(op->nb[1]/4)};
        auto dst=ggml_metal_get_buffer_id(op),a=dst;a.offs+=ggml_nbytes(op);
        char fn[64];snprintf(fn,sizeof(fn),"phone_prepare_interleave_%d",int(x->ne[1]));
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,fn));
        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),0);
        ggml_metal_encoder_set_buffer(enc,a,1);ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),2);
        ggml_metal_encoder_dispatch_threadgroups(enc,(4*cfg[0]+127)/128,1,1,128,1,1);
        ggml_metal_op_concurrency_reset(ctx);
        snprintf(fn,sizeof(fn),"phone_dense_interleave_%d_%d",int(x->ne[1]),rows);
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,fn));
        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),0);
        ggml_metal_encoder_set_buffer(enc,a,1);ggml_metal_encoder_set_buffer(enc,dst,2);
        ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),3);
        ggml_metal_encoder_dispatch_threadgroups(enc,w->ne[1]/(groups*rows),1,1,groups*32,1,1);
        ggml_metal_op_concurrency_reset(ctx);
        static bool seen[5]={};if(!seen[x->ne[1]]){seen[x->ne[1]]=true;printf("interleaved_dense_rows=%d mode=%d weight=%s\n",int(x->ne[1]),mode,w->name);}
        return 1;
    }
    if(const char *setting=getenv("PHONE_HEAD_WORDS")){
        auto *w=op->src[0],*x=op->src[1];const auto *orig=w->view_src?w->view_src:w;
        const int shape=atoi(setting),mode=shape/100,groups=shape/10%10,rows=shape%10;
        if(mode>=0 && mode<=2 && (rows==2 || rows==4 || rows==8) && (groups==2 || groups==4 || groups==8) &&
           strstr(orig->name,"output.weight") && w->type==GGML_TYPE_Q4_0 && w->ne[0]==2048 && w->ne[1]>=32000 &&
           w->ne[1]%(groups*rows)==0 && w->ne[2]==1 && w->ne[3]==1 && x->type==GGML_TYPE_F32 &&
           x->ne[1]==1 && x->ne[2]==1 && x->ne[3]==1 && ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(op)){
            uint32_t blocks=64;char fn[48];snprintf(fn,sizeof(fn),"phone_head_words_%d_%d",rows,mode);
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,fn));
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),0);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),2);
            ggml_metal_encoder_set_bytes(enc,&blocks,sizeof(blocks),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,w->ne[1]/(groups*rows),1,1,32*groups,1,1);
            ggml_metal_op_concurrency_reset(ctx);
            static bool seen=false;if(!seen){seen=true;printf("aligned_vocab_word_shape=%d\n",shape);}return 1;
        }
    }
    if (const char *setting = getenv("PHONE_TARGET_HEAD_SHAPE")) {
        const auto *w = op->src[0], *x = op->src[1];
        const auto *original = w->view_src ? w->view_src : w;
        const int shape = atoi(setting), groups = shape / 10, rows = shape % 10;
        const int positions = x->ne[1];
        if ((groups == 1 || groups == 2 || groups == 4 || groups == 8) &&
            (rows == 1 || rows == 2 || rows == 4 || rows == 8) && (positions == 1 || positions == 4) &&
            strstr(original->name, "output.weight") && w->ne[1] >= 32000 && w->ne[1] % (groups*rows) == 0 &&
            w->type == GGML_TYPE_Q4_0 && x->type == GGML_TYPE_F32 && w->ne[0] % 256 == 0 &&
            w->ne[2] == 1 && w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
            x->nb[0] == 4 && x->nb[1] % 16 == 0 && ggml_is_contiguous(w) && ggml_is_contiguous(op)) {
            uint32_t cfg[] = {uint32_t(w->ne[0]),uint32_t(w->nb[1]),0,0,uint32_t(x->nb[1]/4),
                              0,0,uint32_t(op->nb[1]/4),8,uint32_t(positions),1};
            char name[48];
            snprintf(name,sizeof(name),"phone_target_head_%d_%d",positions,rows);
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,name));
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),0);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),2);
            ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,w->ne[1]/(groups*rows),1,1,32*groups,1,1);
            ggml_metal_op_concurrency_reset(ctx);
            static int seen = 0;
            if (!(seen & positions)) { seen |= positions; printf("target_head_positions=%d shape=%d\n",positions,shape); }
            return 1;
        }
    }
    if(const char *setting=getenv("PHONE_DENSE_WHOLE")){
        auto *w=op->src[0],*x=op->src[1],*orig=w->view_src?w->view_src:w;
        int mode=atoi(setting),r=mode/10;
        int family=strstr(orig->name,"output.weight") && w->ne[1]>100000?1:
            strstr(orig->name,"attn_qkv") || strstr(orig->name,"attn_gate") || strstr(orig->name,"ssm_out")?2:4;
        if(((mode%10)&family) && (r==1 || r==2 || r==4) && w->type==GGML_TYPE_Q4_0 && x->type==GGML_TYPE_F32 &&
           x->ne[1]==1 && x->ne[2]==1 && x->ne[3]==1 && w->ne[0]%32==0 && w->ne[1]%(4*r)==0 &&
           w->ne[2]==1 && w->ne[3]==1 && ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(op)){
            uint32_t groups=w->ne[0]/32;
            bool half_dot=getenv("PHONE_DENSE_HALF")!=nullptr;
            const char *kernel=half_dot?(r==1?"phone_dense_half1":r==2?"phone_dense_half2":"phone_dense_half4"):
                (r==1?"phone_dense_whole1":r==2?"phone_dense_whole2":"phone_dense_whole4");
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,kernel));
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),0);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),2);
            ggml_metal_encoder_set_bytes(enc,&groups,sizeof(groups),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,w->ne[1]/(4*r),1,1,128,1,1);
            static int seen=0;if(!(seen&family)){seen|=family;printf("dense_whole_family=%d rows=%d half_dot=%d\n",family,r,half_dot);}
            return 1;
        }
    }
    if(const char *arg=op->src[1]->ne[1]==8?getenv("PHONE_PREFILL_DENSE_MATRIX"):getenv("PHONE_DENSE_MMA")){
        auto *w=op->src[0],*x=op->src[1],*orig=w->view_src?w->view_src:w;
        int family=strstr(orig->name,"output.weight") && w->ne[1]>100000?1:
            strstr(orig->name,"attn_qkv") || strstr(orig->name,"attn_gate") || strstr(orig->name,"ssm_out")?2:4;
        int opt=atoi(arg),tiles=opt>=10?2:1;
        if(((opt%10)&family) && (x->ne[1]==4 || x->ne[1]==5 || x->ne[1]==8) &&
           w->type==GGML_TYPE_Q4_0 && x->type==GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0]%32==0 &&
           w->ne[1]%(32*tiles)==0 && w->ne[2]==1 && w->ne[3]==1 && x->nb[0]==4 && x->ne[2]==1 && x->ne[3]==1 &&
           ggml_is_contiguous(op)){
            uint32_t cfg[]={uint32_t(w->ne[0]/32),uint32_t(x->nb[1]/4),uint32_t(op->nb[1]/4),uint32_t(x->ne[1])};
            const bool scaled=x->ne[1]==4 && getenv("PHONE_FOUR_SCALED");
            const char *kernel=x->ne[1]==8?"phone_dense_exact_width8":scaled?(tiles==2?"phone_four_scaled16":"phone_four_scaled8"):(tiles==2?"phone_dense_mma16":"phone_dense_mma8");
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,kernel));
            if(x->ne[1]==8){static int observed=0;if(!(observed&family)){observed|=family;printf("eight_dense_matrix_family=%d\n",family);}}
            if(scaled){static int observed=0;if(!(observed&family)){observed|=family;printf("four_scaled_family=%d tiles=%d\n",family,tiles);}}
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),0);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),2);
            ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,w->ne[1]/(32*tiles),1,1,128,1,1);
            ggml_metal_op_concurrency_reset(ctx);
            static bool shown[5]={};if(!shown[family]){shown[family]=true;printf("dense_mma_family=%d rows_per_simd=%d\n",family,8*tiles);}
            return 1;
        }
    }
    if(const char *arg=getenv("PHONE_DENSE_BLOCK")){
        auto *w=op->src[0],*x=op->src[1],*origin=w->view_src?w->view_src:w;
        const int mask=atoi(arg),nt=x->ne[1];
        const int family=strstr(origin->name,"output.weight") && w->ne[1]>=32000?1:
            (strstr(origin->name,"attn_qkv") || strstr(origin->name,"attn_gate") || strstr(origin->name,"ssm_out"))?2:4;
        if((mask&family) && w->type==GGML_TYPE_Q4_0 && x->type==GGML_TYPE_F32 && (nt==1 || nt==4 || nt==5 || (nt==2 && getenv("PHONE_TWO_BLOCK")) || (nt==3 && getenv("PHONE_THREE_BLOCK"))) &&
           w->ne[0]%256==0 && w->ne[1]%8==0 && w->ne[2]==1 && w->ne[3]==1 && x->ne[2]==1 && x->ne[3]==1 &&
           x->nb[0]==4 && x->nb[1]%16==0 && ggml_is_contiguous(op)){
            uint32_t cfg[]={uint32_t(w->ne[0]),uint32_t(w->nb[1]),0,0,uint32_t(x->nb[1]/4),
                            0,0,uint32_t(op->nb[1]/4),8,uint32_t(nt),1};
            auto fn=nt==1?"phone_dense_block_1":nt==2?"phone_dense_block_2":nt==3?"phone_dense_block_3":nt==4?"phone_dense_block_4":"phone_dense_block_5";
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,fn));
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),0);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),2);
            ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,w->ne[1]/8,1,1,128,1,1);
            ggml_metal_op_concurrency_reset(ctx);
            static bool seen[5]={};if(!seen[family]){seen[family]=true;printf("dense_block_family=%d positions=%d\n",family,nt);}
            return 1;
        }
    }
    if(getenv("PHONE_TILE_HEAD")){
        auto *w=op->src[0],*x=op->src[1];
        int tokens=x->ne[1];
        if(w->type==GGML_TYPE_Q4_0 && x->type==GGML_TYPE_F32 && strstr(w->name,"output.weight") &&
           w->ne[0]==2048 && w->ne[1]%32==0 && w->ne[2]==1 && w->ne[3]==1 && !w->view_src &&
           ggml_is_contiguous(w) && (tokens==1 || tokens==4 || tokens==5) && x->ne[2]==1 && x->ne[3]==1 &&
           x->nb[0]==4 && x->nb[1]%16==0 && ggml_is_contiguous(op)){
            uint32_t cfg[]={uint32_t(w->ne[1]),uint32_t(x->nb[1]/4)};
            auto packed=phone_pack_q4_head(ggml_metal_get_buffer_id(w),cfg[0]);auto scale=packed;
            scale.offs+=(size_t)cfg[0]*1024;
            const char *fn=tokens==1?"phone_tile_head_1":tokens==4?"phone_tile_head_4":"phone_tile_head_5";
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,fn));
            ggml_metal_encoder_set_buffer(enc,packed,0);
            ggml_metal_encoder_set_buffer(enc,scale,1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),2);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),3);
            ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),4);
            ggml_metal_encoder_dispatch_threadgroups(enc,cfg[0]/32,1,1,128,1,1);
            ggml_metal_op_concurrency_reset(ctx);
            return 1;
        }
    }
    if(getenv("PHONE_Q4_HEAD_ROWS")){
        auto *w=op->src[0],*x=op->src[1],*original=w->view_src?w->view_src:w;
        if(w->type==GGML_TYPE_Q4_0 && x->type==GGML_TYPE_F32 && strstr(original->name,"output.weight") &&
           w->ne[0]==2048 && w->ne[1]%4==0 && ggml_is_contiguous(w) && w->ne[2]==1 && w->ne[3]==1 &&
           x->ne[1]<=8 && x->ne[2]==1 && x->ne[3]==1 && x->nb[0]==4 && ggml_is_contiguous(op)){
            uint32_t shape[4]={uint32_t(w->ne[1]),uint32_t(x->ne[1]),uint32_t(x->nb[1]/4),0};
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_native_q4_rows"));
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),0);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),1);
            ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),2);
            ggml_metal_encoder_set_bytes(enc,shape,sizeof(shape),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,shape[0]/4,(shape[1]+3)/4,1,128,1,1);
            ggml_metal_op_concurrency_reset(ctx);
            return 1;
        }
    }
    if(phone_native_scratch(op)){
        auto *w=op->src[0],*x=op->src[1];auto *original=w->view_src?w->view_src:w;
        uint32_t width=w->ne[1],cfg[2]={uint32_t(x->ne[1]),uint32_t(x->nb[1]/4)};
        auto fp4=phone_make_fp4_head(ggml_metal_get_buffer_id(original),original->ne[1]);
        auto scales=fp4;scales.offs+=original->ne[1]*1024;
        auto dst=ggml_metal_get_buffer_id(op),a=dst;a.offs+=ggml_nbytes(op);auto raw=a;raw.offs+=8*2048*2;
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_native_pack"));
        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),0);
        ggml_metal_encoder_set_buffer(enc,a,1);ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),2);
        ggml_metal_encoder_dispatch_threadgroups(enc,64,1,1,256,1,1);ggml_metal_op_concurrency_reset(ctx);
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_native_dot"));
        ggml_metal_encoder_set_buffer(enc,a,0);ggml_metal_encoder_set_buffer(enc,fp4,1);
        ggml_metal_encoder_set_buffer(enc,raw,2);ggml_metal_encoder_set_bytes(enc,&width,sizeof(width),3);
        ggml_metal_encoder_dispatch_threadgroups(enc,width/32,1,1,128,1,1);ggml_metal_op_concurrency_reset(ctx);
        cfg[0]=width;cfg[1]=x->ne[1];
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_native_scale"));
        ggml_metal_encoder_set_buffer(enc,raw,0);ggml_metal_encoder_set_buffer(enc,scales,1);
        ggml_metal_encoder_set_buffer(enc,dst,2);ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),3);
        ggml_metal_encoder_dispatch_threadgroups(enc,(width*cfg[1]+255)/256,1,1,256,1,1);
        ggml_metal_op_concurrency_reset(ctx);return 1;
    }
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    if (ggml_metal_op_mul_mat_use_fwht(op, props_dev->max_theadgroup_memory_size)) {
        return ggml_metal_op_fwht(ctx, idx);
    }

    if (props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma(op)) {
        return ggml_metal_op_mul_mat_mma(ctx, idx);
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ne00 == ne10);

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    if(phone_verify_mv(op)){
        static bool seen=false;if(!seen){seen=true;printf("verify_single_row_kernel=1\n");}
        return ggml_metal_op_mul_mat_mv(ctx,idx);
    }
    // first try to use small-batch mat-mv kernels
    // these should be efficient for BS [2, ~8]
    if (op->src[1]->type == GGML_TYPE_F32 && (ne00%128 == 0) &&
        (
         (
          (
           op->src[0]->type == GGML_TYPE_F32  || // TODO: helper function
           op->src[0]->type == GGML_TYPE_F16  ||
           op->src[0]->type == GGML_TYPE_BF16 ||
           op->src[0]->type == GGML_TYPE_Q1_0 ||
           op->src[0]->type == GGML_TYPE_Q2_0 ||
           op->src[0]->type == GGML_TYPE_Q4_0 ||
           op->src[0]->type == GGML_TYPE_Q4_1 ||
           op->src[0]->type == GGML_TYPE_Q5_0 ||
           op->src[0]->type == GGML_TYPE_Q5_1 ||
           op->src[0]->type == GGML_TYPE_Q8_0 ||
           op->src[0]->type == GGML_TYPE_MXFP4 ||
           op->src[0]->type == GGML_TYPE_IQ4_NL ||
           false) && (ne11 >= 2 && ne11 <= 8)
         ) ||
         (
          (
           op->src[0]->type == GGML_TYPE_Q4_K ||
           op->src[0]->type == GGML_TYPE_Q5_K ||
           op->src[0]->type == GGML_TYPE_Q6_K ||
           op->src[0]->type == GGML_TYPE_Q2_K ||
           op->src[0]->type == GGML_TYPE_Q3_K ||
           false) && (ne11 >= 4 && ne11 <= 8)
         )
        )
       ) {
        // TODO: determine the optimal parameters based on grid utilization
        //       I still don't know why we should not always use the maximum available threads:
        //
        //       nsg = pipeline.maxTotalThreadsPerThreadgroup / 32
        //
        //       my current hypothesis is that the work grid is not evenly divisible for different nsg
        //       values and there can be some tail effects when nsg is high. need to confirm this
        //
        int nsg = 2;                 // num simdgroups per threadgroup

        // num threads along row per simdgroup
        int16_t nxpsg = 0;
        if (ne00 % 256 == 0 && ne11 < 3) {
            nxpsg = 16;
        } else if (ne00 % 128 == 0) {
            nxpsg = 8;
        } else {
            nxpsg = 4;
        }

        if(const char *setting=getenv("PHONE_FOUR_GRID");setting && ne11==4 && op->src[0]->type==GGML_TYPE_Q4_0){
            const int value=atoi(setting),groups=value/100,lanes=value%100;
            GGML_ASSERT(groups==1 || groups==2 || groups==4 || groups==8);
            GGML_ASSERT(lanes==4 || lanes==8 || lanes==16 || lanes==32);
            // The stock vectorized loop reads four float4 chunks per participating lane.
            if(ne00%(16*lanes)==0 && ne01>=32){
                nsg=groups;nxpsg=lanes;
                static bool seen=false;if(!seen){seen=true;printf("four_dense_grid=%d lanes=%d\n",groups,lanes);}
            }
        }
        const int16_t nypsg  = 32/nxpsg;          // num threads along col per simdgroup (i.e. a simdgroup processes that many src0 rows at a time)
        const int16_t r0ptg  = nypsg*nsg;         // num src0 rows per threadgroup
              int16_t r1ptg  = 4;                 // num src1 rows per threadgroup

        // note: not sure how optimal are those across all different hardware. there might be something cleverer
        switch (ne11) {
            case 2:
                r1ptg = 2; break;
            case 3:
            case 6:
                r1ptg = 3; break;
            case 4:
            case 7:
            case 8:
                r1ptg = 4; break;
            case 5:
                r1ptg = 5; break;
            default:
                GGML_ABORT("unsupported ne11");
        };

        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_ext(lib, op, nsg, nxpsg, r1ptg);

        ggml_metal_kargs_mul_mv_ext args = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne10  =*/ ne10,
            /*.ne11  =*/ ne11,
            /*.ne12  =*/ ne12,
            /*.nb10  =*/ nb10,
            /*.nb11  =*/ nb11,
            /*.nb12  =*/ nb12,
            /*.nb13  =*/ nb13,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.r2    =*/ r2,
            /*.r3    =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + r0ptg - 1)/r0ptg), ((ne11 + r1ptg - 1)/r1ptg), ne12*ne13, 32, nsg, 1);
    } else if (ggml_metal_op_mul_mat_use_mm(op, props_dev->has_simdgroup_mm)) {
        //GGML_LOG_INFO("matrix: ne00 = %6d, ne01 = %6d, ne02 = %6d, ne11 = %6d, ne12 = %6d\n", ne00, ne01, ne02, ne11, ne12);

        // some Metal matrix data types require aligned pointers
        // ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
        //switch (op->src[0]->type) {
        //    case GGML_TYPE_F32:  GGML_ASSERT(nb01 % 16 == 0); break;
        //    case GGML_TYPE_F16:  GGML_ASSERT(nb01 % 8  == 0); break;
        //    case GGML_TYPE_BF16: GGML_ASSERT(nb01 % 8  == 0); break;
        //    default: break;
        //}

        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);

        ggml_metal_kargs_mul_mm args = {
            /*.ne00 =*/ ne00,
            /*.ne02 =*/ ne02,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        const size_t smem = pipeline.smem;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + nr1 - 1) / nr1), ((ne01 + nr0 - 1) / nr0), ne12 * ne13, 32, nsg, 1);
    } else {
        return ggml_metal_op_mul_mat_mv(ctx, idx);
    }

    return 1;
}

// PHONE_HEAD_ROWS=<rows per SIMD group>[,<SIMD groups>]: dedicated few-position output head.
static bool phone_head_matvec(ggml_metal_op_t ctx, ggml_tensor * op) {
    const char * opt = getenv("PHONE_HEAD_ROWS");
    const ggml_tensor * w = op->src[0], * x = op->src[1];
    // PHONE_Q4_STAGE_ALL=1: also send every other k=2048 Q4_0 matvec with 2..5 positions and at
    // least 2048 rows (draft FFN/attention, target qkv/gate) through the staged head kernel.
    const bool stage_all = ((getenv("PHONE_Q4_STAGE_ALL") && getenv("PHONE_HEAD_STAGE") && w->ne[0] == 2048) ||
        (getenv("PHONE_Q4_STREAM_ALL") && getenv("PHONE_HEAD_STREAM") && w->ne[0] % 32 == 0)) &&
        w->type == GGML_TYPE_Q4_0 && w->ne[1] >= 1024 && x->ne[1] >= 2 && x->ne[1] <= 5;
    if (!opt || w->type != GGML_TYPE_Q4_0 || x->type != GGML_TYPE_F32 ||
        (!stage_all && w->ne[1] < (w->view_src || !strcmp(w->name, "output.weight") ? 16384 : 100000)) ||
        ggml_get_src_scale(op, 0) != nullptr || w->ne[2] != 1 || x->ne[2] != 1 || op->ne[2] != 1 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) || w->ne[0] % 32) return false;
    const int nt = x->ne[1];
    if (const char * per_opt = getenv("PHONE_HEAD_KSPLIT"); per_opt && !stage_all && w->ne[0] == 2048 && (nt == 1 || nt == 2 || nt == 4)) {
        const int rows = w->ne[1], per = std::max(32, atoi(per_opt)/32*32);
        const int32_t shape[4] = {(int32_t) w->ne[0], rows, per, 0};
        char name[32]; snprintf(name, sizeof(name), "phone_q4_head_k_%d", nt);
        ggml_metal_encoder_set_pipeline(ctx->enc, phone_kernel(ctx->lib, name));
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(w), 0);
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(x), 1);
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 2);
        ggml_metal_encoder_set_bytes(ctx->enc, (void *) shape, sizeof(shape), 3);
        ggml_metal_encoder_set_threadgroup_memory_size(ctx->enc, 4*32*sizeof(float), 0);
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (rows + per - 1)/per, 1, 1, 128, 1, 1);
        static int seen = 0;
        if (!(seen & (1 << nt))) { seen |= 1 << nt; printf("phone_head_ksplit positions=%d rows_per_group=%d\n", nt, per); }
        return true;
    }
    if (nt < 1 || nt > 5) return false;
    int nr0 = atoi(opt), nsg = 2;
    if (const char * comma = strchr(opt, ',')) nsg = std::max(1, std::min(8, atoi(comma + 1)));
    if (nt != 4 || (nr0 != 2 && nr0 != 8)) nr0 = 4;
    char name[48]; snprintf(name, sizeof(name), "phone_q4_head_%d_%d", nt, nr0);
    if (getenv("PHONE_HEAD_STREAM") && nt >= 2) {
        // streaming head: 4 rows per SIMD group, 8 SIMD groups per threadgroup
        nr0 = 4; nsg = 8;
        snprintf(name, sizeof(name), "phone_q4_head_s_%d_4", nt);
    }
    // PHONE_HEAD_STAGE=1: stage the positions in threadgroup memory as half (k == 2048 only).
    if (getenv("PHONE_HEAD_STAGE") && w->ne[0] == 2048 && nt >= 2) {
        nr0 = 4; nsg = 8;
        snprintf(name, sizeof(name), "phone_q4_head_g_%d_4", nt);
    } else if (getenv("PHONE_HEAD_FLOAT4") && (nt == 1 || nt == 4)) {
        if (nt == 1) nr0 = 4;
        snprintf(name, sizeof(name), "phone_q4_head_v_%d_%d", nt, nr0);
    }
    const int rows = w->ne[1];
    const int32_t shape[4] = {(int32_t) w->ne[0], rows, 0, 0};
    ggml_metal_encoder_set_pipeline(ctx->enc, phone_kernel(ctx->lib, name));
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(w), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(x), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 2);
    ggml_metal_encoder_set_bytes(ctx->enc, (void *) shape, sizeof(shape), 3);
    const int per_group = nr0*nsg;
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (rows + per_group - 1)/per_group, 1, 1, 32*nsg, 1, 1);
    static int seen = 0;
    if (!(seen & (1 << nt))) { seen |= 1 << nt; printf("phone_head %s positions=%d rows=%d groups=%d\n", name, nt, nr0, nsg); }
    return true;
}

int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (phone_head_matvec(ctx, op)) {
        return 1;
    }

    const int n_fuse = ggml_metal_op_mul_mat_impl(ctx, idx);

    GGML_ASSERT(ggml_get_src_scale(op, 0) == nullptr || n_fuse == 1);

    ggml_metal_op_mul_mat_scale(ctx, op);

    return n_fuse;
}

// upper bound on the number of entry tiles emitted by kernel_mul_mm_id_map0: the full tiles
// over all entries plus at most one partial tile per expert
static int64_t ggml_metal_op_mul_mat_id_max_tiles(const ggml_tensor * op) {
    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne20 = op->src[2]->ne[0]; // n_expert_used
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    const int64_t n_rows = ne20*ne21;
    const int64_t tiles  = (n_rows + 31)/32 + (ne02 < n_rows ? ne02 : n_rows) - 1;

    return n_rows < tiles ? n_rows : tiles;
}

size_t ggml_metal_op_mul_mat_id_extra_tpe(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    // row map of kernel_mul_mm_id: total tile count + one
    // (expert, first entry, valid rows) descriptor per tile
    const int64_t max_tiles = ggml_metal_op_mul_mat_id_max_tiles(op);

    return ggml_type_size(GGML_TYPE_I32)*(1 + 3*max_tiles);
}

size_t ggml_metal_op_mul_mat_id_extra_ids(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne20 = op->src[2]->ne[0]; // n_expert_used
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    // one entry per (expert used, token) pair of ids plus one padding slot per expert
    // (see kernel_mul_mm_id_map0)
    return ggml_type_size(GGML_TYPE_I32)*(ne20*ne21 + ne02);
}

static std::atomic<unsigned> phone_a4_experts{0}, phone_group_calls{0};
extern "C" unsigned phone_grouped_dispatches(){return phone_group_calls.load();}
extern "C" unsigned phone_a4_expert_dispatches(){return phone_a4_experts.load();}
size_t phone_a4_id_scratch(const ggml_tensor *op) {
    const auto *w = op->src[0], *x = op->src[1];
    if (x->type != GGML_TYPE_F32 || w->ne[0] % 512 || w->ne[1] % 16 || x->nb[0] != 4 ||
        op->src[2]->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1) return 0;
    if (w->type != GGML_TYPE_IQ4_XS && w->type != GGML_TYPE_IQ4_NL && w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q4_0) return 0;
    return getenv("PHONE_A4_EXPERTS") ? 20*(w->ne[0]/32)*x->ne[1] : 0;
}
static int ggml_metal_op_mul_mat_id_impl(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // src2 = ids
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);

    GGML_ASSERT(!ggml_is_transposed(op->src[0]));
    GGML_ASSERT(!ggml_is_transposed(op->src[1]));

    GGML_ASSERT(ne03 == 1);
    GGML_ASSERT(ne13 == 1);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const auto wt=op->src[0]->type;
    const bool major_down=strncmp(op->src[0]->name,"resident.k8.",12)==0;
    if(major_down || strncmp(op->src[0]->name,"resident.tile8.",15)==0){
        GGML_ASSERT(ne00==512 && ne01==2048 && ne20==8 && wt==GGML_TYPE_Q4_0 && !ctx->down_phase &&
                    op->src[1]->type==GGML_TYPE_F32 && nb10==4 && nb11%16==0 && nb12%16==0 && nb20==4);
        const int setting=atoi(getenv("PHONE_RESIDENT_DOWN_TILE")),groups=setting/10,rows=setting%10;
        GGML_ASSERT((groups==2 || groups==4 || groups==8) && (rows==1 || rows==2 || rows==4));
        auto *parent=op->src[2]->view_src;
        const bool grouped=ne21==4 && parent && parent->op_params[10]==0x51425450 && !op->src[2]->view_offs &&
            ggml_is_contiguous(op->src[2]) && getenv("PHONE_ROUTE_GROUP_MAP") && !getenv("PHONE_INDIRECT_GROUPS");
        auto map=bid_src2;if(grouped)map.offs+=ne21*16*sizeof(float);
        uint32_t cfg[]={uint32_t(nb02),uint32_t(nb11/4),uint32_t(nb12/4),uint32_t(nb21/4),uint32_t(nb1/4),
                        uint32_t(nb2/4),uint32_t(ne11),uint32_t(major_down)};
        char fn[40];snprintf(fn,sizeof(fn),"phone_resident_down_%d_%d",grouped,rows);
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,fn));
        ggml_metal_encoder_set_buffer(enc,bid_src0,0);ggml_metal_encoder_set_buffer(enc,bid_src1,1);
        ggml_metal_encoder_set_buffer(enc,map,2);ggml_metal_encoder_set_buffer(enc,bid_dst,3);
        ggml_metal_encoder_set_bytes(enc,cfg,sizeof(cfg),4);
        ggml_metal_encoder_dispatch_threadgroups(enc,ne01/(groups*rows*8),ne20*ne21,1,32*groups,1,1);
        ++phone_group_calls;
        if(ne21==1 || ne21==4){static int seen=0;if(!(seen&ne21)){seen|=ne21;printf("resident_down_positions=%d shape=%d grouped=%d\n",int(ne21),setting,grouped);}}
        return 1;
    }
    if(const char *setting=getenv("PHONE_DOWN_STRIP");setting && ne21==1 && ne00==512 && ne20==8 && wt==GGML_TYPE_Q4_0 &&
       op->src[1]->type==GGML_TYPE_F32 && nb10==4 && nb11%16==0 && nb12%16==0 && nb20==4){
        const int mode=atoi(setting),groups=mode/1000,width=(mode/10)%100,base_rows=mode%10;
        const bool word=getenv("PHONE_SCALAR_WORD_STRIP") && mode==4162 && !getenv("PHONE_EXPERT_ORDER");
        const int rows=word?4:base_rows;
        if((width==8 || width==16 || width==32) && (rows==2 || rows==4) && (groups==2 || groups==4 || groups==8) && (ne01*width)%(32*groups*rows)==0){
            uint32_t s[]={uint32_t(ne00),uint32_t(nb01),uint32_t(nb02),uint32_t(nb11/4),uint32_t(nb12/4),
                uint32_t(nb21/4),uint32_t(nb1/4),uint32_t(nb2/4),uint32_t(ne20),uint32_t(ne21),uint32_t(ne11)};
                char name[40];
                snprintf(name,sizeof(name),"phone_down_strip_%d_%d_%d",int(ne21),width,rows);
                if(getenv("PHONE_ROW_PACK_DOWN") && !word && !getenv("PHONE_EXPERT_ORDER") && mode==4162 && nb1%8==0){
                    strcpy(name,"phone_row_pack_down");static bool seen=false;if(!seen){seen=true;puts("row_packed_down_positions=1");}
                }
                if(word){snprintf(name,sizeof(name),"phone_word_strip_1");static bool seen=false;if(!seen){seen=true;puts("scalar_word_strip_rows=4");}}
                uint32_t stripe=getenv("PHONE_EXPERT_ORDER")?uint32_t(atoi(getenv("PHONE_EXPERT_ORDER"))):0;
                if(stripe && width==16 && rows==2 && (ne01*width/(32*groups*rows))%stripe==0){
                    snprintf(name,sizeof(name),"phone_ordered_strip_%d",int(ne21));
                    ggml_metal_encoder_set_bytes(enc,&stripe,sizeof(stripe),5);
                    static int seen=0;if(!(seen&ne21)){seen|=ne21;printf("expert_tile_stripe=%u positions=%d\n",stripe,int(ne21));}
                }
                ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,name));
                ggml_metal_encoder_set_buffer(enc,bid_src0,0);
                ggml_metal_encoder_set_buffer(enc,bid_src1,1);
                ggml_metal_encoder_set_buffer(enc,bid_src2,2);
                ggml_metal_encoder_set_buffer(enc,bid_dst,3);
                ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
                ggml_metal_encoder_dispatch_threadgroups(enc,ne01*width/(32*groups*rows),ne20*ne21,1,32*groups,1,1);
                ++phone_group_calls;
                static bool seen=false; if(!seen){seen=true;printf("down_strip_shape=%d\n",mode);}
                return 1;
        }
    }
    if(const char *setting=getenv("PHONE_WARP_DOWN");setting && ne21==1 && ne00==512 && ne20==8 && wt==GGML_TYPE_Q4_0 &&
       op->src[1]->type==GGML_TYPE_F32 && nb10==4 && nb11%16==0 && nb12%16==0 && nb20==4){
        const int mode=atoi(setting),groups=mode/100,width=mode%100;
        if((width==4 || width==8 || width==16 || width==32) && (groups==2 || groups==4 || groups==8) && (ne01*width)%(32*groups)==0){
            uint32_t s[]={uint32_t(ne00),uint32_t(nb01),uint32_t(nb02),uint32_t(nb11/4),uint32_t(nb12/4),
                uint32_t(nb21/4),uint32_t(nb1/4),uint32_t(nb2/4),uint32_t(ne20),uint32_t(ne21),uint32_t(ne11)};
                char name[40];
                const bool shifted=getenv("PHONE_SIGNED_DOWN");
                snprintf(name,sizeof(name),shifted?"phone_signed_down_%d_%d":"phone_warp_down_%d_%d",int(ne21),width);
                if(shifted){static bool reported=false;if(!reported){reported=true;printf("signed_down_shape=%d positions=%d\n",mode,int(ne21));}}
                ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,name));
                ggml_metal_encoder_set_buffer(enc,bid_src0,0);
                ggml_metal_encoder_set_buffer(enc,bid_src1,1);
                ggml_metal_encoder_set_buffer(enc,bid_src2,2);
                ggml_metal_encoder_set_buffer(enc,bid_dst,3);
                ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
                ggml_metal_encoder_dispatch_threadgroups(enc,ne01*width/(32*groups),ne20*ne21,1,32*groups,1,1);
                ++phone_group_calls;
                static bool seen=false; if(!seen){seen=true;printf("warp_down_shape=%d\n",mode);}
                return 1;
        }
    }
    if(getenv("PHONE_TILE_EXPERTS") && strncmp(op->src[0]->name,"resident",8)==0){
        GGML_ASSERT(wt==GGML_TYPE_Q4_0 && ne01%32==0 && ne00%32==0 && ne20==8 && ne21<=5 &&
                    op->src[1]->type==GGML_TYPE_F32 && nb10==4 && nb20==4);
        uint32_t s[]={uint32_t(ne00/32),uint32_t(nb02),uint32_t(nb11/4),uint32_t(nb12/4),
                      uint32_t(nb21/4),uint32_t(nb1/4),uint32_t(nb2/4),uint32_t(ne11)};
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_tile_experts"));
        ggml_metal_encoder_set_buffer(enc,bid_src0,0);
        ggml_metal_encoder_set_buffer(enc,bid_src1,1);
        ggml_metal_encoder_set_buffer(enc,bid_src2,2);
        ggml_metal_encoder_set_buffer(enc,bid_dst,3);
        ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
        ggml_metal_encoder_dispatch_threadgroups(enc,ne01/32,ne20,ne21,128,1,1);
        ++phone_group_calls;
        static bool seen=false;if(!seen){seen=true;printf("tiled_expert_kernel=1\n");}
        return 1;
    }
    const auto *eight_ids=op->src[2];
    const bool grouped_eight=ne21==8 && getenv("PHONE_EXPERT_EIGHT") && eight_ids->view_src &&
        eight_ids->view_src->op_params[10]==0x51425450 && !eight_ids->view_offs && ggml_is_contiguous(eight_ids);
    if(getenv("PHONE_BLOCK_DOT") && wt==GGML_TYPE_Q4_0 && ne20==8 && (grouped_eight || ne21==4 || ne21==5 || (getenv("PHONE_STATIC_GROUPS") && ((ne21==2 && getenv("PHONE_TWO_BLOCK")) || (ne21==3 && getenv("PHONE_THREE_BLOCK"))))) &&
       ne00%256==0 && ne01%16==0 && op->src[1]->type==GGML_TYPE_F32 && nb10==4 && nb11%16==0 && nb12%16==0 && nb20==4){
        uint32_t s[]={uint32_t(ne00),uint32_t(nb01),uint32_t(nb02),uint32_t(nb11/4),uint32_t(nb12/4),
                      uint32_t(nb21/4),uint32_t(nb1/4),uint32_t(nb2/4),uint32_t(ne20),uint32_t(ne21),uint32_t(ne11)};
        auto map=bid_dst;map.offs+=ggml_nbytes(op);
        const auto *parent=op->src[2]->view_src;
        const bool reuse=getenv("PHONE_ROUTE_GROUP_MAP") && getenv("PHONE_STATIC_GROUPS") && !getenv("PHONE_MAP_PAIRS") &&
            parent && parent->op_params[10]==0x51425450 && !op->src[2]->view_offs && ggml_is_contiguous(op->src[2]) &&
            ggml_nbytes(parent)>=size_t(ne21*32*sizeof(float));
        if(ctx->down_phase){GGML_ASSERT(reuse && !getenv("PHONE_INDIRECT_GROUPS") && !op->src[3]);if(ctx->down_buffer)bid_dst={ctx->down_buffer,0};}
        if(reuse){
            if(grouped_eight){static bool seen=false;if(!seen){seen=true;puts("eight_tiled_expert_down=1");}}
            map=bid_src2;map.offs+=ne21*(ctx->down_phase==1?64:ctx->down_phase==2?80:getenv("PHONE_INDIRECT_GROUPS")?32:16)*sizeof(float);
            static bool seen=false;if(!seen){seen=true;printf("router_expert_groups_reused=1\n");}
        }else{
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,getenv("PHONE_STATIC_GROUPS")?"phone_static_map":getenv("PHONE_MAP_PAIRS")?"phone_pair_map":"phone_block_map"));
            ggml_metal_encoder_set_buffer(enc,bid_src2,0);
            ggml_metal_encoder_set_buffer(enc,map,1);
            ggml_metal_encoder_set_bytes(enc,s,sizeof(s),2);
            ggml_metal_encoder_dispatch_threadgroups(enc,1,1,1,64,1,1);
            ggml_metal_op_concurrency_reset(ctx);
        }
        if(getenv("PHONE_MAP_PAIRS")){
            int rows=atoi(getenv("PHONE_BLOCK_DOT"))==4?4:8;
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,rows==4?"phone_mapped_pair_4":"phone_mapped_pair_8"));
            ggml_metal_encoder_set_buffer(enc,bid_src0,0);ggml_metal_encoder_set_buffer(enc,bid_src1,1);
            ggml_metal_encoder_set_buffer(enc,map,2);ggml_metal_encoder_set_buffer(enc,bid_dst,3);
            ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
            ggml_metal_encoder_dispatch_threadgroups(enc,ne01/(4*rows),ne20,ne21,128,1,1);
            ++phone_group_calls;
            static bool seen=false;if(!seen){seen=true;printf("precomputed_pairs=1\n");}
            return 1;
        }

        const char *strip_setting=ne21==5?(getenv("PHONE_DOWN_STRIP_FIVE")?getenv("PHONE_DOWN_STRIP_FIVE"):getenv("PHONE_DOWN_STRIP")):getenv("PHONE_DOWN_STRIP");
        if(const char *setting=strip_setting;setting && ne00==512 && ne21>=2 && ne21<=5 &&
           getenv("PHONE_STATIC_GROUPS") && !getenv("PHONE_INDIRECT_GROUPS")){
            const int mode=atoi(setting),groups=mode/1000,width=(mode/10)%100,rows=mode%10;
            if((width==8 || width==16 || width==32) && (rows==2 || rows==4) && !(ne21==5 && width==32 && rows==4) && !(ne21==5 && width==8 && rows==4) &&
               (groups==2 || groups==4 || groups==8) && (ne01*width)%(32*groups*rows)==0){
                char name[40];
                snprintf(name,sizeof(name),"phone_down_strip_%d_%d_%d",ne21==5?5:4,width,rows);
                uint32_t stripe=getenv("PHONE_EXPERT_ORDER")?uint32_t(atoi(getenv("PHONE_EXPERT_ORDER"))):0;
                if(ne21==4 && stripe && width==16 && rows==2 && (ne01*width/(32*groups*rows))%stripe==0){
                    snprintf(name,sizeof(name),"phone_ordered_strip_%d",int(ne21));
                    ggml_metal_encoder_set_bytes(enc,&stripe,sizeof(stripe),5);
                    static int seen=0;if(!(seen&ne21)){seen|=ne21;printf("expert_tile_stripe=%u positions=%d\n",stripe,int(ne21));}
                }
                ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,name));
                ggml_metal_encoder_set_buffer(enc,bid_src0,0);
                ggml_metal_encoder_set_buffer(enc,bid_src1,1);
                ggml_metal_encoder_set_buffer(enc,map,2);
                ggml_metal_encoder_set_buffer(enc,bid_dst,3);
                ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
                const int strip_tiles=ne01*width/(32*groups*rows);
                if(ctx->down_phase && getenv("PHONE_COMPACT_HOT_GATE")){
                    auto args=bid_src2;args.offs+=(ctx->down_phase==1?48:64)*ne21*sizeof(float);
                    phone_dispatch_expert_width(enc,args,ne21,strip_tiles,32*groups);
                }else{
                    ggml_metal_encoder_dispatch_threadgroups(enc,strip_tiles,ne20*ne21,1,32*groups,1,1);
                }
                ++phone_group_calls;
                static int seen=0; if(!(seen&(1<<ne21))){seen|=1<<ne21;printf("down_strip_shape=%d positions=%d phase=%d\n",mode,int(ne21),ctx->down_phase);}
                return 1;
            }
        }
        if(const char *setting=getenv("PHONE_WARP_DOWN");setting && ne00==512 && ne21==4 &&
           getenv("PHONE_STATIC_GROUPS") && !getenv("PHONE_INDIRECT_GROUPS") && !ctx->down_phase){
            const int mode=atoi(setting),groups=mode/100,width=mode%100;
            if((width==4 || width==8 || width==16 || width==32) && (groups==2 || groups==4 || groups==8) && (ne01*width)%(32*groups)==0){
                char name[40];
                const bool shifted=getenv("PHONE_SIGNED_DOWN");
                snprintf(name,sizeof(name),shifted?"phone_signed_down_%d_%d":"phone_warp_down_%d_%d",int(ne21),width);
                if(shifted){static bool reported=false;if(!reported){reported=true;printf("signed_down_shape=%d positions=%d\n",mode,int(ne21));}}
                ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,name));
                ggml_metal_encoder_set_buffer(enc,bid_src0,0);
                ggml_metal_encoder_set_buffer(enc,bid_src1,1);
                ggml_metal_encoder_set_buffer(enc,map,2);
                ggml_metal_encoder_set_buffer(enc,bid_dst,3);
                ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
                ggml_metal_encoder_dispatch_threadgroups(enc,ne01*width/(32*groups),ne20*ne21,1,32*groups,1,1);
                ++phone_group_calls;
                static bool seen=false; if(!seen){seen=true;printf("warp_down_shape=%d\n",mode);}
                return 1;
            }
        }
        if(const char *setting=getenv("PHONE_DOWN512"); setting && ne00==512 && ne21==4 &&
            getenv("PHONE_STATIC_GROUPS") && !getenv("PHONE_INDIRECT_GROUPS") && !ctx->down_phase) {
            const int mode=atoi(setting), groups=mode/10, rows=mode%10;
            if((groups==1 || groups==2 || groups==4 || groups==8) && (rows==1 || rows==2 || rows==4 || rows==8) &&
                ne01%(groups*rows)==0) {
                char name[40];
                snprintf(name,sizeof(name),"phone_down512_%d",rows);
                ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,name));
                ggml_metal_encoder_set_buffer(enc,bid_src0,0);
                ggml_metal_encoder_set_buffer(enc,bid_src1,1);
                ggml_metal_encoder_set_buffer(enc,map,2);
                ggml_metal_encoder_set_buffer(enc,bid_dst,3);
                ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
                ggml_metal_encoder_dispatch_threadgroups(enc,ne01/(groups*rows),ne20*ne21,1,32*groups,1,1);
                ++phone_group_calls;
                static bool seen=false; if(!seen){seen=true;printf("down512_shape=%d\n",mode);}
                return 1;
            }
        }
        int matrix_mask=getenv("PHONE_MATRIX_GROUPS")?atoi(getenv("PHONE_MATRIX_GROUPS")):0;
        if(getenv("PHONE_STATIC_GROUPS") && !getenv("PHONE_MAP_PAIRS") && (matrix_mask&(ne00==512?2:1))){
            int tiles=getenv("PHONE_MATRIX_WIDE")?2:1;
            const bool scaled=getenv("PHONE_MATRIX_SCALED");
            const int hybrid=getenv("PHONE_HYBRID_MATRIX")?atoi(getenv("PHONE_HYBRID_MATRIX")):0;
            auto fn=!scaled && tiles==1 && hybrid>=3?(hybrid==3?"phone_matrix_hybrid_3":"phone_matrix_hybrid_4"):scaled?(tiles==2?"phone_matrix_scaled_2":"phone_matrix_scaled"):
                (tiles==2?"phone_matrix_groups_2":"phone_matrix_groups");
            if(const char *mode=getenv("PHONE_DOWN_VARIANT");mode && ne00==512 && ne21==4){
                int selector=atoi(mode);tiles=selector;
                GGML_ASSERT(tiles==1 || tiles==2 || tiles==4);
                fn=tiles==1?"phone_matrix_single_dot":tiles==2?"phone_matrix_single_wide":"phone_matrix_wide_four";
                static bool seen=false;if(!seen){seen=true;printf("down_variant_tiles=%d\n",tiles);}
            }
            if(const char *mode=getenv("PHONE_DOWN_WORD");mode && ne00==512 && ne21==4){
                tiles=atoi(mode);GGML_ASSERT(tiles==1 || tiles==2 || tiles==4);
                fn=tiles==1?"phone_matrix_word1":tiles==2?"phone_matrix_word2":"phone_matrix_word4";
                static bool seen=false;if(!seen){seen=true;printf("down_word_tiles=%d\n",tiles);}
            }
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,fn));
            ggml_metal_encoder_set_buffer(enc,bid_src0,0);ggml_metal_encoder_set_buffer(enc,bid_src1,1);
            ggml_metal_encoder_set_buffer(enc,map,2);ggml_metal_encoder_set_buffer(enc,bid_dst,3);
            ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
            if(ctx->down_phase && getenv("PHONE_COMPACT_HOT_GATE")){
                auto args=bid_src2;args.offs+=(ctx->down_phase==1?48:64)*ne21*sizeof(float);
                phone_dispatch_expert_groups(enc,args,ne21,ne01/(32*tiles));
            }else if(reuse && getenv("PHONE_INDIRECT_GROUPS"))phone_dispatch_expert_groups(enc,bid_src2,ne21,ne01/(32*tiles));
            else ggml_metal_encoder_dispatch_threadgroups(enc,ne01/(32*tiles),ne20*ne21,1,128,1,1);
            ++phone_group_calls;static bool seen[2]={};
            if(!seen[ne00==512]){seen[ne00==512]=true;printf("matrix_expert_k=%d hybrid_min=%d\n",ne00,hybrid);}
            return 1;
        }
        const int rows=atoi(getenv("PHONE_BLOCK_DOT"))==2?2:4;
        const bool ordered_down=ne00==512 && ne21==4 && ne01%32==0 && getenv("PHONE_STATIC_GROUPS") && getenv("PHONE_ORDERED_DOWN");
        const int tiles=ordered_down?ne01/32:ne01/(4*rows);
        if(ordered_down){static bool seen=false;if(!seen){seen=true;printf("ordered_down_positions=4 lanes=8\n");}}
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,ordered_down?"phone_q4_ordered_down":getenv("PHONE_STATIC_GROUPS")?(rows==2?"phone_static_2":"phone_static_4"):(rows==2?"phone_block_dot_2":"phone_block_dot_4")));
        ggml_metal_encoder_set_buffer(enc,bid_src0,0);
        ggml_metal_encoder_set_buffer(enc,bid_src1,1);
        ggml_metal_encoder_set_buffer(enc,map,2);
        ggml_metal_encoder_set_buffer(enc,bid_dst,3);
        ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
        if(reuse && getenv("PHONE_INDIRECT_GROUPS")){
            phone_dispatch_expert_width(enc,bid_src2,ne21,tiles,ordered_down?256:128);
            static bool seen=false;if(!seen){seen=true;printf("indirect_expert_groups=1\n");}
        }else ggml_metal_encoder_dispatch_threadgroups(enc,tiles,ne20*ne21,1,ordered_down?256:128,1,1);
        ++phone_group_calls;
        static bool seen=false;
        if(!seen){seen=true;printf("block_dot_rows=%d\n",rows);}
        return 1;
    }
    const char *tune_rows=getenv("PHONE_EXPERT_DOT_ROWS");
    if(tune_rows && (wt==GGML_TYPE_Q4_0 || (wt==GGML_TYPE_Q3_K && ne00%256==0)) && ne21<=5 && ne20==8 && ne00%32==0 &&
       op->src[1]->type==GGML_TYPE_F32 && nb10==4 && nb11%16==0 && nb12%16==0 && op->src[2]->nb[0]==4) {
        const int rows=atoi(tune_rows);
        GGML_ASSERT(rows==2 || rows==4 || rows==8);
        if(ne01%(4*rows)==0){
            const char *kernel=rows==2?"phone_expert_dot_2":rows==4?"phone_expert_dot_4":"phone_expert_dot_8";
            bool whole=getenv("PHONE_WHOLE_GROUP") && ne21==1 && wt==GGML_TYPE_Q4_0 &&
                !getenv("PHONE_WORD_DOT") && !getenv("PHONE_SHIFT_DOT") && !getenv("PHONE_EXPERT_HALF");
            if(whole){
                kernel=rows==2?"phone_whole_2":rows==4?"phone_whole_4":"phone_whole_8";
                static bool seen=false;if(!seen){seen=true;printf("whole_group_dot_active=1\n");}
            }
            if(getenv("PHONE_WORD_DOT") && wt==GGML_TYPE_Q4_0){
                kernel=rows==2?"phone_word_2":rows==4?"phone_word_4":"phone_word_8";
                static bool seen=false;if(!seen){seen=true;printf("word_dot_active=1\n");}
            }
            if(getenv("PHONE_SHIFT_DOT") && wt==GGML_TYPE_Q4_0){
                kernel=rows==2?"phone_shift_2":rows==4?"phone_shift_4":"phone_shift_8";
                static bool seen=false;if(!seen){seen=true;printf("shift_dot_active=1\n");}
            }
            if(getenv("PHONE_EXPERT_HALF"))kernel=rows==2?"phone_expert_half_2":rows==4?"phone_expert_half_4":"phone_expert_half_8";
            if (getenv("PHONE_PAIR_EXPERT") && ne21>=2 && (rows==4 || rows==8)) {
                kernel=rows==4?"phone_pair_4":"phone_pair_8";
                if(getenv("PHONE_PAIR_ACROSS"))kernel=rows==4?"phone_across_4":"phone_across_8";
                static bool seen=false;
                if(!seen){printf("pair_expert_kernel_active=1\n");seen=true;}
            }
            if (wt==GGML_TYPE_Q3_K) {
                kernel=rows==2?"phone_q3_expert_2":rows==4?"phone_q3_expert_4":"phone_q3_expert_8";
                static bool seen=false;
                if(!seen){seen=true;printf("q3_expert_kernel_active=1\n");}
            }
            uint32_t s[]={uint32_t(ne00),uint32_t(nb01),uint32_t(nb02),uint32_t(nb11/4),uint32_t(nb12/4),
                          uint32_t(nb21/4),uint32_t(nb1/4),uint32_t(nb2/4),uint32_t(ne20),uint32_t(ne21),uint32_t(ne11)};
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,kernel));
            ggml_metal_encoder_set_buffer(enc,bid_src0,0);
            ggml_metal_encoder_set_buffer(enc,bid_src1,1);
            ggml_metal_encoder_set_buffer(enc,bid_src2,2);
            ggml_metal_encoder_set_buffer(enc,bid_dst,3);
            ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
            ggml_metal_encoder_dispatch_threadgroups(enc,ne01/(4*rows*(whole && ne00==512?2:1)),ne20,ne21,128,1,1);
            ++phone_group_calls;
            return 1;
        }
    }
    if(getenv("PHONE_GROUP_EXPERTS") && ne21>=2 && (ne21<=4 || (ne21==5 && wt==GGML_TYPE_Q4_0)) && ne20==8 && ne01%8==0 && ne00%256==0 &&
       op->src[1]->type==GGML_TYPE_F32 && nb10==4 && op->src[2]->nb[0]==4 &&
       (wt==GGML_TYPE_Q4_K || wt==GGML_TYPE_IQ4_XS || wt==GGML_TYPE_IQ4_NL || wt==GGML_TYPE_Q4_0)){
        const char *kernel=wt==GGML_TYPE_Q4_K?"phone_group_k":wt==GGML_TYPE_IQ4_XS?"phone_group_xs":
                           wt==GGML_TYPE_IQ4_NL?"phone_group_nl":ne21==5?"phone_group_linear_five":"phone_group_linear";
        uint32_t s[]={uint32_t(ne00),uint32_t(nb01),uint32_t(nb02),uint32_t(nb11/4),uint32_t(nb12/4),
                      uint32_t(nb21/4),uint32_t(nb1/4),uint32_t(nb2/4),uint32_t(ne20),uint32_t(ne21),uint32_t(ne11)};
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,kernel));
        ggml_metal_encoder_set_buffer(enc,bid_src0,0);
        ggml_metal_encoder_set_buffer(enc,bid_src1,1);
        ggml_metal_encoder_set_buffer(enc,bid_src2,2);
        ggml_metal_encoder_set_buffer(enc,bid_dst,3);
        ggml_metal_encoder_set_bytes(enc,s,sizeof(s),4);
        ggml_metal_encoder_dispatch_threadgroups(enc,ne01/8,ne20,ne21,128,1,1);
        ++phone_group_calls;
        return 1;
    }
    if(phone_a4_id_scratch(op)){
        uint32_t args[]={uint32_t(ne00/32),uint32_t(nb11/4),uint32_t(nb01),uint32_t(nb02),uint32_t(ne01),uint32_t(ne11)};
        auto scratch=bid_dst;scratch.offs+=ggml_nbytes(op);
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,"phone_pack_a4_rows"));
        ggml_metal_encoder_set_buffer(enc,bid_src1,0);
        ggml_metal_encoder_set_buffer(enc,scratch,1);
        ggml_metal_encoder_set_bytes(enc,args,sizeof(args),2);
        ggml_metal_encoder_dispatch_threadgroups(enc,ne00/32,ne11,1,32,1,1);
        ggml_metal_op_concurrency_reset(ctx);
        const auto type=op->src[0]->type;
        const char *kernel=type==GGML_TYPE_Q4_K?"phone_id_a4_k":type==GGML_TYPE_IQ4_XS?"phone_id_a4_xs":type==GGML_TYPE_IQ4_NL?"phone_id_a4_nl":"phone_id_a4_linear";
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(lib,kernel));
        ggml_metal_encoder_set_buffer(enc,bid_src0,0);
        ggml_metal_encoder_set_buffer(enc,scratch,1);
        ggml_metal_encoder_set_buffer(enc,bid_src2,2);
        ggml_metal_encoder_set_buffer(enc,bid_dst,3);
        ggml_metal_encoder_set_bytes(enc,args,sizeof(args),4);
        ggml_metal_encoder_dispatch_threadgroups(enc,ne01/16,ne20,1,128,1,1);
        ggml_metal_op_concurrency_reset(ctx);
        ++phone_a4_experts;
        return 1;
    }
    const uint32_t r2 = 1;
    const uint32_t r3 = 1;

    if (ggml_metal_op_mul_mat_id_use_mm(op, props_dev->has_simdgroup_mm)) {
        // some Metal matrix data types require aligned pointers
        // ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
        //switch (op->src[0]->type) {
        //    case GGML_TYPE_F32:  GGML_ASSERT(nb01 % 16 == 0); break;
        //    case GGML_TYPE_F16:  GGML_ASSERT(nb01 % 8  == 0); break;
        //    case GGML_TYPE_BF16: GGML_ASSERT(nb01 % 8  == 0); break;
        //    default: break;
        //}

        // extra buffers for intermediate id mapping (reuse peer gate/up map0 when paired by the next GLU consumer)
        ggml_metal_buffer_id bid_tpe = bid_dst;
        bid_tpe.offs += ggml_nbytes(op);

        ggml_metal_buffer_id bid_ids = bid_tpe;
        bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(op);

        bool reuse_peer_map0 = false;
        const ggml_tensor * id_src = op->src[2];
        const bool src2_from_argsort = id_src && (id_src->op == GGML_OP_ARGSORT ||
            (id_src->op == GGML_OP_VIEW && id_src->view_src && id_src->view_src->op == GGML_OP_ARGSORT));
        if (src2_from_argsort) {
            const ggml_tensor * next_node = ctx->next_gf_node(idx);
            const ggml_tensor * peer = nullptr;
            // Only src[1] (the second projection, up_exps) reuses src[0] (gate_exps), guaranteeing
            // src[0] always executed kernel_mul_mm_id_map0 itself.
            if (next_node && (next_node->op == GGML_OP_GLU || next_node->op == GGML_OP_MUL) &&
                next_node->src[1] == op) {
                peer = next_node->src[0];
            }
            if (peer && peer != op && peer->op == GGML_OP_MUL_MAT_ID &&
                peer->src[2] == op->src[2] && peer->src[0] && peer->src[0]->ne[2] == ne02 &&
                peer->ne[1] == ne20 && peer->ne[2] == ne21 &&
                ggml_metal_op_mul_mat_id_use_mm(peer, props_dev->has_simdgroup_mm)) {
                bid_tpe = ggml_metal_get_buffer_id(peer);
                bid_tpe.offs += ggml_nbytes(peer);
                bid_ids = bid_tpe;
                bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(peer);
                reuse_peer_map0 = true;
            }
            // Also reuse src[0]'s (bid_tpe, bid_ids) on down_exps immediately after GLU when no
            // intervening tensor allocation overlaps src[0]'s extra map0 tail.
            if (!reuse_peer_map0 && op->src[1] && op->src[1]->op == GGML_OP_GLU) {
                const ggml_tensor * glu = op->src[1];
                const ggml_tensor * prev_node = ctx->prev_gf_node(idx);
                if (!prev_node) {
                    prev_node = g_phone_prev_split_tail.load(std::memory_order_relaxed);
                }
                const ggml_tensor * p0 = glu->src[0];
                const ggml_tensor * p1 = glu->src[1];
                if (prev_node == glu && p0 && p1 && p0 != op && p0 != p1 &&
                    p0->op == GGML_OP_MUL_MAT_ID && p0->src[2] == op->src[2] &&
                    p0->src[0] && p0->src[0]->ne[2] == ne02 &&
                    p0->ne[1] == ne20 && p0->ne[2] == ne21 &&
                    ggml_metal_op_mul_mat_id_use_mm(p0, props_dev->has_simdgroup_mm)) {
                    ggml_metal_buffer_id p0_tpe = ggml_metal_get_buffer_id(p0);
                    p0_tpe.offs += ggml_nbytes(p0);
                    const size_t p0_extra_tpe = ggml_metal_op_mul_mat_id_extra_tpe(p0);
                    const size_t p0_map_bytes = p0_extra_tpe + ggml_metal_op_mul_mat_id_extra_ids(p0);
                    const size_t p0_end = p0_tpe.offs + p0_map_bytes;
                    auto disjoint = [&](const ggml_tensor * t, size_t extra) -> bool {
                        if (!t) return true;
                        const ggml_metal_buffer_id b = ggml_metal_get_buffer_id(t);
                        if (b.metal != p0_tpe.metal) return true;
                        const size_t t_end = b.offs + ggml_nbytes(t) + extra;
                        return (t_end <= p0_tpe.offs) || (p0_end <= b.offs);
                    };
                    const size_t p1_extra = (p1->op == GGML_OP_MUL_MAT_ID)
                        ? (ggml_metal_op_mul_mat_id_extra_tpe(p1) + ggml_metal_op_mul_mat_id_extra_ids(p1)) : 0;
                    const size_t op_extra = ggml_metal_op_mul_mat_id_extra_tpe(op) + ggml_metal_op_mul_mat_id_extra_ids(op);
                    if (disjoint(p1, p1_extra) && disjoint(p1->src[0], 0) &&
                        disjoint(glu, 0) && disjoint(op->src[0], 0) && disjoint(op, op_extra)) {
                        bid_tpe = p0_tpe;
                        bid_ids = p0_tpe;
                        bid_ids.offs += p0_extra_tpe;
                        reuse_peer_map0 = true;
                    }
                }
            }
        }

        if (!reuse_peer_map0) {
            ggml_metal_kargs_mul_mm_id_map0 args = {
                ne10,
                ne11, // n_expert_used (bcast)
                nb11,
                nb12,
                ne21, // n_tokens
                ne20, // n_expert_used
                nb21,
            };

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map0(lib, ne02, ne20);

            const size_t smem = pipeline.smem;

            GGML_ASSERT(ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

            GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, ne02, 1, 1);
        }

        // zero the rows that no expert owns - disjoint from what kernel_mul_mm_id writes.
        // top-k argsort indices are strictly in [0, ne02 - 1] and can never be -1.
        if (!src2_from_argsort) {
            ggml_metal_kargs_mul_mm_id_zero args = {
                /*.ne0  =*/ ne0,
                /*.nb1  =*/ nb1,
                /*.nb2  =*/ nb2,
                /*.nb21 =*/ nb21,
            };

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
        }

        if (!reuse_peer_map0) {
            // this barrier is always needed because the next kernel has to wait for the id maps to be computed
            ggml_metal_op_concurrency_reset(ctx);
        }

        {
            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id(lib, op);

            ggml_metal_kargs_mul_mm_id args = {
                /*.ne00  =*/ ne00,
                /*.ne02  =*/ ne02,
                /*.nb01  =*/ nb01,
                /*.nb02  =*/ nb02,
                /*.nb03  =*/ nb03,
                /*.ne11  =*/ ne11, // n_expert_used (bcast)
                /*.nb10  =*/ nb10,
                /*.nb11  =*/ nb11,
                /*.nb12  =*/ nb12,
                /*.nb13  =*/ nb13,
                /*.ne20  =*/ ne20, // n_expert_used
                /*.ne0   =*/ ne0,
                /*.ne1   =*/ ne1,
                /*.r2    =*/ r2,
                /*.r3    =*/ r3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  3);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  4);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  5);

            const size_t smem = pipeline.smem;

            GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(op);

            ggml_metal_encoder_dispatch_threadgroups(enc, max_tiles, (ne01 + 63)/64, 1, 128, 1, 1);
        }
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_id(lib, op);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const size_t smem = pipeline.smem;

        ggml_metal_kargs_mul_mv_id args = {
            /*.nei0 =*/ ne20,
            /*.nei1 =*/ ne21,
            /*.nbi1 =*/ nb21,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.ne13 =*/ ne13,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nb1  =*/ nb1,
            /*.nr0  =*/ nr0,
        };

        if (ggml_is_quantized(op->src[0]->type)) {
            GGML_ASSERT(ne00 >= nsg*nr0);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer(enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst,  3);
        ggml_metal_encoder_set_buffer(enc, bid_src2, 4);

        const int64_t _ne1 = 1;
        const int64_t ne123 = ne20*ne21;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        if (op->src[0]->type == GGML_TYPE_F32 ||
            op->src[0]->type == GGML_TYPE_F16 ||
            op->src[0]->type == GGML_TYPE_BF16 ||
            op->src[0]->type == GGML_TYPE_Q8_0) {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0 - 1)/(nr0), (_ne1 + nr1 - 1)/nr1, ne123, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0*nsg - 1)/(nr0*nsg), (_ne1 + nr1 - 1)/nr1, ne123, 32, nsg, 1);
        }
    }

    return 1;
}

int ggml_metal_op_mul_mat_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    const int n_fuse = ggml_metal_op_mul_mat_id_impl(ctx, idx);

    GGML_ASSERT(ggml_get_src_scale(op, 0) == nullptr || n_fuse == 1);

    ggml_metal_op_mul_mat_scale(ctx, op);

    return n_fuse;
}

int ggml_metal_op_add_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_kargs_add_id args = {
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb11 =*/ nb11,
        /*.nb21 =*/ nb21,
    };

    auto pipeline = ggml_metal_library_get_pipeline_base(lib, GGML_OP_ADD_ID);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, 1, nth, 1, 1);

    return 1;
}

bool ggml_metal_op_flash_attn_ext_use_vec(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const int64_t ne00 = op->src[0]->ne[0]; // head size
    const int64_t ne01 = op->src[0]->ne[1]; // batch size

    // use vec kernel if the batch size is small and if the head size is supported
    return (ne01 < 20) && (ne00 % 32 == 0);
}

// ref: https://github.com/ggml-org/llama.cpp/pull/27390
// dequantize the quantized KV cache to F16 before running the F16 flash attention kernels
static bool ggml_metal_op_flash_attn_ext_use_kv_f16(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    // depending on compute/bandwidth ratio, dequant to f16 kv is not always beneficial
    // ref: https://github.com/ggml-org/llama.cpp/pull/27390#issuecomment-5355152767
    // TODO: tune per device
    // large heads need the upfront dequant to fit the non-vec threadgroup memory
    if (op->src[0]->ne[1] < 32 &&
        (op->src[0]->ne[0] < 512 || ggml_metal_op_flash_attn_ext_use_vec(op))) {
        return false;
    }

    switch (op->src[1]->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

static bool ggml_metal_op_flash_attn_ext_use_tensor(const ggml_tensor * op, bool has_tensor) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    if (!has_tensor || ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return false;
    }

    const int64_t ne01 = op->src[0]->ne[1];
    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne03 = op->src[0]->ne[3];

    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    const bool dk_dv_ok = (dk == 64  && dv == 64)  ||
                          (dk == 128 && dv == 128) ||
                          (dk == 192 && dv == 128) ||
                          (dk == 256 && dv == 256) ||
                          (dk == 512 && dv == 512) ||
                          (dk == 576 && dv == 512);

    if (!dk_dv_ok) {
        return false;
    }

    // large heads use fewer queries per threadgroup, so that the queries fit in threadgroup memory
    const int64_t nqptg = dk >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG;

    // few heads and small batches do not fill the GPU - the half8x8 kernel is faster there
    // TODO: tune per device
    if (((ne01 + nqptg - 1)/nqptg)*ne02*ne03*dk < 8192) {
        return false;
    }

    if (op->src[1]->type != GGML_TYPE_F16 && op->src[1]->type != GGML_TYPE_BF16 && !ggml_metal_op_flash_attn_ext_use_kv_f16(op)) {
        return false;
    }

    // with kv_rows, the attention runs over the compacted row lists (padded to 256), not over the cache
    const int64_t ne11_attn = op->src[5] ? op->src[5]->ne[0] : op->src[1]->ne[1];

    return ne11_attn % OP_FLASH_ATTN_EXT_TENSOR_NCPSG == 0;
}

// returns the n_kv_max hint if the sparse path is available for this op, or 0 otherwise
// the mask (src[3]) remains the single source of truth: finite entries are the valid KV positions,
// n_kv_max is only an upper bound on their number per mask row, used to size the index lists
static int ggml_metal_op_flash_attn_ext_n_kv_max_sparse(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    // K/V row lists are handled by the dense kernels, not by the sparse path
    if (op->src[5] != nullptr) {
        return 0;
    }

    int32_t n_kv_max = 0;
    memcpy(&n_kv_max, ((const int32_t *) op->op_params) + 4, sizeof(n_kv_max));

    if (n_kv_max <= 0) {
        return 0;
    }

    // the sparse indices are gathered from the mask
    if (!op->src[3]) {
        return 0;
    }

    // bound the size of the index lists
    if (n_kv_max > 4096) {
        return 0;
    }

    // vec kernel instantiations exist for these (type, dk, dv) combinations only
    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    const bool dk_dv_ok = (dk == 32  && dv == 32)  ||
                          (dk == 64  && dv == 64)  ||
                          (dk == 96  && dv == 96)  ||
                          (dk == 96  && dv == 64)  ||
                          (dk == 128 && dv == 128) ||
                          (dk == 128 && dv == 96)  ||
                          (dk == 192 && dv == 128) ||
                          (dk == 192 && dv == 192) ||
                          (dk == 256 && dv == 256) ||
                          (dk == 320 && dv == 256) ||
                          (dk == 512 && dv == 512) ||
                          (dk == 576 && dv == 512);

    if (!dk_dv_ok) {
        return 0;
    }

    switch (op->src[1]->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            break;
        default:
            return 0;
    }

    return n_kv_max;
}

// in some models (e.g. MLA-based), V is a view of K (the first ne20 elements of each K row);
// the dequantized V is then a view of the dequantized K and does not need its own dequant or scratch
// - ref: https://github.com/ggml-org/llama.cpp/pull/13435
static bool ggml_metal_op_flash_attn_ext_v_is_view_of_k(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * K = op->src[1];
    const ggml_tensor * V = op->src[2];

    return V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
}

// size of the F16 dequantized K tensor; the dequantized V tensor follows it in the same scratch buffer
static size_t ggml_metal_op_flash_attn_ext_kv_f16_k_size(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    return GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne10*ne11*ne12*ne13, 16);
}

size_t ggml_metal_op_flash_attn_ext_extra_pad(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;
    const bool use_kv_f16 = ggml_metal_op_flash_attn_ext_use_kv_f16(op);

    // when the KV is dequantized to F16, the pad kernel copies the tail chunk from the F16 scratch buffer
    // note: when V is a view of K, the dequantized V is read from the dequantized K with K's row stride
    const bool v_is_view_of_k = use_kv_f16 && ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);
    uint64_t nb11_pad = nb11;
    uint64_t nb21_pad = nb21;

    if (use_kv_f16) {
        nb11_pad = sizeof(ggml_fp16_t)*ne10;
        nb21_pad = sizeof(ggml_fp16_t)*(v_is_view_of_k ? ne10 : ne20);
    }

    // note: the non-vec kernel requires more extra memory, so always reserve for it
    GGML_ASSERT(OP_FLASH_ATTN_EXT_NCPSG >= OP_FLASH_ATTN_EXT_VEC_NCPSG);

    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
    if (false) {
        // note: always reserve the padding space to avoid graph reallocations
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_VEC_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_VEC_NCPSG*(
                nb11_pad*ne12*ne13 +
                nb21_pad*ne22*ne23 +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    } else {
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_NCPSG*(
                nb11_pad*ne12*ne13 +
                nb21_pad*ne22*ne23 +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_blk(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;

    if (!has_mask) {
        return res;
    }

    const bool is_vec = ggml_metal_op_flash_attn_ext_use_vec(op);

    // this optimization is not useful for the vector kernels
    // note: always reserve the blk buffer to avoid graph reallocations
    //if (is_vec) {
    //    return res;
    //}

    const int nqptg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NQPSG : OP_FLASH_ATTN_EXT_NQPSG;
    const int ncpsg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NCPSG : OP_FLASH_ATTN_EXT_NCPSG;

    const int64_t ne1 = (ne01 + nqptg - 1)/nqptg;
    const int64_t ne0 = (ne30 + ncpsg - 1)/ncpsg;

    res += GGML_PAD(ggml_type_size(GGML_TYPE_I8)*ne0*ne1*ne32*ne33, 32);

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_tmp(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    // note: always reserve the temp buffer to avoid graph reallocations
    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
    if (true) {
        const int64_t nwg = 32;
        const int64_t ne01_max = std::min(ne01, 32);

        // temp buffer for writing the results from each workgroup
        // - ne20: the size of the Value head
        // -  + 2: the S and M values for each intermediate result
        res += ggml_type_size(GGML_TYPE_F32)*(ne01_max*ne02*ne03*nwg*(ne20 + 2));
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_kv_f16(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    // With packed Q8, reserve full planes only for a dispatch that converts
    // them. Ordinary short batches and sparse attention read Q8 directly.
    if(op->src[1]->type==GGML_TYPE_Q8_0 && op->src[2]->type==GGML_TYPE_Q8_0){
        const bool gather_rows=op->src[5] && !ggml_metal_op_flash_attn_ext_use_vec(op);
        const bool convert=ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op)==0 &&
                           (gather_rows || ggml_metal_op_flash_attn_ext_use_kv_f16(op));
        if(!convert)return 0;
    }

    // note: always reserve the temp buffer to avoid graph reallocations
    //if (!ggml_metal_op_flash_attn_ext_use_kv_f16(op)) {
    //    return 0;
    //}

    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);

    const size_t k_size = ggml_metal_op_flash_attn_ext_kv_f16_k_size(op);

    // when V is a view of K, the dequantized V is a view of the dequantized K
    const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);
    if (v_is_view_of_k) {
        return k_size;
    }

    const size_t v_size = GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne20*ne21*ne22*ne23, 16);

    return k_size + v_size;
}

// Archived attention builds its chronological row lists while gathering KV.
static const ggml_tensor *phone_history_row_storage(const ggml_tensor *mask){
    for(auto *view=mask;view && view->view_src;view=view->src[0]){
        if(view->op==GGML_OP_CUSTOM){
            const auto tag=view->op_params[GGML_MAX_OP_PARAMS/4-1];
            if(tag==0x51414852 || tag==0x51483655)return view;
        }
        if(view->op!=GGML_OP_VIEW && view->op!=GGML_OP_RESHAPE && view->op!=GGML_OP_PERMUTE && view->op!=GGML_OP_TRANSPOSE)break;
    }
    return mask?mask->view_src:nullptr;
}
static bool phone_history_has_rows(const ggml_tensor *op,int stride){
    const auto *mask=op->src[3],*storage=phone_history_row_storage(mask);
    return stride>0 && storage && storage->op==GGML_OP_CUSTOM &&
        (storage->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51414852 || storage->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51483655) &&
        storage->op_params[10]==stride && mask->type==GGML_TYPE_F16 &&
        mask->nb[1]==sizeof(ggml_fp16_t)*mask->ne[0] && mask->ne[2]==1 && mask->ne[3]==1;
}
// size of the sparse index lists: one list of KV indices per mask row,
// padded with -1 up to a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG
size_t ggml_metal_op_flash_attn_ext_extra_idx(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);

    const int n_kv_max = ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op);

    if (n_kv_max <= 0) {
        return 0;
    }

    const int n_kv_max_padded = GGML_PAD(n_kv_max, OP_FLASH_ATTN_EXT_VEC_NCPSG);

    if(phone_history_has_rows(op,n_kv_max_padded))return 0;
    return GGML_PAD(sizeof(int32_t)*(size_t) n_kv_max_padded*ne31*ne32*ne33, 16);
}

// size of the contiguous F16 buffers holding the K/V rows referenced by the kv_rows lists
// the attention over these buffers is a standard dense op (no per-tile gather in the main kernel)
size_t ggml_metal_op_flash_attn_ext_extra_rows(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * kv_rows = op->src[5];

    if (!kv_rows) {
        return 0;
    }

    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);

    const int64_t n_rows   = kv_rows->ne[0];
    const int64_t n_slices = kv_rows->ne[1];

    // note: when V is a view of K, the gathered V is read from the gathered K, so only K is gathered
    const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

    const size_t k_size = GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne10*n_rows*ne12*n_slices, 16);
    const size_t v_size = v_is_view_of_k ? 0 : GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne20*n_rows*ne22*n_slices, 16);

    return k_size + v_size;
}

int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS( int32_t, nb,  op,         nb);

    GGML_ASSERT(ne00 % 4 == 0);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == op->src[2]->type);

    //GGML_ASSERT(ggml_are_same_shape (src1, src2));
    GGML_ASSERT(ne11 == ne21);
    GGML_ASSERT(ne12 == ne22);

    GGML_ASSERT(!op->src[3] || op->src[3]->type == GGML_TYPE_F16);
    GGML_ASSERT(!op->src[3] || op->src[3]->ne[1] >= op->src[0]->ne[1] &&
            "the Flash-Attention Metal kernel requires the mask to be at least n_queries big");

    // K/V row lists (ggml_flash_attn_ext_rows): src[5] holds one list of cache rows per q slice
    // the attention loops then run over the mask columns and read K/V rows through the lists
    const ggml_tensor * kv_rows = op->src[5];
    const bool has_rows = kv_rows != nullptr;

    GGML_ASSERT(!has_rows || (kv_rows->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_rows)));
    GGML_ASSERT(!has_rows || (kv_rows->ne[1] == ne03 && kv_rows->ne[2] == 1 && kv_rows->ne[3] == 1));
    GGML_ASSERT(!has_rows || op->src[3]);

    // the loop bound over the mask columns / K/V row lists
    const int64_t ne11_attn = has_rows ? kv_rows->ne[0] : ne11;

    // the row lists are padded by the KV cache to a multiple of 256, so the pad path never triggers
    GGML_ASSERT(!has_rows || ne11_attn % OP_FLASH_ATTN_EXT_NCPSG == 0);
    GGML_ASSERT(!has_rows || ne11_attn % OP_FLASH_ATTN_EXT_VEC_NCPSG == 0);

    float scale;
    float max_bias;
    float logit_softcap;

    memcpy(&scale,         ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias,      ((const int32_t *) op->op_params) + 1, sizeof(max_bias));
    memcpy(&logit_softcap, ((const int32_t *) op->op_params) + 2, sizeof(logit_softcap));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const bool has_mask  = op->src[3] != NULL;
    const bool has_sinks = op->src[4] != NULL;

    GGML_ASSERT(!has_rows || has_mask);
    const bool has_bias  = max_bias != 0.0f;
    const bool has_scap  = logit_softcap != 0.0f;

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    GGML_ASSERT(ne01 < 65536);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_src3 = has_mask  ? ggml_metal_get_buffer_id(op->src[3]) : bid_src0;
    ggml_metal_buffer_id bid_src4 = has_sinks ? ggml_metal_get_buffer_id(op->src[4]) : bid_src0;

    ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_pad = bid_dst;
    bid_pad.offs += ggml_nbytes(op);

    ggml_metal_buffer_id bid_blk = bid_pad;
    bid_blk.offs += ggml_metal_op_flash_attn_ext_extra_pad(op);

    ggml_metal_buffer_id bid_tmp = bid_blk;
    bid_tmp.offs += ggml_metal_op_flash_attn_ext_extra_blk(op);

    ggml_metal_buffer_id bid_kv_f16 = bid_tmp;
    bid_kv_f16.offs += ggml_metal_op_flash_attn_ext_extra_tmp(op);

    // sparse path: gather the finite mask entries into index lists and run the vec kernels over them
    const int n_kv_max_sparse = ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op);
    const bool use_sparse = n_kv_max_sparse > 0;
    const ggml_tensor *archive_rows=op->src[3]?phone_history_row_storage(op->src[3]):nullptr;
    const bool visible_row_list=archive_rows && archive_rows->op==GGML_OP_CUSTOM &&
        archive_rows->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51414852 && archive_rows->op_params[12]==3;
    if(visible_row_list)GGML_ASSERT(use_sparse && op->src[3]->ne[1]==ne01 &&
        phone_history_has_rows(op,GGML_PAD(n_kv_max_sparse,OP_FLASH_ATTN_EXT_VEC_NCPSG)));
    const int n_kv_max_padded = use_sparse ? GGML_PAD(n_kv_max_sparse, OP_FLASH_ATTN_EXT_VEC_NCPSG) : 0;

    const bool use_vec = ggml_metal_op_flash_attn_ext_use_vec(op);

    // with kv_rows, the non-vec path gathers the referenced rows into a contiguous F16 buffer and
    // attends over it with the F16 kernel - quantized KV is first dequantized with the F16 pass
    const bool rows_gather = has_rows && !use_vec;

    // the vec kernels dequantize the KV inline; no need for the F16 dequant pass in the sparse path
    const bool dequant_kv = !use_sparse && (rows_gather ?
        ggml_is_quantized(op->src[1]->type) : ggml_metal_op_flash_attn_ext_use_kv_f16(op));

    const bool use_kv_f16 = !use_sparse && (rows_gather ? true : dequant_kv);

    ggml_metal_buffer_id bid_idx = bid_kv_f16;
    bid_idx.offs += ggml_metal_op_flash_attn_ext_extra_kv_f16(op);

    // contiguous K/V buffers holding the rows referenced by the kv_rows lists
    ggml_metal_buffer_id bid_rows = bid_idx;
    bid_rows.offs += ggml_metal_op_flash_attn_ext_extra_idx(op);

    ggml_metal_buffer_id bid_k = bid_src1;
    ggml_metal_buffer_id bid_v = bid_src2;

    uint64_t nb10_attn = nb10;
    uint64_t nb11_attn = nb11;
    uint64_t nb12_attn = nb12;
    uint64_t nb13_attn = nb13;
    uint64_t nb20_attn = nb20;
    uint64_t nb21_attn = nb21;
    uint64_t nb22_attn = nb22;
    uint64_t nb23_attn = nb23;

    if (dequant_kv) {
        assert(ggml_metal_op_flash_attn_ext_extra_kv_f16(op) != 0);

        const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

        const int64_t nblocks1_64 = (ne10/ggml_blck_size(op->src[1]->type))*(int64_t) ne11*ne12*ne13;
        GGML_ASSERT(nblocks1_64 <= INT32_MAX);
        const int32_t nblocks1 = nblocks1_64;

        ggml_metal_buffer_id bid_v_f16 = bid_kv_f16;
        bid_v_f16.offs += ggml_metal_op_flash_attn_ext_kv_f16_k_size(op);

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_kv_f16(lib, op);
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 256);

        // K
        ggml_metal_kargs_flash_attn_ext_kv_f16 args_k = {
            /*.ne0    =*/ ne10,
            /*.ne1    =*/ ne11,
            /*.ne2    =*/ ne12,
            /*.ne3    =*/ ne13,
            /*.nb0    =*/ nb10,
            /*.nb1    =*/ nb11,
            /*.nb2    =*/ nb12,
            /*.nb3    =*/ nb13,
            /*.nblocks =*/ nblocks1,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args_k, sizeof(args_k), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src1,        1);
        ggml_metal_encoder_set_buffer  (enc, bid_kv_f16, 2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (nblocks1 + nth - 1)/nth, 1, 1, nth, 1, 1);

        // V (skip when V is a view of K: the dequantized V is a view of the dequantized K)
        if (!v_is_view_of_k) {
            const int64_t nblocks2_64 = (ne20/ggml_blck_size(op->src[2]->type))*(int64_t) ne21*ne22*ne23;
            GGML_ASSERT(nblocks2_64 <= INT32_MAX);
            const int32_t nblocks2 = nblocks2_64;

            ggml_metal_kargs_flash_attn_ext_kv_f16 args_v = {
                /*.ne0    =*/ ne20,
                /*.ne1    =*/ ne21,
                /*.ne2    =*/ ne22,
                /*.ne3    =*/ ne23,
                /*.nb0    =*/ nb20,
                /*.nb1    =*/ nb21,
                /*.nb2    =*/ nb22,
                /*.nb3    =*/ nb23,
                /*.nblocks =*/ nblocks2,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args_v, sizeof(args_v), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2,        1);
            ggml_metal_encoder_set_buffer  (enc, bid_v_f16,       2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (nblocks2 + nth - 1)/nth, 1, 1, nth, 1, 1);
        }

        // the pad and attention kernels read the dequantized KV
        ggml_metal_op_concurrency_reset(ctx);

        bid_k = bid_kv_f16;
        bid_v = v_is_view_of_k ? bid_k : bid_v_f16;

        // contiguous F16 layout of the dequantized K
        nb10_attn = sizeof(ggml_fp16_t);
        nb11_attn = nb10_attn*ne10;
        nb12_attn = nb11_attn*ne11;
        nb13_attn = nb12_attn*ne12;

        // if V is a view of K, the dequantized V is read from the dequantized K with K's strides
        if (v_is_view_of_k) {
            nb20_attn = nb10_attn;
            nb21_attn = nb11_attn;
            nb22_attn = nb12_attn;
            nb23_attn = nb13_attn;
        } else {
            // contiguous F16 layout of the dequantized V
            nb20_attn = sizeof(ggml_fp16_t);
            nb21_attn = nb20_attn*ne20;
            nb22_attn = nb21_attn*ne21;
            nb23_attn = nb22_attn*ne22;
        }
    }

    // with kv_rows, gather the cache rows referenced by the lists into contiguous F16 buffers
    // the attention then runs as a standard dense op over the gathered rows (tensor or half8x8 kernel)
    if (rows_gather) {
        assert(ggml_metal_op_flash_attn_ext_extra_rows(op) != 0);

        const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

        GGML_ASSERT(ne20 % 4 == 0);

        const size_t k_size = GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne10*ne11_attn*ne12*ne03, 16);

        ggml_metal_kargs_flash_attn_ext_rows args0 = {
            /*.ne11    =*/ (int32_t) ne11_attn,
            /*.ne_12_2 =*/ ne12,
            /*.ne10    =*/ ne10,
            /*.ne20    =*/ v_is_view_of_k ? 0 : ne20, // the gathered V is a view of the gathered K
            /*.v_off   =*/ k_size,
            /*.nb11    =*/ nb11_attn,
            /*.nb12    =*/ nb12_attn,
            /*.nb21    =*/ nb21_attn,
            /*.nb22    =*/ nb22_attn,
        };

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_rows(lib, op);
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 64);

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_k, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_v, 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(kv_rows), 3);
        ggml_metal_encoder_set_buffer  (enc, bid_rows, 4);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne11_attn, ne03, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        // contiguous F16 layout of the gathered rows: [DK, n_rows, n_head_kv, n_streams]
        bid_k = bid_rows;

        nb10_attn = sizeof(ggml_fp16_t);
        nb11_attn = nb10_attn*ne10;
        nb12_attn = nb11_attn*ne11_attn;
        nb13_attn = nb12_attn*ne12;

        // if V is a view of K, the gathered V is read from the gathered K with K's strides
        if (v_is_view_of_k) {
            bid_v = bid_k;

            nb20_attn = nb10_attn;
            nb21_attn = nb11_attn;
            nb22_attn = nb12_attn;
            nb23_attn = nb13_attn;
        } else {
            bid_v = bid_rows;
            bid_v.offs += k_size;

            nb20_attn = sizeof(ggml_fp16_t);
            nb21_attn = nb20_attn*ne20;
            nb22_attn = nb21_attn*ne11_attn;
            nb23_attn = nb22_attn*ne22;
        }
    }

    if (!use_sparse && ggml_metal_op_flash_attn_ext_use_tensor(op, props_dev->has_tensor)) {
        // tensor API kernel
        const int nqptg = ne00 >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_TENSOR_NCPSG; // cache values per threadgroup
        const int nsg   = OP_FLASH_ATTN_EXT_TENSOR_NSG;

        if (has_mask) {
            assert(ggml_metal_op_flash_attn_ext_extra_blk(op) != 0);

            ggml_metal_kargs_flash_attn_ext_blk args0 = {
                /*.ne01 =*/ ne01,
                /*.ne30 =*/ ne30,
                /*.ne31 =*/ ne31,
                /*.ne32 =*/ ne32,
                /*.ne33 =*/ ne33,
                /*.nb31 =*/ nb31,
                /*.nb32 =*/ nb32,
                /*.nb33 =*/ nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, nqptg, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);

            const int32_t nblk1 = ((ne01 + nqptg - 1)/nqptg);
            const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

            ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);
        }

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13, // the gathered K/V holds one copy per stream
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
        };

        // shared memory layout: queries (16-bit), scores (float), probabilities (16-bit), row scale (float), rescale flag (int)
        const size_t smem = GGML_PAD(nqptg*ne00*sizeof(ggml_fp16_t) + nqptg*ncpsg*(sizeof(float) + sizeof(ggml_fp16_t)) + nqptg*sizeof(float) + sizeof(int32_t), 16);

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_tensor(lib, op, has_mask, has_sinks, has_bias, has_scap);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  7);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02, ne03, 32, nsg, 1);
    } else if (!use_sparse && !ggml_metal_op_flash_attn_ext_use_vec(op)) {
        // half8x8 kernel
        const int nqptg = OP_FLASH_ATTN_EXT_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_NCPSG; // cache values per simdgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg  % 8  == 0);
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = ne11_attn % ncpsg != 0;

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/ne11,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/ne13,
                /*.nb11    =*/nb11_attn,
                /*.nb12    =*/nb12_attn,
                /*.nb13    =*/nb13_attn,
                /*.nb21    =*/nb21_attn,
                /*.nb22    =*/nb22_attn,
                /*.nb23    =*/nb23_attn,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_k,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_v,    2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max(ne13, ne33), 32, 1, 1);

            need_sync = true;
        }

        if (has_mask) {
            assert(ggml_metal_op_flash_attn_ext_extra_blk(op) != 0);

            ggml_metal_kargs_flash_attn_ext_blk args0 = {
                /*.ne01 =*/ ne01,
                /*.ne30 =*/ ne30,
                /*.ne31 =*/ ne31,
                /*.ne32 =*/ ne32,
                /*.ne33 =*/ ne33,
                /*.nb31 =*/ nb31,
                /*.nb32 =*/ nb32,
                /*.nb33 =*/ nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, nqptg, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);

            const int32_t nblk1 = ((ne01 + nqptg - 1)/nqptg);
            const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

            ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        const int is_q = !use_kv_f16 && ggml_is_quantized(op->src[1]->type) ? 1 : 0;

        // shared memory layout (halfs unless noted):
        //   queries/attn/result: Q*(DK + 2*PAD2(DV,64) + 4*C)
        //   quantized KV scratch: 16*32*NSG (only when is_q)
        const int64_t dv_pad = GGML_PAD(ne20, 64);

        auto fa_smem = [&](int32_t nsg) -> size_t {
            const size_t smem_half = nqptg*(ne00 + 2*dv_pad + 4*ncpsg) + is_q*(16*32*nsg);
            return GGML_PAD(smem_half*sizeof(ggml_fp16_t), 16);
        };

        // simdgroups per threadgroup (a.k.a. warps)
        int32_t nsg = ne00 >= 512 ? 8 : 4;

        const size_t smem = fa_smem(nsg);

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13, // the gathered K/V holds one copy per stream
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
        };

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, nsg, use_kv_f16, ns10, ns20);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_pad,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  8);

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02, ne03, 32, nsg, 1);
    } else {
        // half4x4 kernel
        // sparse: the index lists are per query row, so a threadgroup can share KV with Q == 1 only
        auto cfg = use_sparse
                ? ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20)
                : ggml_metal_tuning::fa_vec_pick(
                          props_dev->gpu_family,
                          (int) op->src[1]->type,
                          (int) ne00, (int) ne20,   // dk, dv (ne00 == dk for FA)
                          ne11, ne01);

        int nqptg = cfg.Q; // queries per threadgroup

        const int ncpsg = OP_FLASH_ATTN_EXT_VEC_NCPSG; // cache values per simdgroup !! sync with kernel template arguments !!
        const int nhptg = 1;                           // heads per threadgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg == 1 || nqptg == 2 || nqptg == 4);  // only instantiated Q values
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = !use_sparse && ne11_attn % ncpsg != 0;

        if(use_sparse && phone_history_has_rows(op,n_kv_max_padded)){
            bid_idx=bid_src3;
            bid_idx.offs+=op->src[3]->nb[1]*op->src[3]->ne[1];
            if(phone_history_row_storage(op->src[3])->op_params[13]){
                if(op->src[3]->ne[1]==4){
                    static bool logged=false;if(!logged){logged=true;puts("archive_stable_prefill_rows=4");}
                }else{
                    static bool logged=false;if(!logged){logged=true;puts("archive_stable_decode_rows=1");}
                }
            }
            static bool seen=false;if(!seen){seen=true;puts("history_native_sparse_rows=1");}
        }else if (use_sparse) {
            assert(ggml_metal_op_flash_attn_ext_extra_idx(op) != 0);

            GGML_ASSERT(ne30 == ne11);

            ggml_metal_kargs_flash_attn_ext_vec_idx args0 = {
                /*.ne30              =*/ ne30,
                /*.ne31              =*/ ne31,
                /*.ne32              =*/ ne32,
                /*.ne33              =*/ ne33,
                /*.nb31              =*/ nb31,
                /*.nb32              =*/ nb32,
                /*.nb33              =*/ nb33,
                /*.n_kv_max          =*/ n_kv_max_sparse,
                /*.n_kv_max_padded   =*/ n_kv_max_padded,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_idx(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_idx,  2);

            int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 256);
            nth = std::max(32, (nth/32)*32);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne31, ne32, ne33, nth, 1, 1);

            need_sync = true;
        }

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/ne11,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/ne13,
                /*.nb11    =*/nb11_attn,
                /*.nb12    =*/nb12_attn,
                /*.nb13    =*/nb13_attn,
                /*.nb21    =*/nb21_attn,
                /*.nb22    =*/nb22_attn,
                /*.nb23    =*/nb23_attn,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_k,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_v,    2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max(ne13, ne33), 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // note: for simplicity assume the K is larger or equal than V
        GGML_ASSERT(ne10 >= ne20);

        // shared memory layout (halfs unless noted):
        //   queries:      Q*NSG*PAD2(ne00, 128)
        //   attn + mask:  NSG*4*Q*C
        //   results:      2*NSG*Q*PAD2(ne20, 128)
        //   sparse idx:   NSG*C ints (when use_sparse, or when gathering K/V rows)
        const int64_t dk_pad = GGML_PAD(ne00, 128);
        const int64_t dv_pad = GGML_PAD(ne20, 128);

        auto fa_vec_smem = [&](int64_t nsg, int32_t nqptg) -> size_t {
            const size_t smem_half = (size_t) (dk_pad + 4*ncpsg + 2*dv_pad)*nqptg*nsg;
            return GGML_PAD(smem_half*sizeof(ggml_fp16_t) + ((use_sparse || has_rows) ? (size_t) nsg*ncpsg*sizeof(int) : 0), 16);
        };

        int64_t nsg = 1;

        // workgroups
        // each workgroup handles nsg*nkpsg cache values
        int32_t nwg = 1;
        if (use_sparse) {
            if (ne01 > 32) {
                // large sparse batch
                nwg = 1;
                nsg = 1;
                if (n_kv_max_padded == 640) {
                    nsg = 4; // 640 % (4*32) == 0
                } else {
                    while (2*nwg*nsg*ncpsg < n_kv_max_padded && nsg < 4) {
                        nsg *= 2;
                    }
                }
            } else {
                // small sparse batch
                nwg = 32;
                nsg = 1;
                while (2*nwg*nsg*ncpsg < n_kv_max_padded && nsg < 4) {
                    nsg *= 2;
                }
            }
        } else {
            nwg = 32;
            nsg = 1;
            while (2*nwg*nsg*ncpsg < ne11_attn && nsg < 4) {
                nsg *= 2;
            }
        }

        // fall back to baseline (Q=1) if the tuned config exceeds threadgroup memory
        if (fa_vec_smem(nsg, nqptg) > props_dev->max_theadgroup_memory_size) {
            cfg   = ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20);
            nqptg = cfg.Q;  // = 1
        }

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext_vec args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ use_sparse ? n_kv_max_padded : (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ ne13,
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.n_kv_max_padded =*/ n_kv_max_padded,
            /*.visible_row_list =*/ visible_row_list,
        };

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_vec(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, use_sparse, has_rows, nqptg, cfg.NE, nsg, nwg, use_kv_f16, ns10, ns20);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, use_sparse ? bid_idx : (has_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_src0), 8);

        const size_t smem = fa_vec_smem(nsg, nqptg);

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        if (nwg == 1) {
            // using 1 workgroup -> write the result directly into dst
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_dst, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);
        } else {
            // sanity checks
            assert(ggml_metal_op_flash_attn_ext_extra_tmp(op) != 0);

            GGML_ASSERT(ne01*ne02*ne03 == ne1*ne2*ne3);
            GGML_ASSERT((uint64_t)ne1*ne2*ne3 <= (1u << 31));

            // write the results from each workgroup into a temp buffer
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_tmp, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);

            // sync the 2 kernels
            ggml_metal_op_concurrency_reset(ctx);

            // reduce the results from the workgroups
            {
                const int32_t nrows = ne1*ne2*ne3;

                ggml_metal_kargs_flash_attn_ext_vec_reduce args0 = {
                    nrows,
                };

                auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(lib, op, ne20, nwg);

                ggml_metal_encoder_set_pipeline(enc, pipeline0);
                ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

                ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, 32*nwg, 1, 1);
            }
        }
    }

    return 1;
}

int ggml_metal_op_bin(ggml_metal_op_t ctx, int idx) {
    int n_fuse = 1;
    const ggml_metal_fusion * fusion = nullptr;

    const bool use_fusion = ctx->use_fusion();

    if (use_fusion) {
        int n = 1;
        fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        n_fuse = n;

        // snake activation autofuse: mul -> sin -> sqr -> mul -> add
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SNAKE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_snake_fused(ctx, idx);
        }

        // MoE output reduction: experts * weights -> weighted sum
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MOE_REDUCE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_moe_reduce(ctx, idx);
        }
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.offs =*/ 0,
        /*.o1   =*/ { bid_src1.offs },
    };

    // c[0] = add(a,    b[0])
    // c[1] = add(c[0], b[1])
    // c[2] = add(c[1], b[2])
    // ...
    if (use_fusion && fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_ADD_CHAIN) {
        // the offsets of the fused addends are relative to the start of the src1 buffer
        for (int i = 1; i < n_fuse; i++) {
            args.o1[i] = ggml_metal_get_buffer_id(ctx->node(idx + i)->src[1]).offs;
        }

        ctx->count_fusions(fusion);

        if (debug_fusion > 1) {
            GGML_LOG_DEBUG("%s: fuse: ADD x %d\n", __func__, n_fuse);
        }
    }

    // the offsets of src1 and all fused buffers are relative to the start of the src1 buffer
    bid_src1.offs = 0;

    struct ggml_metal_pipeline_with_params pipeline;

    pipeline = ggml_metal_library_get_pipeline_bin(lib, op, n_fuse);

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne10 = ne10/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

    if (pipeline.cnt) {
        const int nth = MIN(256, args.ne0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (args.ne0 + nth - 1)/nth, ggml_nrows(op), 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        int nth = 1;

        while (2*nth < args.ne0 && nth < nth_max) {
            nth *= 2;
        }

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return n_fuse;
}

int ggml_metal_op_silu_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_silu_back(lib, op);

    const int64_t ne = ggml_nelements(op);

    ggml_metal_kargs_silu_back args = {
        /*.ne =*/ ne,
    };

    int arg_idx{0};

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), arg_idx++);

    const int nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne);
    const int64_t n = (ne + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_l2_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_kargs_l2_norm args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.eps   =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_l2_norm(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_group_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t ngrp = ((const int32_t *) op->op_params)[0];

    float eps;
    memcpy(&eps, op->op_params + 1, sizeof(float));

    ggml_metal_kargs_group_norm args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.ngrp =*/ ngrp,
        /*.eps  =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_group_norm(lib, op);

    int nth = 32; // SIMD width
    //while (nth < ne00/4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
    //    nth *= 2;
    //}

    //nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    //nth = std::min(nth, ne00/4);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ngrp, 1, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion();

    const int debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_norm args = {
        /*.ne00   =*/ ne00,
        /*.ne00_t =*/ ne00 % 4 == 0 ? ne00/4 : ne00,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.eps    =*/ eps,
        /*.nef1   =*/ { ne01 },
        /*.nef2   =*/ { ne02 },
        /*.nef3   =*/ { ne03 },
        /*.nbf1   =*/ { nb01 },
        /*.nbf2   =*/ { nb02 },
        /*.nbf3   =*/ { nb03 },
        /*.scale =*/ 1.0f,
    };

    int n_fuse = 1;
    bool fused_norm_scale = false;

    ggml_metal_buffer_id bid_fuse[2] = { bid_src0, bid_src0 };

    // d[0] = norm(a)
    // d[1] = mul(d[0], b) or scale(d[0])
    // d[2] = add(d[1], c)
    if (use_fusion) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);

        if (fusion && (ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL || ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL_ADD)) {
            n_fuse = n;

            ctx->count_fusions(fusion);

            for (int i = 1; i < n_fuse; i++) {
                const ggml_tensor * fn = ctx->node(idx + i);
                const ggml_tensor * fs = fn->src[0] == ctx->node(idx + i - 1) ? fn->src[1] : fn->src[0];

                bid_fuse[i - 1] = ggml_metal_get_buffer_id(fs);

                args.nef1[i] = fs->ne[1];
                args.nef2[i] = fs->ne[2];
                args.nef3[i] = fs->ne[3];

                args.nbf1[i] = fs->nb[1];
                args.nbf2[i] = fs->nb[2];
                args.nbf3[i] = fs->nb[3];
            }

            if (debug_fusion > 1) {
                if (n_fuse == 2) {
                    GGML_LOG_DEBUG("%s: fuse: %s + MUL\n", __func__, ggml_op_name(op->op));
                }
                if (n_fuse == 3) {
                    GGML_LOG_DEBUG("%s: fuse: %s + MUL + ADD\n", __func__, ggml_op_name(op->op));
                }
            }
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_SCALE) {
            n_fuse = n;
            fused_norm_scale = true;

            ctx->count_fusions(fusion);

            const ggml_tensor * scale_node = ctx->node(idx + 1);
            args.scale = ggml_get_op_params_f32(scale_node, 0);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: %s + SCALE\n", __func__, ggml_op_name(op->op));
            }
        }
    }

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    auto pipeline = fused_norm_scale ?
        ggml_metal_library_get_pipeline_norm_scale(lib, op) :
        ggml_metal_library_get_pipeline_norm(lib, op, n_fuse);

    int nth = 32; // SIMD width

    while (nth < args.ne00_t && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (args.ne00_t + 31)/32*32);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0,    1);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[0], 2);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[1], 3);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,     4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return n_fuse;
}

int ggml_metal_op_rope(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // make sure we have one or more position id(ne10) per token(ne02)
    GGML_ASSERT(ne10 % ne02 == 0);
    GGML_ASSERT(ne10 >= ne02);

    const int nth = std::min(1024, ne00);

    const int n_past     = ((const int32_t *) op->op_params)[0];
    const int n_dims     = ((const int32_t *) op->op_params)[1];
  //const int mode       = ((const int32_t *) op->op_params)[2];
    // skip 3, n_ctx, used in GLM RoPE, unimplemented in metal
    const int n_ctx_orig = ((const int32_t *) op->op_params)[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (const int32_t *) op->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) op->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) op->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) op->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) op->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) op->op_params + 10, sizeof(float));

    // mrope
    const int sect_0 = ((const int32_t *) op->op_params)[11];
    const int sect_1 = ((const int32_t *) op->op_params)[12];
    const int sect_2 = ((const int32_t *) op->op_params)[13];
    const int sect_3 = ((const int32_t *) op->op_params)[14];

    const int n_offs = ((const int32_t *) op->op_params)[15];

    // when dst aliases src0, the channels outside the rotated window already hold the correct data
    const bool inplace = op->data == op->src[0]->data;

    ggml_metal_kargs_rope args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.ne03        =*/ ne03,
        /*.nb00        =*/ nb00,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne0         =*/ ne0,
        /*.ne1         =*/ ne1,
        /*.ne2         =*/ ne2,
        /*.ne3         =*/ ne3,
        /*.nb0         =*/ nb0,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.n_past      =*/ n_past,
        /*.n_dims      =*/ n_dims,
        /*.n_offs      =*/ n_offs,
        /*.n_ctx_orig  =*/ n_ctx_orig,
        /*.freq_base   =*/ freq_base,
        /*.freq_scale  =*/ freq_scale,
        /*.ext_factor  =*/ ext_factor,
        /*.attn_factor =*/ attn_factor,
        /*.beta_fast   =*/ beta_fast,
        /*.beta_slow   =*/ beta_slow,
        /* sect_0      =*/ sect_0,
        /* sect_1      =*/ sect_1,
        /* sect_2      =*/ sect_2,
        /* sect_3      =*/ sect_3,
        /* src2        =*/ op->src[2] != nullptr,
        /* inplace     =*/ inplace,
    };

    auto pipeline = ggml_metal_library_get_pipeline_rope(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_im2col(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];
    const int32_t p1 = ((const int32_t *)(op->op_params))[3];
    const int32_t d0 = ((const int32_t *)(op->op_params))[4];
    const int32_t d1 = ((const int32_t *)(op->op_params))[5];

    const bool is_2D = ((const int32_t *)(op->op_params))[6] == 1;

    const int32_t N  = op->src[1]->ne[is_2D ? 3 : 2];
    const int32_t IC = op->src[1]->ne[is_2D ? 2 : 1];
    const int32_t IH = is_2D ? op->src[1]->ne[1] : 1;
    const int32_t IW =         op->src[1]->ne[0];

    const int32_t KH = is_2D ? op->src[0]->ne[1] : 1;
    const int32_t KW =         op->src[0]->ne[0];

    const int32_t OH = is_2D ? op->ne[2] : 1;
    const int32_t OW =         op->ne[1];

    const int32_t CHW = IC * KH * KW;

    const uint64_t ofs0 = op->src[1]->nb[is_2D ? 3 : 2] / 4;
    const uint64_t ofs1 = op->src[1]->nb[is_2D ? 2 : 1] / 4;

    ggml_metal_kargs_im2col args = {
        /*.ofs0 =*/ ofs0,
        /*.ofs1 =*/ ofs1,
        /*.IW   =*/ IW,
        /*.IH   =*/ IH,
        /*.CHW  =*/ CHW,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
        /*.N    =*/ N,
        /*.KH   =*/ KH,
        /*.KW   =*/ KW,
        /*.KHW  =*/ KH * KW,
    };

    auto pipeline = ggml_metal_library_get_pipeline_im2col(lib, op);

    if (KH*KW <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        const uint64_t ntptg0 = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)/(KH*KW), N);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, IC, OH, OW, ntptg0, KH, KW);
    } else {
        const uint64_t n_threads = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), N);
        const int64_t  quotient  = N / n_threads + (N % n_threads > 0 ? 1 : 0);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, quotient * CHW, OH, OW, n_threads, 1, 1);
    }

    return 1;
}

// number of reduction splits of the conv_2d matmul kernels
// A small output with a long reduction leaves the GPU idle, so the reduction is split until there are about 1M partial sums.
static int ggml_metal_op_conv_2d_nsplit(const ggml_tensor * op, int32_t * nk) {
    const int64_t K      = op->src[0]->ne[0]*op->src[0]->ne[1]*op->src[0]->ne[2];
    const int64_t nsteps = (K + 31)/32;
    const int64_t ne     = ggml_nelements(op);

    // at least 3 reduction steps of 32 per split, at most 32 splits
    const int64_t nsplit = std::max<int64_t>(1, std::min<int64_t>({ (1024*1024 + ne - 1)/ne, nsteps/3, 32 }));
    const int64_t steps  = (nsteps + nsplit - 1)/nsplit;

    if (nk) {
        *nk = (int32_t) (steps*32);
    }

    return (int) ((nsteps + steps - 1)/steps);
}

size_t ggml_metal_op_conv_2d_extra_tmp(const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_2D);

    const int nsplit = ggml_metal_op_conv_2d_nsplit(op, nullptr);

    // partial sums of the reduction splits
    return nsplit > 1 ? nsplit*ggml_nelements(op)*sizeof(float) : 0;
}

int ggml_metal_op_conv_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.IC   =*/ ne02,
        /*.OC   =*/ ne03,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
        /*.nk   =*/ 0,
    };

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    // the matmul kernels walk the patches with 32-bit byte offsets inside an image
    // larger images, possibly a strided view, take the generic kernel
    const uint64_t max_off = (ne12 - 1)*nb12 + (ne11 - 1)*nb11 + (ne10 - 1)*nb10 + sizeof(float);
    const bool     fits_32 = max_off <= UINT32_MAX;

    if (props_dev->has_simdgroup_mm && fits_32) {
        auto pipeline = ggml_metal_library_get_pipeline_conv_2d_mm(lib, op);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const int64_t NP = ne3*ne1*ne0;
        const int64_t OC = ne03;

        const int nsplit = ggml_metal_op_conv_2d_nsplit(op, &args.nk);

        ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
        ggml_metal_buffer_id bid_tmp = bid_dst;
        bid_tmp.offs += ggml_nbytes(op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, nsplit > 1 ? bid_tmp : bid_dst,       3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

        if (props_dev->has_tensor) {
            // per image: nr0 positions times nr1 channels per threadgroup
            const int64_t OHW = ne1*ne0;
            ggml_metal_encoder_dispatch_threadgroups(enc, (OC + nr1 - 1)/nr1, (OHW + nr0 - 1)/nr0, ne3*nsplit, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, (NP + nr1 - 1)/nr1, (OC + nr0 - 1)/nr0, nsplit, 32, nsg, 1);
        }

        if (nsplit > 1) {
            GGML_ASSERT(ggml_is_contiguous(op));

            // sync the 2 kernels
            ggml_metal_op_concurrency_reset(ctx);

            ggml_metal_kargs_conv_2d_reduce args0 = {
                /*.ne     =*/ (int32_t) ggml_nelements(op),
                /*.nsplit =*/ nsplit,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_conv_2d_mm_reduce(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (args0.ne + 255)/256, 1, 1, 256, 1, 1);
        }

        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d(lib, op);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const uint64_t n_out = ggml_nelements(op);

    uint64_t tg = (n_out + nth - 1)/nth;
    tg = std::max<uint64_t>(tg, 1);
    tg = std::min<uint64_t>(tg, (uint64_t) std::numeric_limits<int>::max());

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_2d_dw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d_dw args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.C    =*/ ne12,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne13,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
    };

    const bool use_tiled = (nb12 < nb10);

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d_dw(lib, op, use_tiled);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const int32_t OW = ne0;
    const int32_t OH = ne1;
    const int32_t C  = ne12;
    const int32_t N  = ne13;

    const int tg_x = use_tiled ? (C + nth - 1) / nth : (OW + nth - 1) / nth;
    const int tg_y = OH;
    const int tg_z = use_tiled ? OW * N : C * N;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg_x, tg_y, tg_z, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_3d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // 1. Extract standard dimensions and byte strides
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // 2. Extract hyperparams from op_params
    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t s2 = ((const int32_t *)(op->op_params))[2];
    const int32_t p0 = ((const int32_t *)(op->op_params))[3];
    const int32_t p1 = ((const int32_t *)(op->op_params))[4];
    const int32_t p2 = ((const int32_t *)(op->op_params))[5];
    const int32_t d0 = ((const int32_t *)(op->op_params))[6];
    const int32_t d1 = ((const int32_t *)(op->op_params))[7];
    const int32_t d2 = ((const int32_t *)(op->op_params))[8];
    const int32_t IC = ((const int32_t *)(op->op_params))[9];
    const int32_t N  = ((const int32_t *)(op->op_params))[10];
    const int32_t OC = ((const int32_t *)(op->op_params))[11];

    // 3. Build the parameter struct using the macro-generated variables
    ggml_metal_kargs_conv_3d args = {
        /*.IW =*/ (int32_t)op->src[1]->ne[0],
        /*.IH =*/ (int32_t)op->src[1]->ne[1],
        /*.ID =*/ (int32_t)op->src[1]->ne[2],
        /*.OW =*/ (int32_t)op->ne[0],
        /*.OH =*/ (int32_t)op->ne[1],
        /*.OD =*/ (int32_t)op->ne[2],
        /*.KW =*/ (int32_t)op->src[0]->ne[0],
        /*.KH =*/ (int32_t)op->src[0]->ne[1],
        /*.KD =*/ (int32_t)op->src[0]->ne[2],
        s0, s1, s2,
        p0, p1, p2,
        d0, d1, d2,
        IC, N, OC,
        nb00, nb01, nb02, nb03, // Weight strides
        nb10, nb11, nb12, nb13, // Input strides
        nb0,  nb1,  nb2,  nb3   // Output strides
    };

    // 4. Fetch the JIT pipeline
    auto pipeline = ggml_metal_library_get_pipeline_conv_3d(lib, op);

    // 5. Grid mapping
    int nth0 = 32; // Standard SIMD width for Apple Silicon
    int nth1 = 1;
    int nth2 = 1;

    int64_t spatial_volume = args.OW * args.OH * args.OD;

    int ntg0 = (spatial_volume + nth0 - 1) / nth0;
    int ntg1 = args.OC;
    int ntg2 = args.N;

    // 6. Bind and Dispatch via the ggml C wrapper
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg0, ntg1, ntg2, nth0, nth1, nth2);

    return 1;
}

int ggml_metal_op_conv_transpose_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[1];
    const int32_t IL = op->src[1]->ne[0];

    const int32_t K  = op->src[0]->ne[0];

    const int32_t OL = op->ne[0];
    const int32_t OC = op->ne[1];

    ggml_metal_kargs_conv_transpose_1d args = {
        /*.IC  =*/ IC,
        /*.IL  =*/ IL,
        /*.K   =*/ K,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_1d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, OL, OC, 1, 1, 1, 1);

    return 1;
}

int ggml_metal_op_col2im_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t OC = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];

    const int32_t K_OC  = (int32_t) op->src[0]->ne[0];
    const int32_t T_in  = (int32_t) op->src[0]->ne[1];
    const int32_t K     = K_OC / OC;
    const int32_t T_out = (int32_t) op->ne[0];

    ggml_metal_kargs_col2im_1d args = {
        /*.T_in  =*/ T_in,
        /*.T_out =*/ T_out,
        /*.OC    =*/ OC,
        /*.K     =*/ K,
        /*.K_OC  =*/ K_OC,
        /*.s0    =*/ s0,
        /*.p0    =*/ p0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_col2im_1d(lib, op);

    const int total = T_out * OC;
    const int nth   = 256;
    const int ntg   = (total + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// Dispatch the fused snake kernel from the matched mul -> sin -> sqr -> mul -> add chain.
// idx points at the leading mul. The caller has validated the chain.
int ggml_metal_op_snake_fused(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mul0 = ctx->node(idx + 0);
    const ggml_tensor * sqr  = ctx->node(idx + 2);
    const ggml_tensor * mul1 = ctx->node(idx + 3);
    ggml_tensor *       add  = ctx->node(idx + 4);

    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    const int T     = (int) x->ne[0];
    const int C     = (int) x->ne[1];
    const int total = T * C;

    // the encode loop pre-checked the leading mul only, check the rest of the chain
    for (int i = 1; i < 5; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);

            break;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_snake(lib, x->type);

    ggml_metal_kargs_snake args = {
        /*.T =*/ T,
        /*.C =*/ C,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),     1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),     2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(inv_b), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),   4);

    const int nth = 256;
    const int ntg = (total + nth - 1) / nth;
    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 5;
}

int ggml_metal_op_conv_transpose_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[2];
    const int32_t IH = op->src[1]->ne[1];
    const int32_t IW = op->src[1]->ne[0];

    const int32_t KH = op->src[0]->ne[1];
    const int32_t KW = op->src[0]->ne[0];

    const int32_t OW = op->ne[0];
    const int32_t OH = op->ne[1];
    const int32_t OC = op->ne[2];
    const int32_t N  = op->src[1]->ne[3];

    ggml_metal_kargs_conv_transpose_2d args = {
        /*.IC  =*/ IC,
        /*.IH  =*/ IH,
        /*.IW  =*/ IW,
        /*.KH  =*/ KH,
        /*.KW  =*/ KW,
        /*.OC  =*/ OC,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
        /*.nb2 =*/ nb2,
        /*.nb3 =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_2d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    // Metal requires buffer size to be multiple of 16 bytes
    const size_t smem = GGML_PAD(KW * KH * sizeof(float), 16);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, OW, OH, OC * N, KW, KH, 1);

    return 1;
}

int ggml_metal_op_upscale(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float sf0 = (float)ne0/op->src[0]->ne[0];
    float sf1 = (float)ne1/op->src[0]->ne[1];
    float sf2 = (float)ne2/op->src[0]->ne[2];
    float sf3 = (float)ne3/op->src[0]->ne[3];

    const int32_t mode_flags = ggml_get_op_params_i32(op, 0);

    float poffs = 0.5f;

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        poffs = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    ggml_metal_kargs_upscale args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.sf0   =*/ sf0,
        /*.sf1   =*/ sf1,
        /*.sf2   =*/ sf2,
        /*.sf3   =*/ sf3,
        /*.poffs =*/ poffs,
    };

    auto pipeline = ggml_metal_library_get_pipeline_upscale(lib, op);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_roll(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t s2 = ggml_get_op_params_i32(op, 2);
    const int32_t s3 = ggml_get_op_params_i32(op, 3);

    ggml_metal_kargs_roll args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.s2   =*/ s2,
        /*.s3   =*/ s3
    };

    auto pipeline = ggml_metal_library_get_pipeline_roll(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.lp0  =*/ ggml_get_op_params_i32(op, 0),
        /*.lp1  =*/ ggml_get_op_params_i32(op, 2),
        /*.lp2  =*/ ggml_get_op_params_i32(op, 4),
        /*.lp3  =*/ ggml_get_op_params_i32(op, 6),
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad(lib, op);

    const int nth_max = MIN(64, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int nth = MIN(args.ne0, nth_max);
    const int nk0 = (args.ne0 + 1024 - 1)/1024; // note: 1024 is hardcoded in the kernel!

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad_reflect_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad_reflect_1d args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.p0 =*/ ((const int32_t *)(op->op_params))[0],
        /*.p1 =*/ ((const int32_t *)(op->op_params))[1]
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad_reflect_1d(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_arange(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float start;
    float step;

    memcpy(&start, ((const int32_t *) op->op_params) + 0, sizeof(float));
    memcpy(&step,  ((const int32_t *) op->op_params) + 2, sizeof(float));

    ggml_metal_kargs_arange args = {
        /*.ne0   =*/ ne0,
        /*.start =*/ start,
        /*.step  =*/ step
    };

    const int nth = std::min(1024, ne0);

    auto pipeline = ggml_metal_library_get_pipeline_arange(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 1);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_timestep_embedding(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int dim        = op->op_params[0];
    const int max_period = op->op_params[1];

    ggml_metal_kargs_timestep_embedding args = {
        /*.nb1 =*/ nb1,
        /*.dim =*/ dim,
        /*.max_period =*/ max_period,
    };

    auto pipeline = ggml_metal_library_get_pipeline_timestep_embedding(lib, op);

    const int nth = std::max(1, std::min(1024, dim/2));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne00, 1, 1, nth, 1, 1);

    return 1;
}

size_t ggml_metal_op_argmax_extra(const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGMAX);

    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne01 = op->src[0]->ne[1];

    int npart = 1;
    if (ne00 > N_ARGMAX_CHUNK) {
        npart = (int) std::min<int64_t>(N_ARGMAX_NPART_MAX, (ne00 + N_ARGMAX_CHUNK - 1)/N_ARGMAX_CHUNK);
    }

    if (npart == 1) {
        return 0;
    }

    // partial max + partial argmax for every row
    return (sizeof(float) + sizeof(int32_t)) * npart * ne01;
}

int ggml_metal_op_argmax(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t nrows = ggml_nrows(op->src[0]);

    int npart = 1;
    if (ne00 > N_ARGMAX_CHUNK) {
        npart = (int) std::min<int64_t>(N_ARGMAX_NPART_MAX, (ne00 + N_ARGMAX_CHUNK - 1)/N_ARGMAX_CHUNK);
    }

    ggml_metal_kargs_argmax args = {
        /*.ne00  = */ ne00,
        /*.nb01  = */ nb01,
        /*.npart = */ npart,
        /*.ne01  = */ ne01,
    };

    const size_t smem = 32*(sizeof(float) + sizeof(int32_t));

    if (npart > 1) {
        auto pipeline_part = ggml_metal_library_get_pipeline_argmax_part(lib);
        auto pipeline_final = ggml_metal_library_get_pipeline_argmax_final(lib);

        ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
        ggml_metal_buffer_id bid_tmp = bid_dst;
        bid_tmp.offs += ggml_nbytes(op);

        ggml_metal_encoder_set_pipeline(enc, pipeline_part);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, npart, nrows, 1, 256, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        int nth = 32; // SIMD width
        while (nth < npart && nth < 256) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline_final);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_argmax(lib, op);

    int nth = 32; // SIMD width
    while (nth < ne00 && nth*ne01*ne02*ne03 < 256) {
        nth *= 2;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_argsort(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_argsort(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    const int npr = (ne00 + nth - 1)/nth;

    // Metal kernels require the buffer size to be multiple of 16 bytes
    // https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/1443142-setthreadgroupmemorylength
    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ nth,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_argsort_merge(lib, op);

    int len = nth;

    while (len < ne00) {
        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ ne00,
            /*.len   =*/ len,
        };

        // merges per row
        const int nm = (ne00 + 2*len - 1) / (2*len);

        const int nth = std::min(512, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge));

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }

    return 1;
}

// bitonic-sort + merge fallback: efficient when k is small and there are few rows,
// where the single-workgroup-per-row radix-select cannot reach enough parallelism
static void ggml_metal_op_top_k_bitonic(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    // blocks per row
    const int npr = (ne00 + nth - 1)/nth;

    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += sizeof(int32_t)*ggml_nelements(op->src[0]);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    const int top_k = ne0;

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ std::min(nth, top_k), // for each block, keep just the top_k indices
    };

    if (npr > 1) {
        args.ne0 = (npr - 1)*args.top_k + std::min(ne00 - (npr - 1)*nth, args.top_k);
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_top_k_merge(lib, op);

    int len = args.top_k;

    while (len < args.ne0) {
        ggml_metal_op_concurrency_reset(ctx);

        // merges per row
        const int nm = (args.ne0 + 2*len - 1) / (2*len);

        const int nth = std::min(512, std::min(len, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge)));

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ args.ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ nm == 1 ? top_k : args.ne0, // the final merge outputs top_k elements
            /*.len   =*/ len,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }
}

// radix-select: one workgroup per row. Maps each float to an order-preserving unsigned
// key, finds the k-th largest via 4 radix-8 histogram passes, then compacts the top-k
// indices. Fast for large k and/or many rows.
static void ggml_metal_op_top_k_radix(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k_radix(lib, op);

    // one workgroup per row; radix-select the k-th largest value
    const int nth = std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_kargs_top_k args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.top_k =*/ (int32_t) op->ne[0],
        /*.ordered_columns =*/ op->op_params[0],
        /*.simd_histogram =*/  op->ne[0]==512 && ne00>=4096 && getenv("PHONE_SIMD_RADIX_HISTOGRAM")!=nullptr,
    };
    if(args.simd_histogram){static bool seen=false;if(!seen){seen=true;puts("archive_simd_radix_histogram=1");}}
    if(args.ordered_columns){static bool once=false;if(!once){once=true;puts("archive_ordered_radix=1");}}

    // shared memory: 256-entry histogram + bucket/above scalars
    const size_t smem_histo  = GGML_PAD(256*sizeof(uint32_t), 16);
    const size_t smem_bucket = GGML_PAD(    sizeof(uint32_t), 16);
    const size_t smem_above  = GGML_PAD(    sizeof(uint32_t), 16);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_histo,  0);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_bucket, 1);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_above,  2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
}

int ggml_metal_op_topk_moe(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_TOPK_MOE) {
        return 1;
    }

    ggml_tensor * first  = ctx->node(idx);
    ggml_tensor * logits = first->src[0];

    // the unary chains score with sigmoid or sqrt(softplus) and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const int  gating     = !with_unary ? 0 : ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS ? 1 : 2;

    ggml_tensor * get_rows  = nullptr;
    ggml_tensor * sum_rows  = nullptr;
    ggml_tensor * prob_bias = nullptr;
    int sum_rows_pos = -1;
    for (int j = 0; j < n_fuse; ++j) {
        ggml_tensor * node = ctx->node(idx + j);
        if (node->op == GGML_OP_GET_ROWS) { get_rows = node; }
        if (node->op == GGML_OP_ADD)      { prob_bias = node->src[1]; }
        if (node->op == GGML_OP_SUM_ROWS) { sum_rows = node; sum_rows_pos = j; }
    }

    ggml_tensor * ids     = get_rows->src[1];
    ggml_tensor * weights = ctx->node(idx + n_fuse - 1);

    const bool with_norm  = sum_rows != nullptr;
    const bool with_scale = weights->op == GGML_OP_SCALE;

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    float clamp = -INFINITY;
    float bias  = 0.0f;
    if (with_norm) {
        ggml_tensor * denom_node = ctx->node(idx + sum_rows_pos + 1);
        if (denom_node->op == GGML_OP_SCALE) {
            bias = ggml_get_op_params_f32(denom_node, 1);
        } else {
            clamp = ggml_get_op_params_f32(denom_node, 0);
        }
    }

    float scale = 1.0f;
    if (with_scale) {
        scale = ggml_get_op_params_f32(weights, 0);
    }

    ggml_metal_kargs_topk_moe args = {
        /*.ne01      =*/ (int32_t) n_tokens,
        /*.nb01      =*/ logits->nb[1],
        /*.nb1_ids   =*/ ids->nb[1],
        /*.clamp =*/ clamp,
        /*.bias  =*/ bias,
        /*.scale =*/ scale,
    };

    auto pipeline = ggml_metal_library_get_pipeline_topk_moe(lib, (int32_t) n_expert, (int32_t) n_expert_used,
            with_norm, gating, prob_bias != nullptr);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(logits),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(weights), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),     3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(prob_bias ? prob_bias : logits), 4);

    ggml_metal_encoder_dispatch_threadgroups(enc, (uint32_t) n_tokens, 1, 1, 32, 1, 1);

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: %s + ARGSORT + GET_ROWS\n", __func__,
                gating == 1 ? "SOFTPLUS + SQRT" : gating == 2 ? "SIGMOID" : "SOFT_MAX");
    }

    return n_fuse;
}

int ggml_metal_op_moe_reduce(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MOE_REDUCE) {
        return 1;
    }

    ggml_tensor * mul     = ctx->node(idx);
    ggml_tensor * experts = mul->src[0];
    ggml_tensor * weights = mul->src[1];
    ggml_tensor * dst     = ctx->node(idx + n_fuse - 1);

    ggml_metal_kargs_moe_reduce args = {
        /*.ne00 =*/ (int32_t) experts->ne[0],
        /*.ne02 =*/ (int32_t) experts->ne[2],
    };

    auto pipeline = ggml_metal_library_get_pipeline_moe_reduce(lib, (int32_t) experts->ne[1]);

    const int nth = std::min(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int n_col_tiles = (args.ne00 + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(experts), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(weights), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),     3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (uint32_t) args.ne02, (uint32_t) n_col_tiles, 1, nth, 1, 1);

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MOE_REDUCE\n", __func__);
    }

    return n_fuse;
}

static int ggml_metal_op_top_k_bitonic_ncols_thold(void) {
    return 128;
}

bool ggml_metal_op_top_k_use_radix(const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K);

    const int ncols = op->src[0]->ne[0];

    return ncols > ggml_metal_op_top_k_bitonic_ncols_thold();
}

static int phone_vocab_top_items(const ggml_tensor *op){
    const char *opt=getenv("PHONE_VOCAB_TOP");
    if(!opt || op->ne[0]!=20 || op->src[0]->type!=GGML_TYPE_F32 || op->src[0]->nb[0]!=4 ||
       op->src[0]->ne[0]<32000 || ggml_nrows(op->src[0])!=1 || !ggml_is_contiguous(op))return 0;
    const int items=atoi(opt);return items==4 || items==8 || items==16?items:0;
}
static bool phone_dflash_vocab(const ggml_tensor *op){
    const auto *src=op->src[0];
    return op->ne[0]==16 && src->type==GGML_TYPE_F32 && src->ne[0]>=32000 &&
        src->ne[0]<=262144 && ggml_nrows(src)<=4 &&
        ggml_is_contiguous(src) && ggml_is_contiguous(op) && getenv("PHONE_DFLASH_SKIP_ANCHOR");
}

static int phone_vocab_peak_mode(const ggml_tensor *op){
    if(!getenv("PHONE_VOCAB_PEAKS") || op->ne[0]!=20 || !ggml_is_contiguous(op) ||
       op->src[0]->type!=GGML_TYPE_F32 || op->src[0]->nb[0]!=4 || ggml_nrows(op->src[0])!=1 ||
       op->src[0]->ne[0]<32000 || op->src[0]->ne[0]>262144)return 0;
    int mode=atoi(getenv("PHONE_VOCAB_PEAKS"));return mode>=1 && mode<=3?mode:0;
}
size_t ggml_metal_op_top_k_extra(const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K);

    const int64_t nrows = ggml_nrows(op->src[0]);
    const size_t tensor_bytes = ggml_nbytes(op);

    if(phone_dflash_vocab(op))return 16*((op->src[0]->ne[0]+8191)/8192)*nrows*sizeof(uint32_t);

    if(int mode=phone_vocab_peak_mode(op)){
        const size_t tiles=(op->src[0]->ne[0]+255)/256;
        return ((mode!=2?tiles:0)+20*((tiles+31)/32))*sizeof(uint32_t);
    }
    if(int items=phone_vocab_top_items(op)){
        size_t tiles=(op->src[0]->ne[0]+32*items-1)/(32*items);
        return (tiles+(tiles+31)/32)*20*sizeof(uint32_t);
    }

    size_t total;
    if (ggml_metal_op_top_k_use_radix(op)) {
        const size_t bitonic = 2*sizeof(int32_t)*ggml_metal_op_top_k_bitonic_ncols_thold()*nrows;
        total = tensor_bytes > bitonic ? tensor_bytes : bitonic;
    } else {
        total = 2*sizeof(int32_t)*ggml_nelements(op->src[0]);
    }

    return total - tensor_bytes;
}

int ggml_metal_op_top_k(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if(phone_dflash_vocab(op)){
        auto enc=ctx->enc;
        auto src=ggml_metal_get_buffer_id(op->src[0]);
        auto out=ggml_metal_get_buffer_id(op),lists=out;
        lists.offs+=ggml_nbytes(op);
        uint32_t size=op->src[0]->ne[0],rows=ggml_nrows(op),groups=(size+8191)/8192;
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(ctx->lib,"phone_dflash_collect_tiles"));
        ggml_metal_encoder_set_buffer(enc,src,0);
        ggml_metal_encoder_set_buffer(enc,lists,1);
        ggml_metal_encoder_set_bytes(enc,&size,sizeof(size),2);
        ggml_metal_encoder_dispatch_threadgroups(enc,groups,rows,1,256,1,1);
        ggml_metal_op_concurrency_reset(ctx);
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(ctx->lib,"phone_dflash_finish_tiles"));
        ggml_metal_encoder_set_buffer(enc,src,0);
        ggml_metal_encoder_set_buffer(enc,lists,1);
        ggml_metal_encoder_set_buffer(enc,out,2);
        ggml_metal_encoder_set_bytes(enc,&size,sizeof(size),3);
        ggml_metal_encoder_dispatch_threadgroups(enc,1,rows,1,256,1,1);
        ggml_metal_op_concurrency_reset(ctx);
        return 1;
    }

    if(int mode=phone_vocab_peak_mode(op)){
        auto enc=ctx->enc;auto x=ggml_metal_get_buffer_id(op->src[0]),out=ggml_metal_get_buffer_id(op);
        uint32_t n=op->src[0]->ne[0],tiles=(n+255)/256,groups=(tiles+31)/32;
        auto peaks=out;peaks.offs+=ggml_nbytes(op);
        auto lists=peaks;if(mode!=2)lists.offs+=tiles*sizeof(uint32_t);
        auto launch=[&](const char *fn,ggml_metal_buffer_id src,ggml_metal_buffer_id dst,uint32_t count,
                        uint32_t grid,uint32_t threads,bool has_source){
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(ctx->lib,fn));
            ggml_metal_encoder_set_buffer(enc,x,0);int index=1;
            if(has_source)ggml_metal_encoder_set_buffer(enc,src,index++);
            ggml_metal_encoder_set_buffer(enc,dst,index++);ggml_metal_encoder_set_bytes(enc,&count,4,index);
            ggml_metal_encoder_dispatch_threadgroups(enc,grid,1,1,threads,1,1);
            ggml_metal_op_concurrency_reset(ctx);
        };
        if(mode!=2){
            launch("phone_vocab_peaks",x,peaks,n,(tiles+3)/4,128,false);
            launch("phone_vocab_peak_lists",peaks,lists,tiles,groups,32,true);
        }else launch("phone_vocab_collect_tiles",x,lists,n,groups,256,false);
        launch(mode==3?"phone_vocab_finish_sparse":"phone_vocab_finish_tiles",lists,out,n,1,256,true);
        static bool logged=false;if(!logged){logged=true;printf("exact_vocab_peak_tiles=%u mode=%d\n",tiles,mode);}
        return 1;
    }
    if(int items=phone_vocab_top_items(op)){
        auto enc=ctx->enc;auto logits=ggml_metal_get_buffer_id(op->src[0]),dst=ggml_metal_get_buffer_id(op);
        uint32_t n=op->src[0]->ne[0],tiles=(n+32*items-1)/(32*items);
        auto first=dst;first.offs+=ggml_nbytes(op);auto second=first;second.offs+=tiles*20*sizeof(uint32_t);
        char fn[48];snprintf(fn,sizeof(fn),"phone_vocab_top_%d",items);
        ggml_metal_encoder_set_pipeline(enc,phone_kernel(ctx->lib,fn));
        ggml_metal_encoder_set_buffer(enc,logits,0);ggml_metal_encoder_set_buffer(enc,first,1);
        ggml_metal_encoder_set_bytes(enc,&n,sizeof(n),2);
        ggml_metal_encoder_dispatch_threadgroups(enc,(tiles+3)/4,1,1,128,1,1);
        ggml_metal_op_concurrency_reset(ctx);
        while(tiles>1){
            uint32_t next=(tiles+31)/32;
            ggml_metal_encoder_set_pipeline(enc,phone_kernel(ctx->lib,"phone_vocab_merge"));
            ggml_metal_encoder_set_buffer(enc,logits,0);ggml_metal_encoder_set_buffer(enc,first,1);
            ggml_metal_encoder_set_buffer(enc,next==1?dst:second,2);ggml_metal_encoder_set_bytes(enc,&tiles,sizeof(tiles),3);
            ggml_metal_encoder_dispatch_threadgroups(enc,(next+3)/4,1,1,128,1,1);
            ggml_metal_op_concurrency_reset(ctx);std::swap(first,second);tiles=next;
        }
        static bool seen=false;if(!seen){seen=true;printf("vocab_parallel_top=%d items=%d\n",int(op->ne[0]),items);}
        return 1;
    }
    if (ggml_metal_op_top_k_use_radix(op)) {
        ggml_metal_op_top_k_radix(ctx, idx);
    } else {
        ggml_metal_op_top_k_bitonic(ctx, idx);
    }

    return 1;
}

int ggml_metal_op_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_tri args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_tri(lib, op);

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, ne00);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_adamw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_adamw(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_adamw args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_sgd(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_sgd(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_sgd args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_count_equal(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);

    {
        ggml_metal_kargs_memset args = { /*.val =*/ 0 };

        auto pipeline = ggml_metal_library_get_pipeline_memset(lib, op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 1, 1, 1);
    }

    ggml_metal_op_concurrency_reset(ctx);

    {
        ggml_metal_kargs_count_equal args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
        };

        auto pipeline = ggml_metal_library_get_pipeline_count_equal(lib, op);

        const size_t smem = pipeline.smem;

        const int nth = 32*pipeline.nsg;

        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}
