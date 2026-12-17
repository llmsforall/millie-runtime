#include "models/flash-residency.h"
#include "llama-graph.h"
#include "ggml-alloc.h"
#include "ggml-phone-stream.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-sampler.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <pthread.h>
#include <cassert>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <arm_neon.h>
#include "phone-slot-map.h"
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#ifdef __APPLE__
#include <TargetConditionals.h>
#if TARGET_OS_IOS
#include <os/proc.h>
#endif
#include <sys/mman.h>
#include <aio.h>
#include <mach/mach.h>
#include <mach/vm_purgable.h>
#include <fcntl.h>
#include <limits.h>
#include <dispatch/dispatch.h>
#include <unistd.h>
#endif

// Phone benchmark only. Each process runs one model, sequence and context.
struct phone_router_state {
    std::vector<unsigned> nominated_at;
    std::vector<std::pair<int,int>> prefill_replacements;
    unsigned prefill_loaded_projections=0;
    unsigned clock = 0;
    unsigned reads = 0;
    unsigned finals = 0;
    ggml_tensor * next_forecast = nullptr;
    int forecast_dest = -1;
    ggml_tensor *shared_work=nullptr;
    phone_stream_bridge bridge{};
    ggml_context * bank_context = nullptr;
    ggml_tensor * combined_gate_up = nullptr;
    bool reusable_seed_buffer=false;
    std::vector<int> prior_seed_owners;
    bool interleaved_gate=false;
    ggml_tensor * page_down_storage = nullptr;
    std::array<ggml_tensor *,4> page_sources{};
    std::array<ggml_tensor *,4> edge_sources{};
    ggml_backend_buffer_t bank_buffer = nullptr;
    std::vector<ggml_backend_buffer_ptr> pinned_ranges;
    int pinned_slots=0;
    bool grow_pins=false;
    std::array<ggml_tensor *,4> banks{};
    std::array<float,256> previous_forecast{},forecast_bias{};
    unsigned observed=0;
    std::vector<int> slot_owner;
    ggml_tensor *mass_ids=nullptr,*mass_weights=nullptr;
    bool fast_router=false;
    unsigned max_residency_union=0;
    bool cache_policy=false, exempt_policy=false;
    float policy_bias=1.f;
    float outsider_bonus=0.f;
    std::array<int,8> eligible_count{};
    std::array<int16_t,256> id_slot{};
    std::vector<int> active_ids;
    int persistent_capacity=0;
    bool first_map=false;
    unsigned complete_maps=0, cover_reads=0;
    bool direct_weights=false;
    bool tiled_down=false,major_down=false;
    int mapped_advice_window=0;
    std::array<unsigned,256> mapped_advice_at{};
    bool collect_io=false;
    bool layer_batch_reported=false;
    std::array<uint8_t,128> incoming_slots{};
    void *io_batch=nullptr;
    bool track_refills=false;
    int elastic_base=0;
    std::array<uint64_t,256> evicted_at{};
    unsigned refills=0;
    int prompt_reuses=-1;
    phone_router_state *bank_peer=nullptr;
    unsigned shared_evictions=0;
    int victim_mode=0;
    std::array<unsigned,256> demand_age{};
    unsigned demand_clock=0;
    int read_predictor=0;
    std::array<float,256> read_correction{};
    std::array<float,256> read_x_mean{},read_y_mean{},read_cov{},read_var{};
    float read_slope=1.f;
    std::array<std::array<float,256>,8> saved_forecast{};
    unsigned read_observations=0;
    int next_advice=0;
    std::array<unsigned,256> hinted_at{};
    unsigned page_hints=0,hint_hits=0;
    float read_confidence=0;
    unsigned confidence_rows=0, skipped_reads=0;
    std::array<float,8> rank_hits{{1,1,1,1,1,1,1,1}};
    std::array<std::array<int,8>,8> forecast_ranks{};
    std::array<float,256> retention_score{};
    std::array<bool,256> eligible_union{};
    bool prefill_seen=false;
    dispatch_group_t seed_jobs=nullptr;
    std::vector<int> prompt_candidates;
    unsigned prompt_projections=0;
    ggml_tensor *prompt_ids=nullptr;
    ggml_tensor *seed_scores=nullptr;
    bool trace_policy=false;
    int last_protected=-1;
    std::array<int,8> protected_row{};
    std::array<unsigned,8> observed_rows{}, admitted_exceptions{}, routed_exceptions{};
    bool select_after_routing=false;
    bool overlap_slot_reads=false;
    bool wait_one_slot=false, wait_winners=false;
    unsigned continuing_reads=0;
    std::array<dispatch_group_t,128> slot_groups{};
    std::array<bool,128> issued_slots{};
    unsigned slot_barriers=0, block_batches=0;
    std::array<std::array<uint8_t,256>,8> allowed_rows{};
    std::array<bool,128> block_pins{};
    std::vector<uint8_t> loading;
    unsigned deferred_publications=0;
    std::vector<uint64_t> slot_recent;
    uint64_t slot_epoch = 0;
    dispatch_group_t pending = nullptr;
    dispatch_group_t gate_reads=nullptr;
    bool phase_winners=false, defer_down=false, late_gate_async=false;
    std::array<uint8_t,128> unfetched_down{};
    std::array<bool,256> early_down{};
    int frontier_step=0;
    std::array<bool,256> earlier_prior_slots{};
    std::array<float,256> frontier_last{};
    std::array<dispatch_group_t,128> gate_slots{};
    std::array<int,128> required_slots{};
    int required_count=0;
    uint64_t bytes_copied = 0;
    uint64_t wait_us = 0;
    uint64_t callback_us = 0;
    unsigned copied = 0;
    unsigned high_ids = 0;
    uint64_t slot_hits=0;

    std::vector<int> admission_order;
    int index = 0;
    int used = 0;
    bool prefetch = false;
    std::array<const ggml_tensor *, 4> weights{};
    std::vector<int> previous;
    int step = 0;
    std::vector<int> order;
};
static std::array<phone_router_state, 128> phone_router_layers;
void phone_seed_scores(int layer,ggml_tensor *scores){
    ggml_set_output(scores);
    phone_router_layers.at(layer).seed_scores=scores;
}
void phone_router_shared_work(int layer,ggml_tensor *shared){phone_router_layers.at(layer).shared_work=shared;}

#ifdef __APPLE__
struct phone_read {
    uintptr_t address;
    size_t size;
};
static dispatch_group_t phone_reads = dispatch_group_create();
static dispatch_semaphore_t phone_slots = dispatch_semaphore_create(16);
static void phone_read_pages(void * data) {
    std::unique_ptr<phone_read> read(static_cast<phone_read *>(data));
    const size_t page=getpagesize();
    const auto * bytes=reinterpret_cast<const volatile unsigned char *>(read->address);
    for(size_t pos=0;pos<read->size;pos+=page) (void)bytes[pos];
    (void)bytes[read->size-1];
    dispatch_semaphore_signal(phone_slots);
}
#endif
static void phone_prefetch(const phone_router_state & next, const int * ids, int count) {
#ifdef __APPLE__
    static const uintptr_t page = getpagesize();
    for (auto weight : next.weights) {
        if (!weight || !weight->data || !weight->buffer ||
            !ggml_backend_buffer_is_host(weight->buffer)) continue;
        for (int j = 0; j < next.used && j < int(count); ++j) {
            const int expert = ids[j];
            const uintptr_t start = reinterpret_cast<uintptr_t>(weight->data) + size_t(expert) * weight->nb[2];
            const uintptr_t aligned = start & ~(page - 1);
            madvise(reinterpret_cast<void *>(aligned), start - aligned + weight->nb[2], MADV_WILLNEED);
            if (std::getenv("PHONE_ASYNC_READ") &&
                dispatch_semaphore_wait(phone_slots, DISPATCH_TIME_NOW)==0) {
                auto * read = new phone_read{start,weight->nb[2]};
                dispatch_group_async_f(phone_reads,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),
                                       read,phone_read_pages);
            }
        }
    }
#endif
}

// Each launch owns one decoder. Banks keep their addresses across graph rebuilds.
static ggml_type phone_slot_type(const ggml_tensor *weight){
    const char *layout=std::getenv("PHONE_W4_LAYOUT");
    if(std::getenv("PHONE_AFFINE_SLOT") && weight->type==GGML_TYPE_Q4_K)return GGML_TYPE_Q4_1;
    if(!layout || weight->type!=GGML_TYPE_IQ4_XS)return weight->type;
    if(strcmp(layout,"linear4")==0)return GGML_TYPE_Q4_0;
    return strcmp(layout,"q8")==0?GGML_TYPE_Q8_0:GGML_TYPE_IQ4_NL;
}
static void phone_unpack_affine(const uint8_t *src,uint8_t *dst,size_t blocks){
    for(size_t b=0;b<blocks;++b,src+=144){
        __fp16 d,m;
        memcpy(&d,src,2);memcpy(&m,src+2,2);
        const uint8_t *s=src+4;
        for(int j=0;j<8;++j,dst+=20){
            const int scale=j<4?s[j]&63:(s[j+4]&15)|((s[j-4]>>6)<<4);
            const int bias=j<4?s[j+4]&63:(s[j+4]>>4)|((s[j]>>6)<<4);
            __fp16 local_d=float(d)*scale,local_m=-float(m)*bias;
            memcpy(dst,&local_d,2);memcpy(dst+2,&local_m,2);
            const uint8_t *group=src+16+32*(j/2);
            auto lo=vld1q_u8(group),hi=vld1q_u8(group+16);
            auto values=j%2?vorrq_u8(vshrq_n_u8(lo,4),vandq_u8(hi,vdupq_n_u8(240))):
                              vorrq_u8(vandq_u8(lo,vdupq_n_u8(15)),vshlq_n_u8(hi,4));
            vst1q_u8(dst+4,values);
        }
    }
}
static void phone_expand_w4(const uint8_t *source,uint8_t *dst,size_t blocks,ggml_type type){
    const int8_t levels[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const auto table=vld1q_s8(levels);
    const uint8_t linear4_levels[16]={0,1,3,4,5,6,7,7,8,9,10,10,11,12,14,15};
    const auto linear4=vld1q_u8(linear4_levels);
    const int stride=type==GGML_TYPE_Q8_0?34:18;
    for(size_t b=0;b<blocks;++b,source+=136){
        __fp16 d;uint16_t high;
        memcpy(&d,source,2);memcpy(&high,source+2,2);
        uint32_t low_scales;memcpy(&low_scales,source+4,sizeof(low_scales));
        for(int j=0;j<8;++j,dst+=stride){
            int scale=((low_scales>>(4*j))&15)|(((high>>(2*j))&3)<<4);
            __fp16 group_scale=float(d)*(scale-32)*(type==GGML_TYPE_Q4_0?16.f:1.f);memcpy(dst,&group_scale,2);
            auto packed=vld1q_u8(source+8+16*j);
            if(type==GGML_TYPE_Q8_0){
                vst1q_s8(reinterpret_cast<int8_t*>(dst+2),vqtbl1q_s8(table,vandq_u8(packed,vdupq_n_u8(15))));
                vst1q_s8(reinterpret_cast<int8_t*>(dst+18),vqtbl1q_s8(table,vshrq_n_u8(packed,4)));
            }else if(type==GGML_TYPE_Q4_0){
                auto lo=vqtbl1q_u8(linear4,vandq_u8(packed,vdupq_n_u8(15)));
                auto hi=vqtbl1q_u8(linear4,vshrq_n_u8(packed,4));
                vst1q_u8(dst+2,vorrq_u8(lo,vshlq_n_u8(hi,4)));
            }else vst1q_u8(dst+2,packed);
        }
    }
}
static void phone_pin_prefix(phone_router_state &state,int end){
    auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    end=std::min(end,(int)state.slot_owner.size());
    if(end<=state.pinned_slots)return;
    for(size_t i=0;i<state.banks.size();++i){
        auto *b=state.banks[i];
        if(!b || (i==1 && b==state.banks[0]))continue;
        const size_t length=(end-state.pinned_slots)*b->nb[2];
        char *start=static_cast<char *>(b->data)+state.pinned_slots*b->nb[2];
        auto pin=ggml_backend_dev_buffer_from_host_ptr(dev,start,length,length);
        GGML_ASSERT(pin);
        state.pinned_ranges.emplace_back(pin);
    }
    state.pinned_slots=end;
}
// Only immutable expert bytes can survive a request. The router and all
// nomination timestamps are initialized from the next prompt's own prefix.
struct retained_expert_bank {
    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    std::array<ggml_tensor *,4> banks{};
    std::array<const ggml_tensor *,4> weights{};
    ggml_tensor * combined=nullptr;
    std::vector<int> owners;
};
static std::array<retained_expert_bank,40> retained_experts;
static std::array<retained_expert_bank,40> upgrade_donor_experts;

extern "C" bool millie_flash_has_retained_slot_plan(const char *plan) {
    if (!plan || strlen(plan)!=2*retained_experts.size())return false;
    for (size_t layer=1;layer<retained_experts.size();++layer) {
        const auto &saved=retained_experts[layer];
        if(!saved.buffer)return false;
        const char field[]={plan[2*layer],plan[2*layer+1],0};
        char *end=nullptr;
        const long slots=strtol(field,&end,16);
        if(end!=field+2 || slots<64 || slots>128 || size_t(slots)!=saved.owners.size())return false;
        int state=0;
        const auto address=reinterpret_cast<vm_address_t>(ggml_backend_buffer_get_base(saved.buffer.get()));
        if(vm_purgable_control(mach_task_self(),address,VM_PURGABLE_GET_STATE,&state)!=KERN_SUCCESS ||
           (state & VM_PURGABLE_STATE_MASK)!=VM_PURGABLE_VOLATILE)return false;
    }
    return true;
}

extern "C" void phone_metal_buffer_set_residency(ggml_backend_buffer_t buffer, bool active) __attribute__((weak_import));

extern "C" size_t millie_flash_drop_retained_expert_banks() {
    size_t freed=0;
    for(auto &saved:retained_experts){
        if(saved.buffer)freed+=ggml_backend_buffer_get_size(saved.buffer.get());
        saved=retained_expert_bank{};
    }
    for(auto &donor:upgrade_donor_experts){
        if(donor.buffer)freed+=ggml_backend_buffer_get_size(donor.buffer.get());
        donor=retained_expert_bank{};
    }
    return freed;
}


static bool set_bank_purge_state(ggml_backend_buffer_t buffer,int &state){
    const auto base=reinterpret_cast<vm_address_t>(ggml_backend_buffer_get_base(buffer));
    return vm_purgable_control(mach_task_self(),base,VM_PURGABLE_SET_STATE,&state)==KERN_SUCCESS;
}

static bool restore_expert_bank(phone_router_state &layer){
    auto saved=std::move(retained_experts[layer.index]);
    if(!saved.buffer || saved.weights!=layer.weights || saved.owners.size()!=layer.slot_owner.size())return false;
    int previous=VM_PURGABLE_NONVOLATILE;
    if(!set_bank_purge_state(saved.buffer.get(),previous))return false;
    if(phone_metal_buffer_set_residency)phone_metal_buffer_set_residency(saved.buffer.get(),true);
    ggml_free(layer.bank_context);
    layer.bank_context=saved.context.release();
    layer.bank_buffer=saved.buffer.release();
    layer.combined_gate_up=saved.combined;
    layer.banks=saved.banks;
    if((previous & VM_PURGABLE_STATE_MASK)!=VM_PURGABLE_EMPTY)
        layer.prior_seed_owners=std::move(saved.owners);
    return true;
}

static void retain_expert_bank(phone_router_state &layer){
    if(!layer.reusable_seed_buffer || !layer.bank_buffer || !layer.combined_gate_up ||
       layer.tiled_down || layer.interleaved_gate || layer.bank_peer || layer.prefill_loaded_projections ||
       layer.edge_sources[0] || layer.page_down_storage || !layer.pinned_ranges.empty())return;
    if(phone_metal_buffer_set_residency)phone_metal_buffer_set_residency(layer.bank_buffer,false);
    int state=VM_PURGABLE_VOLATILE;
    if(!set_bank_purge_state(layer.bank_buffer,state)){
        if(phone_metal_buffer_set_residency)phone_metal_buffer_set_residency(layer.bank_buffer,true);
        return;
    }
    auto &saved=retained_experts[layer.index];
    saved.buffer.reset(layer.bank_buffer);layer.bank_buffer=nullptr;
    saved.context.reset(layer.bank_context);layer.bank_context=nullptr;
    saved.banks=layer.banks;saved.combined=layer.combined_gate_up;saved.weights=layer.weights;
    saved.owners=std::move(layer.slot_owner);
    for(size_t slot=0;slot<saved.owners.size();++slot){
        if(layer.unfetched_down[slot])saved.owners[slot]=-1;
    }
}

extern "C" void phone_bank_allocation(int) __attribute__((weak_import));
static void phone_allocate_bank_storage(phone_router_state &state,int physical){
    auto *up=state.weights[0];
    auto *gate=state.weights[1];
    const int page_mask=getenv("PHONE_PAGE_BANKS")?atoi(getenv("PHONE_PAGE_BANKS")):0;
    const bool separate=(page_mask&3)==3 && up && gate && !state.weights[3] && up->type==GGML_TYPE_Q4_0 &&
        gate->type==up->type && ggml_are_same_shape(up,gate) && up->nb[2]==gate->nb[2] &&
        phone_slot_type(up)==up->type && up->nb[2]%getpagesize()==0 && getenv("PHONE_DIRECT_GATE") && getenv("PHONE_ALIGNED_READ");
    const bool edge=getenv("PHONE_EDGE_READ") && !page_mask && !getenv("PHONE_PAGE_DOWN") && getenv("PHONE_ALIGNED_READ");
    auto aligned_bank=[&](const ggml_tensor *src,int height,size_t index){
        const size_t bytes=src->nb[1]*height*physical+2*getpagesize(),bs=ggml_type_size(src->type);
        auto *storage=ggml_new_tensor_1d(state.bank_context,src->type,((bytes+bs-1)/bs)*ggml_blck_size(src->type));
        state.edge_sources[index]=storage;
        return ggml_view_3d(state.bank_context,storage,src->ne[0],height,physical,src->nb[1],src->nb[1]*height,0);
    };
    state.interleaved_gate=getenv("PHONE_INTERLEAVED_GATE") && !page_mask && !edge && !state.bank_peer &&
        !getenv("PHONE_METAL_IO") && !getenv("PHONE_PROMPT_TEE") && !getenv("PHONE_TILE_EXPERTS") &&
        !getenv("PHONE_SCATTER_READ") && !getenv("PHONE_READ_TARGET") && getenv("PHONE_ALIGNED_READ") &&
        getenv("PHONE_DIRECT_GATE") && getenv("PHONE_INITIAL_IO") && up && gate && !state.weights[3] &&
        up->type==GGML_TYPE_Q4_0 && phone_slot_type(up)==up->type && up->type==gate->type &&
        ggml_are_same_shape(up,gate) && ggml_is_contiguous(up) && ggml_is_contiguous(gate) &&
        up->ne[0]==2048 && up->ne[1]==512 &&
        (!getenv("PHONE_SPLIT_READ") || size_t(atoi(getenv("PHONE_SPLIT_READ")))*1024>=up->nb[2]);
    if(state.interleaved_gate){
        auto *storage=ggml_new_tensor_3d(state.bank_context,up->type,up->ne[0],2*up->ne[1],physical);
        for(int i=0;i<2;++i){
            auto *view=ggml_view_3d(state.bank_context,storage,up->ne[0],up->ne[1],physical,
                2*up->nb[1],2*up->nb[2],i==0?up->nb[1]:0);
            ggml_format_name(view,"resident.%s",state.weights[i]->name);
            state.banks[i]=view;
        }
        static bool seen=false;if(!seen){seen=true;printf("interleaved_gate_rows stride=%zu expert_bytes=%zu\n",2*up->nb[1],2*up->nb[2]);}
    }
    if(!state.interleaved_gate && !separate && std::getenv("PHONE_MERGE_GATE") && up && gate && !state.weights[3] &&
       up->type==gate->type && ggml_are_same_shape(up,gate) && up->nb[2]==gate->nb[2]){
        state.combined_gate_up=edge && phone_slot_type(up)==up->type && up->nb[2]%getpagesize()==0 ?
            aligned_bank(up,2*up->ne[1],0):ggml_new_tensor_3d(state.bank_context,phone_slot_type(up),up->ne[0],2*up->ne[1],physical);
        ggml_set_name(state.combined_gate_up,"resident_gate_up");
    }
    for(size_t i=0;i<state.weights.size();++i) {
        if(i<2 && state.interleaved_gate)continue;
        if(i<2 && state.combined_gate_up){state.banks[i]=state.combined_gate_up;continue;}
        auto * src=state.weights[i];
        if(!src) continue;
        GGML_ASSERT(src->ne[2]==256 && src->data);
        ggml_tensor *bank=nullptr;
        const size_t page=getpagesize();
        if(((i==2 && (getenv("PHONE_PAGE_DOWN") || (page_mask&4))) || (i<2 && separate)) && getenv("PHONE_ALIGNED_READ") && src->type==GGML_TYPE_Q4_0 &&
           phone_slot_type(src)==src->type && src->nb[2]%page==0){
            const size_t stride=src->nb[2]+page,bytes=(physical+1)*stride+2*page;
            const size_t bs=ggml_type_size(src->type);
            auto *storage=ggml_new_tensor_1d(state.bank_context,src->type,((bytes+bs-1)/bs)*ggml_blck_size(src->type));
            bank=ggml_view_3d(state.bank_context,storage,src->ne[0],src->ne[1],physical,src->nb[1],stride,0);
            state.page_sources[i]=storage;
            if(i==2)state.page_down_storage=storage;
        }else if(edge && phone_slot_type(src)==src->type && src->nb[2]%page==0)bank=aligned_bank(src,src->ne[1],i);
        else bank=ggml_new_tensor_3d(state.bank_context,phone_slot_type(src),src->ne[0],src->ne[1],physical);
        GGML_ASSERT(bank->type!=src->type || bank->nb[2]==src->nb[2] || state.page_sources[i]);
        ggml_format_name(bank,"resident.%s",src->name);
        if(i==2 && getenv("PHONE_RESIDENT_DOWN_TILE") && src->type==GGML_TYPE_Q4_0 && phone_slot_type(src)==src->type &&
           src->ne[0]==512 && src->ne[1]==2048 && !getenv("PHONE_TILE_EXPERTS") && (!getenv("PHONE_SPLIT_READ") || size_t(atoi(getenv("PHONE_SPLIT_READ")))*1024>=src->nb[2]) &&
           !getenv("PHONE_METAL_IO") && !getenv("PHONE_VERIFY_MTLIO") && !getenv("PHONE_CAPTURE_BANK") &&
           !getenv("PHONE_PREFILL_BANK") && !getenv("PHONE_BANK_PEER")){
            state.tiled_down=true;
            state.major_down=getenv("PHONE_DOWN_MAJOR") && !state.page_sources[i] && !edge;
            ggml_format_name(bank,state.major_down?"resident.k8.%s":"resident.tile8.%s",src->name);
        }
        state.banks[i]=bank;
    }
    auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    GGML_ASSERT(dev);
    const char *allocation=std::getenv("PHONE_BANK_MEMORY");
    const int flags=allocation?(atoi(allocation)>=4?1:atoi(allocation)):0;
    if(phone_bank_allocation)phone_bank_allocation(flags | (state.reusable_seed_buffer?8:0));
    state.bank_buffer=ggml_backend_alloc_ctx_tensors_from_buft(state.bank_context,ggml_backend_dev_buffer_type(dev));
    if(phone_bank_allocation)phone_bank_allocation(0);
    GGML_ASSERT(state.bank_buffer);
    for(size_t i=0;i<state.edge_sources.size();++i)if(state.edge_sources[i]){
        auto *storage=state.edge_sources[i],*bank=state.banks[i];
        const size_t page=getpagesize(),base=reinterpret_cast<uintptr_t>(storage->data);
        const size_t bias=reinterpret_cast<uintptr_t>(state.weights[i]->data)%page;
        bank->view_offs=(page-base%page)%page+bias;
        bank->data=(char *)storage->data+bank->view_offs;
        GGML_ASSERT(bank->view_offs+ggml_nbytes(bank)<=ggml_nbytes(storage));
        static unsigned seen=0;if(!(seen&(1u<<i))){seen|=1u<<i;printf("aligned_bank_edge_projection=%zu bias=%zu\n",i,bias);}
    }
    for(size_t i=0;i<state.page_sources.size();++i)if(state.page_sources[i]){
        auto *bank=state.banks[i];auto *storage=state.page_sources[i];
        const size_t page=getpagesize(),base=reinterpret_cast<uintptr_t>(storage->data);
        const size_t file_bias=reinterpret_cast<uintptr_t>(state.weights[i]->data)%page;
        bank->view_offs=(page-base%page)%page+file_bias;
        bank->data=(char *)storage->data+bank->view_offs;
        GGML_ASSERT(bank->view_offs+ggml_nbytes(bank)+page<=ggml_nbytes(storage));
        if(page_mask){static unsigned seen=0;if(!(seen&(1u<<i))){seen|=1u<<i;printf("direct_bank_pages=%d projection=%zu stride=%zu bias=%zu\n",page_mask,i,bank->nb[2],file_bias);}}
        static bool reported=false;if(i==2 && !reported){reported=true;printf("direct_down_page_stride=%zu file_bias=%zu\n",bank->nb[2],file_bias);}
    }
    ggml_backend_buffer_set_usage(state.bank_buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if(allocation && atoi(allocation)>=4){
        int mode=atoi(allocation);
        state.grow_pins=mode==5;
        phone_pin_prefix(state,mode==6?16:32);
        if(state.index==0)printf("pinned_slots=%d allocated_slots=%d grow=%d\n",state.pinned_slots,physical,state.grow_pins);
    }
}
static void phone_create_banks(phone_router_state & state) {
    if (state.bank_context) return;
    const int capacity=flash_preview::resident_count(std::getenv("PHONE_RESIDENT64") ? 64 : (std::getenv("PHONE_RESIDENT16") ? 16 : 32));
    state.persistent_capacity=capacity;
    state.track_refills=getenv("PHONE_GROW_BANKS") || getenv("PHONE_ELASTIC_BANKS");
    if(const char *mode=getenv("PHONE_VICTIM"))state.victim_mode=atoi(mode);
    state.trace_policy=std::getenv("PHONE_POLICY_COUNTS")!=nullptr;
    if(const char *mode=getenv("PHONE_READ_PREDICTOR"))state.read_predictor=atoi(mode);
    if(const char *n=getenv("PHONE_NEXT_ADVICE"))state.next_advice=std::clamp(atoi(n),0,2);
    if(const char *threshold=getenv("PHONE_READ_CONFIDENCE"))state.read_confidence=std::clamp(atoi(threshold),0,100)*0.01f;
    state.first_map=state.index==0 && std::getenv("PHONE_FIRST_MAP");
    state.fast_router=std::getenv("PHONE_FAST_ROUTER") && std::getenv("PHONE_NO_EXCEPTION") &&
        std::getenv("PHONE_BIAS") && std::atof(std::getenv("PHONE_BIAS"))==1.0 &&
        !std::getenv("PHONE_COLD_LIMIT") && !std::getenv("PHONE_NOMINATE_WIDTH") &&
        !std::getenv("PHONE_PHYSICAL_BIAS") && !std::getenv("PHONE_ROUTE_CALIBRATE") && !std::getenv("PHONE_DEFER_READS");
    if(getenv("PHONE_CACHE_POLICY") && !getenv("PHONE_COLD_LIMIT") && !getenv("PHONE_NOMINATE_WIDTH") &&
       !getenv("PHONE_PHYSICAL_BIAS") && !getenv("PHONE_ROUTE_CALIBRATE") && !getenv("PHONE_DEFER_READS") &&
       !getenv("PHONE_EXEMPT_MARGIN") && !getenv("PHONE_NOM_TRACE")){
        state.cache_policy=true;
        state.fast_router=true;
        state.exempt_policy=!getenv("PHONE_NO_EXCEPTION");
        state.policy_bias=getenv("PHONE_BIAS")?atof(getenv("PHONE_BIAS")):1.5f;
    }
    const char *first_bonus=getenv("PHONE_EXCEPTION_BONUS");
    const char *resident_bonus=getenv("PHONE_BIAS");
    state.outsider_bonus=first_bonus?atof(first_bonus):(resident_bonus?atof(resident_bonus):1.5f);
    if(first_bonus){
        GGML_ASSERT(!getenv("PHONE_NO_EXCEPTION") && state.outsider_bonus>=0);
        if(state.index==1)printf("first_outside_bonus=%.2f resident_bonus=%.2f\n",state.outsider_bonus,atof(resident_bonus));
    }
    if(getenv("PHONE_FLASH_PIPE"))state.fast_router=true;
    state.id_slot.fill(-1);
    state.bank_context=ggml_init({ggml_tensor_overhead()*12,nullptr,true});
    state.pending=dispatch_group_create();
    if(getenv("PHONE_PHASE_READ")){
        GGML_ASSERT(getenv("PHONE_SPLIT_READ") && !getenv("PHONE_METAL_IO") && getenv("PHONE_COMPLETE_MAP") && getenv("PHONE_WAIT_ONE_SLOT"));
        state.gate_reads=dispatch_group_create();
        state.phase_winners=getenv("PHONE_PHASE_WINNERS");
    }
    const char *direct_mask=getenv("PHONE_DIRECT_LAYERS");
    state.direct_weights=(state.index==0 && getenv("PHONE_DIRECT_FIRST")) ||
        (direct_mask && state.index>0 && state.index<64 && (strtoull(direct_mask,nullptr,16)&(UINT64_C(1)<<state.index)));
    if(state.direct_weights){
        if(const char *window=getenv("PHONE_MAPPED_ADVICE"))
            state.mapped_advice_window=std::max(0,atoi(window));
        state.select_after_routing=true;
        GGML_ASSERT(getenv("PHONE_ROW_SELECTIVE") && getenv("PHONE_COMPLETE_MAP"));
        auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        size_t mapped=0;
        for(size_t i=0;i<state.weights.size();++i){
            auto *src=state.weights[i];
            if(!src)continue;
            const size_t len=ggml_nbytes(src);
            if (state.index==0 && getenv("PHONE_LOADER_FIRST")) {
                GGML_ASSERT(src->buffer && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src->buffer))==dev);
                state.banks[i]=const_cast<ggml_tensor *>(src);
                printf("loader_direct_weight=%s buffer=%s\n",src->name,ggml_backend_buffer_name(src->buffer));
                mapped+=len;
                continue;
            }
            auto buf=ggml_backend_dev_buffer_from_host_ptr(dev,src->data,len,len);
            GGML_ASSERT(buf);
            ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            auto *alias=ggml_dup_tensor(state.bank_context,src);
            ggml_format_name(alias,"direct_first.%s",src->name);
            ggml_backend_tensor_alloc(buf,alias,src->data);
            state.pinned_ranges.emplace_back(buf);
            state.banks[i]=alias;
            mapped+=len;
        }
        printf("direct_weight_layer=%d mapped_bytes=%zu\n",state.index,mapped);
        return;
    }
    int physical=std::getenv("PHONE_EXTRA_SLOTS") ? capacity+std::atoi(std::getenv("PHONE_EXTRA_SLOTS")) : capacity;
    state.select_after_routing=std::getenv("PHONE_ROW_SELECTIVE")!=nullptr;
    state.wait_one_slot=state.select_after_routing && (std::getenv("PHONE_WAIT_ONE_SLOT")!=nullptr || std::getenv("PHONE_FLASH_PARTIAL_PREFETCH")!=nullptr);
    if(getenv("PHONE_BANK_PHASE") && state.gate_reads){
        GGML_ASSERT(getenv("PHONE_FULL_BANK") && !state.phase_winners);
        state.wait_one_slot=false;
        if(state.index==1)printf("full_bank_phased_reads=1\n");
    }
    state.wait_winners=state.wait_one_slot && getenv("PHONE_WAIT_WINNERS");
    state.overlap_slot_reads=state.select_after_routing && (std::getenv("PHONE_SLOT_READS") || state.wait_one_slot);
    if(const char *width=std::getenv("PHONE_ROW_ROUTING")){
        const int rows=std::atoi(width);
        physical=state.select_after_routing?std::max(physical,8*rows):physical+8*(rows-1);
    }
    if(const char *setting=std::getenv("PHONE_PHYSICAL_SLOTS")){
        GGML_ASSERT(state.select_after_routing && std::getenv("PHONE_ROW_ROUTING"));
        physical=atoi(setting);
        // Layer zero has no incoming lookahead; its cold loads are on the critical path.
        if(state.index==0 && std::getenv("PHONE_FIRST_BANK"))physical=atoi(std::getenv("PHONE_FIRST_BANK"));
        if (const char *layers=getenv("PHONE_WIDE_LAYER_MASK")) {
            if (state.index < 64 && (strtoull(layers, nullptr, 16) & (UINT64_C(1) << state.index))) physical=capacity;
        }

        if(const char *plan=getenv("PHONE_FLASH_BALANCED_DECODE_BANKS")){
            GGML_ASSERT(strlen(plan)==80 && state.index<40 && capacity==64);
            const char field[]={plan[2*state.index],plan[2*state.index+1],0};
            physical=int(strtol(field,nullptr,16));
            GGML_ASSERT(physical==48 || physical==56 || physical==64);
        }
        if(const char *plan=getenv("PHONE_FLASH_SLOT_PLAN");plan && state.index>0){
            GGML_ASSERT(strlen(plan)==80 && state.index<40 && capacity==64);
            char field[]={plan[2*state.index],plan[2*state.index+1],0};
            char *end=nullptr;
            physical=strtol(field,&end,16);
            GGML_ASSERT(end==field+2 && physical>=64 && physical<=128);
            printf("flash_physical_layer=%d slots=%d\n",state.index,physical);
        }
        GGML_ASSERT(physical>=8*atoi(std::getenv("PHONE_ROW_ROUTING")) && physical<=128);
        if(state.index==0)printf("logical_capacity=%d physical_slots=%d\n",capacity,physical);
    }else GGML_ASSERT(physical>=capacity && physical<=128);
    if(getenv("PHONE_PAIRED_BANKS") && state.index>0 && state.index<40 && state.index!=20){
        GGML_ASSERT(state.select_after_routing && getenv("PHONE_COMPLETE_MAP") &&
            !getenv("PHONE_GROW_BANKS") && !getenv("PHONE_TEE_PROMPT") && !getenv("PHONE_DIRECT_LAYERS") &&
            !getenv("PHONE_PARALLEL_MISS") && !getenv("PHONE_BANK_MEMORY") && !getenv("PHONE_SLOT_READS") &&
            !getenv("PHONE_VICTIM"));
        physical*=2;GGML_ASSERT(physical<=128);
        state.bank_peer=&phone_router_layers.at(state.index<20?state.index+20:state.index-20);
    }
    state.slot_owner.assign(physical,-1);
    state.loading.assign(physical,0);
    state.slot_recent.assign(physical,0);
    if(state.bank_peer && state.bank_peer->bank_buffer){
        const auto &peer=*state.bank_peer;
        GGML_ASSERT(peer.slot_owner.size()==state.slot_owner.size());
        for(size_t i=0;i<4;++i){
            GGML_ASSERT((state.weights[i]==nullptr)==(peer.weights[i]==nullptr));
            if(state.weights[i])GGML_ASSERT(state.weights[i]->type==peer.weights[i]->type &&
                                            ggml_are_same_shape(state.weights[i],peer.weights[i]));
        }
        state.banks=peer.banks;
        state.combined_gate_up=peer.combined_gate_up;
        state.bank_buffer=peer.bank_buffer;
        if(state.index==21)printf("paired_banks=19 slots_per_pair=%d\n",physical);
    }else if(getenv("PHONE_ELASTIC_BANKS")){
        GGML_ASSERT(capacity==64 && physical<=64 && state.select_after_routing && !getenv("PHONE_GROW_BANKS"));
        state.elastic_base=physical;
        phone_allocate_bank_storage(state,64);
    }else{
        state.reusable_seed_buffer=state.index>0 && state.index<int(retained_experts.size()) &&
            getenv("PHONE_RETAIN_WEIGHTS") && getenv("PHONE_INITIAL_IO") && !getenv("PHONE_DEFER_DOWN") &&
            !getenv("PHONE_BANK_MEMORY") && !getenv("PHONE_GROW_BANKS");
        if(!state.reusable_seed_buffer || !restore_expert_bank(state))phone_allocate_bank_storage(state,physical);
        if(state.index>0 && state.index<int(upgrade_donor_experts.size()) && upgrade_donor_experts[state.index].buffer){
            auto donor=std::move(upgrade_donor_experts[state.index]);
            if(state.prior_seed_owners.empty() && donor.buffer && donor.weights==state.weights &&
               donor.combined!=nullptr && state.combined_gate_up!=nullptr &&
               donor.banks[2]!=nullptr && state.banks[2]!=nullptr &&
               !state.tiled_down && !state.interleaved_gate && !state.major_down &&
               donor.owners.size()<=state.slot_owner.size()){
                const size_t up_bytes=2*state.weights[0]->nb[2];
                const size_t dn_bytes=state.weights[2]->nb[2];
                for(size_t slot=0;slot<donor.owners.size();++slot){
                    if(donor.owners[slot]<0)continue;
                    memcpy(static_cast<char *>(state.combined_gate_up->data)+slot*state.combined_gate_up->nb[2],
                           static_cast<const char *>(donor.combined->data)+slot*donor.combined->nb[2],up_bytes);
                    memcpy(static_cast<char *>(state.banks[2]->data)+slot*state.banks[2]->nb[2],
                           static_cast<const char *>(donor.banks[2]->data)+slot*donor.banks[2]->nb[2],dn_bytes);
                }
                state.prior_seed_owners=std::move(donor.owners);
                state.prior_seed_owners.resize(state.slot_owner.size(),-1);
            }
        }
    }
}

void phone_distribute_slots(int allowance){
    int allocated=0,added=0;
    std::array<int,128> extra{};
    for(auto &s:phone_router_layers)if(s.elastic_base)allocated+=int(s.slot_owner.size())-s.elastic_base;
    for(;allocated+added+8<=allowance;added+=8){
        phone_router_state *best=nullptr;float priority=0;
        for(auto &s:phone_router_layers){
            if(!s.elastic_base || s.slot_owner.size()>=64 || !s.refills)continue;
            const float score=float(s.refills)/(1+extra[s.index]/8);
            if(score>priority){priority=score;best=&s;}
        }
        if(!best)break;
        const int width=int(best->slot_owner.size())+8;
        GGML_ASSERT(width<=64);
        best->slot_owner.resize(width,-1);
        best->slot_recent.resize(width,0);best->loading.resize(width,0);
        extra[best->index]+=8;
    }
    for(auto &s:phone_router_layers)s.refills=0;
    printf("elastic_staging_extra=%d added_slots=%d allowance=%d\n",allocated+added,added,allowance);
}

void phone_grow_busy_layers(int limit){
    const int64_t start=ggml_time_us();
    const bool from_prompt=getenv("PHONE_PROMPT_BANKS");
    std::vector<phone_router_state *> candidates;
    for(auto &s:phone_router_layers){
        s.track_refills=false;
        if(s.bank_buffer && s.slot_owner.size()<64 && (from_prompt?s.prompt_reuses>=0:s.refills!=0))candidates.push_back(&s);
    }
    std::stable_sort(candidates.begin(),candidates.end(),[from_prompt](const auto *a,const auto *b){return from_prompt?a->prompt_reuses>b->prompt_reuses:a->refills>b->refills;});
    candidates.resize(std::min(candidates.size(),size_t(std::max(limit,0))));
    size_t copied=0;
    for(auto *ptr:candidates){
        auto &s=*ptr;
        if(s.seed_jobs)dispatch_group_wait(s.seed_jobs,DISPATCH_TIME_FOREVER);
        dispatch_group_wait(s.pending,DISPATCH_TIME_FOREVER);
        GGML_ASSERT(s.pinned_ranges.empty() && s.select_after_routing && s.persistent_capacity==64);
        auto old_banks=s.banks;
        auto old_ctx=s.bank_context;
        auto old_buffer=s.bank_buffer;
        s.bank_context=ggml_init({ggml_tensor_overhead()*12,nullptr,true});
        s.banks.fill(nullptr);
        s.combined_gate_up=nullptr;s.page_down_storage=nullptr;s.page_sources.fill(nullptr);s.edge_sources.fill(nullptr);
        phone_allocate_bank_storage(s,64);
        for(size_t i=0;i<old_banks.size();++i){
            if(!old_banks[i] || (i==1 && old_banks[1]==old_banks[0]))continue;
            GGML_ASSERT(old_banks[i]->nb[2]==s.banks[i]->nb[2]);
            size_t slots=s.slot_owner.size();
            while(slots && s.slot_owner[slots-1]<0)--slots;
            size_t length=slots*old_banks[i]->nb[2];
            memcpy(s.banks[i]->data,old_banks[i]->data,length);
            copied+=length;
        }
        ggml_backend_buffer_free(old_buffer);
        ggml_free(old_ctx);
        s.slot_owner.resize(64,-1);
        s.slot_recent.resize(64,0);
        s.loading.resize(64,0);
        printf("grown_layer=%d recent_refills=%u\n",s.index,s.refills);
    }
    printf("grown_layers=%zu migration_bytes=%zu migration_us=%lld\n",candidates.size(),copied,(long long)(ggml_time_us()-start));
}
struct phone_storage_sample {
    std::atomic<uint64_t> pages{0},hot_pages{0},elapsed[3]{},calls[3]{};
    std::atomic<uint64_t> dest_pages{0},dest_hot{0},copy_us{0},touch_us{0};
};
static phone_storage_sample phone_io_sample;
struct phone_matched_sample { size_t source,offset,bytes,src_hot,dst_hot,pages;uint64_t read_us; };
static std::array<phone_matched_sample,4096> phone_matched;
static std::atomic<unsigned> phone_matched_count{0};
static std::atomic<bool> phone_foreground_reads{false};
extern "C" void phone_foreground_verify(){phone_foreground_reads.store(true);}
static std::atomic<bool> phone_first_verification{false};
extern "C" void phone_first_block(int active){phone_first_verification.store(active!=0);}

extern "C" void phone_reset_storage_sample(){
    auto &s=phone_io_sample;
    s.pages=0;s.hot_pages=0;s.dest_pages=0;s.dest_hot=0;s.copy_us=0;s.touch_us=0;
    for(int i=0;i<3;++i){s.elapsed[i]=0;s.calls[i]=0;}
    phone_matched_count=0;
}

extern "C" void phone_storage_report(){
    auto &m=phone_io_sample;
    if(getenv("PHONE_MATCHED_IO")){
        unsigned count=std::min<unsigned>(phone_matched_count.load(),phone_matched.size());
        for(unsigned i=0;i<count;++i){
            const auto &r=phone_matched[i];
            printf("matched_read=%zu offset=%zu bytes=%zu src_hot=%zu dst_hot=%zu pages=%zu read_us=%llu\n",
                   r.source,r.offset,r.bytes,r.src_hot,r.dst_hot,r.pages,(unsigned long long)r.read_us);
        }
    }
    printf("source_sample_pages=%llu source_incore_pages=%llu\n",(unsigned long long)m.pages.load(),(unsigned long long)m.hot_pages.load());
    printf("dest_sample_pages=%llu dest_incore_pages=%llu sampled_copy_us=%llu sampled_touch_us=%llu\n",
           (unsigned long long)m.dest_pages.load(),(unsigned long long)m.dest_hot.load(),
           (unsigned long long)m.copy_us.load(),(unsigned long long)m.touch_us.load());
    for(int i=0;i<3;++i)printf("source_class=%d samples=%llu read_us=%llu\n",i,(unsigned long long)m.calls[i].load(),(unsigned long long)m.elapsed[i].load());
}
extern "C" void *phone_io_file(const char *);
extern "C" void phone_io_submit(ggml_tensor **,const size_t *,void **,const size_t *,const size_t *,int,dispatch_group_t,void **,dispatch_group_t);
extern "C" void phone_io_flush(void **,dispatch_group_t);
static std::atomic<unsigned> phone_mtl_reads{0},phone_warm_fills{0};
struct phone_source {uintptr_t base;size_t length;int fd;int bypass_fd;void *metal_file;bool aligned;bool hot_mmap;bool map_reads;};
static std::atomic<uint64_t> phone_hot_bytes{0};
extern "C" void phone_read_report() {
    if(getenv("PHONE_FULL_BANK")){
        unsigned peak=0;int live_min=256,live_max=0,layers=0,capacity=0;
        for(auto &state:phone_router_layers){
            if(state.index<=0 || state.direct_weights || state.slot_owner.empty())continue;
            peak=std::max(peak,state.max_residency_union);
            int live=std::count_if(state.slot_owner.begin(),state.slot_owner.end(),[](int id){return id>=0;});
            live_min=std::min(live_min,live);live_max=std::max(live_max,live);++layers;capacity=state.slot_owner.size();
        }
        printf("final_bank_layers=%d min_live=%d max_live=%d peak_union=%u allocated_slots=%d\n",layers,live_min,live_max,peak,capacity);
    }
    if(std::getenv("PHONE_HOT_MMAP") || std::getenv("PHONE_MAP_READS") || getenv("PHONE_VERIFY_MAP_READ"))printf("hot_mmap_bytes=%llu\n",(unsigned long long)phone_hot_bytes.load());
    if(std::getenv("PHONE_ROW_SELECTIVE")){
        printf("selective_rows_active=1\n");
    }
    if(getenv("PHONE_WAIT_WINNERS")){
        unsigned blocks=0;for(const auto &s:phone_router_layers)blocks+=s.continuing_reads;
        printf("disk_reads_overlapped_gpu=%u\n",blocks);
    }
    if(getenv("PHONE_COLD_IO"))printf("cold_metal_fills=%u warm_buffered_fills=%u\n",phone_mtl_reads.load(),phone_warm_fills.load());
    if(getenv("PHONE_NEXT_ADVICE")){
        unsigned hints=0,hits=0;for(const auto &s:phone_router_layers){hints+=s.page_hints;hits+=s.hint_hits;}
        printf("early_page_hints=%u hints_used_within_8_rows=%u\n",hints,hits);
    }
    if(getenv("PHONE_READ_CONFIDENCE")){
        unsigned skipped=0,rows=0;
        for(const auto &state:phone_router_layers){skipped+=state.skipped_reads;rows+=state.confidence_rows;}
        printf("physical_prefetch_skipped=%u observed_rows=%u\n",skipped,rows);
    }
    if(std::getenv("PHONE_SLOT_READS")){
        unsigned waits=0,batches=0;
        for(auto &state:phone_router_layers){waits+=state.slot_barriers;batches+=state.block_batches;}
        printf("slot_read_batches=%u collision_barriers=%u\n",batches,waits);
    }
}
static std::vector<phone_source> phone_sources;
extern "C" void phone_enable_verify_map_reads(){
    for(auto &source:phone_sources)source.map_reads=true;
    printf("verify_mapped_sources=%zu\n",phone_sources.size());
}
extern "C" void phone_verify_file_mode(int mode){
    GGML_ASSERT(mode>=1 && mode<=3);
    if(const char *setting=getenv("PHONE_PROMPT_SLOT_BUDGET")){
        std::vector<phone_router_state*> banks;
        for(auto &s:phone_router_layers)if(s.index>0 && !s.direct_weights && !s.slot_owner.empty())banks.push_back(&s);
        std::stable_sort(banks.begin(),banks.end(),[](auto *a,auto *b){return a->copied<b->copied;});
        unsigned total=0,minimum=128,maximum=0;
        for(size_t rank=0;rank<banks.size();++rank){
            auto &s=*banks[rank];
            GGML_ASSERT(!s.bank_peer && s.persistent_capacity==64 && banks.size()>1);
            int center=atoi(setting),spread=std::min(center-64,int(s.slot_owner.size())-center);
            GGML_ASSERT(spread>=0);
            unsigned capacity=center-spread+int((2*spread*rank+(banks.size()-1)/2)/(banks.size()-1));
            dispatch_group_wait(s.pending,DISPATCH_TIME_FOREVER);
            for(size_t i=capacity;i<s.slot_owner.size();++i)if(s.slot_owner[i]>=0)s.id_slot[s.slot_owner[i]]=-1;
            s.slot_owner.resize(capacity);s.loading.resize(capacity);s.slot_recent.resize(capacity);
            total+=capacity;minimum=std::min(minimum,capacity);maximum=std::max(maximum,capacity);
        }
        printf("prompt_physical_slots_min=%u max=%u total=%u layers=%zu\n",minimum,maximum,total,banks.size());
    }
    for(auto &source:phone_sources){
        if(mode&1)GGML_ASSERT(fcntl(source.fd,F_NOCACHE,1)==0);
        if(mode&2)GGML_ASSERT(fcntl(source.fd,F_RDAHEAD,0)==0);
    }


    if(const char *rank=getenv("PHONE_FLASH_READ_RANK")){
        GGML_ASSERT(atoi(rank)>=1 && atoi(rank)<=64);
        setenv("PHONE_FLASH_ACTIVE_RANK",rank,1);
        printf("flash_prefetch_ranks=%d\n",atoi(rank));
    }
    if(getenv("PHONE_FLASH_CACHE_TRACE")){
        for(const auto &s:phone_router_layers){
            if(s.index<=0 || s.slot_owner.empty())continue;
            char owners[257]={};
            for(size_t i=0;i<s.slot_owner.size();++i)snprintf(owners+2*i,3,"%02x",std::max(0,s.slot_owner[i]));
            // Represent empty slots separately because expert 255 is valid.
            char valid[129]={};
            for(size_t i=0;i<s.slot_owner.size();++i)valid[i]=s.slot_owner[i]>=0?'1':'0';
            printf("flash_cache_seed layer=%d owners=%s valid=%s\n",s.index,owners,valid);
        }
        setenv("PHONE_FLASH_CACHE_TRACE_ACTIVE","1",1);
    }
    if(getenv("PHONE_DEFER_DOWN"))setenv("PHONE_DEFER_DOWN_ACTIVE","1",1);
    printf("verify_fd_mode=%d sources=%zu\n",mode,phone_sources.size());
}
static std::atomic<uint64_t> phone_disk_bytes{0};
extern "C" uint64_t phone_pread_bytes(){return phone_disk_bytes.load(std::memory_order_relaxed);}
void phone_register_source(const void * addr,size_t len,int fd) {
    char path[PATH_MAX];
    GGML_ASSERT(fcntl(fd,F_GETPATH,path)==0);
    int own=open(path,O_RDONLY);
    GGML_ASSERT(own>=0);
    if(!std::getenv("PHONE_BUFFERED_IO")) GGML_ASSERT(fcntl(own,F_NOCACHE,1)==0);
    if(std::getenv("PHONE_RANDOM_IO"))GGML_ASSERT(fcntl(own,F_RDAHEAD,0)==0);
    int bypass_fd=-1;
    if(getenv("PHONE_BYPASS_COLD")){
        bypass_fd=open(path,O_RDONLY);
        GGML_ASSERT(bypass_fd>=0 && fcntl(bypass_fd,F_NOCACHE,1)==0);
    }
    phone_sources.push_back({reinterpret_cast<uintptr_t>(addr),len,own,bypass_fd,(getenv("PHONE_METAL_IO") || getenv("PHONE_VERIFY_MTLIO") || getenv("PHONE_PREFILL_MTLIO"))?phone_io_file(path):nullptr,std::getenv("PHONE_ALIGNED_READ")!=nullptr,std::getenv("PHONE_HOT_MMAP")!=nullptr,std::getenv("PHONE_MAP_READS")!=nullptr});
}
// Gather small rows of a mapped table with concurrent aligned reads instead of page
// faults. A wide prompt batch needs ~16 rows per token from the 6.4 GB PLE table, and
// faulting them one at a time on one thread is bound by the SSD's single-request latency.
bool phone_gather_rows(const void *base,size_t stride,size_t row_bytes,const int32_t *rows,size_t count,void *out){
    if(phone_sources.empty() || !count)return false;
    const uintptr_t first=reinterpret_cast<uintptr_t>(base);
    const phone_source *file=nullptr;
    for(const auto &source:phone_sources){
        if(first>=source.base && first-source.base<source.length){file=&source;break;}
    }
    if(!file)return false;
    for(size_t i=0;i<count;++i){
        const size_t offset=first-file->base+size_t(rows[i])*stride;
        if(rows[i]<0 || offset+row_bytes>file->length)return false;
    }
    constexpr size_t block=4096;
    constexpr int lanes=32;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::atomic<uint64_t> bytes{0};
    auto lane=[&]{
        void *scratch=nullptr;
        if(posix_memalign(&scratch,block,2*block)){failed=true;return;}
        uint64_t read=0;
        for(size_t i;(i=next.fetch_add(1,std::memory_order_relaxed))<count && !failed;){
            const size_t offset=first-file->base+size_t(rows[i])*stride;
            const size_t aligned=offset-offset%block;
            const size_t span=(offset+row_bytes-aligned+block-1)/block*block;
            if(span>2*block || pread(file->fd,scratch,span,aligned)<ssize_t(offset+row_bytes-aligned)){failed=true;break;}
            memcpy(static_cast<char *>(out)+i*row_bytes,static_cast<char *>(scratch)+(offset-aligned),row_bytes);
            read+=span;
        }
        bytes+=read;
        free(scratch);
    };
    dispatch_apply_f(std::min<size_t>(lanes,count),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),
        &lane,[](void *context,size_t){(*static_cast<decltype(lane)*>(context))();});
    phone_disk_bytes.fetch_add(bytes,std::memory_order_relaxed);
    return !failed;
}
#include <sys/uio.h>
static std::atomic<uint64_t> phone_edge_read_count{0},phone_edge_fallback{0};
struct phone_fill_sample {
    int layer,step,slot,expert,projection;
    int64_t submit,start,read_at,read_done,finish;
    size_t bytes;
};
static std::array<phone_fill_sample,32768> phone_fill_samples{};
static std::atomic<unsigned> phone_fill_cursor{0};
// Router callback spans (kind 'P' forecast, 'S' selection) on the same clock as fill spans.
struct phone_route_event {char kind;int layer;int64_t begin,end;};
static std::array<phone_route_event,32768> phone_route_events{};
static std::atomic<unsigned> phone_route_cursor{0};
static bool phone_fill_tracing(int layer){
    static const bool active=getenv("PHONE_FILL_ACTIVE")!=nullptr,all=getenv("PHONE_FILL_ALL")!=nullptr;
    return active && (all || layer==14 || layer==35 || layer==18);
}
struct phone_route_scope {
    phone_route_event *event=nullptr;
    phone_route_scope(char kind,int layer){
        if(!phone_fill_tracing(layer))return;
        const unsigned i=phone_route_cursor.fetch_add(1,std::memory_order_relaxed);
        if(i<phone_route_events.size()){event=&phone_route_events[i];*event={kind,layer,ggml_time_us(),0};}
    }
    ~phone_route_scope(){if(event)event->end=ggml_time_us();}
};
extern "C" void phone_fill_reset(){phone_fill_cursor=0;phone_route_cursor=0;}
static thread_local phone_fill_sample *phone_current_fill=nullptr;
extern "C" void phone_fill_dump(){
    unsigned count=std::min<unsigned>(phone_fill_cursor.load(),phone_fill_samples.size());
    for(unsigned i=0;i<count;++i){
        const auto &v=phone_fill_samples[i];
        printf("fill_span layer=%d step=%d slot=%d id=%d proj=%d submit=%lld start=%lld pread=%lld returned=%lld finish=%lld bytes=%zu\n",
               v.layer,v.step,v.slot,v.expert,v.projection,(long long)v.submit,(long long)v.start,(long long)v.read_at,
               (long long)v.read_done,(long long)v.finish,v.bytes);
    }
    count=std::min<unsigned>(phone_route_cursor.load(),phone_route_events.size());
    for(unsigned i=0;i<count;++i){
        const auto &e=phone_route_events[i];
        printf("route_span kind=%c layer=%d begin=%lld end=%lld\n",e.kind,e.layer,(long long)e.begin,(long long)e.end);
    }
    fflush(stdout);
}
static void phone_store_major_down(const uint8_t *src,uint8_t *dst,size_t bytes){
    constexpr size_t expert_bytes=2048*16*18;
    GGML_ASSERT(bytes%expert_bytes==0);
    for(size_t off=0;off<bytes;off+=expert_bytes){
        for(int group=0;group<256;++group)for(int k=0;k<16;++k){
            uint8_t *stripe=dst+off+(k*256+group)*144;
            for(int r=0;r<8;++r){
                const uint8_t *block=src+off+((8*group+r)*16+k)*18;
                vst1q_u8(stripe+16*r,vld1q_u8(block+2));memcpy(stripe+128+2*r,block,2);
            }
        }
    }
}
static bool phone_read_into_slot(const void * src,void * dest,size_t bytes,bool page_slot=false,size_t striped_row=0,bool major=false,bool seed_direct=false) {
    GGML_ASSERT(!major || (!page_slot && !striped_row));
    auto store=[&](const void *read){
        if(major){phone_store_major_down((const uint8_t *)read,(uint8_t *)dest,bytes);return;}
        if(!striped_row){memcpy(dest,read,bytes);return;}
        GGML_ASSERT(bytes%striped_row==0);
        for(size_t j=0;j<bytes;j+=striped_row)memcpy((char *)dest+2*j,(const char *)read+j,striped_row);
    };
    if(phone_sources.empty()) return false;
    uintptr_t addr=reinterpret_cast<uintptr_t>(src);
    for(const auto & source:phone_sources) {
        if(addr<source.base || addr-source.base>source.length || bytes>source.length-(addr-source.base)) continue;
        if (source.map_reads) {
            store(src);
            phone_hot_bytes.fetch_add(bytes,std::memory_order_relaxed);
            return true;
        }
        if (source.hot_mmap) {
            static const size_t page = getpagesize();
            const uintptr_t first = addr - addr%page;
            const size_t span = addr-first+bytes;
            thread_local std::vector<char> pages;
            pages.resize((span+page-1)/page);
            if (mincore(reinterpret_cast<void *>(first),span,pages.data())==0 &&
                std::all_of(pages.begin(),pages.end(),[](char flags){return (flags & 1)!=0;})) {
                store(src);
                phone_hot_bytes.fetch_add(bytes,std::memory_order_relaxed);
                return true;
            }
        }
        size_t offset=addr-source.base, length=bytes, prefix=0;
        char *output=static_cast<char *>(dest);
        struct aligned_scratch {
            void *data=nullptr;
            size_t size=0;
            ~aligned_scratch(){free(data);}
        };
        thread_local aligned_scratch scratch;
        // Seed fills run before the verification descriptor switches to uncached I/O.
        const bool align_read=source.aligned && !(seed_direct && getenv("PHONE_BUFFERED_IO") &&
                        source.bypass_fd<0 && !striped_row && !major && !page_slot);
        bool edges=false;
        GGML_ASSERT(!striped_row || (source.aligned && !page_slot));
        if(align_read){
            const size_t page=getpagesize();
            prefix=offset%page;
            offset-=prefix;
            length=std::min(source.length-offset,(bytes+prefix+page-1)/page*page);
            edges=!major && !page_slot && getenv("PHONE_EDGE_READ") && prefix && reinterpret_cast<uintptr_t>(dest)%page==prefix && bytes>=2*page;
            if(page_slot){
                output=static_cast<char *>(dest)-prefix;
                GGML_ASSERT(reinterpret_cast<uintptr_t>(output)%page==0);
            }else{
                size_t alloc=edges?2*page:length;
                if(alloc>scratch.size){
                    free(scratch.data);
                    GGML_ASSERT(posix_memalign(&scratch.data,page,alloc)==0);
                    scratch.size=alloc;
                }
                output=static_cast<char *>(scratch.data);
            }
        }
        const char *read_target=std::getenv("PHONE_READ_TARGET");
        if((major || (read_target && atoi(read_target)==1)) && !align_read){
            if(length>scratch.size){
                free(scratch.data);
                GGML_ASSERT(posix_memalign(&scratch.data,getpagesize(),length)==0);
                scratch.size=length;
            }
            output=static_cast<char *>(scratch.data);
        }
        int sample_class=-1;
        int64_t sample_start=0;
        phone_matched_sample sampled{};
        bool matched=false;
        if(getenv("PHONE_MATCHED_IO") && phone_first_verification.load()){
            uint64_t hash=(addr-source.base)/512;
            hash^=hash>>30;hash*=0xbf58476d1ce4e5b9ull;
            hash^=hash>>27;hash*=0x94d049bb133111ebull;
            matched=((hash^(hash>>31))%8)==0;
        }
        if(std::getenv("PHONE_STORAGE_STATS")){
            thread_local unsigned calls=0;
            if(matched || (++calls%16)==1){
                static const size_t page=getpagesize();
                const uintptr_t first=addr-addr%page;
                const size_t span=addr-first+bytes,count=(span+page-1)/page;
                thread_local std::vector<char> flags;flags.resize(count);
                if(mincore((void *)first,span,flags.data())==0){
                    uint64_t hot=0;for(char status:flags)hot+=(status&1)!=0;
                    phone_io_sample.pages+=count;phone_io_sample.hot_pages+=hot;
                    sampled={size_t(&source-phone_sources.data()),addr-source.base,bytes,hot,0,count,0};
                    sample_class=hot==count?2:hot==0?0:1;
                    const uintptr_t target=(uintptr_t)dest,base=target-target%page;
                    const size_t dspan=target-base+bytes,dc=(dspan+page-1)/page;
                    flags.resize(dc);
                    if(mincore((void *)base,dspan,flags.data())==0){
                        uint64_t n=0;for(char f:flags)n+=(f&1)!=0;
                        phone_io_sample.dest_pages+=dc;phone_io_sample.dest_hot+=n;
                        sampled.dst_hot=n;
                    }
                    sample_start=ggml_time_us();
                }
            }
        }
        if(read_target && atoi(read_target)==2){
            const size_t page=getpagesize();
            auto *d=static_cast<volatile uint8_t *>(dest);
            for(size_t o=0;o<bytes;o+=page)d[o]=0;
            d[bytes-1]=0;
            if(sample_class>=0){const int64_t now=ggml_time_us();phone_io_sample.touch_us+=now-sample_start;sample_start=now;}
        }
        int read_fd=source.fd;
        if(source.bypass_fd>=0){
            const size_t page=getpagesize();
            const uintptr_t first=addr-addr%page;
            const size_t count=(addr-first+bytes+page-1)/page;
            thread_local std::vector<char> resident;
            resident.resize(count);
            if(mincore((void*)first,addr-first+bytes,resident.data())==0){
                const bool mostly_cold=std::count_if(resident.begin(),resident.end(),[](char flag){return (flag&1)!=0;})*4<count;
                if(mostly_cold)read_fd=source.bypass_fd;
            }
        }
        if(phone_current_fill){phone_current_fill->read_at=ggml_time_us();phone_current_fill->bytes+=length;}
        size_t done=0;
        if(edges){
            const size_t page=getpagesize(),first=page-prefix;
            const size_t middle=(bytes-first)/page*page,tail=bytes-first-middle;
            const size_t last_read=length-page-middle;
            GGML_ASSERT(last_read<=page && last_read>=tail);
            struct iovec vec[]={{output,page},{static_cast<char *>(dest)+first,middle},{output+page,last_read}};
            ssize_t got;
            do{got=preadv(read_fd,vec,last_read?3:2,offset);}while(got<0 && errno==EINTR);
            if(got==ssize_t(length)){
                memcpy(dest,output+prefix,first);
                if(tail)memcpy(static_cast<char *>(dest)+first+middle,output+page,tail);
                output=static_cast<char *>(dest);done=length;
                if(phone_edge_read_count.fetch_add(1,std::memory_order_relaxed)==0)printf("edge_aligned_body_bytes=%zu copied_edges=%zu\n",middle,first+tail);
            }else{
                ++phone_edge_fallback;
                if(scratch.size<length){
                    free(scratch.data);GGML_ASSERT(posix_memalign(&scratch.data,page,length)==0);scratch.size=length;
                }
                output=static_cast<char *>(scratch.data);
            }
        }
        if(!done && !major && align_read && !page_slot && getenv("PHONE_SCATTER_READ") && length>=bytes+prefix){
            const size_t tail=length-prefix-bytes;
            struct iovec parts[3];int n=0;
            if(prefix)parts[n++]={output,prefix};
            parts[n++]={dest,bytes};
            if(tail)parts[n++]={output+prefix,tail};
            ssize_t got;
            do{got=preadv(read_fd,parts,n,offset);}while(got<0 && errno==EINTR);
            if(got==ssize_t(length)){output=static_cast<char *>(dest);done=length;}
        }
        while(done<length){
            auto n=pread(read_fd,output+done,length-done,offset+done);
            if(n<0 && errno==EINTR)continue;
            GGML_ASSERT(n>0);
            done+=n;
        }
        if(phone_current_fill)phone_current_fill->read_done=ggml_time_us();
        if(sample_class>=0){
            phone_io_sample.calls[sample_class]++;
            sampled.read_us=ggml_time_us()-sample_start;
            phone_io_sample.elapsed[sample_class]+=sampled.read_us;
            if(matched){
                unsigned pos=phone_matched_count.fetch_add(1);
                if(pos<phone_matched.size())phone_matched[pos]=sampled;
            }
        }
        if(output+prefix!=dest && output!=dest){
            const int64_t start=sample_class>=0?ggml_time_us():0;
            store(output+prefix);
            if(sample_class>=0)phone_io_sample.copy_us+=ggml_time_us()-start;
        }
        phone_disk_bytes.fetch_add(length,std::memory_order_relaxed);
        return true;
    }
    GGML_ABORT("expert address outside registered GGUF mappings");
}
extern "C" void *phone_shared_prefill_dst(const ggml_tensor *);
extern "C" void phone_bind_prefill_ring_buffer(const ggml_tensor *,ggml_backend_buffer_t,int);
extern "C" void phone_wait_prefill_ring_slot(int);
static const ggml_tensor *phone_last_prefilled_dst=nullptr;
static void *phone_last_prefilled_ptr=nullptr;
void *phone_prefilled_base(const ggml_tensor *t){
    if(t && t==phone_last_prefilled_dst && phone_last_prefilled_ptr)return phone_last_prefilled_ptr;
    return phone_shared_prefill_dst(t);
}
extern "C" void phone_flash_layer_seeds(int,uint8_t *,int);
static void phone_refresh_prefill_bank(phone_router_state &state,int projection,const ggml_tensor *src,
                                      const char *staged,const std::vector<bool> &used){
    if(!getenv("PHONE_PREFILL_REFRESH_BANKS") || state.index<1 || state.index>=40 ||
       state.direct_weights || state.bank_peer || state.tiled_down || state.interleaved_gate ||
       state.weights[3] || !state.pending || !getenv("PHONE_FLASH_ROUTER"))return;
    for(int i=0;i<3;++i){
        if(!state.banks[i] || state.banks[i]->type!=state.weights[i]->type ||
           state.banks[i]->nb[1]!=state.weights[i]->nb[1])return;
    }
    GGML_ASSERT(projection>=0 && projection<3 && !(state.prefill_loaded_projections&(1u<<projection)));
    if(!state.prefill_loaded_projections){
        std::array<uint8_t,flash_preview::adapter_expert_count> ids;
        phone_flash_layer_seeds(state.index,ids.data(),std::max(flash_preview::trained_seed_count,state.persistent_capacity));
        std::array<bool,256> keep{};
        for(int i=0;i<state.persistent_capacity;++i)keep[ids[i]]=true;
        std::vector<int> victims;
        for(size_t slot=0;slot<state.slot_owner.size();++slot){
            int old=state.slot_owner[slot];
            if(old<0 || !keep[old])victims.push_back(slot);
        }
        std::stable_sort(victims.begin(),victims.end(),[&](int a,int b){return state.slot_recent[a]<state.slot_recent[b];});
        for(int i=0;i<state.persistent_capacity && state.prefill_replacements.size()<victims.size();++i){
            if(used[ids[i]] && state.id_slot[ids[i]]<0)
                state.prefill_replacements.emplace_back(ids[i],victims[state.prefill_replacements.size()]);
        }
    }
    auto *bank=state.banks[projection];
    const size_t bytes=src->nb[2], offset=projection==0 && state.combined_gate_up?bytes:0;
    if(state.prefill_replacements.size()>=8 && !getenv("PHONE_PREFILL_LAYER_ARCHIVE")){
        struct refresh_ctx { char * bank_base; size_t bank_stride; size_t offset; const char * staged; size_t bytes; const std::pair<int,int> * items; size_t count; size_t lanes; };
        const size_t lanes=std::min<size_t>(4,state.prefill_replacements.size());
        refresh_ctx ctx{static_cast<char *>(bank->data),bank->nb[2],offset,staged,bytes,state.prefill_replacements.data(),state.prefill_replacements.size(),lanes};
        dispatch_apply_f(lanes,dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0),&ctx,[](void *opaque,size_t lane){
            const auto &c=*static_cast<const refresh_ctx *>(opaque);
            const size_t b0=(c.count*lane)/c.lanes, b1=(c.count*(lane+1))/c.lanes;
            for(size_t i=b0;i<b1;++i){
                const auto [expert,slot]=c.items[i];
                memcpy(c.bank_base+slot*c.bank_stride+c.offset,c.staged+expert*c.bytes,c.bytes);
            }
        });
    }else{
        for(auto [expert,slot]:state.prefill_replacements){
            GGML_ASSERT(used[expert]);
            memcpy(static_cast<char *>(bank->data)+slot*bank->nb[2]+offset,staged+expert*bytes,bytes);
        }
    }
    state.prefill_loaded_projections|=1u<<projection;
    if(state.prefill_loaded_projections!=7)return;
    for(auto [expert,slot]:state.prefill_replacements){
        int old=state.slot_owner[slot];if(old>=0)state.id_slot[old]=-1;
        state.slot_owner[slot]=expert;state.id_slot[expert]=slot;state.slot_recent[slot]=++state.slot_epoch;
    }
    state.prefill_loaded_projections=0;state.prefill_replacements.clear();
}
static bool phone_use_wired_prefill_ring(){
#if TARGET_OS_IOS
    return true;
#else
    if(const char *env=getenv("PHONE_PREFILL_RING"))return atoi(env)!=0;
    static const bool ge_32gb=(uint64_t(sysconf(_SC_PHYS_PAGES))*uint64_t(getpagesize()))>=(32ULL<<30);
    // When PHONE_GPU_BANK is deferred (e.g. 33.6K..128K layerArchive prefill), the 3.75 GiB decode
    // banks are not resident during prefill and millie_flash_trim_prefill_reads() frees the ring
    // before decode banks allocate, so <32 GB Macs safely get zero-copy ring speed without page eviction.
    return ge_32gb || !getenv("PHONE_GPU_BANK");
#endif
}
// On iOS and >=32 GB Macs, gate/up/down stage directly into a 3-slot shared Metal buffer ring
// while Metal executes the previous projection (zero consume memcpy, zero intra-layer GPU drains).
// On <32 GB Macs (e.g. 24 GB unified memory where 3.75 GiB decode banks coexist with the 15.2 GB
// GGUF OS page cache), an unwired 144 MiB host read-ahead buffer avoids wiring 432 MiB out of the
// unified page cache while still overlapping pread with GPU compute.
struct prefill_read_ahead {
    struct copy_item { char * d; const char * s; };
    struct ring_slot {
        ggml_backend_buffer_t buf=nullptr;
        char *base=nullptr;
        size_t capacity=0;
        const ggml_tensor *weight=nullptr;
        std::array<bool,256> ready{};
        std::array<bool,256> disk_mask{};
        std::vector<copy_item> bank_items;
        int n_lanes=6;
        int slot_idx=0;
    };
    std::array<ring_slot,3> ring{};
    int staged_slot=-1;
    std::unique_ptr<uint8_t[]> host_buf;
    size_t host_cap=0;
    const ggml_tensor *host_weight=nullptr;
    std::array<bool,256> host_ready{};
    int host_lanes=6;
    dispatch_group_t pending=nullptr;

    void wait(){
        if(pending)dispatch_group_wait(pending,DISPATCH_TIME_FOREVER);
    }
    void cancel(){
        wait();
        staged_slot=-1;
        host_weight=nullptr;
        for(auto &r:ring)r.weight=nullptr;
    }
    void reset(){
        cancel();
        host_buf.reset();
        host_cap=0;
        phone_bind_prefill_ring_buffer(nullptr,nullptr,-1);
        phone_last_prefilled_dst=nullptr;
        phone_last_prefilled_ptr=nullptr;
        for(int s=0;s<3;++s){
            phone_wait_prefill_ring_slot(s);
            if(ring[s].buf){
                ggml_backend_buffer_free(ring[s].buf);
                ring[s].buf=nullptr;
            }
            ring[s].base=nullptr;
            ring[s].capacity=0;
            ring[s].bank_items.clear();
        }
        if(pending){dispatch_release(pending);pending=nullptr;}
    }
    bool ensure_slot(ggml_backend_t backend,int s,size_t needed){
        if(s<0 || s>=3 || !backend)return false;
        auto &rs=ring[s];
        if(needed<=rs.capacity && rs.buf && rs.base)return true;
        phone_wait_prefill_ring_slot(s);
#if TARGET_OS_IOS
        const size_t extra=needed>rs.capacity?(needed-rs.capacity):needed;
        const uint64_t guard=getenv("PHONE_PREFILL_LAYER_ARCHIVE")?(960ULL<<20):(800ULL<<20);
        if(os_proc_available_memory()<extra+guard)return false;
#endif
        if(rs.buf){
            ggml_backend_buffer_free(rs.buf);
            rs.buf=nullptr;rs.base=nullptr;rs.capacity=0;
        }
        ggml_backend_buffer_type_t buft=ggml_backend_dev_buffer_type(ggml_backend_get_device(backend));
        ggml_backend_buffer_t b=ggml_backend_buft_alloc_buffer(buft,needed);
        if(!b)return false;
        ggml_tensor dummy{};
        dummy.buffer=b;
        dummy.data=ggml_backend_buffer_get_base(b);
        void *shared=phone_shared_prefill_dst(&dummy);
        if(!shared){
            ggml_backend_buffer_free(b);
            return false;
        }
        rs.buf=b;
        rs.base=static_cast<char *>(shared);
        rs.capacity=needed;
        return true;
    }
    void start_ring(ggml_backend_t backend,int s,const ggml_tensor *source,
                    const std::array<bool,256> &desired,
                    phone_router_state *bank_state,int bank_proj){
        wait();
        staged_slot=-1;
        if(!backend || !source || source->ne[2]!=256 || s<0 || s>=3)return;
        const size_t stride=source->nb[2];
        const size_t total_bytes=256*stride;
        if(!total_bytes || total_bytes>160ULL*1024*1024)return;
        bool any=false;
        for(bool v:desired)if(v){any=true;break;}
        if(!any)return;
        if(!ensure_slot(backend,s,total_bytes))return;
        auto &rs=ring[s];
        rs.weight=source;
        rs.ready=desired;
        rs.disk_mask=desired;
        rs.bank_items.clear();
        rs.slot_idx=s;
        const bool short_prefill_experts=getenv("PHONE_SHORT_PREFILL_EXPERTS")!=nullptr || !getenv("PHONE_GPU_BANK");
        if(bank_state && bank_proj>=0 && bank_proj<3 && (getenv("PHONE_PREFILL_REUSE_BANKS") || short_prefill_experts) &&
           !bank_state->direct_weights && !bank_state->bank_peer && !bank_state->slot_owner.empty() &&
           !(bank_proj==2 && bank_state->tiled_down) && !getenv("PHONE_DEFER_DOWN_ACTIVE")){
            const auto *bank=bank_state->banks[bank_proj];
            if(bank && source->type==bank->type && source->nb[1]==bank->nb[1]){
                if(bank_state->seed_jobs)dispatch_group_wait(bank_state->seed_jobs,DISPATCH_TIME_FOREVER);
                if(bank_state->pending)dispatch_group_wait(bank_state->pending,DISPATCH_TIME_FOREVER);
                const size_t offset=(bank_proj==0 && bank_state->combined_gate_up)?stride:0;
                rs.bank_items.reserve(64);
                for(size_t expert=0;expert<256;++expert){
                    if(!desired[expert])continue;
                    const int slot=bank_state->id_slot[expert];
                    if(slot<0 || size_t(slot)>=bank_state->slot_owner.size() || bank_state->slot_owner[slot]!=int(expert) || bank_state->loading[slot])continue;
                    const char *cached=static_cast<const char *>(bank->data)+size_t(slot)*bank->nb[2]+offset;
                    rs.bank_items.push_back({rs.base+expert*stride,cached});
                    rs.disk_mask[expert]=false;
                }
            }
        }
        const char *read_env=getenv("PHONE_PREFILL_READ");
        rs.n_lanes=std::clamp(read_env?atoi(read_env):6,1,8);
        if(!pending)pending=dispatch_group_create();
        staged_slot=s;
        dispatch_group_async_f(pending,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&rs,[](void *arg){
            auto &slot=*static_cast<ring_slot *>(arg);
            phone_wait_prefill_ring_slot(slot.slot_idx);
            dispatch_apply_f(size_t(slot.n_lanes),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&slot,[](void *opaque,size_t lane){
                const auto &w=*static_cast<const ring_slot *>(opaque);
                const size_t stride=w.weight->nb[2];
                const size_t n_lanes=size_t(w.n_lanes);
                const size_t b0=(w.bank_items.size()*lane)/n_lanes;
                const size_t b1=(w.bank_items.size()*(lane+1))/n_lanes;
                for(size_t i=b0;i<b1;++i){
                    memcpy(w.bank_items[i].d,w.bank_items[i].s,stride);
                }
                const int e0=int((256*lane)/n_lanes);
                const int e1=int((256*(lane+1))/n_lanes);
                const char *src_base=static_cast<const char *>(w.weight->data);
                for(int id=e0;id<e1;){
                    if(!w.disk_mask[id]){++id;continue;}
                    int length=1;
                    while(length<16 && id+length<e1 && w.disk_mask[id+length])++length;
                    GGML_ASSERT(phone_read_into_slot(src_base+size_t(id)*stride,w.base+size_t(id)*stride,size_t(length)*stride));
                    id+=length;
                }
            });
        });
    }
    void start_host(const ggml_tensor *source,const std::array<bool,256> &desired,
                    phone_router_state *bank_state,int bank_proj){
        wait();
        host_weight=nullptr;
        if(!source || source->ne[2]!=256)return;
        const size_t stride=source->nb[2];
        const size_t total_bytes=256*stride;
        if(!total_bytes || total_bytes>160ULL*1024*1024)return;
        host_ready=desired;
        const bool short_prefill_experts=getenv("PHONE_SHORT_PREFILL_EXPERTS")!=nullptr || !getenv("PHONE_GPU_BANK");
        if(bank_state && bank_proj>=0 && bank_proj<3 && (getenv("PHONE_PREFILL_REUSE_BANKS") || short_prefill_experts) &&
           !bank_state->direct_weights && !bank_state->bank_peer && !bank_state->slot_owner.empty() &&
           !(bank_proj==2 && bank_state->tiled_down) && !getenv("PHONE_DEFER_DOWN_ACTIVE")){
            const auto *bank=bank_state->banks[bank_proj];
            if(bank && source->type==bank->type && source->nb[1]==bank->nb[1]){
                for(size_t expert=0;expert<256;++expert){
                    if(!host_ready[expert])continue;
                    const int slot=bank_state->id_slot[expert];
                    if(slot>=0 && size_t(slot)<bank_state->slot_owner.size() &&
                       bank_state->slot_owner[slot]==int(expert) && !bank_state->loading[slot]){
                        host_ready[expert]=false;
                    }
                }
            }
        }
        bool any=false;
        for(bool v:host_ready)if(v){any=true;break;}
        if(!any)return;
        if(total_bytes>host_cap || !host_buf){
            host_buf=std::make_unique<uint8_t[]>(total_bytes);
            host_cap=total_bytes;
        }
        host_weight=source;
        const char *read_env=getenv("PHONE_PREFILL_READ");
        host_lanes=std::clamp(read_env?atoi(read_env):6,1,8);
        if(!pending)pending=dispatch_group_create();
        dispatch_group_async_f(pending,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),this,[](void *arg){
            auto &self=*static_cast<prefill_read_ahead *>(arg);
            dispatch_apply_f(size_t(self.host_lanes),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&self,[](void *opaque,size_t lane){
                const auto &r=*static_cast<const prefill_read_ahead *>(opaque);
                const size_t stride=r.host_weight->nb[2];
                const int e0=int((256*lane)/size_t(r.host_lanes));
                const int e1=int((256*(lane+1))/size_t(r.host_lanes));
                const char *src_base=static_cast<const char *>(r.host_weight->data);
                char *dst_base=reinterpret_cast<char *>(r.host_buf.get());
                for(int id=e0;id<e1;){
                    if(!r.host_ready[id]){++id;continue;}
                    int length=1;
                    while(length<16 && id+length<e1 && r.host_ready[id+length])++length;
                    GGML_ASSERT(phone_read_into_slot(src_base+size_t(id)*stride,dst_base+size_t(id)*stride,size_t(length)*stride));
                    id+=length;
                }
            });
        });
    }
    void consume_host(const ggml_tensor *source,char *output,std::vector<bool> &remaining){
        if(!host_weight)return;
        wait();
        const bool match=(host_weight==source && host_buf!=nullptr);
        host_weight=nullptr;
        if(!match || !output)return;
        std::vector<int> hits;
        hits.reserve(128);
        for(size_t e=0;e<remaining.size() && e<256;++e){
            if(remaining[e] && host_ready[e]){
                hits.push_back(int(e));
                remaining[e]=false;
            }
        }
        if(hits.empty())return;
        const size_t stride=source->nb[2];
        const char *staged=reinterpret_cast<const char *>(host_buf.get());
        if(hits.size()>=12){
            struct host_copy_ctx { const int *ids; size_t count; const char *src; char *dst; size_t stride; size_t lanes; };
            const size_t lanes=std::min<size_t>(4,hits.size());
            host_copy_ctx ctx{hits.data(),hits.size(),staged,output,stride,lanes};
            dispatch_apply_f(lanes,dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0),&ctx,[](void *opaque,size_t lane){
                const auto &c=*static_cast<const host_copy_ctx *>(opaque);
                const size_t b0=(c.count*lane)/c.lanes;
                const size_t b1=(c.count*(lane+1))/c.lanes;
                for(size_t i=b0;i<b1;++i){
                    const size_t off=size_t(c.ids[i])*c.stride;
                    memcpy(c.dst+off,c.src+off,c.stride);
                }
            });
        }else{
            for(int id:hits){
                const size_t off=size_t(id)*stride;
                memcpy(output+off,staged+off,stride);
            }
        }
    }
    void start_next(ggml_backend_t backend,int s,const ggml_tensor *source,
                    const std::array<bool,256> &desired,
                    phone_router_state *bank_state,int bank_proj){
        if(phone_use_wired_prefill_ring())start_ring(backend,s,source,desired,bank_state,bank_proj);
        else start_host(source,desired,bank_state,bank_proj);
    }
};
static prefill_read_ahead prefill_reader;
void phone_trim_prefill_reads(){prefill_reader.reset();}
extern "C" void millie_flash_trim_prefill_reads(){prefill_reader.reset();}
static std::array<bool,256> phone_next_gate_seed_rows(int layer_idx){
    std::array<bool,256> rows{};
    if(getenv("PHONE_FLASH_ROUTER") && layer_idx>=1 && layer_idx<40){
        const int cap=flash_preview::resident_count(getenv("PHONE_RESIDENT64")?64:(getenv("PHONE_RESIDENT16")?16:32));
        const int n_seeds=std::clamp(cap,1,64);
        std::array<uint8_t,64> seeds{};
        phone_flash_layer_seeds(layer_idx,seeds.data(),n_seeds);
        for(int i=0;i<n_seeds;++i)rows[seeds[i]]=true;
    }else{
        rows.fill(true);
    }
    return rows;
}
void phone_kickoff_layer1_prefill_read(ggml_backend_t backend,const llama_model *model){
    if(!backend || !model || model->layers.size()<=1 || phone_sources.empty() || getenv("PHONE_PREFILL_MTLIO"))return;
    if(ggml_backend_dev_type(ggml_backend_get_device(backend))!=GGML_BACKEND_DEVICE_TYPE_GPU)return;
    const bool short_prefill_experts=getenv("PHONE_SHORT_PREFILL_EXPERTS")!=nullptr || !getenv("PHONE_GPU_BANK");
    if(!getenv("PHONE_PREFILL_READ_AHEAD") && !short_prefill_experts)return;
    const auto *next_gate=model->layers[1].ffn_gate_exps;
    if(!next_gate || next_gate->ne[2]!=256)return;
    const auto seed_rows=phone_next_gate_seed_rows(1);
    phone_router_state *ns=phone_router_layers.size()>1?&phone_router_layers[1]:nullptr;
    prefill_reader.start_next(backend,0,next_gate,seed_rows,ns,1);
}
bool phone_prefill_read(ggml_backend_t backend,const llama_model *model,const ggml_tensor *src,ggml_tensor *dst,const std::vector<bool>&used,int64_t n_tokens){
    if(phone_sources.empty() || ggml_backend_dev_type(ggml_backend_get_device(backend))!=GGML_BACKEND_DEVICE_TYPE_GPU)return false;
    phone_bind_prefill_ring_buffer(nullptr,nullptr,-1);
    auto *output=static_cast<char *>(phone_shared_prefill_dst(dst));
    if(!output && !getenv("PHONE_PREFILL_MTLIO"))return false;
    const bool prof_io=getenv("PHONE_PREFILL_IO_PROFILE")!=nullptr;
    const int64_t t_io0=prof_io?ggml_time_us():0;
    struct range {size_t start,size;};
    phone_router_state *resident_state=nullptr;
    int resident_projection=-1;
    const bool short_prefill_experts=getenv("PHONE_SHORT_PREFILL_EXPERTS")!=nullptr || !getenv("PHONE_GPU_BANK");
    if(output && (getenv("PHONE_PREFILL_REUSE_BANKS") || short_prefill_experts)){
        for(auto &state:phone_router_layers){
            auto it=std::find(state.weights.begin(),state.weights.end(),src);
            if(it==state.weights.end() || state.direct_weights || state.bank_peer || state.slot_owner.empty())continue;
            const size_t projection=it-state.weights.begin();
            const auto *bank=state.banks[projection];
            if(!bank || src->type!=bank->type || src->nb[1]!=bank->nb[1] ||
               (projection==2 && state.tiled_down) || getenv("PHONE_DEFER_DOWN_ACTIVE"))break;
            if(state.seed_jobs)dispatch_group_wait(state.seed_jobs,DISPATCH_TIME_FOREVER);
            if(state.pending)dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
            resident_state=&state;
            resident_projection=int(projection);
            break;
        }
    }
    int cur_layer=resident_state?resident_state->index:-1;
    int layer_projection=resident_projection;
    const ggml_tensor *next_up=resident_state?resident_state->weights[0]:nullptr;
    const ggml_tensor *next_down=resident_state?resident_state->weights[2]:nullptr;
    if((layer_projection<0 || cur_layer<0) && model && src->name[0]){
        int il=-1;
        if(sscanf(src->name,"blk.%d.",&il)==1 && il>=0 && size_t(il)<model->layers.size()){
            cur_layer=il;
            if(layer_projection<0){
                const auto &ml=model->layers[il];
                if(src==ml.ffn_gate_exps){layer_projection=1;next_up=ml.ffn_up_exps;}
                else if(src==ml.ffn_up_exps){layer_projection=0;next_down=ml.ffn_down_exps;}
                else if(src==ml.ffn_down_exps){layer_projection=2;}
            }
        }
    }
    const bool overlap=(layer_projection>=0) && output && (getenv("PHONE_PREFILL_READ_AHEAD") || short_prefill_experts) && !getenv("PHONE_PREFILL_MTLIO");
    const char *read_threads_env=getenv("PHONE_PREFILL_READ");
    const size_t threads=std::clamp(read_threads_env?atoi(read_threads_env):6,1,12);

    // Fast path: ping-pong ring hit (already staged in background while GPU ran previous split;
    // zero CPU-GPU synchronize and zero consume memcpy).
    if(overlap && prefill_reader.staged_slot>=0 && prefill_reader.ring[prefill_reader.staged_slot].weight==src){
        const int s=prefill_reader.staged_slot;
        prefill_reader.wait();
        prefill_reader.staged_slot=-1;
        auto &rs=prefill_reader.ring[s];
        rs.weight=nullptr;
        const int64_t t_after_consume=prof_io?ggml_time_us():0;
        std::vector<bool> remaining(used.size(),false);
        for(size_t e=0;e<used.size() && e<256;++e){
            if(used[e] && !rs.ready[e])remaining[e]=true;
        }
        if(resident_state){
            if(resident_state->pending)dispatch_group_wait(resident_state->pending,DISPATCH_TIME_FOREVER);
            const auto *bank=resident_state->banks[resident_projection];
            const size_t offset=(resident_projection==0 && resident_state->combined_gate_up)?src->nb[2]:0;
            for(size_t e=0;e<remaining.size();++e){
                if(!remaining[e])continue;
                const int slot=resident_state->id_slot[e];
                if(slot<0 || size_t(slot)>=resident_state->slot_owner.size() || resident_state->slot_owner[slot]!=int(e) || resident_state->loading[slot])continue;
                memcpy(rs.base+e*src->nb[2],static_cast<const char *>(bank->data)+size_t(slot)*bank->nb[2]+offset,src->nb[2]);
                remaining[e]=false;
            }
        }
        std::vector<range> ranges;
        for(size_t e=0;e<remaining.size();){
            if(!remaining[e]){++e;continue;}
            size_t start=e++;
            while(e<remaining.size() && remaining[e] && e-start<16)++e;
            ranges.push_back({start*src->nb[2],(e-start)*src->nb[2]});
        }
        if(!ranges.empty()){
            struct work {const std::vector<range> &ranges;const char *source;char *output;size_t threads;};
            work payload{ranges,static_cast<const char *>(src->data),rs.base,threads};
            dispatch_apply_f(std::min(threads,ranges.size()),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&payload,[](void *opaque,size_t thread){
                const auto &w=*static_cast<work *>(opaque);
                const size_t active_threads=std::min(w.threads,w.ranges.size());
                for(size_t j=thread;j<w.ranges.size();j+=active_threads){
                    const auto &r=w.ranges[j];
                    GGML_ASSERT(phone_read_into_slot(w.source+r.start,w.output+r.start,r.size));
                }
            });
        }
        const int64_t t_after_read=prof_io?ggml_time_us():0;
        if(resident_state)phone_refresh_prefill_bank(*resident_state,resident_projection,src,rs.base,used);
        phone_bind_prefill_ring_buffer(dst,rs.buf,s);
        phone_last_prefilled_dst=dst;
        phone_last_prefilled_ptr=rs.base;
        const int next_slot=(s+1)%3;
        std::array<bool,256> used_arr{};
        for(size_t e=0;e<used.size() && e<256;++e)used_arr[e]=used[e];
        if(layer_projection==1 && next_up){
            prefill_reader.start_ring(backend,next_slot,next_up,used_arr,resident_state,0);
        }else if(layer_projection==0 && next_down){
            prefill_reader.start_ring(backend,next_slot,next_down,used_arr,
                (resident_state && !resident_state->tiled_down)?resident_state:nullptr,2);
        }else if(layer_projection==2 && model && cur_layer>=1 && size_t(cur_layer+1)<model->layers.size()){
            const auto *next_gate=model->layers[cur_layer+1].ffn_gate_exps;
            if(next_gate && n_tokens>=16){
                const auto seed_rows=phone_next_gate_seed_rows(cur_layer+1);
                phone_router_state *ns=size_t(cur_layer+1)<phone_router_layers.size()?&phone_router_layers[cur_layer+1]:nullptr;
                prefill_reader.start_ring(backend,next_slot,next_gate,seed_rows,ns,1);
            }
        }
        if(prof_io){
            static uint64_t ring_hits=0,wait_us=0,fixup_us=0,refresh_us=0;
            const int64_t t_end=ggml_time_us();
            wait_us+=t_after_consume-t_io0;
            fixup_us+=t_after_read-t_after_consume;
            refresh_us+=t_end-t_after_read;
            if(++ring_hits%117==0){
                printf("prefill_ring_profile hits=%llu wait_ms=%.1f fixup_ms=%.1f refresh_ms=%.1f\n",
                       (unsigned long long)ring_hits,wait_us/1000.0,fixup_us/1000.0,refresh_us/1000.0);
            }
        }
        return true;
    }

    // Fallback / unwired host read-ahead / initial un-staged projection:
    if(phone_use_wired_prefill_ring() || !overlap)prefill_reader.cancel();
    ggml_backend_synchronize(backend);
    const int64_t t_sync=prof_io?ggml_time_us():0;
    std::vector<bool> remaining=used;
    if(resident_state){
        if(resident_state->pending)dispatch_group_wait(resident_state->pending,DISPATCH_TIME_FOREVER);
        const auto *bank=resident_state->banks[resident_projection];
        const size_t offset=resident_projection==0 && resident_state->combined_gate_up?src->nb[2]:0;
        struct copy_item { char * d; const char * s; };
        std::vector<copy_item> bank_items;
        bank_items.reserve(used.size());
        for(size_t expert=0;expert<used.size();++expert){
            if(!used[expert])continue;
            const int slot=resident_state->id_slot[expert];
            if(slot<0 || size_t(slot)>=resident_state->slot_owner.size() || resident_state->slot_owner[slot]!=int(expert) || resident_state->loading[slot])continue;
            const char *cached=static_cast<const char *>(bank->data)+size_t(slot)*bank->nb[2]+offset;
            bank_items.push_back({output+expert*src->nb[2], cached});
            remaining[expert]=false;
        }
        if(bank_items.size()>=16 && !getenv("PHONE_PREFILL_LAYER_ARCHIVE")){
            struct copy_ctx { const copy_item * items; size_t count; size_t stride; size_t lanes; };
            const size_t lanes=std::min<size_t>(4,bank_items.size());
            copy_ctx ctx{bank_items.data(),bank_items.size(),src->nb[2],lanes};
            dispatch_apply_f(lanes,dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0),&ctx,[](void *opaque,size_t lane){
                const auto &c=*static_cast<const copy_ctx *>(opaque);
                const size_t begin=(c.count*lane)/c.lanes;
                const size_t end=(c.count*(lane+1))/c.lanes;
                for(size_t i=begin;i<end;++i)memcpy(c.items[i].d,c.items[i].s,c.stride);
            });
        }else{
            for(const auto &it:bank_items)memcpy(it.d,it.s,src->nb[2]);
        }
    }
    const int64_t t_before_consume=prof_io?ggml_time_us():0;
    if(!phone_use_wired_prefill_ring())prefill_reader.consume_host(src,output,remaining);
    const int64_t t_after_consume=prof_io?ggml_time_us():0;
    std::vector<range> ranges;
    for(size_t e=0;e<remaining.size();){
        if(!remaining[e]){++e;continue;}
        size_t start=e++;
        while(e<remaining.size() && remaining[e] && e-start<16)++e;
        ranges.push_back({start*src->nb[2],(e-start)*src->nb[2]});
    }
    if(getenv("PHONE_PREFILL_MTLIO")){
        const auto source=(uintptr_t)src->data;
        for(const auto &file:phone_sources){
            if(!file.metal_file || source<file.base || source-file.base>file.length ||
               ggml_nbytes(src)>file.length-(source-file.base))continue;
            dispatch_group_t done=dispatch_group_create();void *batch=nullptr;
            for(const auto &r:ranges){
                size_t off=source-file.base+r.start;
                void *handle=file.metal_file;
                phone_io_submit(&dst,&r.start,&handle,&off,&r.size,1,done,&batch,nullptr);
            }
            phone_io_flush(&batch,done);dispatch_group_wait(done,DISPATCH_TIME_FOREVER);dispatch_release(done);
            static bool logged=false;if(!logged){logged=true;printf("prefill_metalio_active=1\n");}
            return true;
        }
        return false;
    }
    struct work {const std::vector<range> &ranges;const char *source;char *output;size_t threads;};
    work payload{ranges,static_cast<const char *>(src->data),output,threads};
    if(!ranges.empty()){
        dispatch_apply_f(std::min(threads,ranges.size()),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&payload,[](void *opaque,size_t thread){
            const auto &w=*static_cast<work *>(opaque);
            const size_t active_threads=std::min(w.threads,w.ranges.size());
            for(size_t j=thread;j<w.ranges.size();j+=active_threads){
                const auto &r=w.ranges[j];
                GGML_ASSERT(phone_read_into_slot(w.source+r.start,w.output+r.start,r.size));
            }
        });
    }
    const int64_t t_after_read=prof_io?ggml_time_us():0;
    if(resident_state)phone_refresh_prefill_bank(*resident_state,resident_projection,src,output,used);
    phone_last_prefilled_dst=dst;
    phone_last_prefilled_ptr=output;
    if(overlap){
        std::array<bool,256> used_arr{};
        for(size_t e=0;e<used.size() && e<256;++e)used_arr[e]=used[e];
        if(layer_projection==1 && next_up){
            prefill_reader.start_next(backend,0,next_up,used_arr,resident_state,0);
        }else if(layer_projection==0 && next_down){
            prefill_reader.start_next(backend,0,next_down,used_arr,
                (resident_state && !resident_state->tiled_down)?resident_state:nullptr,2);
        }else if(layer_projection==2 && model && cur_layer>=1 && size_t(cur_layer+1)<model->layers.size()){
            const auto *next_gate=model->layers[cur_layer+1].ffn_gate_exps;
            if(next_gate && n_tokens>=16){
                const auto seed_rows=phone_next_gate_seed_rows(cur_layer+1);
                phone_router_state *ns=size_t(cur_layer+1)<phone_router_layers.size()?&phone_router_layers[cur_layer+1]:nullptr;
                prefill_reader.start_next(backend,0,next_gate,seed_rows,ns,1);
            }
        }
    }
    if(prof_io){
        static uint64_t calls=0,sync_us=0,bank_reuse_us=0,consume_us=0,direct_us=0,refresh_us=0;
        const int64_t t_end=ggml_time_us();
        sync_us+=t_sync-t_io0;
        bank_reuse_us+=t_before_consume-t_sync;
        consume_us+=t_after_consume-t_before_consume;
        direct_us+=t_after_read-t_after_consume;
        refresh_us+=t_end-t_after_read;
        if(++calls%39==0){
            printf("prefill_io_profile calls=%llu sync_ms=%.1f bank_reuse_ms=%.1f consume_ms=%.1f direct_read_ms=%.1f refresh_ms=%.1f\n",
                   (unsigned long long)calls,sync_us/1000.0,bank_reuse_us/1000.0,consume_us/1000.0,direct_us/1000.0,refresh_us/1000.0);
        }
    }
    static bool logged=false;
    if(!logged){logged=true;printf("prefill_direct_read_threads=%zu\n",threads);}
    return true;
}
// Immutable source bytes. An unused hint may be evicted without touching bank residency.
struct phone_hint_bytes {
    const char *address=nullptr;
    std::vector<uint8_t> data;
    bool reading=false,claimed=false;
    uint64_t stamp=0;
};
static std::array<phone_hint_bytes,12> phone_hint_cache;
static std::array<std::atomic<unsigned>,128> phone_hint_epochs{};
static std::mutex phone_hint_mutex;
static std::condition_variable phone_hint_cv;
static uint64_t phone_hint_clock=0,phone_hint_reads=0,phone_hint_hits=0,phone_hint_joins=0,phone_hint_wait=0;
static void phone_read_hint_blob(const ggml_tensor *w,int expert){
    if(!w)return;
    const size_t n=w->nb[2];
    const char *address=(const char *)w->data+expert*n;
    phone_hint_bytes *entry=nullptr;
    {
        std::lock_guard<std::mutex> lock(phone_hint_mutex);
        const int slots=getenv("PHONE_HINT_DEPTH")?12:4;
        for(int i=0;i<slots;++i){
            auto &b=phone_hint_cache[i];
            if(b.address==address)return;
            if(!b.reading && !b.claimed && (!entry || b.stamp<entry->stamp))entry=&b;
        }
        if(!entry)return;
        entry->address=address;entry->stamp=++phone_hint_clock;entry->reading=true;
        entry->data.resize(n);++phone_hint_reads;
    }
    bool ok=phone_read_into_slot(address,entry->data.data(),n);
    {
        std::lock_guard<std::mutex> lock(phone_hint_mutex);
        entry->reading=false;if(!ok)entry->address=nullptr;
    }
    phone_hint_cv.notify_all();
}
static bool phone_use_hint_blob(const char *address,void *out,size_t n){
    std::unique_lock<std::mutex> lock(phone_hint_mutex);
    for(auto &b:phone_hint_cache){
        if(b.address!=address || b.data.size()!=n || b.claimed)continue;
        b.claimed=true;
        if(b.reading){
            const int64_t begin=ggml_time_us();
            ++phone_hint_joins;phone_hint_cv.wait(lock,[&]{return !b.reading;});
            phone_hint_wait+=ggml_time_us()-begin;
        }
        if(!b.address){b.claimed=false;return false;}
        lock.unlock();memcpy(out,b.data.data(),n);lock.lock();
        b.claimed=false;b.address=nullptr;b.stamp=0;++phone_hint_hits;return true;
    }
    return false;
}
extern "C" void phone_hint_read_stats(){
    std::lock_guard<std::mutex> lock(phone_hint_mutex);
    printf("causal_reads=%llu hits=%llu joined=%llu join_us=%llu slots=%d\n",
        (unsigned long long)phone_hint_reads,(unsigned long long)phone_hint_hits,
        (unsigned long long)phone_hint_joins,(unsigned long long)phone_hint_wait,getenv("PHONE_HINT_DEPTH")?12:4);
}
struct phone_copy_job { phone_router_state * state; int expert; int slot; int first; int end; size_t offset; size_t chunk; phone_fill_sample *trace=nullptr; };
// Within each eight-output tile, keep sixteen coefficient bytes from
// neighbouring rows together. Every original Q4_0 scale is copied verbatim.
static void phone_tile_down_inplace(uint8_t *slot){
    alignas(64) std::array<uint8_t,8*16*18> row_tile;
    for(int row=0;row<2048;row+=8){
        auto *dst=slot+row*16*18;memcpy(row_tile.data(),dst,row_tile.size());
        for(int k=0;k<16;++k)for(int r=0;r<8;++r){
            const auto *source=row_tile.data()+(16*r+k)*18;
            auto *block=dst+144*k;
            vst1q_u8(block+16*r,vld1q_u8(source+2));memcpy(block+128+2*r,source,2);
        }
    }
}
static void phone_execute_copy(const phone_copy_job *job) {
    for(int i=job->first;i<job->end;++i) {
        auto * bank=job->state->banks[i];
        if(!bank) continue;
        auto * src=job->state->weights[i];
        size_t length=std::min(job->chunk,src->nb[2]-job->offset);
        const auto * address=static_cast<const char *>(src->data)+job->expert*src->nb[2]+job->offset;
        if(bank->type!=src->type){
            const size_t block_bytes=ggml_type_size(src->type);
            GGML_ASSERT(job->offset%block_bytes==0 && length%block_bytes==0);
            thread_local std::vector<uint8_t> staging;

            const size_t stride=8*ggml_type_size(bank->type);
            size_t offset=job->slot*bank->nb[2]+job->offset/block_bytes*stride;
            if(job->state->combined_gate_up && i==0)offset+=src->nb[2]/block_bytes*stride;
            auto *target=static_cast<uint8_t*>(bank->data)+offset;
            if(src->type==GGML_TYPE_IQ4_XS && bank->type==GGML_TYPE_IQ4_NL && std::getenv("PHONE_INPLACE_NL")){
                const size_t output=length/block_bytes*stride;
                auto *packed=target+output-length;
                GGML_ASSERT(phone_read_into_slot(address,packed,length));
                phone_expand_w4(packed,target,length/block_bytes,bank->type);
                continue;
            }
            staging.resize(length);
            GGML_ASSERT(phone_read_into_slot(address,staging.data(),length));
            if(src->type==GGML_TYPE_Q4_K)phone_unpack_affine(staging.data(),target,length/block_bytes);
            else phone_expand_w4(staging.data(),target,length/block_bytes,bank->type);
            continue;
        }
        size_t target=job->slot*bank->nb[2]+job->offset;
        if(job->state->combined_gate_up && i==0)target+=src->nb[2];
        if(i<2 && job->state->interleaved_gate){
            GGML_ASSERT(job->offset==0 && length==src->nb[2]);
            GGML_ASSERT(phone_read_into_slot(address,(char*)bank->data+target,length,false,src->nb[1]));
            continue;
        }
        if(i==2 && job->state->tiled_down){
            GGML_ASSERT(job->offset==0 && length==src->nb[2]);
            auto *dst=static_cast<uint8_t*>(bank->data)+target;
            GGML_ASSERT(phone_read_into_slot(address,dst,length,job->state->page_sources[2]!=nullptr,0,job->state->major_down));
            if(!job->state->major_down)phone_tile_down_inplace(dst);
            continue;
        }
        if(getenv("PHONE_TILE_EXPERTS")){
            GGML_ASSERT(src->type==GGML_TYPE_Q4_0 && job->offset==0 && length==src->nb[2] && src->ne[1]%8==0);
            thread_local std::vector<uint8_t> temp;
            temp.resize(length);
            GGML_ASSERT(phone_read_into_slot(address,temp.data(),length));
            auto *d=(uint8_t*)bank->data+target;
            const size_t blocks=src->ne[0]/32;
            for(int row=0;row<src->ne[1];row+=8){
                for(size_t b=0;b<blocks;++b){
                    unsigned char *tile=d+((size_t(row)/8)*blocks+b)*144;
                    for(int j=0;j<8;++j){
                        auto *q=temp.data()+(((size_t)row+j)*blocks+b)*18;
                        vst1q_u8(tile+16*j,vld1q_u8(q+2));
                        memcpy(tile+128+2*j,q,2);
                    }
                }
            }
            continue;
        }
        if(job->state->first_map){
            memcpy(static_cast<char *>(bank->data)+target,address,length);
            continue;
        }
        const bool page_slot=job->state->page_sources[i] && job->offset==0 && length==src->nb[2];
        if(getenv("PHONE_CAUSAL_READ") && job->offset==0 && length==src->nb[2] &&
           phone_use_hint_blob(address,static_cast<char *>(bank->data)+target,length))continue;
        if(!phone_sources.empty() && phone_read_into_slot(address,static_cast<char *>(bank->data)+target,length,page_slot)) continue;
        ggml_backend_tensor_set(bank,address,target,length);
    }
    if(job->state->gate_reads && job->first!=2){
        if(job->state->phase_winners)dispatch_group_leave(job->state->gate_slots[job->slot]);
        dispatch_group_leave(job->state->gate_reads);
    }
    if(job->state->wait_one_slot)dispatch_group_leave(job->state->slot_groups[job->slot]);
}
static void phone_copy_slot(void *ptr) {
    std::unique_ptr<phone_copy_job> job(static_cast<phone_copy_job *>(ptr));
    if(job->trace){phone_current_fill=job->trace;job->trace->start=ggml_time_us();}
    phone_execute_copy(job.get());
    if(job->trace){job->trace->finish=ggml_time_us();phone_current_fill=nullptr;}
}
// Blocking reads share one FIFO. A worker that finishes early can take any pending
// projection, including one submitted while another lane is stalled on storage.
class phone_pread_workers {
    struct item {phone_copy_job *job;dispatch_group_t pending;};
    std::mutex mutex;
    std::condition_variable work;
    std::deque<item> queued;
    std::vector<std::thread> threads;
    bool stopping=false;
public:
    explicit phone_pread_workers(unsigned n){
        threads.reserve(n);
        for(unsigned i=0;i<n;++i)threads.emplace_back([this]{
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
            for(;;){
                item next;
                {
                    std::unique_lock<std::mutex> guard(mutex);
                    work.wait(guard,[this]{return stopping || !queued.empty();});
                    if(queued.empty())return;
                    next=queued.front();queued.pop_front();
                }
                phone_copy_slot(next.job);
                dispatch_group_leave(next.pending);
            }
        });
        printf("dedicated_projection_readers=%u\n",n);
    }
    void submit(phone_copy_job *job,dispatch_group_t pending){
        dispatch_group_enter(pending);
        {
            std::lock_guard<std::mutex> guard(mutex);
            queued.push_back({job,pending});
        }
        work.notify_one();
    }
    ~phone_pread_workers(){
        {
            std::lock_guard<std::mutex> guard(mutex);stopping=true;
        }
        work.notify_all();
        for(auto &thread:threads)thread.join();
    }
};
struct phone_read_batch {
    std::vector<phone_copy_job> reads;
};
static void phone_copy_batch(void *ptr) {
    std::unique_ptr<phone_read_batch> batch(static_cast<phone_read_batch *>(ptr));
    for (const auto &read : batch->reads) phone_execute_copy(&read);
}
struct phone_async_read {
    struct aiocb request{};
    phone_copy_job fallback{};
    bool submitted=false;
};
struct phone_async_batch {
    std::vector<phone_async_read> jobs;
};
static std::atomic<uint64_t> phone_async_ok{0},phone_async_fallback{0};
static void phone_finish_async_reads(void *data){
    std::unique_ptr<phone_async_batch> batch(static_cast<phone_async_batch *>(data));
    for(auto &job:batch->jobs){
        auto *req=&job.request;
        if(job.submitted){
            const aiocb *wait_for[]={req};
            while(aio_error(req)==EINPROGRESS){
                if(aio_suspend(wait_for,1,nullptr)<0 && errno!=EINTR)usleep(20);
            }
            const ssize_t received=aio_return(req);
            if(received==ssize_t(req->aio_nbytes)){
                phone_disk_bytes+=received;++phone_async_ok;continue;
            }
        }
        ++phone_async_fallback;phone_execute_copy(&job.fallback);
    }
}
static void phone_submit_async_reads(phone_router_state &state,const std::pair<int,int> *misses,int count){
    auto batch=std::make_unique<phone_async_batch>();
    batch->jobs.reserve(count*4);
    // Reserve all request storage before passing any pointers to the kernel.
    for(int j=0;j<count;++j)for(int i=0;i<4;++i){
        auto *w=state.weights[i];auto *bank=state.banks[i];
        if(!w || !bank)continue;
        auto [expert,slot]=misses[j];
        batch->jobs.emplace_back();
        auto &job=batch->jobs.back();job.fallback={&state,expert,slot,i,i+1,0,SIZE_MAX};
        if(w->type!=bank->type)continue;
        const size_t length=w->nb[2];
        const uintptr_t addr=(uintptr_t)w->data+expert*length;
        const auto it=std::find_if(phone_sources.begin(),phone_sources.end(),[&](const phone_source &f){
            return addr>=f.base && addr-f.base<=f.length && length<=f.length-(addr-f.base);
        });
        if(it==phone_sources.end())continue;
        auto &req=job.request;req.aio_fildes=it->fd;req.aio_offset=addr-it->base;
        req.aio_buf=static_cast<char *>(bank->data)+slot*bank->nb[2]+(state.combined_gate_up && i==0?length:0);
        req.aio_nbytes=length;req.aio_sigevent.sigev_notify=SIGEV_NONE;
        job.submitted=aio_read(&req)==0;
    }
    dispatch_group_async_f(state.pending,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),batch.release(),phone_finish_async_reads);
}
extern "C" void phone_async_report(){
    printf("verify_async_reads=%llu fallback=%llu\n",(unsigned long long)phone_async_ok.load(),(unsigned long long)phone_async_fallback.load());
}
static std::atomic<unsigned> phone_advice_ok{0},phone_advice_error{0};
static void phone_advise_expert(const phone_router_state &state,int expert){
    for(auto *w:state.weights){
        if(!w)continue;
        const size_t length=w->nb[2];
        const uintptr_t address=(uintptr_t)w->data+expert*length;
        for(const auto &src:phone_sources){
            if(address<src.base || address-src.base>src.length || length>src.length-(address-src.base))continue;
            struct radvisory advice={(off_t)(address-src.base),(int)length};
            if(fcntl(src.fd,F_RDADVISE,&advice)==0)++phone_advice_ok;
            else ++phone_advice_error;
            break;
        }
    }
}
extern "C" unsigned phone_hint_owners(int l,uint64_t *bits){
    std::fill(bits,bits+4,0);
    for(int e:phone_router_layers.at(l).slot_owner)if(e>=0)bits[e/64]|=UINT64_C(1)<<(e%64);
    return phone_hint_epochs[l].load(std::memory_order_relaxed);
}
extern "C" void phone_hint_pages(int l,const float *scores,const uint64_t *owned,float threshold,unsigned epoch){
    int winner=-1;float best=threshold;
    std::array<float,256> peak;peak.fill(-INFINITY);
    for(int r=0;r<4;++r){
        const float *row=scores+r*256;
        std::array<float,256> order;
        std::copy(row,row+256,order.begin());
        std::nth_element(order.begin(),order.begin()+63,order.end(),std::greater<float>());
        for(int e=0;e<256;++e){
            if(owned[e/64]&(UINT64_C(1)<<(e%64)))continue;
            float score=row[e]-order[63];
            peak[e]=std::max(peak[e],score);
            if(score>best){best=score;winner=e;}
        }
    }
    if(winner>=0){
        auto &state=phone_router_layers.at(l);
        if(const char *depth=getenv("PHONE_HINT_DEPTH")){
            int ids[4],n=0,max_n=std::clamp(atoi(depth),1,4);
            for(;n<max_n;++n){
                auto it=std::max_element(peak.begin(),peak.end());
                if(*it<threshold)break;
                ids[n]=int(it-peak.begin());*it=-INFINITY;
            }
            const int *choices=ids;
            auto *st=&state;
            dispatch_apply(3,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t lane){
                for(int j=0;j<n;++j){
                    if(phone_hint_epochs[l].load(std::memory_order_acquire)!=epoch)break;
                    phone_read_hint_blob(st->weights[(lane+2)%3],choices[j]);
                }
            });
        }else if(const char *projection=getenv("PHONE_CAUSAL_READ")){
            if(atoi(projection)==3){for(int i:{2,0,1})phone_read_hint_blob(state.weights[i],winner);}
            else phone_read_hint_blob(state.weights[std::clamp(atoi(projection),0,2)],winner);
        }
        else phone_advise_expert(state,winner);
    }
}
static bool phone_load_metal(phone_router_state &s,int expert,int slot){
    ggml_tensor *banks[4];void *handles[4];size_t dst[4],src[4],length[4];int n=0;
    const char *cold=getenv("PHONE_COLD_IO");
    unsigned hot_pages=0,total_pages=0;
    for(int i=0;i<4;++i){
        auto *w=s.weights[i];if(!w)continue;
        if(w->type!=s.banks[i]->type)return false;
        const size_t len=w->nb[2];
        uintptr_t addr=(uintptr_t)w->data+expert*len;
        auto found=std::find_if(phone_sources.begin(),phone_sources.end(),[&](const phone_source &file){
            return addr>=file.base && addr-file.base<=file.length && len<=file.length-(addr-file.base);
        });
        if(found==phone_sources.end() || !found->metal_file)return false;
        if(cold){
            static const size_t page=getpagesize();
            char resident[128];uintptr_t start=addr-addr%page;
            size_t span=addr-start+len,count=(span+page-1)/page;
            if(count>sizeof(resident) || mincore((void *)start,span,resident)!=0)return false;
            total_pages+=count;
            for(size_t j=0;j<count;++j)hot_pages+=(resident[j]&1)!=0;
        }
        banks[n]=s.banks[i];handles[n]=found->metal_file;src[n]=addr-found->base;
        dst[n]=slot*banks[n]->nb[2]+(s.combined_gate_up && i==0?len:0);
        length[n++]=len;
    }
    if(!n)return false;
    if(cold && 100*(total_pages-hot_pages)<unsigned(atoi(cold))*total_pages){++phone_warm_fills;return false;}
    if(s.wait_one_slot && !s.slot_groups[slot])s.slot_groups[slot]=dispatch_group_create();
    phone_io_submit(banks,dst,handles,src,length,n,s.pending,s.collect_io?&s.io_batch:nullptr,s.wait_one_slot?s.slot_groups[slot]:nullptr);
    ++phone_mtl_reads;return true;
}
static dispatch_queue_t phone_read_queue(unsigned width){
    struct read_pool {
        std::array<dispatch_queue_t,12> queues{};
        std::atomic<unsigned> next{0};
        explicit read_pool(unsigned n){
            auto qos=dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INITIATED,0);
            for(unsigned i=0;i<n;++i)queues[i]=dispatch_queue_create("expert.file.read",qos);
            printf("expert_read_workers=%u\n",n);
        }
    };
    static read_pool pool(width);
    // Each serial lane gets work directly. No worker sleeps waiting for a permit.
    const unsigned lane=pool.next.fetch_add(1,std::memory_order_relaxed)%width;
    return pool.queues[lane];
}
static void phone_issue_copy(phone_router_state & state,int expert,int slot,bool only_down=false) {
    if((getenv("PHONE_METAL_IO") || state.collect_io) && (!state.wait_one_slot || getenv("PHONE_SLOT_METALIO")) && !state.gate_reads && !getenv("PHONE_TILE_EXPERTS") && phone_load_metal(state,expert,slot))return;
    if(const char *v=std::getenv("PHONE_ADVISE_COLD"))
        if(atoi(v)==2 || state.clock<=8)phone_advise_expert(state,expert);
    if(getenv("PHONE_FRONTIER_ACTIVE") && !only_down)printf("frontier_fill layer=%d step=%d id=%d\n",state.index,state.frontier_step,expert);
    const bool foreground=phone_foreground_reads.load(std::memory_order_relaxed);
    if(foreground){static std::atomic<bool> seen{false};if(!seen.exchange(true))printf("foreground_expert_reads=1\n");}
    auto queue=dispatch_get_global_queue(foreground?QOS_CLASS_USER_INTERACTIVE:QOS_CLASS_USER_INITIATED,0);
    auto submit=[&](int first,int end,size_t offset,size_t bytes){
        if(state.gate_reads && first!=2){
            dispatch_group_enter(state.gate_reads);
            if(state.phase_winners){
                if(!state.gate_slots[slot])state.gate_slots[slot]=dispatch_group_create();
                dispatch_group_enter(state.gate_slots[slot]);
            }
        }
        if(state.wait_one_slot){
            if(!state.slot_groups[slot])state.slot_groups[slot]=dispatch_group_create();
            dispatch_group_enter(state.slot_groups[slot]);
        }
        static const unsigned width=getenv("PHONE_READ_WORKERS")?std::clamp(atoi(getenv("PHONE_READ_WORKERS")),1,12):0;
        auto target=width?phone_read_queue(width):queue;
        auto *job=new phone_copy_job{&state,expert,slot,first,end,offset,bytes};
        if(phone_fill_tracing(state.index)){
            unsigned i=phone_fill_cursor.fetch_add(1,std::memory_order_relaxed);
            if(i<phone_fill_samples.size()){
                auto &v=phone_fill_samples[i];v.layer=state.index;v.step=state.clock;v.slot=slot;v.expert=expert;
                v.projection=first;v.submit=ggml_time_us();v.bytes=0;v.start=v.read_at=v.read_done=v.finish=0;job->trace=&v;
            }
        }
        static const unsigned dedicated=getenv("PHONE_PREAD_POOL")?std::clamp(atoi(getenv("PHONE_PREAD_POOL")),1,24):0;
        if(dedicated){static phone_pread_workers workers(dedicated);workers.submit(job,state.pending);}
        else dispatch_group_async_f(state.pending,target,job,phone_copy_slot);
    };
    if(state.defer_down){
        GGML_ASSERT(state.phase_winners && state.wait_one_slot && state.banks[2] && !state.banks[3]);
        if(only_down){
            GGML_ASSERT(state.unfetched_down.at(slot));state.unfetched_down[slot]=0;
            state.issued_slots[slot]=true;submit(2,3,0,SIZE_MAX);
            static bool seen=false;if(!seen){seen=true;puts("demand_down_winner_read=1");}
        }else{
            state.unfetched_down[slot]=!state.early_down[expert];
            submit(0,1,0,SIZE_MAX);submit(1,2,0,SIZE_MAX);
            if(!state.unfetched_down[slot])submit(2,3,0,SIZE_MAX);
        }
        return;
    }
    const char * split=std::getenv("PHONE_SPLIT_READ");
    if(!split) {
        submit(0,4,0,SIZE_MAX);
        return;
    }
    const size_t chunk=size_t(std::atoi(split))*1024;
    GGML_ASSERT(chunk>0);
    static const char *pair_gate_jobs=getenv("PHONE_PAIR_GATE_READS");
    if(pair_gate_jobs && state.banks[0] && state.banks[1] && !state.banks[3] &&
       state.weights[0]->nb[2]==state.weights[1]->nb[2] &&
       state.weights[0]->type==state.banks[0]->type && state.weights[1]->type==state.banks[1]->type){
        const size_t length=state.weights[0]->nb[2];
        auto gate=[&](){
            for(size_t offset=0;offset<length;offset+=chunk)submit(0,2,offset,chunk);
        };
        auto down=[&](){
            if(state.banks[2])for(size_t offset=0;offset<state.weights[2]->nb[2];offset+=chunk)
                submit(2,3,offset,chunk);
        };
        if(atoi(pair_gate_jobs)==2){down();gate();}else{gate();down();}
        return;
    }
    for(int i=0;i<4;++i) {
        auto * bank=state.banks[i];
        if(!bank) continue;
        const size_t block_bytes=ggml_type_size(state.weights[i]->type);
        const size_t step=bank->type==state.weights[i]->type?chunk:(chunk/block_bytes)*block_bytes;
        for(size_t offset=0;offset<state.weights[i]->nb[2];offset+=step)
            submit(i,i+1,offset,step);
    }
}
static int phone_schedule_slot(phone_router_state & state,int expert,const int * keep,int n, bool defer_read=false,const uint8_t *already_protected=nullptr) {
    auto & owners=state.slot_owner;
    int hit=-1;
    if(state.fast_router)hit=state.id_slot[expert];
    else{
        const auto it=std::find(owners.begin(),owners.end(),expert);
        if(it!=owners.end())hit=int(it-owners.begin());
    }
    auto &epoch=state.bank_peer && state.index>20?state.bank_peer->slot_epoch:state.slot_epoch;
    if(hit>=0){
        ++state.slot_hits;state.slot_recent[hit]=++epoch;return hit;
    }
    std::array<uint8_t,256> scratch_ids;
    auto *protected_ids=already_protected;
    if(state.victim_mode>=6 && !protected_ids){
        scratch_ids.fill(0);
        for(int j=0;j<n;++j)scratch_ids[keep[j]]=1;
        protected_ids=scratch_ids.data();
    }
    int slot=-1;
    if(state.bank_peer){
        auto &peer=*state.bank_peer;
        uint64_t oldest=UINT64_MAX;
        for(int i=0;i<int(owners.size());++i){
            int local=owners[i];
            int other=peer.slot_owner.empty()?-1:peer.slot_owner[i];
            if(local<0 && other<0){slot=i;break;}
            if(local>=0 && std::find(keep,keep+n,local)!=keep+n)continue;
            auto age=local>=0?state.slot_recent[i]:peer.slot_recent[i];
            if(age<oldest){slot=i;oldest=age;}
        }
        if(slot>=0 && !peer.slot_owner.empty() && peer.slot_owner[slot]>=0){
            // The paired layers are twenty graph barriers apart. All earlier GPU uses
            // have finished before the host services this layer's incoming prediction.
            dispatch_group_wait(peer.pending,DISPATCH_TIME_FOREVER);
            peer.id_slot[peer.slot_owner[slot]]=-1;peer.slot_owner[slot]=-1;
            ++state.shared_evictions;
        }
    }else for(int i=0;i<int(owners.size());++i) {
        const int old=owners[i];
        if(state.block_pins[i])continue;
        if(old<0){slot=i;break;}
        if((!state.select_after_routing && !state.nominated_at.empty() && state.nominated_at[old]) ||
           (state.victim_mode>=6 ? protected_ids[old]!=0 : std::find(keep,keep+n,old)!=keep+n)) continue;
        if(slot<0){slot=i;continue;}
        if(state.victim_mode && !state.nominated_at.empty()){
            const int other=owners[slot];
            const unsigned a=state.nominated_at[old],b=state.nominated_at[other];
            bool old_allowed=state.victim_mode==5?state.eligible_union[old]:bool(a);
            bool other_allowed=state.victim_mode==5?state.eligible_union[other]:bool(b);
            if(old_allowed!=other_allowed){if(!old_allowed)slot=i;continue;}
            if(state.victim_mode==5 && state.retention_score[old]!=state.retention_score[other]){
                if(state.retention_score[old]<state.retention_score[other])slot=i;
                continue;
            }
            if((state.victim_mode==4 || state.victim_mode>=6) && state.retention_score[old]!=state.retention_score[other]){
                if(state.retention_score[old]<state.retention_score[other])slot=i;
                continue;
            }
            if(state.victim_mode==2 && a!=b){if(a<b)slot=i;continue;}
            if(state.victim_mode==3 && state.demand_age[old]!=state.demand_age[other]){
                if(state.demand_age[old]<state.demand_age[other])slot=i;
                continue;
            }
        }
        if(state.slot_recent[i]<state.slot_recent[slot])slot=i;
    }
    if(slot>=0) {
        if(state.track_refills){
            if(state.evicted_at[expert] && state.copied+1-state.evicted_at[expert]<=32)++state.refills;
            if(owners[slot]>=0)state.evicted_at[owners[slot]]=state.copied+1;
        }
        if(state.grow_pins && slot>=state.pinned_slots)phone_pin_prefix(state,8*(slot/8+1));
        if (state.overlap_slot_reads) {
            if (state.issued_slots[slot]) {
                if(state.wait_one_slot)dispatch_group_wait(state.slot_groups[slot],DISPATCH_TIME_FOREVER);
                else{
                    dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
                    state.issued_slots.fill(false);
                }
                ++state.slot_barriers;
            }
            state.issued_slots[slot] = true;
        }
        state.slot_recent[slot]=++epoch;
        if(state.fast_router){
            if(owners[slot]>=0)state.id_slot[owners[slot]]=-1;
            state.id_slot[expert]=slot;
        }
        owners[slot]=expert;
        if(state.next_advice && state.hinted_at[expert]){
            if(state.clock+1-state.hinted_at[expert]<=8)++state.hint_hits;
            state.hinted_at[expert]=0;
        }
        ++state.copied;
        state.high_ids+=(expert>=64);
        for(auto * weight:state.weights) if(weight) state.bytes_copied+=weight->nb[2];
        state.loading[slot]=1;
        if(!defer_read)phone_issue_copy(state,expert,slot);
        return slot;
    }
    GGML_ABORT("all resident slots protected");
}
// Carry the unrestricted prompt's normalized expert mass into the logical and physical banks.
static void phone_stage_mass_order(ggml_tensor *out,const ggml_tensor *ids,const ggml_tensor *weights,int thread,int,void *context){
    if(thread!=0)return;
    auto &state=*static_cast<phone_router_state *>(context);
    GGML_ASSERT(ids->ne[0]==8 && ids->ne[1]==weights->ne[2] && weights->ne[1]==8);
    std::array<double,256> mass{};
    for(int64_t t=0;t<ids->ne[1];++t)for(int k=0;k<8;++k){
        int e;float w;
        memcpy(&e,(const char*)ids->data+t*ids->nb[1]+k*ids->nb[0],4);
        memcpy(&w,(const char*)weights->data+t*weights->nb[2]+k*weights->nb[1],4);
        GGML_ASSERT(e>=0 && e<256 && std::isfinite(w) && w>=0);
        memcpy((char*)out->data+t*out->nb[1]+k*out->nb[0],&e,4);mass[e]+=w;
    }
    phone_create_banks(state);
    if(state.direct_weights)return;
    auto order=std::array<int,256>{};
    std::iota(order.begin(),order.end(),0);
    int retain=std::min<int>(state.persistent_capacity,state.slot_owner.size());
    std::partial_sort(order.begin(),order.begin()+retain,order.end(),[&](int a,int b){
        return mass[a]==mass[b]?a<b:mass[a]>mass[b];
    });
    state.prompt_candidates.clear();
    for(int j=0;j<retain && mass[order[j]]>0;++j)state.prompt_candidates.push_back(order[j]);
}
struct phone_initial_io {
    std::array<const ggml_tensor *,4> weights;
    std::array<ggml_tensor *,4> banks;
    std::vector<int> sorted;
    int capacity,lanes;
    bool combined,interleaved,major,tiled;
    std::vector<int> destinations;
    std::vector<bool> present;
    void match_resident_slots(std::vector<int> &owners){
        if(std::none_of(owners.begin(),owners.end(),[](int id){return id>=0;}))return;
        std::vector<bool> occupied(owners.size());
        destinations.assign(sorted.size(),-1);
        present.assign(sorted.size(),false);
        for(size_t j=0;j<sorted.size();++j){
            auto it=std::find(owners.begin(),owners.end(),sorted[j]);
            if(it==owners.end())continue;
            const int slot=int(it-owners.begin());
            occupied[slot]=true;
            present[j]=true;
            destinations[j]=slot;
        }
        int next=0;
        for(int &slot:destinations)if(slot<0){
            while(occupied[next])++next;
            slot=next++;
        }
        std::fill(owners.begin(),owners.end(),-1);
    }
    int destination(int j)const{return destinations.empty()?j:destinations[j];}
    bool already_loaded(int j)const{return !present.empty() && present[j];}
};
static void phone_initial_io_lane(void *opaque,size_t lane){
    auto &job=*static_cast<phone_initial_io *>(opaque);
    const int first=job.capacity*lane/job.lanes,end=job.capacity*(lane+1)/job.lanes;
    for(int proj=0;proj<3;++proj){
        auto *w=job.weights[proj];auto *bank=job.banks[proj];size_t size=w->nb[2];
        for(int j=first;j<end;){
            if(job.already_loaded(j)){++j;continue;}
            const int slot=job.destination(j);
            int len=1;
            if(bank->nb[2]==size)while(j+len<end && job.sorted[j+len]==job.sorted[j]+len &&
                !job.already_loaded(j+len) && job.destination(j+len)==slot+len)++len;
            const char *src=(const char *)w->data+size*job.sorted[j];
            char *dst=(char *)bank->data+slot*bank->nb[2]+(job.combined && proj==0?size:0);
            GGML_ASSERT(phone_read_into_slot(src,dst,len*size,false,proj<2 && job.interleaved?w->nb[1]:0,proj==2 && job.major,getenv("PHONE_SEED_DIRECT")!=nullptr));
            if(proj==2 && job.tiled && !job.major)for(int k=0;k<len;++k)phone_tile_down_inplace((uint8_t *)dst+k*size);
            j+=len;
        }
    }
}
extern "C" void phone_begin_seeded_prompt(const llama_model *model,const uint8_t *seeds,size_t length,bool load_seed_weights){
    const int capacity=flash_preview::resident_count(getenv("PHONE_RESIDENT64")?64:32);
    const int seed_count=std::max(flash_preview::trained_seed_count,capacity);
    GGML_ASSERT(model && length==size_t(39*seed_count) && model->layers.size()>=40);
    const char *pipeline=getenv("PHONE_INITIAL_PIPELINE");
    const int worker_count=pipeline?std::clamp(atoi(pipeline),1,12):0;
    const bool overlap=worker_count && getenv("PHONE_OVERLAP_SEED");
    struct lane_task{phone_initial_io *job;size_t lane;};
    std::array<phone_initial_io,39> jobs{};
    std::array<lane_task,39*16> tasks{};
    std::array<dispatch_queue_t,12> queues{};
    dispatch_group_t ready=nullptr;
    if(worker_count){
        GGML_ASSERT(getenv("PHONE_INITIAL_IO"));
        ready=dispatch_group_create();
        auto qos=dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INITIATED,0);
        for(int i=0;i<worker_count;++i)queues[i]=dispatch_queue_create("initial.expert.read",qos);
    }
    uint64_t hash=1469598103934665603ull;
    for(int layer=1;layer<40;++layer){
        auto &s=phone_router_layers.at(layer);const auto &l=model->layers[layer];
        GGML_ASSERT(s.nominated_at.empty() && !s.copied);
        s.index=layer;s.used=8;s.weights={l.ffn_up_exps,l.ffn_gate_exps,l.ffn_down_exps,l.ffn_gate_up_exps};
        phone_create_banks(s);GGML_ASSERT(s.persistent_capacity==capacity);
        auto &order=s.admission_order;order.resize(256);s.nominated_at.assign(256,0);
        for(int j=0;j<capacity;++j){
            const int expert=seeds[(layer-1)*seed_count+j];
            GGML_ASSERT(!s.nominated_at[expert]);s.nominated_at[expert]=capacity-j;order[j]=expert;
            hash=(hash^uint64_t(expert))*1099511628211ull;
        }
        int n=capacity;for(int e=0;e<256;++e)if(!s.nominated_at[e])order[n++]=e;
        GGML_ASSERT(n==256);s.clock=capacity;s.active_ids.assign(order.begin(),order.begin()+capacity);
        if(!load_seed_weights)continue;
        if(!s.direct_weights){
            int physical=std::min(capacity,int(s.slot_owner.size()));
            if(const char *mode=getenv("PHONE_INITIAL_IO")){
                int lanes=std::clamp(atoi(mode),1,16);
                for(int j=0;j<3;++j)GGML_ASSERT(s.weights[j] && s.banks[j] && s.weights[j]->type==GGML_TYPE_Q4_0 && s.banks[j]->type==GGML_TYPE_Q4_0);
                GGML_ASSERT(!s.weights[3] && !getenv("PHONE_TILE_EXPERTS"));
                phone_initial_io job{s.weights,s.banks,std::vector<int>(order.begin(),order.begin()+physical),physical,lanes,
                                     s.combined_gate_up!=nullptr,s.interleaved_gate,s.major_down,s.tiled_down,{},{}};
                std::sort(job.sorted.begin(),job.sorted.end());
                if(!s.prior_seed_owners.empty())job.match_resident_slots(s.prior_seed_owners);
                if(overlap){
                    GGML_ASSERT(!s.bank_peer && !s.seed_jobs);
                    s.seed_jobs=dispatch_group_create();
                    struct pending_lane {std::shared_ptr<phone_initial_io> job;size_t lane;};
                    auto owned=std::make_shared<phone_initial_io>(job);
                    for(int lane=0;lane<lanes;++lane){
                        auto *task=new pending_lane{owned,size_t(lane)};
                        dispatch_group_async_f(s.seed_jobs,queues[((layer-1)*lanes+lane)%worker_count],task,[](void *arg){
                            std::unique_ptr<pending_lane> t(static_cast<pending_lane*>(arg));
                            phone_initial_io_lane(t->job.get(),t->lane);
                        });
                    }
                }else if(worker_count){
                    GGML_ASSERT(!s.bank_peer);
                    auto &saved=jobs[layer-1];saved=job;
                    for(int lane=0;lane<lanes;++lane){
                        auto &task=tasks[(layer-1)*16+lane];task={&saved,size_t(lane)};
                        dispatch_group_async_f(ready,queues[((layer-1)*lanes+lane)%worker_count],&task,[](void *arg){
                            auto &t=*static_cast<lane_task *>(arg);phone_initial_io_lane(t.job,t.lane);
                        });
                    }
                }else dispatch_apply_f(lanes,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&job,phone_initial_io_lane);
                for(int j=0;j<physical;++j){
                    int e=job.sorted[j],slot=job.destination(j);
                    s.slot_owner[slot]=e;s.id_slot[e]=slot;s.slot_recent[slot]=s.nominated_at[e];s.loading[slot]=0;
                    s.high_ids+=(e>=64);
                }
                s.slot_epoch=capacity;s.copied+=physical;
                for(int i=0;i<3;++i)s.bytes_copied+=s.weights[i]->nb[2]*physical;
            }else{
                for(int j=physical-1;j>=0;--j)phone_schedule_slot(s,order[j],order.data(),physical);
                dispatch_group_wait(s.pending,DISPATCH_TIME_FOREVER);
            }
            for(int j=0;j<physical;++j)GGML_ASSERT(std::count(s.slot_owner.begin(),s.slot_owner.end(),order[j])==1);
        }
    }
    if(worker_count){
        dispatch_group_wait(ready,DISPATCH_TIME_FOREVER);
        for(int i=0;i<worker_count;++i)dispatch_release(queues[i]);
        dispatch_release(ready);
        printf("initial_read_workers=%d overlap_by_layer=%d\n",worker_count,int(overlap));
    }
    if(getenv("PHONE_INITIAL_IO"))printf("initial_sorted_read_lanes=%s\n",getenv("PHONE_INITIAL_IO"));
    printf("initial_seed_layers=39 residents=%d seed_hash=%016llx\n",capacity,(unsigned long long)hash);
}
extern "C" void phone_finish_full_bank(){
    for(auto &s:phone_router_layers){
        if(s.index<=0 || s.nominated_at.empty() || s.direct_weights)continue;
        int live=0;
        for(auto &e:s.slot_owner)if(e>=0){
            if(s.nominated_at[e])++live;
            else{s.id_slot[e]=-1;e=-1;}
        }
        GGML_ASSERT(live==s.persistent_capacity);
    }
}
extern "C" void phone_stream_prompt_state(int tokens){
    int layers=0;uint64_t digest=1469598103934665603ull;int smallest=256,largest=0;
    for(const auto &s:phone_router_layers){
        if(s.index<=0 || s.nominated_at.size()!=256)continue;
        ++layers;int active=0;
        for(auto age:s.nominated_at){digest=(digest^age)*1099511628211ull;active+=(age!=0);}
        smallest=std::min(smallest,active);largest=std::max(largest,active);
    }
    GGML_ASSERT(layers==39 && smallest>=8);
    if(getenv("PHONE_FULL_BANK")){
        unsigned peak=0;for(const auto &s:phone_router_layers)peak=std::max(peak,s.max_residency_union);
        printf("full_weight_banks=39 max_prompt_union=%u\n",peak);
    }
    if(getenv("PHONE_FULL_INITIAL"))GGML_ASSERT(smallest==largest && smallest==(flash_preview::resident_count(getenv("PHONE_RESIDENT64")?64:32)));
    printf("stream_prompt_layers=%d rows=%d min_residents=%d max_residents=%d residency_hash=%016llx\n",
           layers,tokens,smallest,largest,(unsigned long long)digest);
}
extern "C" void phone_finish_prompt_mass(int tokens){
    GGML_ASSERT(tokens>8);
    int layers=0;uint64_t fingerprint=1469598103934665603ull;
    const int lanes=getenv("PHONE_HANDOFF_LANES")?std::clamp(atoi(getenv("PHONE_HANDOFF_LANES")),1,8):1;
    const auto started=ggml_time_us();
    std::vector<dispatch_group_t> staging;
    auto join=[&](){for(auto group:staging)dispatch_group_wait(group,DISPATCH_TIME_FOREVER);staging.clear();};
    for(auto &s:phone_router_layers){
        if(!s.mass_ids)continue;
        auto *ids=s.mass_ids,*weights=s.mass_weights;
        GGML_ASSERT(ids->ne[0]==8 && ids->ne[1]==tokens && weights->ne[0]==1 && weights->ne[1]==8 && weights->ne[2]==tokens);
        GGML_ASSERT(ids->type==GGML_TYPE_I32 && weights->type==GGML_TYPE_F32);
        std::vector<uint8_t> indices(ggml_nbytes(ids)),values(ggml_nbytes(weights));
        ggml_backend_tensor_get(ids,indices.data(),0,indices.size());
        ggml_backend_tensor_get(weights,values.data(),0,values.size());
        std::array<double,256> mass{};
        for(int t=0;t<tokens;++t)for(int k=0;k<8;++k){
            int e;float weight;
            memcpy(&e,indices.data()+t*ids->nb[1]+k*ids->nb[0],4);
            memcpy(&weight,values.data()+t*weights->nb[2]+k*weights->nb[1],4);
            GGML_ASSERT(e>=0 && e<256 && std::isfinite(weight) && weight>=0);
            mass[e]+=weight;
        }
        if(getenv("PHONE_CALIBRATE_INITIAL")){
            printf("calibration_mass layer=%d",s.index);
            for(double value:mass)printf(" %.8g",value);
            printf("\n");
        }
        phone_create_banks(s);
        auto &order=s.admission_order;order.resize(256);std::iota(order.begin(),order.end(),0);
        int n=s.persistent_capacity;
        std::partial_sort(order.begin(),order.begin()+n,order.end(),[&](int a,int b){
            return mass[a]==mass[b]?a<b:mass[a]>mass[b];
        });
        s.nominated_at.assign(256,0);
        s.clock=n;s.active_ids.assign(order.begin(),order.begin()+n);
        for(int j=0;j<n;++j){
            s.nominated_at[order[j]]=n-j;
            fingerprint=(fingerprint^uint64_t(order[j]))*1099511628211ull;
        }
        if(getenv("PHONE_PROMPT_TEE") && !s.direct_weights){
            GGML_ASSERT(s.prompt_projections==7);
            for(size_t j=0;j<s.prompt_candidates.size();++j)GGML_ASSERT(s.slot_owner[j]==order[j]);
        }
        if(!s.direct_weights){
            int physical=std::min<int>(n,s.slot_owner.size());
            for(int j=physical-1;j>=0;--j)phone_schedule_slot(s,order[j],order.data(),physical);
            staging.push_back(s.pending);
            if(int(staging.size())==lanes)join();
        }
        s.mass_ids=nullptr;s.mass_weights=nullptr;++layers;
    }
    join();
    printf("prompt_handoff_us=%lld layers_in_flight=%d\n",(long long)(ggml_time_us()-started),lanes);
    GGML_ASSERT(layers==39);
    printf("prompt_mass_layers=%d rows=%d residency_hash=%016llx\n",layers,tokens,(unsigned long long)fingerprint);
}
extern "C" void phone_seed_cpu_rows(int layer,const ggml_tensor *ids){
    if(layer==0 && getenv("PHONE_DIRECT_FIRST"))return;
    if(layer<0 || layer>=int(phone_router_layers.size()))return;
    auto &s=phone_router_layers[layer];
    if(s.prefill_seen || !s.weights[2] || s.used!=8 || ids->type!=GGML_TYPE_I32 || ids->ne[0]!=8)return;
    s.prefill_seen=true;
    phone_create_banks(s);
    if(s.direct_weights)return;
    const int keep=std::clamp(atoi(getenv("PHONE_CAPTURE_BANK")?getenv("PHONE_CAPTURE_BANK"):getenv("PHONE_PREFILL_BANK")),1,std::min(32,(int)s.slot_owner.size()));
    std::array<int,256> count{},rank{};
    std::iota(rank.begin(),rank.end(),0);
    const int tail=getenv("PHONE_TEE_TAIL")?std::clamp(atoi(getenv("PHONE_TEE_TAIL")),1,32):8;
        for(int t=std::max(0,(int)ids->ne[1]-tail);t<ids->ne[1];++t){
        auto *row=(const int32_t *)((const char *)ids->data+t*ids->nb[1]);
        for(int j=0;j<8;++j){GGML_ASSERT(row[j]>=0 && row[j]<256);count[row[j]]+=t+3>=ids->ne[1]?2:1;}
    }
    std::partial_sort(rank.begin(),rank.begin()+keep,rank.end(),[&](int a,int b){
        return count[a]==count[b]?a<b:count[a]>count[b];
    });
    for(int j=0;j<keep && count[rank[j]];++j)phone_schedule_slot(s,rank[j],rank.data(),keep);
    dispatch_group_wait(s.pending,DISPATCH_TIME_FOREVER);
    if(layer==0)printf("prefill_cpu_seed=%d rows=%lld\n",keep,(long long)ids->ne[1]);
}
struct phone_seed_copy {
    const uint8_t *src;
    uint8_t *dst;
    size_t bytes,stride,step;
    std::vector<int> experts;
    bool read_file;
};
static void phone_seed_lane(void *opaque,size_t lane){
    const auto &job=*static_cast<const phone_seed_copy *>(opaque);
    for(size_t i=lane;i<job.experts.size();i+=job.step){
        auto *src=job.src+job.experts[i]*job.bytes;
        auto *dst=job.dst+i*job.stride;
        if(job.read_file){GGML_ASSERT(phone_read_into_slot(src,dst,job.bytes));}
        else memcpy(dst,src,job.bytes);
    }
}
static void phone_seed_background(void *opaque){
    std::unique_ptr<phone_seed_copy> job(static_cast<phone_seed_copy *>(opaque));
    phone_seed_lane(job.get(),0);
}
static void phone_wait_seed(phone_router_state &s){
    if(!s.seed_jobs)return;
    dispatch_group_wait(s.seed_jobs,DISPATCH_TIME_FOREVER);
    dispatch_release(s.seed_jobs);s.seed_jobs=nullptr;
}
extern "C" void phone_finish_seed_copies(){
    for(auto &s:phone_router_layers)phone_wait_seed(s);
}
// Finish reads while their source and destination tensors are still alive.
static void release_flash_banks(bool retain){
    phone_trim_prefill_reads();
    dispatch_group_wait(phone_reads,DISPATCH_TIME_FOREVER);
    for(auto &layer:phone_router_layers){
        phone_wait_seed(layer);
        auto release_group=[](dispatch_group_t group){
            if(group){dispatch_group_wait(group,DISPATCH_TIME_FOREVER);dispatch_release(group);}
        };
        release_group(layer.pending);
        release_group(layer.gate_reads);
        for(auto group:layer.slot_groups)release_group(group);
        for(auto group:layer.gate_slots)release_group(group);
        if(retain)retain_expert_bank(layer);
        layer.pinned_ranges.clear();
        if(layer.bank_buffer){
            if(layer.bank_peer)layer.bank_peer->bank_buffer=nullptr;
            ggml_backend_buffer_free(layer.bank_buffer);
        }
        if(layer.bank_context)ggml_free(layer.bank_context);
        layer=phone_router_state{};
    }
}

extern "C" void millie_flash_release_banks(){
    release_flash_banks(false);
    millie_flash_drop_retained_expert_banks();
}
extern "C" void millie_flash_finish_request(){release_flash_banks(true);}
extern "C" void millie_flash_prepare_bank_upgrade(){
    phone_trim_prefill_reads();
    dispatch_group_wait(phone_reads,DISPATCH_TIME_FOREVER);
    for(auto &layer:phone_router_layers){
        phone_wait_seed(layer);
        auto release_group=[](dispatch_group_t group){
            if(group){dispatch_group_wait(group,DISPATCH_TIME_FOREVER);dispatch_release(group);}
        };
        release_group(layer.pending);
        release_group(layer.gate_reads);
        for(auto group:layer.slot_groups)release_group(group);
        for(auto group:layer.gate_slots)release_group(group);
        layer.pinned_ranges.clear();
        if(layer.index>0 && layer.index<int(upgrade_donor_experts.size()) &&
           layer.bank_buffer && layer.combined_gate_up && !layer.tiled_down &&
           !layer.interleaved_gate && !layer.major_down && !layer.bank_peer &&
           !layer.prefill_loaded_projections && !layer.edge_sources[0] && !layer.page_down_storage){
            auto &donor=upgrade_donor_experts[layer.index];
            donor.buffer.reset(layer.bank_buffer);layer.bank_buffer=nullptr;
            donor.context.reset(layer.bank_context);layer.bank_context=nullptr;
            donor.banks=layer.banks;donor.combined=layer.combined_gate_up;donor.weights=layer.weights;
            donor.owners=std::move(layer.slot_owner);
            for(size_t slot=0;slot<donor.owners.size();++slot){
                if(layer.unfetched_down[slot])donor.owners[slot]=-1;
            }
        }
        if(layer.bank_buffer){
            if(layer.bank_peer)layer.bank_peer->bank_buffer=nullptr;
            ggml_backend_buffer_free(layer.bank_buffer);
        }
        if(layer.bank_context)ggml_free(layer.bank_context);
        layer=phone_router_state{};
    }
}
extern "C" void phone_archive_io_release(void *);
extern "C" void millie_flash_close_weight_sources(){
    millie_flash_drop_retained_expert_banks();
    for(auto &source:phone_sources){
        close(source.fd);
        if(source.bypass_fd>=0)close(source.bypass_fd);
        if(source.metal_file)phone_archive_io_release(source.metal_file);
    }
    phone_sources.clear();
}
void phone_tee_projection(const ggml_tensor *src,const ggml_tensor *ids,const int32_t *rows,const void *prefilled){
    int layer=-1;
    if(sscanf(src->name,"blk.%d.",&layer)!=1 || layer<0 || layer>=int(phone_router_layers.size()))return;
    auto &s=phone_router_layers[layer];
    int proj=0;
    for(;proj<4 && s.weights[proj]!=src;++proj){}
    if(proj==4 || s.prefill_seen || (s.prompt_projections&(1u<<proj)))return;
    phone_create_banks(s);
    if(s.copied || !s.combined_gate_up || src->type!=GGML_TYPE_Q4_0)return;
    if(getenv("PHONE_PROMPT_TEE") && s.prompt_candidates.empty())return;
    if(s.prompt_candidates.empty()){
        if(getenv("PHONE_PROMPT_CACHE_STATS") || getenv("PHONE_PROMPT_BANKS")){
            std::array<int,256> frequency{},last{};
            int clock=0,extra_reuses=0;
            for(int t=0;t<ids->ne[1];++t)for(int j=0;j<8;++j){
                int e=rows[t*ids->nb[1]/4+j*ids->nb[0]/4];++frequency[e];
                if(last[e]){
                    int newer=std::count_if(last.begin(),last.end(),[&](int time){return time>last[e];});
                    extra_reuses+=newer>=32 && newer<64;
                }
                last[e]=++clock;
            }
            s.prompt_reuses=extra_reuses;
            std::sort(frequency.rbegin(),frequency.rend());
            const int distinct=std::count_if(frequency.begin(),frequency.end(),[](int n){return n>0;});
            const int mid=std::accumulate(frequency.begin()+32,frequency.begin()+64,0);
            const int hot=std::accumulate(frequency.begin(),frequency.begin()+8,0);
            printf("prompt_cache_layer=%d rows=%lld distinct=%d rank33_64=%d lru_extra=%d top8=%d\n",
                   layer,(long long)ids->ne[1],distinct,mid,extra_reuses,hot);
        }
        std::array<float,256> freq{};
        const int decay=getenv("PHONE_SEED_DECAY")?atoi(getenv("PHONE_SEED_DECAY")):0;
        const int tail=getenv("PHONE_TEE_TAIL")?std::clamp(atoi(getenv("PHONE_TEE_TAIL")),1,32):8;
        for(int t=std::max(0,(int)ids->ne[1]-tail);t<ids->ne[1];++t){
            for(int j=0;j<8;++j){
                const int e=rows[t*ids->nb[1]/4+j*ids->nb[0]/4];
                GGML_ASSERT(e>=0 && e<256);
                int age=ids->ne[1]-1-t;
                freq[e]+=decay>0?exp2f(-float(age)/decay):age<3?2.f:1.f;
            }
        }
        if(s.seed_scores && s.seed_scores->buffer && ggml_is_contiguous(s.seed_scores) && s.seed_scores->type==GGML_TYPE_F32){
            auto *scores=s.seed_scores;
            const int window=std::min<int>(scores->ne[1],atoi(getenv("PHONE_SEED_SCORES")));
            GGML_ASSERT(window>0 && window<=32 && scores->ne[0]==256);
            std::vector<float> values(256*window);
            ggml_backend_tensor_get(scores,values.data(),(scores->ne[1]-window)*scores->nb[1],values.size()*sizeof(float));
            std::array<bool,256> touched{};
            for(int t=0;t<ids->ne[1];++t)for(int k=0;k<8;++k)touched[rows[t*ids->nb[1]/4+k*ids->nb[0]/4]]=true;
            for(int e=0;e<256;++e){
                float sum=0;
                for(int t=0;t<window;++t)sum+=values[t*256+e];
                freq[e]=touched[e]?sum:0;
            }
            if(getenv("PHONE_SEED_OBSERVE")){
                freq.fill(0);
                for(int t=std::max(0,(int)ids->ne[1]-tail);t<ids->ne[1];++t)for(int j=0;j<8;++j){
                    int e=rows[t*ids->nb[1]/4+j*ids->nb[0]/4];freq[e]+=t+3>=ids->ne[1]?2:1;
                }
            }
            if(layer==1)printf("prompt_score_rows=%d forecast=%d\n",window,getenv("PHONE_SEED_FORECAST")!=nullptr);
            s.seed_scores=nullptr;
        }
        std::array<int,256> order;std::iota(order.begin(),order.end(),0);
        const int keep=std::clamp(atoi(getenv("PHONE_TEE_PROMPT")),1,std::min(64,(int)s.slot_owner.size()));
        std::partial_sort(order.begin(),order.begin()+keep,order.end(),[&](int a,int b){
            return freq[a]==freq[b]?a<b:freq[a]>freq[b];
        });
        for(int i=0;i<keep && freq[order[i]];++i)s.prompt_candidates.push_back(order[i]);
    }
    const size_t span=src->nb[2];
    auto *bank=s.banks[proj];
    const int copy_mode=getenv("PHONE_SEED_COPY")?atoi(getenv("PHONE_SEED_COPY")):0;
    auto *target=(uint8_t*)bank->data+(proj==0?span:0);
    if(copy_mode==1 || copy_mode==2){
        if(!s.seed_jobs)s.seed_jobs=dispatch_group_create();
        // The GGUF mapping outlives the job. The prefill scheduler owns the transient buffer.
        auto *job=new phone_seed_copy{(const uint8_t*)src->data,target,span,bank->nb[2],1,s.prompt_candidates,copy_mode==2};
        dispatch_group_async_f(s.seed_jobs,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),job,phone_seed_background);
    }else if(copy_mode>=3){
        size_t lanes=std::min<size_t>(copy_mode,s.prompt_candidates.size());
        phone_seed_copy job{(const uint8_t*)(prefilled?prefilled:src->data),target,span,bank->nb[2],lanes,s.prompt_candidates,false};
        dispatch_apply_f(lanes,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&job,phone_seed_lane);
    }else for(size_t slot=0;slot<s.prompt_candidates.size();++slot){
        memcpy(target+slot*bank->nb[2],(const char*)(prefilled?prefilled:src->data)+s.prompt_candidates[slot]*span,span);
    }
    if(getenv("PHONE_SEED_CHECK")){
        if(s.seed_jobs)dispatch_group_wait(s.seed_jobs,DISPATCH_TIME_FOREVER);
        size_t errors=0;
        for(size_t slot=0;slot<s.prompt_candidates.size();++slot){
            auto *expected=(const uint8_t*)src->data+s.prompt_candidates[slot]*span;
            auto *stored=target+slot*bank->nb[2];
            for(size_t offset=0;offset+32<=span;offset+=16384)errors+=memcmp(expected+offset,stored+offset,32)!=0;
            errors+=memcmp(expected+span-32,stored+span-32,32)!=0;
        }
        if(errors || layer==1)printf("seed_check_layer=%d proj=%d count=%zu mismatches=%zu\n",layer,proj,s.prompt_candidates.size(),errors);
        GGML_ASSERT(errors==0);
    }
    s.prompt_projections|=1u<<proj;
    if(s.prompt_projections==7){
        for(size_t slot=0;slot<s.prompt_candidates.size();++slot){
            const int expert=s.prompt_candidates[slot];
            s.slot_owner[slot]=expert;
            if(s.fast_router)s.id_slot[expert]=slot;
            s.slot_recent[slot]=getenv("PHONE_SEED_RECENT")?s.slot_epoch+s.prompt_candidates.size()-slot:slot+s.slot_epoch+1;
        }
        s.slot_epoch+=s.prompt_candidates.size();
        s.prefill_seen=true;
        if(getenv("PHONE_CACHE_TRACE")){
            char ids[129]={};for(size_t i=0;i<s.prompt_candidates.size();++i)snprintf(ids+2*i,3,"%02x",s.prompt_candidates[i]);
            printf("cache_seed=%d ids=%s\n",layer,ids);
        }
        if(layer<=1)printf("prompt_tee_slots=%zu from_prefill=%d\n",s.prompt_candidates.size(),prefilled!=nullptr);
    }
}
void phone_stage_host_rows(int layer,const ggml_tensor *ids,const int32_t *rows){
    ggml_tensor host=*ids;
    host.data=const_cast<int32_t *>(rows);
    phone_seed_cpu_rows(layer,&host);
}
extern "C" void phone_stage_prompt_ids(){
    unsigned captured=0;
    for(auto &s:phone_router_layers){
        auto *ids=s.prompt_ids;
        if(!ids)continue;
        s.prompt_ids=nullptr;
        GGML_ASSERT(ids->buffer && ids->ne[0]==8 && ids->type==GGML_TYPE_I32);
        const int rows=std::min<int>(8,ids->ne[1]);
        int32_t packed[64];
        for(int t=0;t<rows;++t){
            ggml_backend_tensor_get(ids,packed+8*t,(ids->ne[1]-rows+t)*ids->nb[1],8*sizeof(int32_t));
        }
        ggml_tensor host=*ids;
        host.data=packed;
        host.ne[1]=rows;
        host.nb[1]=8*sizeof(int32_t);
        if(atoi(getenv("PHONE_CAPTURE_BANK"))>0)phone_seed_cpu_rows(s.index,&host);
        ++captured;
    }
    printf("captured_prompt_layers=%u\n",captured);
}
static void phone_seed_from_prompt(ggml_tensor *dst,const ggml_tensor *ids,int thread,int,void *context){
    if(thread)return;
    auto &state=*static_cast<phone_router_state *>(context);
    std::array<int,256> counts{},rank{};
    std::iota(rank.begin(),rank.end(),0);
    for(int row=0;row<ids->ne[1];++row){
        const auto *chosen=(const int *)((const char *)ids->data+row*ids->nb[1]);
        auto *result=(int *)((char *)dst->data+row*dst->nb[1]);
        for(int j=0;j<ids->ne[0];++j){
            int e=chosen[j];GGML_ASSERT(e>=0 && e<256);result[j]=e;
            counts[e]+=1+(row+3>=ids->ne[1]);
        }
    }
    phone_create_banks(state);
    const int n=std::clamp(atoi(getenv("PHONE_SEED_PROMPT")),1,std::min(32,int(state.slot_owner.size())));
    std::partial_sort(rank.begin(),rank.begin()+n,rank.end(),[&](int a,int b){
        return counts[a]==counts[b]?a<b:counts[a]>counts[b];
    });
    for(int j=0;j<n && counts[rank[j]]>0;++j)phone_schedule_slot(state,rank[j],rank.data(),n);
    dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
}
static void phone_map_slots(ggml_tensor * dest,const ggml_tensor * ids,int thread,int,void * context) {
    if(thread!=0) return;
    auto & state=*static_cast<phone_router_state *>(context);
    auto * in=static_cast<const int *>(ids->data);
    auto * out=static_cast<int *>(dest->data);
    GGML_ASSERT(ids->nb[0]==sizeof(int) && ggml_nelements(ids)==state.used);
    for(int j=0;j<state.used;++j) out[j]=phone_schedule_slot(state,in[j],in,state.used);
    int64_t wait_start=ggml_time_us();
    dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
    state.wait_us+=ggml_time_us()-wait_start;
}

// Tie physical cache eviction to this request's trained router forecasts.
// Logical residency, the +0.5 bias, and the selected experts remain the
// responsibility of flash_resident_mask. A larger score preserves a spare slot.
static void phone_flash_retain(phone_router_state &s,const float *forecast,int rows,int mode) {
    float peak[256], mean=0;
    for(int e=0;e<256;++e){
        float score=forecast[e];
        for(int r=1;r<rows;++r)score=std::max(score,forecast[256*r+e]);
        peak[e]=score;mean+=score;
    }
    mean*=1.f/256;
    const float keep=mode==2?0.5f:mode==3?0.875f:mode==4?0.96875f:0.f;
    for(int e=0;e<256;++e){
        const float value=peak[e]-mean;
        s.retention_score[e]=keep*s.retention_score[e]+(1.f-keep)*value;
    }
    static bool seen=false;if(!seen){seen=true;printf("flash_physical_retention=%d\n",mode);}
}

static void phone_mark_prefetch(const unsigned *mask,const float *scores,int rank,uint8_t *selected) {
    std::array<int,flash_preview::adapter_expert_count> candidates{};
    int n=0;
    for(int e=0;e<256;++e)if(mask[e])candidates.at(n++)=e;
    GGML_ASSERT(n==flash_preview::resident_count(64) && rank<=n);
    std::partial_sort(candidates.begin(),candidates.begin()+rank,candidates.begin()+n,[&](int a,int b){
        return scores[a]!=scores[b]?scores[a]>scores[b]:a<b;
    });
    for(int j=0;j<rank;++j)selected[candidates[j]]=1;
}
// The logical mask protects every eligible expert. Only enumerate physical misses.
static bool phone_sparse_nominate(phone_router_state &state,const float *prediction) {
    if(!getenv("PHONE_SPARSE_NOMINATE") || !state.fast_router || state.bank_peer ||
       state.victim_mode<6 || state.slot_owner.size()<64 ||
       state.persistent_capacity>int(state.slot_owner.size()) || getenv("PHONE_FLASH_CACHE_TRACE_ACTIVE") ||
       getenv("PHONE_FLASH_TRIM_BANK") || getenv("PHONE_FLASH_ACTIVE_RANK"))return false;
    extern const int *flash_advance_ages(int,const float *,int &);
    int cutoff;
    const int *age=flash_advance_ages(state.index,prediction,cutoff);
    if(const char *mode=getenv("PHONE_FLASH_RETAIN"))phone_flash_retain(state,prediction,1,atoi(mode));
    auto &allowed=state.allowed_rows[0];
    state.nominated_at.resize(256);
    std::array<int,flash_preview::adapter_expert_count> misses;
    int count=0;
    for(int e=0;e<256;e+=16){
        uint32x4_t groups[4];
        for(int j=0;j<4;++j){
            groups[j]=vshrq_n_u32(vcgeq_s32(vld1q_s32(age+e+4*j),vdupq_n_s32(cutoff)),31);
            vst1q_u32(state.nominated_at.data()+e+4*j,groups[j]);
        }
        auto lo=vcombine_u16(vmovn_u32(groups[0]),vmovn_u32(groups[1]));
        auto hi=vcombine_u16(vmovn_u32(groups[2]),vmovn_u32(groups[3]));
        auto mask=vcombine_u8(vmovn_u16(lo),vmovn_u16(hi));
        vst1q_u8(allowed.data()+e,mask);
        auto absent=vcombine_u8(vmovn_u16(vcltq_s16(vld1q_s16(state.id_slot.data()+e),vdupq_n_s16(0))),
                                vmovn_u16(vcltq_s16(vld1q_s16(state.id_slot.data()+e+8),vdupq_n_s16(0))));
        auto fresh=vreinterpretq_u64_u8(vandq_u8(mask,absent));
        uint64_t words[]={vgetq_lane_u64(fresh,0),vgetq_lane_u64(fresh,1)};
        for(int h=0;h<2;++h)for(auto bits=words[h];bits;bits&=bits-1)
            misses[count++]=e+8*h+__builtin_ctzll(bits)/8;
    }
    ++state.clock;
    for(int j=0;j<count;++j){
        ++state.reads;
        phone_schedule_slot(state,misses[j],nullptr,0,false,allowed.data());
    }
    state.eligible_count[0]=state.persistent_capacity;
    static bool reported=false;if(!reported){reported=true;printf("sparse_forecast_residents=%d\n",state.persistent_capacity);}
    return true;
}
static void phone_nominate(phone_router_state & state,const float * predicted,int count) {
    if(getenv("PHONE_FLASH_PIPE") && getenv("PHONE_FLASH_ROUTER")){
        GGML_ASSERT(count==256 && state.index>0 && state.bank_context && !state.direct_weights);
        extern void flash_resident_mask(int,const float *,unsigned *);
        state.nominated_at.resize(count);
        flash_resident_mask(state.index,predicted,state.nominated_at.data());
        if(const char *mode=getenv("PHONE_FLASH_RETAIN"))phone_flash_retain(state,predicted,1,atoi(mode));
        std::array<int,flash_preview::adapter_expert_count> allowed{};
        int n=0;
        for(int e=0;e<count;++e) if(state.nominated_at[e]) allowed.at(n++)=e;
        GGML_ASSERT(n==state.persistent_capacity);
        ++state.clock;
        if(getenv("PHONE_FLASH_TRIM_BANK") && state.slot_owner.size()>=64){
            for(int &e:state.slot_owner)if(e>=0 && !state.nominated_at[e]){
                state.id_slot[e]=-1;e=-1;
            }
        }

        // An omitted physical prefetch is resolved from the actual router
        // scores before expert execution. Every eligible ID stays in the logical mask.
        const int available=static_cast<int>(state.slot_owner.size());
        const bool fullBank=available>=n && getenv("PHONE_FLASH_BALANCED_DECODE_BANKS");
        const char *limit=fullBank?nullptr:getenv("PHONE_FLASH_ACTIVE_RANK");
        std::array<uint8_t,256> selected{};
        if(limit){
            const int rank=std::min({atoi(limit),available,n});
            phone_mark_prefetch(state.nominated_at.data(),predicted,rank,selected.data());
            if(n>available){
                // Protect just the prefetched IDs. Actual routing still sees the complete mask.
                auto end=std::remove_if(allowed.begin(),allowed.begin()+n,[&](int id){return !selected[id];});
                n=static_cast<int>(end-allowed.begin());
            }
        }
        for(int j=0;j<n && int(state.slot_owner.size())>=n;++j){
            const int e=allowed[j];
            if(state.id_slot[e]>=0 || (limit && !selected[e]))continue;
            ++state.reads;
            phone_schedule_slot(state,e,allowed.data(),n);
        }
        return;
    }
    if(getenv("PHONE_ORDERED_RESIDENTS") && state.index>0){
        GGML_ASSERT(getenv("PHONE_FULL_BANK") && state.used==8 && count==256 && state.select_after_routing);
        auto &recent=state.active_ids;auto &age=state.nominated_at;auto &rank=state.admission_order;
        const int capacity=state.persistent_capacity;
        GGML_ASSERT(int(recent.size())==capacity && age.size()==256 && rank.size()==256);
        int outsider=-1;
        if(!getenv("PHONE_NO_EXCEPTION"))for(int e=0;e<count;++e)
            if(!age[e] && (outsider<0 || predicted[e]>predicted[outsider]))outsider=e;
        if(state.trace_policy)state.last_protected=outsider;
        const float bias=atof(getenv("PHONE_BIAS"));
        std::array<double,256> scores;
        for(int e=0;e<count;++e)scores[e]=double(predicted[e])+(age[e]?double(bias):e==outsider?double(state.outsider_bonus):0.);
        std::partial_sort(rank.begin(),rank.begin()+8,rank.end(),[&](int a,int b){
            if(scores[a]!=scores[b])return scores[a]>scores[b];
            if(bool(age[a])!=bool(age[b]))return bool(age[a]);
            return a<b;
        });
        std::sort(rank.begin(),rank.begin()+8,[&](int a,int b){return predicted[a]==predicted[b]?a<b:predicted[a]>predicted[b];});
        std::array<uint8_t,256> chosen{};std::array<int,flash_preview::adapter_expert_count> next;
        std::copy_n(rank.begin(),8,next.begin());
        for(int j=0;j<8;++j){int e=rank[j];chosen[e]=1;state.reads+=!age[e];}
        int used=8;
        for(int e:recent)if(!chosen[e] && used<capacity)next[used++]=e;
        GGML_ASSERT(used==capacity);
        for(int e:recent)age[e]=0;
        for(int j=0;j<capacity;++j){recent[j]=next[j];age[next[j]]=capacity-j;}
        ++state.clock;return;
    }
    if(state.fast_router){
        GGML_ASSERT(count==256 && state.used==8);
        auto &age=state.nominated_at;
        auto &order=state.admission_order;
        if(age.empty()){
            age.resize(count,0);order.resize(count);
            std::iota(order.begin(),order.end(),0);
            state.active_ids.reserve(state.persistent_capacity+state.used);
        }
        std::array<float,256> scores;
        int outsider=-1;
        if(state.exempt_policy)for(int e=0;e<count;++e)
            if(!age[e] && (outsider<0 || predicted[e]>predicted[outsider]))outsider=e;
        if(state.trace_policy)state.last_protected=outsider;
        for(int i=0;i<count;++i)scores[i]=predicted[i]+(age[i]?state.policy_bias:i==outsider?state.outsider_bonus:0.f);
        std::partial_sort(order.begin(),order.begin()+state.used,order.end(),[&](int a,int b){return scores[a]>scores[b];});
        ++state.clock;
        for(int j=0;j<state.used;++j){
            const int e=order[j];
            if(!age[e]){++state.reads;state.active_ids.push_back(e);}
            age[e]=state.clock;
        }
        while(state.active_ids.size()>size_t(state.persistent_capacity)){
            auto oldest=std::min_element(state.active_ids.begin(),state.active_ids.end(),
                [&](int a,int b){return age[a]==age[b]?a<b:age[a]<age[b];});
            age[*oldest]=0;*oldest=state.active_ids.back();state.active_ids.pop_back();
        }
        if(!state.select_after_routing)
            for(int j=0;j<state.used;++j)phone_schedule_slot(state,order[j],order.data(),state.used);
        return;
    }
    if(std::getenv("PHONE_DEFER_READS") && state.pending){
        dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
        std::fill(state.loading.begin(),state.loading.end(),0);
    }
    const char *nominate_width=std::getenv("PHONE_NOMINATE_WIDTH");
    const int active=nominate_width?std::max(state.used,std::min(16,std::atoi(nominate_width))):state.used;
    GGML_ASSERT(active > 0 && active <= count);
    if (state.nominated_at.empty()) {
        state.nominated_at.resize(count, 0);
        state.admission_order.resize(count);
        std::iota(state.admission_order.begin(), state.admission_order.end(), 0);
    }
    std::array<float,256> adjusted;
    if(std::getenv("PHONE_ROUTE_CALIBRATE")){
        for(int e=0;e<count;++e){
            state.previous_forecast[e]=predicted[e];
            adjusted[e]=predicted[e]+state.forecast_bias[e];
        }
        predicted=adjusted.data();
    }
    const char *physical_setting=std::getenv("PHONE_PHYSICAL_BIAS");
    const float secondary_bonus=physical_setting?std::atof(physical_setting):0;
    std::array<bool,256> already_loaded{};
    if(physical_setting){
        for(size_t i=0;i<state.slot_owner.size();++i){
            const int e=state.slot_owner[i];
            if(e>=0)already_loaded[e]=true;
        }
    }
    int protected_id = -1;
    if (!std::getenv("PHONE_NO_EXCEPTION")) {
        for (int e = 0; e < count; ++e)
            if (!state.nominated_at[e] && (protected_id < 0 || predicted[e] > predicted[protected_id]))
                protected_id = e;
    }
    if(const char *margin=std::getenv("PHONE_EXEMPT_MARGIN")){
        float peak=-INFINITY;
        for(int e=0;e<count;++e)if(state.nominated_at[e])peak=std::max(peak,predicted[e]);
        if(protected_id>=0 && predicted[protected_id]+std::atof(margin)<peak)protected_id=-1;
    }
    if(state.trace_policy)state.last_protected=protected_id;
    const char * configured_bias=std::getenv("PHONE_BIAS");
    const float bonus=configured_bias ? std::atof(configured_bias) : 1.5f;
    auto score = [&](int e) { return predicted[e] + (state.nominated_at[e]?bonus:e==protected_id?state.outsider_bonus:already_loaded[e]?secondary_bonus:0.0f); };
    auto & order = state.admission_order;
    std::partial_sort(order.begin(),order.begin()+active,order.end(),[&](int a,int b) { return score(a)>score(b); });
    const char * cold_limit=std::getenv("PHONE_COLD_LIMIT");
    if(cold_limit && std::count_if(state.nominated_at.begin(),state.nominated_at.end(),[](unsigned age){return age!=0;})>=
       flash_preview::resident_count((std::getenv("PHONE_RESIDENT64")?64:(std::getenv("PHONE_RESIDENT16")?16:32)))){
        int budget=std::max(1,std::atoi(cold_limit));
        const char *period_setting=std::getenv("PHONE_ADMISSION_PERIOD");
        const int period=period_setting?std::max(1,std::atoi(period_setting)):1;
        if((state.clock+state.index)%period!=0){
            float resident_peak=-INFINITY;
            for(int e=0;e<count;++e) if(state.nominated_at[e])resident_peak=std::max(resident_peak,predicted[e]);
            budget=protected_id>=0 && predicted[protected_id]>resident_peak+2.0f ? 1:0;
        }
        int cold=0;
        std::array<bool,256> eligible{};
        for(int j=0;j<active;++j){
            int e=order[j];
            if(!state.nominated_at[e] && cold<budget){eligible[e]=true;++cold;}
        }
        auto limited=[&](int e){return state.nominated_at[e] || eligible[e]?score(e):-INFINITY;};
        std::partial_sort(order.begin(),order.begin()+active,order.end(),[&](int a,int b){return limited(a)>limited(b);});
    }
    float edge=0;int alternative=-1;
    const bool explain=getenv("PHONE_NOM_TRACE")!=nullptr;
    if(explain){
        alternative=*std::max_element(order.begin()+active,order.end(),[&](int a,int b){return score(a)<score(b);});
        edge=score(order[active-1])-score(alternative);
    }
    ++state.clock;
    for (int j=0;j<active;++j) {
        int e=order[j];
        if (!state.nominated_at[e]) { if(!state.bank_context) phone_prefetch(state,&e,1); ++state.reads; }
        state.nominated_at[e]=state.clock;
    }
    const int capacity=flash_preview::resident_count(std::getenv("PHONE_RESIDENT64") ? 64 : (std::getenv("PHONE_RESIDENT16") ? 16 : 32));
    int size=std::count_if(state.nominated_at.begin(),state.nominated_at.end(),[](unsigned age){return age!=0;});
    while(size>capacity) {
        int oldest=-1;
        for(int e=0;e<count;++e) if(state.nominated_at[e] && state.nominated_at[e]<state.clock &&
            (oldest<0 || state.nominated_at[e]<state.nominated_at[oldest])) oldest=e;
        GGML_ASSERT(oldest>=0);
        state.nominated_at[oldest]=0;
        --size;
    }
    if(explain){
        uint64_t admitted=1469598103934665603ull,chosen=admitted;
        for(int e=0;e<count;++e){
            if(state.nominated_at[e])admitted=(admitted^e)*1099511628211ull;
            if(std::find(order.begin(),order.begin()+active,e)!=order.begin()+active)chosen=(chosen^e)*1099511628211ull;
        }
        printf("nom_step=%u layer=%d allowed=%llx picks=%llx protected=%d edge=%.9g last=%d next=%d\n",
               state.clock-1,state.index,(unsigned long long)admitted,(unsigned long long)chosen,protected_id,edge,order[active-1],alternative);
    }
    if(state.bank_context && !state.select_after_routing) {
        for(int j=0;j<active;++j) phone_schedule_slot(state,order[j],order.data(),active);
    }
}

static void phone_current_slots(ggml_tensor * dest,const ggml_tensor * scores,int thread,int,void * data) {
    if(thread!=0) return;
    auto & state=*static_cast<phone_router_state *>(data);
    const int count=scores->ne[0];
    GGML_ASSERT(count==256 && scores->type==GGML_TYPE_F32 && ggml_is_contiguous(scores));
    auto * probabilities=static_cast<const float *>(scores->data);
    if(state.nominated_at.empty()) {
        // At layer zero there is no preceding prediction. Load the actual winners on demand.
        std::array<int,256> order;
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+state.used,order.end(),
                          [&](int a,int b){return probabilities[a]>probabilities[b];});
        for(int j=0;j<state.used;++j) phone_schedule_slot(state,order[j],order.data(),state.used);
    }
    int64_t wait_start=ggml_time_us();
    dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
    state.wait_us+=ggml_time_us()-wait_start;
    float * out=static_cast<float *>(dest->data);
    std::fill(out,out+ggml_nelements(scores),0.0f);
    for(size_t slot=0;slot<state.slot_owner.size();++slot) {
        int e=state.slot_owner[slot];
        if(e>=0 && (state.nominated_at.empty() || state.nominated_at[e]))
            for(int row=0;row<scores->ne[1];++row) out[row*count+slot]=probabilities[row*count+e];
    }
    ++state.finals;
}

// Update the union eight experts at a time. At most eight new IDs per
// subsequent row can enter the trained mask. Enumerate them in ID order.
static void phone_append_allowed(const unsigned *mask,uint8_t *allowed,uint8_t *seen,int *ids,int &count){
    for(int e=0;e<256;e+=16){
        uint16x8_t a=vcombine_u16(vmovn_u32(vld1q_u32(mask+e)),vmovn_u32(vld1q_u32(mask+e+4)));
        uint16x8_t b=vcombine_u16(vmovn_u32(vld1q_u32(mask+e+8)),vmovn_u32(vld1q_u32(mask+e+12)));
        uint8x16_t bits=vcombine_u8(vmovn_u16(a),vmovn_u16(b)),prior=vld1q_u8(seen+e);
        vst1q_u8(allowed+e,bits);vst1q_u8(seen+e,vorrq_u8(prior,bits));
        uint64x2_t fresh=vreinterpretq_u64_u8(vbicq_u8(bits,prior));
        uint64_t words[]={vgetq_lane_u64(fresh,0),vgetq_lane_u64(fresh,1)};
        for(int h=0;h<2;++h)for(uint64_t v=words[h];v;v&=v-1)ids[count++]=e+8*h+__builtin_ctzll(v)/8;
    }
}
static void phone_advance_union(int layer,const float *forecast,unsigned *mask,uint8_t *allowed,
        uint8_t *seen,int *ids,int &count){
    extern const int *flash_advance_ages(int,const float *,int &);
    int cutoff;const int *ages=flash_advance_ages(layer,forecast,cutoff);
    auto limit=vdupq_n_s32(cutoff);
    for(int e=0;e<256;e+=16){
        uint32x4_t groups[4];
        for(int j=0;j<4;++j){
            groups[j]=vshrq_n_u32(vcgeq_s32(vld1q_s32(ages+e+4*j),limit),31);
            vst1q_u32(mask+e+4*j,groups[j]);
        }
        auto a=vcombine_u16(vmovn_u32(groups[0]),vmovn_u32(groups[1]));
        auto b=vcombine_u16(vmovn_u32(groups[2]),vmovn_u32(groups[3]));
        auto bits=vcombine_u8(vmovn_u16(a),vmovn_u16(b)),prior=vld1q_u8(seen+e);
        vst1q_u8(allowed+e,bits);vst1q_u8(seen+e,vorrq_u8(bits,prior));
        auto fresh=vreinterpretq_u64_u8(vbicq_u8(bits,prior));
        uint64_t words[]={vgetq_lane_u64(fresh,0),vgetq_lane_u64(fresh,1)};
        for(int half=0;half<2;++half)for(auto word=words[half];word;word&=word-1)
            ids[count++]=e+8*half+__builtin_ctzll(word)/8;
    }
}
static void phone_observe_pipe(void *ptr,const float *actual){
    auto &state=*static_cast<phone_router_state *>(ptr);
    if(!state.clock)return;
    float max_actual=*std::max_element(actual,actual+256);
    float max_forecast=*std::max_element(state.previous_forecast.begin(),state.previous_forecast.end());
    if(max_actual<=0)return;
    float alpha=std::atof(std::getenv("PHONE_ROUTE_CALIBRATE"));
    for(int e=0;e<256;++e){
        float target=std::log(std::max(actual[e],1e-20f)/max_actual);
        float residual=std::clamp(target-(state.previous_forecast[e]-max_forecast),-4.f,4.f);
        state.forecast_bias[e]+=alpha*(residual-state.forecast_bias[e]);
    }
    ++state.observed;
}
static void phone_early_pipe(void * ptr,const float * predicted) {
    auto & state=*static_cast<phone_router_state *>(ptr);
    phone_nominate(phone_router_layers.at(state.forecast_dest),predicted,256);
}
// Record sequential logical admissions first. Only materialize experts shared by the
// actual winning routes once the current layer exposes its scores.
extern "C" void phone_report_earlier(const float *scores,int rows,int layer,int distance){
    if(layer<=0 || layer>=int(phone_router_layers.size()))return;
    const auto &state=phone_router_layers[layer];
    std::array<float,256> peak;peak.fill(-INFINITY);
    for(int r=0;r<rows;++r){
        const float *row=scores+r*256;std::array<float,256> sorted;
        std::copy(row,row+256,sorted.begin());std::nth_element(sorted.begin(),sorted.begin()+63,sorted.end(),std::greater<float>());
        for(int e=0;e<256;++e)peak[e]=std::max(peak[e],row[e]-sorted[63]);
    }
    std::vector<int> ids;for(int e=0;e<256;++e)if(!state.earlier_prior_slots[e])ids.push_back(e);
    size_t n=std::min<size_t>(8,ids.size());
    std::partial_sort(ids.begin(),ids.begin()+n,ids.end(),[&](int a,int b){return peak[a]==peak[b]?a<b:peak[a]>peak[b];});
    printf("earlier_hint layer=%d step=%d distance=%d ranked=",layer,state.frontier_step,distance);
    for(size_t i=0;i<n;++i)printf("%02x:%.3f,",ids[i],peak[ids[i]]);
    printf("\n");
}
static void phone_predict_rows(void *ptr,const float *forecast,int rows){
    auto &state=*static_cast<phone_router_state *>(ptr);
    phone_route_scope traced('P',state.index);
    if(getenv("PHONE_HINT_DEPTH"))phone_hint_epochs[state.index].fetch_add(1,std::memory_order_release);
    phone_wait_seed(state);
    const bool frontier=getenv("PHONE_FRONTIER_ACTIVE");
    if(frontier)++state.frontier_step;
    if(frontier && state.index>0 && getenv("PHONE_EARLIER_TRACE")){
        state.earlier_prior_slots.fill(false);
        for(int e:state.slot_owner)if(e>=0)state.earlier_prior_slots[e]=true;
        phone_report_earlier(forecast,rows,state.index,0);
    }
    GGML_ASSERT(rows>=1 && rows<=8);
    if(!state.direct_weights && getenv("PHONE_DEFER_DOWN_ACTIVE"))state.defer_down=true;
    if(state.defer_down && getenv("PHONE_EARLY_DOWN_RANK")){
        const int rank=std::clamp(atoi(getenv("PHONE_EARLY_DOWN_RANK")),1,8);
        state.early_down.fill(false);
        for(int r=0;r<rows;++r){
            const auto *scores=forecast+r*256;std::array<int,256> ids;std::iota(ids.begin(),ids.end(),0);
            std::partial_sort(ids.begin(),ids.begin()+rank,ids.end(),[&](int a,int b){return scores[a]!=scores[b]?scores[a]>scores[b]:a<b;});
            for(int j=0;j<rank;++j)state.early_down[ids[j]]=true;
        }
        static bool seen=false;if(!seen){seen=true;printf("forecast_early_down_rank=%d\n",rank);}
    }
    if(getenv("PHONE_FLASH_PIPE") && getenv("PHONE_FLASH_ROUTER")){
        if(rows==1) {
            if(phone_sparse_nominate(state,forecast))return;
            phone_nominate(state,forecast,256);
            for(int e=0;e<256;++e)state.allowed_rows[0][e]=state.nominated_at[e]!=0;
            state.eligible_count[0]=state.persistent_capacity;
            return;
        }
        extern void flash_resident_mask(int,const float *,unsigned *);
        std::array<uint8_t,256> needed{};std::array<int,256> ids{};
        state.nominated_at.resize(256);
        state.late_gate_async=false;
        state.incoming_slots.fill(0);
        if(state.wait_one_slot){
            for(size_t s=0;s<state.slot_owner.size() && s<state.slot_groups.size();++s){
                if(state.slot_groups[s] && dispatch_group_wait(state.slot_groups[s],DISPATCH_TIME_NOW)!=0)
                    state.incoming_slots[s]=1;
            }
        }
        const bool early=getenv("PHONE_ROW_READ_AHEAD") && state.slot_owner.size()>=64 && rows>1;
        if(const char *mode=getenv("PHONE_FLASH_RETAIN"))phone_flash_retain(state,forecast,rows,atoi(mode));
        else if(state.victim_mode>=6){
            // Refresh physical eviction priorities using only these four available forecast rows.
            for(int e=0;e<256;++e){
                float peak=forecast[e],sum=peak;
                for(int r=1;r<rows;++r){const float score=forecast[256*r+e];peak=std::max(peak,score);sum+=score;}
                float score=state.victim_mode==7 ? sum/rows : peak;
                if(state.victim_mode==8)score=std::max(peak,0.8f*state.retention_score[e]);
                state.retention_score[e]=score;
            }
        }
        const char *limit=getenv("PHONE_FLASH_ACTIVE_RANK");
        std::array<uint8_t,256> selected{};
        const bool packed=getenv("PHONE_MASK_UNION");
        const bool fused=getenv("PHONE_AGE_UNION") && !getenv("PHONE_FLASH_CACHE_TRACE_ACTIVE");
        if(fused){static bool logged=false;if(!logged){logged=true;puts("exact_age_union_rows=4");}}
        int n=0,covered=0;
        for(int r=0;r<rows;++r){
            if(fused)phone_advance_union(state.index,forecast+256*r,state.nominated_at.data(),state.allowed_rows[r].data(),needed.data(),ids.data(),n);
            else flash_resident_mask(state.index,forecast+256*r,state.nominated_at.data());
            ++state.clock;
            if(limit)phone_mark_prefetch(state.nominated_at.data(),forecast+256*r,atoi(limit),selected.data());
            if(!fused && packed){
                phone_append_allowed(state.nominated_at.data(),state.allowed_rows[r].data(),needed.data(),ids.data(),n);
                static bool seen=false;if(!seen){seen=true;puts("packed_flash_mask_union=1");}
            }else if(!fused)for(int e=0;e<256;++e){
                state.allowed_rows[r][e]=state.nominated_at[e]!=0;
                if(state.allowed_rows[r][e] && !needed[e]){
                    needed[e]=true;ids[n++]=e;
                }
            }
            state.eligible_count[r]=state.persistent_capacity;
            if(early && r<rows-1 && n<=int(state.slot_owner.size())){
                for(int j=covered;j<n;++j)if(state.id_slot[ids[j]]<0 && (!limit || selected[ids[j]])){
                    ++state.reads;
                    int slot=phone_schedule_slot(state,ids[j],ids.data(),n,false,fused?needed.data():nullptr);
                    state.incoming_slots.at(slot)=1;
                }
                if((packed || fused) && !limit)covered=n;
            }
        }

        const char *io_cap=getenv("PHONE_FORECAST_IO_CAP");
        int misses=0;
        if(io_cap)for(int j=0;j<n;++j)misses+=state.id_slot[ids[j]]<0;
        if(n<=int(state.slot_owner.size()) && (!io_cap || misses<=atoi(io_cap))){
            if(getenv("PHONE_FLASH_TRIM_BANK")){
                for(int &e:state.slot_owner)if(e>=0 && !needed[e]){
                    state.id_slot[e]=-1;e=-1;
                }
            }
            for(int j=covered;j<n;++j)if(state.id_slot[ids[j]]<0 && (!limit || selected[ids[j]])){
                ++state.reads;int slot=phone_schedule_slot(state,ids[j],ids.data(),n,false,fused?needed.data():nullptr);state.incoming_slots.at(slot)=1;
            }
        }
        else if(getenv("PHONE_FLASH_PARTIAL_PREFETCH")){
            if(early)dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
            // Fill slots from the highest forecast logits within each trained row mask,
            // while protecting already-resident runner-up candidates from eviction and
            // prefetching up to two near-tie boundary misses per layer.
            std::array<int,64> fetch{};
            std::array<uint8_t,256> protect{};
            std::array<std::array<int,14>,8> row_top{};
            std::array<int,8> row_top_n{};
            int fetch_count=0,protected_count=0;
            const int bank_slots=int(state.slot_owner.size());
            GGML_ASSERT(rows<=int(row_top.size()));
            for(int r=0;r<rows;++r){
                const auto &mask=state.allowed_rows[r];
                const float *logits=forecast+r*256;
                std::array<int,256> rank;
                int m=0;
                for(int e=0;e<256;++e)if(mask[e])rank[m++]=e;
                const int k_sort=std::min(14,m);
                std::partial_sort(rank.begin(),rank.begin()+k_sort,rank.begin()+m,[&](int a,int b){
                    return logits[a]!=logits[b]?logits[a]>logits[b]:a<b;
                });
                row_top_n[r]=k_sort;
                for(int j=0;j<k_sort;++j)row_top[r][j]=rank[j];
                const int k_req=std::min(8,k_sort);
                for(int j=0;j<k_req;++j){
                    const int e=rank[j];
                    if(!protect[e]){
                        protect[e]=1;
                        ++protected_count;
                        fetch[fetch_count++]=e;
                    }
                }
            }
            const int max_protect=std::max(fetch_count,bank_slots-4);
            int base_misses=0;
            for(int j=0;j<fetch_count;++j)base_misses+=(state.id_slot[fetch[j]]<0);
            const int max_extra=(bank_slots<64 && state.wait_one_slot)?std::max(1,3-base_misses):1;
            const int max_extra_rank=(bank_slots<64 && state.wait_one_slot)?9:8;
            const float extra_margin=(bank_slots<64 && state.wait_one_slot)?0.22f:0.12f;
            int extra_misses=0;
            for(int j=8;j<14 && protected_count<max_protect;++j){
                for(int r=0;r<rows && protected_count<max_protect;++r){
                    if(j>=row_top_n[r])continue;
                    const int e=row_top[r][j];
                    if(protect[e])continue;
                    if(state.id_slot[e]>=0){
                        protect[e]=1;
                        ++protected_count;
                    }else if(j<=max_extra_rank && extra_misses<max_extra && fetch_count<int(fetch.size()) && row_top_n[r]>=8){
                        const float *logits=forecast+r*256;
                        if(logits[e]>=logits[row_top[r][7]]-extra_margin){
                            protect[e]=1;
                            ++protected_count;
                            fetch[fetch_count++]=e;
                            ++extra_misses;
                        }
                    }
                }
            }
            if(fetch_count<=bank_slots)for(int j=0;j<fetch_count;++j)if(state.id_slot[fetch[j]]<0){
                ++state.reads;
                int slot=phone_schedule_slot(state,fetch[j],fetch.data(),fetch_count,false,protect.data());
                state.incoming_slots.at(slot)=1;
            }
        }
        if(frontier){
            const float *last=forecast+(rows-1)*256;
            std::array<int,256> order;std::iota(order.begin(),order.end(),0);
            auto end=std::remove_if(order.begin(),order.end(),[&](int e){return state.id_slot[e]>=0 || needed[e];});
            GGML_ASSERT(end-order.begin()>=16);
            for(int mode=0;mode<3;++mode){
                auto score=[&](int e){
                    return mode==0?last[e]:mode==1?last[e]+0.5f*(last[e]-forecast[e]):last[e]+0.5f*(last[e]-state.frontier_last[e]);
                };
                std::partial_sort(order.begin(),order.begin()+16,end,[&](int a,int b){return score(a)!=score(b)?score(a)>score(b):a<b;});
                printf("frontier_pred layer=%d step=%d mode=%d ids=",state.index,state.frontier_step,mode);
                for(int j=0;j<16;++j)printf("%02x",order[j]);puts("");
            }
            std::copy(last,last+256,state.frontier_last.begin());
        }
        return;
    }
    std::array<int,64> predicted{};
    const char *reuse_setting=std::getenv("PHONE_REUSE_PREFETCH");
    const char *startup_setting=std::getenv("PHONE_STARTUP_PREFETCH");
    const int startup=(startup_setting && rows>1 && state.clock==0)?atoi(startup_setting):0;
    std::array<uint8_t,256> frequency{};
    std::array<float,256> miss_probability;miss_probability.fill(1.0f);
    if(state.victim_mode==4)for(auto &x:state.retention_score)x*=0.75f;
    const bool early_rows=rows==4 && state.index>0 && getenv("PHONE_ROW_READ_AHEAD") && getenv("PHONE_FULL_BANK");
    if(early_rows){
        GGML_ASSERT(!state.bank_peer && !state.grow_pins && !state.collect_io && !getenv("PHONE_VERIFY_AIO"));
        state.incoming_slots.fill(0);
    }
    int count=0;
    for(int row=0;row<rows;++row){
        phone_nominate(state,forecast+row*256,256);
        if(early_rows && row<rows-1){
            for(int j=0;j<state.used;++j){
                int expert=state.admission_order[j];
                if(std::find(state.slot_owner.begin(),state.slot_owner.end(),expert)!=state.slot_owner.end())continue;
                auto free=std::find(state.slot_owner.begin(),state.slot_owner.end(),-1);
                if(free==state.slot_owner.end())break;
                int slot=phone_schedule_slot(state,expert,state.admission_order.data(),state.used,false);
                GGML_ASSERT(slot==int(free-state.slot_owner.begin()));
                state.incoming_slots[slot]=1;
                static bool seen=false;if(!seen){seen=true;printf("early_forecast_row_read=1\n");}
            }
        }
        if(state.trace_policy && rows==4){
            ++state.observed_rows[row];
            state.protected_row[row]=state.last_protected;
            const auto begin=state.admission_order.begin();
            if(std::find(begin,begin+state.used,state.last_protected)!=begin+state.used)++state.admitted_exceptions[row];
        }
        for(int e=0;e<256;++e)state.allowed_rows[row][e]=state.nominated_at[e]!=0;
        if(state.cache_policy)state.eligible_count[row]=int(state.active_ids.size());
        if(getenv("PHONE_FULL_INITIAL") && state.index>0)
            GGML_ASSERT(std::count(state.allowed_rows[row].begin(),state.allowed_rows[row].end(),uint8_t(1))==state.persistent_capacity);
        std::array<int,256> read_order;
        const int *nominees=state.admission_order.data();
        if(state.read_predictor){
            const float *raw=forecast+row*256;
            auto &saved=state.saved_forecast[row];
            std::copy_n(raw,256,saved.begin());
            std::iota(read_order.begin(),read_order.end(),0);
            auto end=std::remove_if(read_order.begin(),read_order.end(),[&](int e){return !state.allowed_rows[row][e];});
            std::array<float,256> score;
            if(state.read_predictor>=3 && state.read_observations){
                const float mean=std::accumulate(raw,raw+256,0.f)/256.f;
                for(int e=0;e<256;++e){
                    float slope=state.read_slope;
                    if(state.read_predictor==4)
                        slope=std::clamp((state.read_cov[e]+0.25f*slope)/(state.read_var[e]+0.25f),0.f,2.f);
                    score[e]=state.read_y_mean[e]+slope*(raw[e]-mean-state.read_x_mean[e]);
                }
            }else for(int e=0;e<256;++e)score[e]=raw[e]+state.read_correction[e];
            std::partial_sort(read_order.begin(),read_order.begin()+state.used,end,[&](int a,int b){return score[a]>score[b];});
            nominees=read_order.data();
        }
        for(int i=0;i<state.used;++i){
            const int id=nominees[i];
            if(state.read_confidence>0){
                state.forecast_ranks[row][i]=id;
                miss_probability[id]*=1-state.rank_hits[i];
            }
            if(state.victim_mode==4)
                state.retention_score[id]=std::max(state.retention_score[id],1.f-i/12.f);
            if(reuse_setting || startup==2)++frequency[id];
            if(std::find(predicted.begin(),predicted.begin()+count,id)==predicted.begin()+count)predicted[count++]=id;
        }
    }
    if(state.victim_mode==5){
        state.eligible_union.fill(false);
        for(int e=0;e<256;++e){
            for(int r=0;r<rows;++r)state.eligible_union[e]|=state.allowed_rows[r][e]!=0;
            state.retention_score[e]*=0.85f;
        }
        for(int rank=0;rank<count;++rank)state.retention_score[predicted[rank]]+=rank<8?1.f:0.5f;
    }
    if(getenv("PHONE_CACHE_TRACE")){
        char ids[81]={},eligible[65]={};
        constexpr char hex[]="0123456789abcdef";
        for(int i=0;i<count;++i){ids[2*i]=hex[predicted[i]>>4];ids[2*i+1]=hex[predicted[i]&15];}
        for(int i=0;i<64;++i){
            int bits=0;
            for(int bit=0;bit<4;++bit)for(int r=0;r<rows;++r)bits|=int(state.allowed_rows[r][4*i+bit]!=0)<<bit;
            eligible[i]=hex[bits];
        }
        std::array<int,256> outsiders;
        std::iota(outsiders.begin(),outsiders.end(),0);
        auto end=std::remove_if(outsiders.begin(),outsiders.end(),[&](int id){return state.nominated_at[id]!=0;});
        int n=std::min<int>(16,end-outsiders.begin());
        auto last=forecast+(rows-1)*256;
        std::partial_sort(outsiders.begin(),outsiders.begin()+n,end,[&](int a,int b){return last[a]>last[b];});
        char candidates[33]={};for(int i=0;i<n;++i)snprintf(candidates+2*i,3,"%02x",outsiders[i]);
        printf("cache_forecast=%u layer=%d predicted=%s eligible=%s outsiders=%s\n",state.clock-rows,state.index,ids,eligible,candidates);
    }
    if(state.direct_weights){
        if(state.mapped_advice_window>0){
            for(int i=0;i<count;++i){
                auto &last=state.mapped_advice_at[predicted[i]];
                if(last==0 || state.clock-last>=unsigned(state.mapped_advice_window)){
                    phone_advise_expert(state,predicted[i]);
                    last=state.clock;
                }
            }
        }
        return;
    }
    if(getenv("PHONE_FULL_BANK") && state.index>0){
        std::array<uint8_t,256> needed{};
        std::array<int,256> keep{};
        int size=0;
        for(int e=0;e<256;++e){
            for(int r=0;r<rows;++r)needed[e]|=state.allowed_rows[r][e];
            if(needed[e])keep[size++]=e;
        }
        GGML_ASSERT(size>=state.persistent_capacity && size<=int(state.slot_owner.size()));
        state.max_residency_union=std::max<unsigned>(state.max_residency_union,size);
        static const bool bank_index=getenv("PHONE_BANK_INDEX");
        std::array<uint8_t,256> present{};
        for(auto &e:state.slot_owner){
            if(e<0)continue;
            if(!needed[e]){state.id_slot[e]=-1;e=-1;}
            else if(bank_index)present[e]=1;
        }
        const char *metal_threshold=getenv("PHONE_VERIFY_MTLIO");
        if(rows==4 && metal_threshold && !state.wait_one_slot && !state.gate_reads){
            int missing=size;
            for(int owner:state.slot_owner)missing-=owner>=0;
            state.collect_io=missing>=std::max(1,atoi(metal_threshold));
        }
        static const char *batch_setting=getenv("PHONE_LAYER_READ_BATCH");
        const bool batch=batch_setting && rows==4 && !state.wait_one_slot && !state.gate_reads &&
                         !state.overlap_slot_reads && !getenv("PHONE_METAL_IO");
        const bool partition_reads=rows==4 && getenv("PHONE_SPLIT_HOT_GATE");
        if(partition_reads && !early_rows)state.incoming_slots.fill(0);
        const bool async_read=getenv("PHONE_VERIFY_AIO") && rows==4 && !state.gate_reads && !state.overlap_slot_reads && !state.wait_one_slot && !state.collect_io;
        std::array<std::pair<int,int>,256> misses;
        int count_misses=0;
        for(int j=0;j<size;++j){
            const int e=keep[j];
            if(bank_index?present[e]:std::find(state.slot_owner.begin(),state.slot_owner.end(),e)!=state.slot_owner.end())continue;
            int slot=phone_schedule_slot(state,e,keep.data(),size,batch || async_read);
            if(partition_reads)state.incoming_slots.at(slot)=1;
            if(batch || async_read)misses[count_misses++]={e,slot};
        }
        if(state.collect_io){
            phone_io_flush(&state.io_batch,state.pending);
            state.collect_io=false;
        }
        if(count_misses && async_read)phone_submit_async_reads(state,misses.data(),count_misses);
        else if(count_misses){
            const int per_batch=std::clamp(atoi(batch_setting),1,16);
            auto queue=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
            for(int first=0;first<count_misses;first+=per_batch){
                for(int projection=0;projection<4;++projection){
                    if(!state.banks[projection])continue;
                    auto work=new phone_read_batch;
                    const int end=std::min(first+per_batch,count_misses);
                    work->reads.reserve(end-first);
                    for(int index=first;index<end;++index){
                        auto [expert,slot]=misses[index];
                        work->reads.push_back({&state,expert,slot,projection,projection+1,0,SIZE_MAX});
                    }
                    dispatch_group_async_f(state.pending,queue,work,phone_copy_batch);
                }
            }
            if(state.index==1 && !state.layer_batch_reported){
                printf("layer_read_batch=%d misses=%d\n",per_batch,count_misses);
                state.layer_batch_reported=true;
            }
        }
        return;
    }
    state.collect_io=getenv("PHONE_BATCH_IO") && !state.overlap_slot_reads;
    if(!std::getenv("PHONE_ROW_DEMAND")){
        const char *limit=std::getenv("PHONE_READ_LIMIT");
        const int max_cold=limit?std::max(0,atoi(limit)):count;
        int started=0;
        int singles=0;
        const int solo_budget=reuse_setting?std::max(0,atoi(reuse_setting)):count;
        if(std::getenv("PHONE_ORDERED_READS") && !startup)std::sort(predicted.begin(),predicted.begin()+count);
        if(reuse_setting)
            std::stable_sort(predicted.begin(),predicted.begin()+count,
                             [&](int a,int b){return frequency[a]>frequency[b];});
        for(int i=0;i<count;++i){
            int id=predicted[i];
            // On the first row the eight nominations are the entire admissible set.
            if(startup==3 || (startup==1 && i>=state.used) ||
               (startup==2 && i>=state.used && frequency[id]<2))continue;
            if(reuse_setting && frequency[id]==1 &&
               std::find(state.slot_owner.begin(),state.slot_owner.end(),id)==state.slot_owner.end()){
                if(singles>=solo_budget)continue;
                ++singles;
            }
            if(limit && std::find(state.slot_owner.begin(),state.slot_owner.end(),id)==state.slot_owner.end()){
                if(started>=max_cold)continue;
                ++started;
            }
            if(state.read_confidence>0 && state.confidence_rows>=8 &&
               1-miss_probability[id]<state.read_confidence &&
               std::find(state.slot_owner.begin(),state.slot_owner.end(),id)==state.slot_owner.end()){
                ++state.skipped_reads;
                continue;
            }
            phone_schedule_slot(state,id,predicted.data(),count);
        }
    }
    if(state.collect_io){phone_io_flush(&state.io_batch,state.pending);state.collect_io=false;}
}
static bool phone_wait_required(phone_router_state &s,bool gate,bool wait){
    auto deadline=wait?DISPATCH_TIME_FOREVER:DISPATCH_TIME_NOW;
    if(!s.phase_winners && !s.late_gate_async)return dispatch_group_wait(gate && s.gate_reads?s.gate_reads:s.pending,deadline)==0;
    for(int j=0;j<s.required_count;++j){
        int slot=s.required_slots[j];
        auto group=(gate && s.gate_reads)?s.gate_slots[slot]:s.slot_groups[slot];
        if(group && dispatch_group_wait(group,deadline)!=0)return false;
    }
    return true;
}
static void phone_select_rows(phone_router_state &state,const float *scores,int32_t *maps,int rows,bool async_late_gate=false){
    state.late_gate_async=false;
    phone_wait_seed(state);
    if(state.direct_weights){
        for(int t=0;t<rows;++t)for(int e=0;e<256;++e){
            maps[t*256+e]=state.nominated_at.empty() || state.allowed_rows[t][e]?e:-1;
        }
        if(async_late_gate)std::fill_n(maps+rows*256,256,0);
        state.finals+=rows;
        return;
    }
    std::array<int,64> winners{},unique{};
    int used=0;
    for(int row=0;row<rows;++row){
        const auto &allowed=state.allowed_rows[row];
        const auto *prob=scores+256*row;
        if(state.read_predictor>=3 && !state.nominated_at.empty()){
            const auto &pred=state.saved_forecast[row];
            float mean_x=std::accumulate(pred.begin(),pred.end(),0.f)/256.f,mean_y=0;
            std::array<float,256> target;
            for(int e=0;e<256;++e){target[e]=logf(std::max(prob[e],1e-16f));mean_y+=target[e]/256.f;}
            float cov=0,var=0,alpha=1.f/std::min(++state.read_observations,16u);
            for(int e=0;e<256;++e){
                const float dx=pred[e]-mean_x-state.read_x_mean[e],dy=target[e]-mean_y-state.read_y_mean[e];
                state.read_x_mean[e]+=alpha*dx;
                state.read_y_mean[e]+=alpha*dy;
                state.read_var[e]=(1-alpha)*(state.read_var[e]+alpha*dx*dx);
                state.read_cov[e]=(1-alpha)*(state.read_cov[e]+alpha*dx*dy);
                cov+=state.read_cov[e];var+=state.read_var[e];
            }
            state.read_slope=std::clamp((cov+8.f)/(var+8.f),0.f,2.f);
        }else if(state.read_predictor>=2 && !state.nominated_at.empty()){
            std::array<float,256> error;
            float mean=0;
            for(int e=0;e<256;++e){
                error[e]=std::log(std::max(prob[e],1e-16f))-state.saved_forecast[row][e];
                mean+=error[e]*(1.f/256);
            }
            const float alpha=state.read_observations?0.2f:1.f;
            for(int e=0;e<256;++e)state.read_correction[e]+=alpha*(error[e]-mean-state.read_correction[e]);
            state.read_observations++;
        }
        std::array<int,256> order;
        std::iota(order.begin(),order.end(),0);
        auto end=state.nominated_at.empty()?order.end():
                 std::remove_if(order.begin(),order.end(),[&](int id){return !allowed[id];});
        GGML_ASSERT(end-order.begin()>=state.used);
        std::partial_sort(order.begin(),order.begin()+state.used,end,[&](int a,int b){return prob[a]>prob[b];});
        if(state.read_confidence>0 && !state.nominated_at.empty()){
            const float alpha=1.f/std::min(16u,++state.confidence_rows);
            for(int j=0;j<state.used;++j){
                const int prediction=state.forecast_ranks[row][j];
                const bool hit=std::find(order.begin(),order.begin()+state.used,prediction)!=order.begin()+state.used;
                state.rank_hits[j]+=alpha*(float(hit)-state.rank_hits[j]);
            }
        }
        for(int j=0;j<state.used;++j){
            const int id=order[j];
            if(state.victim_mode==4)state.retention_score[id]=std::max(state.retention_score[id],1.5f-j/16.f);
            winners[row*state.used+j]=id;
            if(state.victim_mode==3)state.demand_age[id]=++state.demand_clock;
            if(state.trace_policy && rows==4 && !state.nominated_at.empty() && id==state.protected_row[row])
                ++state.routed_exceptions[row];
            if(std::find(unique.begin(),unique.begin()+used,id)==unique.begin()+used)unique[used++]=id;
        }
    }
    if(state.victim_mode==5)for(int j=0;j<used;++j)state.retention_score[unique[j]]+=2.f;
    const int64_t start=ggml_time_us();
    if (!state.overlap_slot_reads) dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
    std::array<int,256> slot_for{};
    state.collect_io=getenv("PHONE_BATCH_IO") && !state.overlap_slot_reads;
    for(int j=0;j<used;++j)slot_for[unique[j]]=phone_schedule_slot(state,unique[j],unique.data(),used);
    if(state.defer_down)for(int j=0;j<used;++j){
        const int e=unique[j],slot=slot_for[e];if(state.unfetched_down[slot])phone_issue_copy(state,e,slot,true);
    }
    if(state.collect_io){phone_io_flush(&state.io_batch,state.pending);state.collect_io=false;}
    const bool use_async_late = async_late_gate && state.wait_one_slot && !state.defer_down && !state.bank_peer;
    if(use_async_late){
        state.required_count=0;
        std::fill_n(maps+rows*256,256,0);
        for(int j=0;j<used;++j){
            const int slot=slot_for[unique[j]];
            if(state.slot_groups[slot] && dispatch_group_wait(state.slot_groups[slot],DISPATCH_TIME_NOW)!=0){
                maps[rows*256+slot]=1;
                state.required_slots[state.required_count++]=slot;
            }
        }
        state.late_gate_async=true;
    }else if(state.gate_reads){
        if(state.phase_winners){
            state.required_count=used;
            for(int j=0;j<used;++j)state.required_slots[j]=slot_for[unique[j]];
        }
        phone_wait_required(state,true,true);
    }
    else if(state.wait_winners){
        for(int j=0;j<used;++j){
            const int slot=slot_for[unique[j]];
            if(state.slot_groups[slot])dispatch_group_wait(state.slot_groups[slot],DISPATCH_TIME_FOREVER);
        }
        if(dispatch_group_wait(state.pending,DISPATCH_TIME_NOW))++state.continuing_reads;
    }else dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
    if(!use_async_late){
        state.wait_us+=ggml_time_us()-start;
        if(async_late_gate)std::fill_n(maps+rows*256,256,0);
    }
    if(state.next_advice && !state.nominated_at.empty()){
        // Warm source pages without assigning a staging slot or changing a route.
        const float *last=scores+(rows-1)*256;
        std::array<bool,256> unavailable{};
        for(int id:state.slot_owner)if(id>=0)unavailable[id]=true;
        for(int j=0;j<state.next_advice;++j){
            int best=-1;
            for(int id=0;id<256;++id){
                if(unavailable[id] || (state.hinted_at[id] && state.clock+1-state.hinted_at[id]<=8))continue;
                if(best<0 || last[id]>last[best])best=id;
            }
            if(best<0 || last[best]<0.75f*last[winners[rows*state.used-1]])break;
            phone_advise_expert(state,best);
            state.hinted_at[best]=state.clock+1;unavailable[best]=true;++state.page_hints;
        }
    }
    if (state.overlap_slot_reads) {
        if(use_async_late || state.wait_winners || state.gate_reads){
            for(size_t slot=0;slot<state.slot_owner.size();++slot){
                if(state.issued_slots[slot] && (!state.slot_groups[slot] || !dispatch_group_wait(state.slot_groups[slot],DISPATCH_TIME_NOW)))
                    state.issued_slots[slot]=false;
            }
        }else state.issued_slots.fill(false);
        ++state.block_batches;
    }
    std::fill_n(maps,rows*256,-1);
    for(int row=0;row<rows;++row){
        for(int j=0;j<state.used;++j){
            int id=winners[row*state.used+j];
            maps[row*256+slot_for[id]]=id;
            if (state.used==8 && std::getenv("PHONE_WINNER_IDS"))
                maps[row*256+128+j]=-2-slot_for[id];
        }
        ++state.finals;
    }
}
// Keep the physical weights for earlier rows alive while logical residency advances by one token.
static void phone_publish_rows(void *ptr,const float *scores,int32_t *maps,int rows,int from_forecast) {
    auto &state=*static_cast<phone_router_state *>(ptr);
    phone_route_scope traced(from_forecast==1?'F':'S',state.index);
    GGML_ASSERT(rows>=1 && rows<=8 && state.slot_owner.size()<=128);
    if(state.select_after_routing){
        GGML_ASSERT(from_forecast==0 || from_forecast==2);
        phone_select_rows(state,scores,maps,rows,from_forecast==2);
    }else for(int row=0;row<rows;++row){
        const float *values=scores+256*row;
        int32_t *map=maps+256*row;
        std::fill_n(map,256,-1);
        if(from_forecast){
            phone_nominate(state,values,256);
            for(size_t slot=0;slot<state.slot_owner.size();++slot){
                const int id=state.slot_owner[slot];
                if(id>=0 && state.nominated_at[id]){
                    map[slot]=id;
                    state.block_pins[slot]=true;
                }
            }
        }else{
            std::array<int,256> order;
            std::iota(order.begin(),order.end(),0);
            std::partial_sort(order.begin(),order.begin()+state.used,order.end(),
                              [&](int a,int b){return values[a]>values[b];});
            for(int j=0;j<state.used;++j){
                const int slot=phone_schedule_slot(state,order[j],order.data(),state.used);
                map[slot]=order[j];
                state.block_pins[slot]=true;
            }
        }
        ++state.finals;
    }
    // The selective path already waited for the projections it publishes.
    if(!state.select_after_routing){
        const int64_t start=ggml_time_us();
        dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
        state.wait_us+=ggml_time_us()-start;
    }
    // The GPU map still addresses the staged weights. Only ownership metadata changes here.
    // Retain at most the configured bank between blocks, as in single-token decoding.
    if(from_forecast && !state.select_after_routing){
        for(auto &id:state.slot_owner)if(id>=0 && !state.nominated_at[id]){state.id_slot[id]=-1;id=-1;}
    }else{
        int occupied=std::count_if(state.slot_owner.begin(),state.slot_owner.end(),[](int id){return id>=0;});
        const int retain=std::getenv("PHONE_PHYSICAL_SLOTS")?int(state.slot_owner.size()):state.persistent_capacity;
        while(occupied>retain){
            int oldest=-1;
            for(int i=0;i<int(state.slot_owner.size());++i)
                if(state.slot_owner[i]>=0 && (oldest<0 || state.slot_recent[i]<state.slot_recent[oldest]))oldest=i;
            state.id_slot[state.slot_owner[oldest]]=-1;state.slot_owner[oldest]=-1;
            --occupied;
        }
    }
    state.block_pins.fill(false);
}
// When every admissible expert is staged, the GPU can select the actual top eight itself.
static int phone_complete_rows(void *ptr,int32_t *maps,int rows){
    auto &s=*static_cast<phone_router_state *>(ptr);
    s.late_gate_async=false;
    if(s.nominated_at.empty() || rows>8)return 0;
    if(s.defer_down)for(size_t slot=0;slot<s.slot_owner.size();++slot){
        const int e=s.slot_owner[slot];
        if(e>=0 && s.unfetched_down[slot])for(int t=0;t<rows;++t)if(s.allowed_rows[t][e])return 0;
    }
    if((rows==4 || (rows==5 && getenv("PHONE_FLASH_PARTIAL_PREFETCH"))) && s.index>0 && getenv("PHONE_SPLIT_HOT_GATE")){
        for(size_t slot=0;slot<s.slot_owner.size();++slot)maps[rows*256+slot]=s.incoming_slots[slot];
    }
    if(s.direct_weights){
        for(int t=0;t<rows;++t)for(int e=0;e<256;++e)maps[t*256+e]=s.allowed_rows[t][e]?e:-1;
        s.complete_maps+=rows;s.finals+=rows;
        return 1;
    }
    if(getenv("PHONE_VECTOR_SLOT_MAP") && getenv("PHONE_FLASH_PIPE") && getenv("PHONE_FLASH_ROUTER") &&
       !getenv("PHONE_COVER_MISSING") && s.index>0 && s.slot_owner.size()<=256){
        for(int t=0;t<rows;t++){
            const auto count=phone_slot_map_row(s.slot_owner.data(),s.slot_owner.size(),s.allowed_rows[t].data(),maps+256*t);
            if(count!=64)return 0;
        }
        if(s.phase_winners){
            s.required_count=0;
            for(size_t slot=0;slot<s.slot_owner.size();++slot){
                bool present=false;
                for(int t=0;t<rows;++t)present|=maps[256*t+slot]>=0;
                if(present)s.required_slots[s.required_count++]=slot;
            }
        }
        static int seen=0;if(!(seen&(1<<rows))){seen|=1<<rows;printf("vector_slot_map_rows=%d\n",rows);}
        s.complete_maps+=rows;s.finals+=rows;
        return 1;
    }
    if(getenv("PHONE_BANK_INDEX") && getenv("PHONE_FULL_BANK") && s.index>0 && !s.phase_winners){
        std::fill_n(maps,rows*256,-1);
        std::array<int,8> counts{};
        for(size_t slot=0;slot<s.slot_owner.size();++slot){
            int e=s.slot_owner[slot];
            if(e<0)continue;
            for(int t=0;t<rows;++t){
                if(!s.allowed_rows[t][e])continue;
                maps[t*256+slot]=e;++counts[t];
            }
        }
        for(int t=0;t<rows;++t)GGML_ASSERT(counts[t]==s.persistent_capacity);
        s.complete_maps+=rows;s.finals+=rows;
        static bool logged=false;if(rows==4 && !logged){logged=true;printf("full_bank_index_rows=4\n");}
        return 1;
    }
    if(s.cache_policy && !getenv("PHONE_COVER_MISSING")){
        s.required_count=0;
        for(int t=0;t<rows;++t){
            auto *map=maps+t*256;
            std::fill_n(map,256,-1);
            int found=0;
            for(size_t i=0;i<s.slot_owner.size();++i){
                const int e=s.slot_owner[i];
                if(e>=0 && s.allowed_rows[t][e]){map[i]=e;++found;}
            }
            if(found!=s.eligible_count[t])return 0;
        }
        if(s.phase_winners)for(size_t i=0;i<s.slot_owner.size();++i){
            bool present=false;
            for(int t=0;t<rows;++t)present|=maps[t*256+i]>=0;
            if(present)s.required_slots[s.required_count++]=i;
        }
        s.complete_maps+=rows;s.finals+=rows;
        return 1;
    }
    std::array<int,256> slot;
    slot.fill(-1);
    for(size_t i=0;i<s.slot_owner.size();++i)if(s.slot_owner[i]>=0)slot[s.slot_owner[i]]=int(i);
    if(const char *setting=getenv("PHONE_COVER_MISSING")){
        int allowed[256],missing[256],n=0,m=0;
        const int limit=atoi(setting);
        for(int e=0;e<256;++e){
            bool admit=false;
            for(int t=0;t<rows;++t)admit|=s.allowed_rows[t][e];
            if(!admit)continue;
            allowed[n++]=e;
            if(slot[e]<0)missing[m++]=e;
            if(m>limit || n>(int)s.slot_owner.size())return 0;
        }
        if(m && !s.overlap_slot_reads)dispatch_group_wait(s.pending,DISPATCH_TIME_FOREVER);
        for(int i=0;i<m;++i)phone_schedule_slot(s,missing[i],allowed,n);
        s.cover_reads+=m;
    }else{
    for(int t=0;t<rows;++t)for(int e=0;e<256;++e)
        if(s.allowed_rows[t][e] && slot[e]<0)return 0;
    }
    std::fill_n(maps,rows*256,-1);
    for(int t=0;t<rows;++t)for(size_t i=0;i<s.slot_owner.size();++i){
        int e=s.slot_owner[i];
        if(e>=0 && s.allowed_rows[t][e])maps[t*256+i]=e;
    }
    if(s.phase_winners){
        s.required_count=0;
        for(size_t i=0;i<s.slot_owner.size();++i){
            bool present=false;
            for(int t=0;t<rows;++t)present|=maps[t*256+i]>=0;
            if(present)s.required_slots[s.required_count++]=i;
        }
    }
    s.complete_maps+=rows;s.finals+=rows;
    return 1;
}
static int phone_down_ready(void *ptr,int wait){
    auto &s=*static_cast<phone_router_state *>(ptr);
    return phone_wait_required(s,false,wait!=0);
}
static void phone_wait_reads(void *ptr){
    auto &s=*static_cast<phone_router_state *>(ptr);
    int64_t start=ggml_time_us();phone_wait_required(s,true,true);
    s.wait_us+=ggml_time_us()-start;
}
static int phone_incoming_count(void *ptr){
    const auto &s=*static_cast<phone_router_state *>(ptr);
    return std::count(s.incoming_slots.begin(),s.incoming_slots.end(),uint8_t(1));
}
static void *phone_all_reads(void *ptr,int gate){
    auto &s=*static_cast<phone_router_state *>(ptr);
    if(s.phase_winners || s.late_gate_async)return nullptr;
    return (void *)(gate && s.gate_reads?s.gate_reads:s.pending);
}
static int phone_bank_ready(void *ptr){
    auto &state=*static_cast<phone_router_state *>(ptr);
    return state.pending && phone_wait_required(state,true,false);
}
static void phone_publish_pipe(void * ptr,const float * actual,int32_t * map) {
    auto & state=*static_cast<phone_router_state *>(ptr);
    if(state.nominated_at.empty()) {
        GGML_ASSERT(actual);
        std::array<int,256> order;
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+state.used,order.end(),
                          [&](int a,int b){return actual[a]>actual[b];});
        for(int j=0;j<state.used;++j) phone_schedule_slot(state,order[j],order.data(),state.used);
    }
    int64_t start=ggml_time_us();
    bool defer=false;
    if(std::getenv("PHONE_DEFER_READS") && !state.nominated_at.empty() &&
       dispatch_group_wait(state.pending,DISPATCH_TIME_NOW)!=0){
        int usable=0;
        for(size_t i=0;i<state.slot_owner.size();++i){
            int e=state.slot_owner[i];
            if(e>=0 && state.nominated_at[e] && !state.loading[i])++usable;
        }
        defer=usable>=state.used;
    }
    if(!defer)dispatch_group_wait(state.pending,DISPATCH_TIME_FOREVER);
    else ++state.deferred_publications;
    state.wait_us+=ggml_time_us()-start;
    std::fill(map,map+256,-1);
    for(size_t slot=0;slot<state.slot_owner.size();++slot) {
        const int expert=state.slot_owner[slot];
        if(expert>=0 && !(defer && state.loading[slot]) && (state.nominated_at.empty() || state.nominated_at[expert])) map[slot]=expert;
    }
    ++state.finals;
}
static void phone_current_and_next(ggml_tensor * out,const ggml_tensor * scores,const ggml_tensor * predicted,
                                   int thread,int nth,void * data) {
    if(thread!=0) return;
    auto & state=*static_cast<phone_router_state *>(data);
    GGML_ASSERT(predicted->ne[0]==256 && predicted->type==GGML_TYPE_F32 && ggml_is_contiguous(predicted));
    int64_t start=ggml_time_us();
    phone_nominate(phone_router_layers.at(state.forecast_dest),static_cast<const float *>(predicted->data),256);
    phone_current_slots(out,scores,thread,nth,data);
    state.callback_us+=ggml_time_us()-start;
}

static void phone_admit(ggml_tensor * out, const ggml_tensor * current, const ggml_tensor * scores,
                        int thread, int, void * context) {
    if (thread != 0) return;
    auto & state = *static_cast<phone_router_state *>(context);
    GGML_ASSERT(scores->type == GGML_TYPE_F32 && ggml_is_contiguous(scores));
    const float * predicted = static_cast<const float *>(scores->data);
    const int count = scores->ne[0];
    phone_nominate(state,predicted,count);
    GGML_ASSERT(ggml_is_contiguous(current) && ggml_is_contiguous(out));
    memcpy(out->data,current->data,ggml_nbytes(current));
}

ggml_tensor * phone_early_admission(ggml_context * ctx,ggml_tensor * cur,ggml_tensor * scores,int layer,int origin) {
    if(std::getenv("PHONE_JOIN_ROUTERS")) {
        if(getenv("PHONE_KEEP_FORECAST")){
            ggml_set_output(scores);
            if(scores->view_src)ggml_set_output(scores->view_src);
        }
        phone_router_layers.at(origin).next_forecast=scores;
        phone_router_layers.at(origin).forecast_dest=layer;
        return cur;
    }
    return ggml_map_custom2(ctx,cur,scores,phone_admit,1,&phone_router_layers.at(layer));
}

static void phone_final_scores(ggml_tensor * dest,const ggml_tensor * scores,int thread,int,void * context) {
    if (thread != 0) return;
    auto & state=*static_cast<phone_router_state *>(context);
    auto * in=static_cast<const float *>(scores->data);
    auto * out=static_cast<float *>(dest->data);
    GGML_ASSERT(ggml_is_contiguous(scores) && scores->type == GGML_TYPE_F32);
    for(int i=0;i<scores->ne[0];++i) out[i]=(state.nominated_at.empty() || state.nominated_at[i]) ? in[i] : -INFINITY;
    ++state.finals;
}
extern "C" void phone_routing_cost(uint64_t * wait,uint64_t * total,uint64_t * traffic) {
    *wait=*total=*traffic=0;
    for(auto & st:phone_router_layers) {
        *wait+=st.wait_us;*total+=st.callback_us;*traffic+=st.bytes_copied;
    }
}
extern "C" void phone_admission_stats(unsigned * predictions,unsigned * reads,unsigned * finals) {
#ifdef __APPLE__
    dispatch_group_wait(phone_reads, DISPATCH_TIME_FOREVER);
#endif
    if(std::getenv("PHONE_DEFER_READS")){
        unsigned deferred=0;
        for(auto &st:phone_router_layers){if(st.pending)dispatch_group_wait(st.pending,DISPATCH_TIME_FOREVER);deferred+=st.deferred_publications;}
        printf("deferred_publications=%u\n",deferred);
    }
    if(getenv("PHONE_METAL_IO") || getenv("PHONE_VERIFY_MTLIO"))printf("metal_io_expert_reads=%u\n",phone_mtl_reads.load());
    if(std::getenv("PHONE_ADVISE_COLD"))
        printf("expert_readahead_ok=%u failed=%u\n",phone_advice_ok.load(),phone_advice_error.load());
    if(std::getenv("PHONE_COMPLETE_MAP")){
        unsigned complete=0;for(const auto &s:phone_router_layers)complete+=s.complete_maps;
        printf("early_complete_routes=%u\n",complete);
        if(getenv("PHONE_COVER_MISSING")){unsigned reads=0;for(auto &s:phone_router_layers)reads+=s.cover_reads;printf("early_cover_reads=%u\n",reads);}
    }
    if(std::getenv("PHONE_POLICY_COUNTS")){
        for(int r=0;r<4;++r){
            unsigned total=0,admitted=0,routed=0;
            for(const auto &s:phone_router_layers){
                total+=s.observed_rows[r];admitted+=s.admitted_exceptions[r];routed+=s.routed_exceptions[r];
            }
            printf("policy_position=%d forecasts=%u exempt_admitted=%u exempt_routed=%u\n",r,total,admitted,routed);
        }
    }
    if (std::getenv("PHONE_LAYER_STATS")) {
        for (size_t i=0;i<phone_router_layers.size();++i) {
            auto &s=phone_router_layers[i];
            if(getenv("PHONE_FULL_BANK") && s.max_residency_union)printf("resident_union_layer=%zu peak=%u\n",i,s.max_residency_union);
            if(s.bank_context)printf("layer_io=%zu reads=%u wait_us=%llu hits=%llu bytes=%llu\n", i,s.copied,(unsigned long long)s.wait_us,(unsigned long long)s.slot_hits,(unsigned long long)s.bytes_copied);
        }
    }
    uint64_t bytes=0;unsigned copies=0,high=0;
    for(auto & st:phone_router_layers){bytes+=st.bytes_copied;copies+=st.copied;high+=st.high_ids;}
    if(!phone_sources.empty()) printf("direct_read_bytes=%llu\n",(unsigned long long)phone_disk_bytes.load());
    if(std::getenv("PHONE_GPU_BANK")) printf("bank_copy_bytes=%llu physical_fills=%u fills_ids_64_255=%u eligible=256\n",(unsigned long long)bytes,copies,high);
    uint64_t hits=0;
    for(const auto &st:phone_router_layers)hits+=st.slot_hits;
    printf("slot_lookup_hits=%llu slot_lookup_misses=%u\n",(unsigned long long)hits,copies);
    *predictions=*reads=*finals=0;
    for(const auto & state:phone_router_layers) {
        *predictions+=state.clock; *reads+=state.reads; *finals+=state.finals;
    }
}

static void phone_block_router(ggml_tensor * dst, const ggml_tensor * src,
                               int ith, int, void * data) {
    if (ith != 0) return;
    auto & state = *static_cast<phone_router_state *>(data);
    const int experts = src->ne[0];
    const char * configured = std::getenv("PHONE_ROUTER_WIDTH");
    const int width = configured ? std::min(experts, std::atoi(configured)) : experts;
    GGML_ASSERT(src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) &&
                ggml_is_contiguous(dst) && ggml_nelements(src) == experts);
    const float * scores = static_cast<const float *>(src->data);
    float * output = static_cast<float *>(dst->data);
    if (width == experts) {
        std::copy(scores, scores + experts, output);
    } else {
        if (state.step++ % 4 == 0) {
            state.order.resize(experts);
            std::iota(state.order.begin(), state.order.end(), 0);
            std::partial_sort(state.order.begin(), state.order.begin() + width, state.order.end(),
                              [scores](int a, int b) { return scores[a] > scores[b]; });
        }
        std::fill(output, output + experts, -INFINITY);
        for (int i = 0; i < width; ++i) {
            const int expert = state.order[i];
            output[expert] = scores[expert];
        }
        if (std::getenv("PHONE_ROUTER_EXCEPTION") && width < experts) {
            auto first = state.order.begin() + width;
            auto best = std::max_element(first, state.order.end(),
                        [scores](int a, int b) { return scores[a] < scores[b]; });
            output[*best] = scores[*best];
        }
    }
#ifdef __APPLE__
    if (state.prefetch) {
        // Use the next layer's selections from its preceding token as a lookahead.
        if (size_t(state.index + 1) < phone_router_layers.size()) {
            const auto & next = phone_router_layers[state.index + 1];
            phone_prefetch(next, next.previous.data(), int(next.previous.size()));
        }
        state.previous.resize(experts);
        std::iota(state.previous.begin(), state.previous.end(), 0);
        std::partial_sort(state.previous.begin(), state.previous.begin()+state.used, state.previous.end(),
                          [output](int a, int b) { return output[a] > output[b]; });
    }
#endif
}

static void phone_predict_router(ggml_tensor * dst, const ggml_tensor * src,
                                 const ggml_tensor * ids, int ith, int nth, void * data) {
    phone_block_router(dst, src, ith, nth, data);
    if (ith != 0) return;
    const auto & state = *static_cast<phone_router_state *>(data);
    const auto & next = phone_router_layers[state.index+1];
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int));
    phone_prefetch(next, static_cast<const int *>(ids->data), ids->ne[0]);
}

// dedup helpers

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        bool force_f16 = false) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    // flash attention and the lightning indexer require an f16 mask
    const auto type = (cparams.flash_attn || force_f16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool can_reuse_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static bool can_reuse_attn_mask(
        const llm_attn_mask & attn_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;
    const uint32_t n_slices  = llama_kv_cache::get_n_kv_slices(ubatch);
    const auto     n_tokens  = ubatch.n_tokens;

    // the current ubatch uses rows only when rows are enabled and it can split into streams
    const bool use_rows = n_kv_rows > 0 && n_slices > 0;

    // the previous mask and the current ubatch must agree on the layout
    if (use_rows != (attn_mask.rows != nullptr)) {
        return false;
    }

    if (!use_rows) {
        return can_reuse_kq_mask(attn_mask.raw, mctx, ubatch, cparams);
    }

    bool res = true;
    res &= attn_mask.n_kv == mctx->get_n_kv();
    res &= attn_mask.rows->ne[0] == n_kv_rows;
    res &= attn_mask.rows->ne[1] == n_slices;
    res &= attn_mask.raw->ne[0] == n_kv_rows;
    res &= attn_mask.raw->ne[1] == n_tokens/n_slices;
    res &= attn_mask.raw->ne[3] == n_slices;

    return res;
}

// KQ mask over the cell lists of kv_rows, or over the whole cache if kv_rows is not used
static llm_attn_mask build_attn_inp_attn_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    llm_attn_mask attn_mask;

    attn_mask.n_kv = mctx->get_n_kv();

    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;

    if (n_kv_rows == 0) {
        attn_mask.rows = nullptr;
        attn_mask.raw = build_attn_inp_kq_mask(ctx, mctx, ubatch, cparams);
    } else {
        const uint32_t n_slices = llama_kv_cache::get_n_kv_slices(ubatch);

        attn_mask.rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_rows, n_slices);
        ggml_set_input(attn_mask.rows);
        ggml_set_name(attn_mask.rows, "attn_inp_kv_rows");

        attn_mask.raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_rows, ubatch.n_tokens/n_slices, 1, n_slices);
        ggml_set_input(attn_mask.raw);
        ggml_set_name(attn_mask.raw, "attn_inp_kq_mask");
    }

    return attn_mask;
}

// impl

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd_row && embd_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd_rows, ubatch->embd_row, 0, n_tokens*ggml_element_size(embd_rows));
    }

    if (ubatch->embd && embd && !ubatch->is_mixed()) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (ubatch->is_mixed() && embd) {
        GGML_ASSERT(mixed_tokens && mixed_slots && mixed_embd && "mixed token/embd ubatch is not supported here");

        std::vector<int32_t> ids;
        std::vector<int64_t> slots;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            if (!ubatch->type[i]) {
                ids.push_back(ubatch->token[i]);
                slots.push_back(i);
            }
        }
        GGML_ASSERT((int64_t) ids.size() == mixed_tokens->ne[0]);
        GGML_ASSERT(n_embd == mixed_embd->ne[0]);

        ggml_backend_tensor_set(mixed_tokens, ids.data(),    0, ggml_nbytes(mixed_tokens));
        ggml_backend_tensor_set(mixed_slots,  slots.data(),  0, ggml_nbytes(mixed_slots));
        ggml_backend_tensor_set(mixed_embd,   ubatch->embd,  0, ggml_nbytes(mixed_embd));
    }

    if (scale_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<float> data(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            data[i] = is_embd ? 1.0f : scale_tok;
        }
        ggml_backend_tensor_set(scale_rows, data.data(), 0, ggml_nbytes(scale_rows));
    }
}

// number of token rows of the mixed path, a non-mixed ubatch is sized for the worst case
static int64_t llm_graph_n_tok_rows(const llama_ubatch & ubatch) {
    if (!ubatch.is_mixed()) {
        return ubatch.n_tokens;
    }
    int64_t n = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        n += !ubatch.type[i];
    }
    return n;
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   &&   embd->ne[1] == params.ubatch.n_tokens);
    res &= (!mixed_tokens) || mixed_tokens->ne[0] == llm_graph_n_tok_rows(params.ubatch);
    res &= (!mixed_embd)   || mixed_embd->ne[1]   == params.ubatch.n_tokens;
    res &= (!scale_rows) || scale_rows->ne[1] == params.ubatch.n_tokens;
    res &= (!params.ubatch.embd_row) || (embd_rows && embd_rows->ne[0] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_embd_h::set_input(const llama_ubatch * ubatch) {
    ASSERT_EMBD_OR_TOKEN(*ubatch);

    const int64_t n_tokens = ubatch->n_tokens;

    if (ubatch->token) {
        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    } else {
        // note: mtmd embedding input goes through here
        GGML_ASSERT(ubatch->embd);
        GGML_ASSERT(n_embd == embd->ne[0]);

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (h_rows) {
        GGML_ASSERT(ubatch->data && ubatch->data->embd_state_row.size() == (size_t) n_tokens);
        ggml_backend_tensor_set(h_rows, ubatch->data->embd_state_row.data(), 0, n_tokens*ggml_element_size(h_rows));
        return;
    }

    GGML_ASSERT(ubatch->embd_state && "this graph requires a state embedding, see llama_batch_ext_set_embd_state()");
    GGML_ASSERT(n_embd_state == h->ne[0]);

    ggml_backend_tensor_set(h, ubatch->embd_state, 0, n_tokens*n_embd_state*ggml_element_size(h));
}

bool llm_graph_input_embd_h::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token)      || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)       || (embd   && embd->ne[1]   == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd_state) || (h      && h->ne[1]      == params.ubatch.n_tokens);

    const bool has_rows = params.ubatch.data && !params.ubatch.data->embd_state_row.empty();
    res &= has_rows == (h_rows != nullptr);
    res &= !has_rows || h_rows->ne[0] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_batch_idxs::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ubatch->data && ubatch->data->batch_idxs.size() == (size_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(idxs->buffer));

    int64_t * data = (int64_t *) idxs->data;
    for (int64_t i = 0; i < n_tokens; ++i) {
        data[i] = ubatch->data->batch_idxs[i];
    }
}

bool llm_graph_input_batch_idxs::can_reuse(const llm_graph_params & params) {
    return idxs->ne[0] == params.ubatch.n_tokens;
}

namespace {
thread_local const llama_pos *flash_vision_positions=nullptr;
thread_local size_t flash_vision_rows=0;
thread_local int flash_vision_shift=0;
}

extern "C" void millie_flash_vision_positions(const llama_pos *positions,size_t rows,int shift) {
    flash_vision_positions=positions;
    flash_vision_rows=rows;
    flash_vision_shift=shift;
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        const bool has_embd = ubatch->is_mixed() || ubatch->token == nullptr;
        if(flash_vision_positions && n_pos_per_embd==4){
            // Flash cache and PLE use physical row indices. Only rotary coordinates are compressed.
            std::vector<llama_pos> adjusted(4*n_tokens);
            for(int64_t i=0;i<n_tokens;++i){
                const auto row=ubatch->pos[i];
                const auto p=row-flash_vision_shift;
                const std::array<llama_pos,4> subsequent={p,p,p,0};
                const auto *coords=row>=0 && size_t(row)<flash_vision_rows ? flash_vision_positions+4*row : subsequent.data();
                const bool swap=rope_section_order==LLAMA_ROPE_SECTION_ORDER_ZYXT &&
                    (ubatch->is_mixed() ? ubatch->type[i]!=0 : has_embd);
                for(int dim=0;dim<4;++dim)adjusted[dim*n_tokens+i]=coords[swap && (dim==0 || dim==3)?3-dim:dim];
            }
            ggml_backend_tensor_set(pos,adjusted.data(),0,adjusted.size()*sizeof(llama_pos));
            return;
        }
        if(const char *shift=getenv("PHONE_HISTORY_OFFSET")){
            GGML_ASSERT(!has_embd);
            std::vector<llama_pos> adjusted(ubatch->pos,ubatch->pos+n_tokens*n_pos_per_embd);
            for(int d=0;d<std::min<int>(3,n_pos_per_embd);++d)
                for(int t=0;t<n_tokens;++t)adjusted[d*n_tokens+t]+=atoi(shift);
            ggml_backend_tensor_set(pos,adjusted.data(),0,adjusted.size()*sizeof(llama_pos));
            return;
        }
        if (rope_section_order == LLAMA_ROPE_SECTION_ORDER_TYXZ || !has_embd) {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
            return;
        }

        // input is always [t, y, x, z]
        // token entries are expanded by the batch to [p, p, p, 0]
        GGML_ASSERT(n_pos_per_embd == 4);

        // slot index per section, slots are t = 0, y = 1, x = 2, z = 3
        std::array<int64_t, 4> slot_of_section = { 0, 1, 2, 3 };
        switch (rope_section_order) {
            case LLAMA_ROPE_SECTION_ORDER_TYXZ: break;
            case LLAMA_ROPE_SECTION_ORDER_ZYXT: slot_of_section = { 3, 1, 2, 0 }; break;
            default: GGML_ABORT("unsupported rope section order");
        }

        std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = ubatch->is_mixed() ? ubatch->type[i] != 0 : true;
            for (int64_t s = 0; s < 4; ++s) {
                const int64_t slot = is_embd ? slot_of_section[s] : s;
                pos_data[s*n_tokens + i] = ubatch->pos[slot*n_tokens + i];
            }
        }
        ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && attn_scale) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(f_attn_temp_scale != 0.0f);
        GGML_ASSERT(n_attn_temp_floor_scale != 0);

        std::vector<float> attn_scale_data(n_tokens, 0.0f);
        if (attn_temp_pow) {
            // (1 + (pos + offset) / length) ^ power
            for (int i = 0; i < n_tokens; ++i) {
                const double pos = ubatch->pos[i];
                attn_scale_data[i] = (float) std::exp((double) f_attn_temp_scale *
                    std::log1p((pos + f_attn_temp_offset) / (double) n_attn_temp_floor_scale));
            }
        } else {
            for (int i = 0; i < n_tokens; ++i) {
                const float pos = ubatch->pos[i];
                attn_scale_data[i] = std::log(
                    std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
                ) * f_attn_temp_scale + 1.0;
            }
        }

        ggml_backend_tensor_set(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
}

bool llm_graph_input_attn_temp::can_reuse(const llm_graph_params & params) {
    // only the power form opts in; the log form keeps no reuse
    return attn_temp_pow && attn_scale != nullptr && attn_scale->ne[2] == params.ubatch.n_tokens;
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(pos_bucket->buffer));
        GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

        int32_t * data = (int32_t *) pos_bucket->data;

        for (int j = 0; j < n_tokens; ++j) {
            for (int i = 0; i < n_tokens; ++i) {
                data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
            }
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = i;
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = i;
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_moe_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(ggml_backend_buffer_is_host(ids->buffer));

    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    // seed from the position: new ids for each step, also when the graph is rebuilt
    std::mt19937 rng(ubatch->pos ? (uint32_t) ubatch->pos[0] : 0);

    std::vector<int32_t> perm(n_expert);
    std::iota(perm.begin(), perm.end(), 0);

    int32_t * data = (int32_t *) ids->data;

    // partial Fisher-Yates: n_used distinct experts per token
    for (int64_t i = 0; i < n_tokens; ++i) {
        for (int64_t j = 0; j < n_used; ++j) {
            std::swap(perm[j], perm[j + rng() % (n_expert - j)]);
            data[i*n_used + j] = perm[j];
        }
    }
}

bool llm_graph_input_moe_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= ids->ne[1] == params.ubatch.n_tokens;

    return res;
}

bool llm_graph_pools_spans(const llama_cparams & cparams) {
    return cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST);
}

int64_t llm_graph_n_pooled(const llama_cparams & cparams, const llama_ubatch & ubatch) {
    return llm_graph_pools_spans(cparams) ? std::max<int64_t>(LLAMA_MAX_POOL_SPANS, cparams.n_seq_max) : ubatch.n_seqs_unq;
}

std::vector<llama_ubatch_span> llm_graph_pooling_spans(const llama_cparams & cparams, const llama_ubatch & ubatch) {
    return llm_graph_pools_spans(cparams) ? llama_ubatch_get_spans(ubatch) : std::vector<llama_ubatch_span>();
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings   &&
       (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK )) {

        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

        float * data = (float *) mean->data;

        memset(mean->data, 0, ggml_nbytes(mean));

        const auto spans = llm_graph_pooling_spans(cparams, *ubatch);
        if (!spans.empty()) {
            GGML_ASSERT((int64_t) spans.size() <= mean->ne[1]);
            for (size_t s = 0; s < spans.size(); ++s) {
                for (int32_t i = spans[s].start; i < spans[s].end; ++i) {
                    data[s*n_tokens + i] = 1.0f/float(spans[s].end - spans[s].start);
                }
            }
            return;
        }

        std::vector<uint64_t> sums(n_seqs_unq, 0);
        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                sums[seq_idx] += ubatch->n_seq_tokens;
            }
        }

        std::vector<float> div(n_seqs_unq, 0.0f);
        for (int s = 0; s < n_seqs_unq; ++s) {
            const uint64_t sum = sums[s];
            if (sum > 0) {
                div[s] = 1.0f/float(sum);
            }
        }

        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                for (int j = 0; j < n_seq_tokens; ++j) {
                    data[seq_idx*n_tokens + i + j] = div[seq_idx];
                }
            }
        }
    }
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    if (cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST
    )) {
        GGML_ASSERT(cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(cls->buffer));

        uint32_t * data = (uint32_t *) cls->data;

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && cparams.causal_attn)
        );

        memset(cls->data, 0, ggml_nbytes(cls));

        const auto spans = llm_graph_pooling_spans(cparams, *ubatch);
        if (!spans.empty()) {
            GGML_ASSERT((int64_t) spans.size() <= cls->ne[0]);
            for (size_t s = 0; s < spans.size(); ++s) {
                data[s] = last ? spans[s].end - 1 : spans[s].start;
            }
            return;
        }

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = ubatch->pos[i];

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                if (
                    (target_pos[seq_idx] == -1) ||
                    ( last && pos >= target_pos[seq_idx]) ||
                    (!last && pos <  target_pos[seq_idx])
                ) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = i;
                }
            }
        }

        for (int s = 0; s < n_seqs_unq; ++s) {
            if (target_row[s] >= 0) {
                data[s] = target_row[s];
            }
        }
    }
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    const int64_t n_rs = mctx->get_n_rs();

    if (s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }

    set_input_rep(mctx, ubatch);
}

void llm_graph_input_rs::set_input_rep(const llama_memory_recurrent_context * mctx, const llama_ubatch * ubatch) {
    if (!has_rep) {
        return;
    }

    const int64_t n_seqs = ubatch->n_seqs;

    int32_t * reps = (int32_t *) rep_n->data;
    int32_t * cols = (int32_t *) rep_cols->data;

    GGML_ASSERT((!rep_n->buffer && delta_ticket && delta_ticket->data) || ggml_backend_buffer_is_host(rep_n->buffer));
    if(delta_ticket && delta_ticket->data)GGML_ASSERT(ggml_backend_buffer_is_host(delta_ticket->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(rep_cols->buffer));

    for (int64_t s = 0; s < n_seqs; ++s) {
        const int64_t n_rep = mctx->get_rs_rep(s);
        GGML_ASSERT(n_rep <= n_pend);

        if(reps)reps[s] = n_rep;
        if(delta_ticket && delta_ticket->data){
            auto *tickets=(uint32_t *)delta_ticket->data;
            tickets[0]=n_rep;tickets[1]=mctx->get_delta_ticket(s,true);tickets[2]=mctx->get_delta_ticket(s,false);
        }

        // the conv history is [window | pending]: the window after the kept tokens
        for (int64_t c = 0; c < n_conv; ++c) {
            cols[s*n_conv + c] = n_rep + c;
        }
    }
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= s_copy->ne[0] == mctx->get_n_rs();

    res &= s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= head == mctx->get_head();
    res &= rs_z == mctx->get_rs_z();
    res &= rs_in_place == mctx->get_rs_in_place();

    return res;
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

template <typename T>
static void print_mask(const T * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swa_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < std::min((int64_t)20, n_tokens); ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
            float val = llama_cast<float>(data[i * n_kv + j]);
            if (val == -INFINITY) {
                LLAMA_LOG_DEBUG(" ∞");
            } else {
                LLAMA_LOG_DEBUG(" 0");
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = self_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type, bool causal, const int32_t * scope) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];
            const int32_t      g1 = scope ? scope[i1] : 0;

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];
                const int32_t   g0    = scope ? scope[i0] : 0;

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask other scopes, see llama_batch_ext_set_attn_scope()
                if (g0 != 0 && g1 != 0 && g0 != g1) {
                    continue;
                }

                // mask future tokens
                if (causal && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = llama_cast<T>(hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f);
            }
        }

        if (debug) {
            print_mask(data, n_tokens, n_kv, n_swa, swa_type);
        }
    };

    // see llama_non_causal_type
    const bool causal     = cparams.causal_attn;
    const bool causal_swa = cparams.causal_attn || hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY;

    GGML_ASSERT(self_attn_mask.raw);
    GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask.raw->buffer));
    if (self_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal, ubatch->attn_scope);
    } else {
        fill_mask((float       *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal, ubatch->attn_scope);
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_attn_mask_swa.raw);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask_swa.raw->buffer));
        if (self_attn_mask_swa.raw->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
        } else {
            fill_mask((float       *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
        }
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    // the idxs are left unallocated when the KV cache is bypassed during training
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs, ubatch);
    }
    if (self_v_idxs && self_v_idxs->buffer) {
        mctx->set_input_v_idxs(self_v_idxs, ubatch);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    // (e.g. DFlash's KV-injection pass)
    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);

    mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    return res;
}

llm_graph_input_attn_kv_msa::llm_graph_input_attn_kv_msa(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        const llama_kv_cache_msa_context * mctx) :
    llm_graph_input_attn_kv(hparams, cparams, mctx->get_base()),
    mctx_msa(mctx) {
}

void llm_graph_input_attn_kv_msa::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_attn_kv::set_input(ubatch);

    if (self_k_idxs_idx) {
        mctx_msa->get_idx()->set_input_k_idxs(self_k_idxs_idx, ubatch);
    }
}

bool llm_graph_input_attn_kv_msa::can_reuse(const llm_graph_params & params) {
    mctx_msa = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

    // the parent class operates on the base cache context
    this->mctx = mctx_msa->get_base();

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    if (self_k_idxs_idx) {
        res &= self_k_idxs_idx->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_attn_mask(self_attn_mask, this->mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa::set_input(const llama_ubatch * ubatch) {
    mctx->get_mla()->set_input_k_idxs(self_k_idxs_mla, ubatch);

    // leave unallocated when the top-k layers use the indexer mask
    if (self_attn_mask_mla.raw->buffer) {
        mctx->get_mla()->set_input_attn_mask(self_attn_mask_mla, ubatch, cparams.causal_attn);
    }

    mctx->get_lid()->set_input_k_idxs(self_k_idxs_lid, ubatch);

    mctx->get_lid()->set_input_attn_mask(self_attn_mask_lid, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_dsa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k_dsa::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs_mla->ne[0] == params.ubatch.n_tokens;
    res &= self_k_idxs_lid->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(self_attn_mask_mla, mctx->get_mla(), params.ubatch, params.cparams);
    res &= can_reuse_attn_mask(self_attn_mask_lid, mctx->get_lid(), params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa_iswa::set_input(const llama_ubatch * ubatch) {
    inp_dsa->set_input(ubatch);
    inp_swa->set_input(ubatch);
}

bool llm_graph_input_attn_k_dsa_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);

    inp_dsa->mctx = mctx->get_dsa();
    inp_swa->mctx = mctx->get_swa();

    bool res = true;

    res &= inp_dsa->can_reuse_impl(params);
    res &= inp_swa->can_reuse_impl(params);

    return res;
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
        if (self_v_idxs) {
            mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);
        }
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
        if (self_v_idxs_swa) {
            mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);
        }
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

void llm_graph_input_attn_k_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

static void dsv4_set_i64(ggml_tensor * dst, const std::vector<int64_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_i32(ggml_tensor * dst, const std::vector<int32_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_kq_mask(
        ggml_tensor * dst,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);
    GGML_ASSERT(dst->ne[0] == plan.n_kv);
    GGML_ASSERT(dst->ne[1] == (int64_t) n_tokens/n_stream);
    GGML_ASSERT(dst->ne[2] == 1);
    GGML_ASSERT(dst->ne[3] == n_stream);
    GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    if (dst->type == GGML_TYPE_F32) {
        float * data = (float *) dst->data;

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? 0.0f : -INFINITY;
            }
        }
    } else if (dst->type == GGML_TYPE_F16) {
        ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
        const ggml_fp16_t fp16_ninf = llama_cast<ggml_fp16_t>(-INFINITY);
        const ggml_fp16_t fp16_zero = llama_cast<ggml_fp16_t>(0.0f);

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? fp16_zero : fp16_ninf;
            }
        }
    }
}

static ggml_tensor * dsv4_build_raw_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);

    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool dsv4_can_reuse_raw_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

static bool dsv4_compress_debug() {
    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    return debug;
}

static void dsv4_set_comp_inputs(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        bool debug,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_set_i32(inp.state_pos, plan.state_pos);
    dsv4_set_i32(inp.state_persist_src_idxs, plan.state_persist_src_idxs);
    dsv4_set_i32(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs);
    dsv4_set_i32(inp.state_restore_src_idxs, plan.state_restore_src_idxs);
    dsv4_set_i32(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs);
    dsv4_set_i32(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs);
    dsv4_set_i32(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs);
    dsv4_set_i32(inp.state_read_idxs, plan.state_read_idxs);
    dsv4_set_i64(inp.state_write_idxs, plan.state_write_idxs);
    dsv4_set_i32(inp.state_write_pos, plan.state_write_pos);
    dsv4_set_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    if (debug || dsv4_compress_debug()) {
        LLAMA_LOG_INFO("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, name, n_tokens, (int) n_stream,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
    }
}

static bool dsv4_can_reuse_tensor_1d(ggml_tensor * t, int64_t ne0) {
    return (t == nullptr && ne0 == 0) || (t != nullptr && t->ne[0] == ne0);
}

static bool dsv4_can_reuse_kq_mask(
        ggml_tensor * t,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (plan.n_kv == 0) {
        return t == nullptr;
    }

    GGML_ASSERT(n_stream > 0);

    return t != nullptr &&
           t->ne[0] == plan.n_kv &&
           t->ne[1] == (int64_t) n_tokens/n_stream &&
           t->ne[2] == 1 &&
           t->ne[3] == n_stream;
}

static bool dsv4_can_reuse_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    bool res = true;
    res &= dsv4_can_reuse_tensor_1d(inp.state_pos, plan.state_pos.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_src_idxs, plan.state_persist_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_src_idxs, plan.state_restore_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_read_idxs, plan.state_read_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_idxs, plan.state_write_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_pos, plan.state_write_pos.size());
    res &= dsv4_can_reuse_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    return res;
}

static ggml_tensor * dsv4_build_input_1d(
        ggml_context * ctx,
        ggml_type type,
        int64_t ne0,
        const std::string & name) {
    if (ne0 == 0) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor_1d(ctx, type, ne0);
    ggml_set_input(res);
    ggml_set_name(res, name.c_str());

    return res;
}

static void dsv4_build_comp_inputs(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const llama_cparams & cparams,
        int64_t n_stream) {
    inp.state_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_pos.size(), std::string("dsv4_") + name + "_state_pos");
    inp.state_persist_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_src_idxs.size(), std::string("dsv4_") + name + "_state_persist_src_idxs");
    inp.state_persist_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_dst_idxs.size(), std::string("dsv4_") + name + "_state_persist_dst_idxs");
    inp.state_restore_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_src_idxs.size(), std::string("dsv4_") + name + "_state_restore_src_idxs");
    inp.state_restore_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_dst_idxs.size(), std::string("dsv4_") + name + "_state_restore_dst_idxs");
    inp.state_snapshot_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_src_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_src_idxs");
    inp.state_snapshot_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_dst_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_dst_idxs");
    inp.state_read_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_read_idxs.size(), std::string("dsv4_") + name + "_state_read_idxs");
    inp.state_write_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I64, plan.state_write_idxs.size(), std::string("dsv4_") + name + "_state_write_idxs");
    inp.state_write_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_write_pos.size(), std::string("dsv4_") + name + "_state_write_pos");

    if (plan.n_kv > 0) {
        const int64_t n_tokens = (int64_t) plan.n_visible.size();

        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);

        inp.kq_mask = ggml_new_tensor_4d(ctx, (strcmp(name, "lid") == 0 || cparams.flash_attn) ? GGML_TYPE_F16 : GGML_TYPE_F32, plan.n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp.kq_mask);
        ggml_set_name(inp.kq_mask, (std::string("dsv4_") + name + "_kq_mask").c_str());
    }
}

void llm_graph_input_dsv4_raw::set_input(const llama_ubatch * ubatch) {
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs);
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
}

void llm_graph_input_dsv4::set_input(const llama_ubatch * ubatch) {
    const auto & plan_csa = mctx->get_csa_plan(*ubatch);
    const auto & plan_hca = mctx->get_hca_plan(*ubatch);
    const auto & plan_lid = mctx->get_lid_plan(*ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    inp_raw->mctx = mctx->get_raw();
    inp_raw->set_input(ubatch);

    dsv4_set_comp_inputs(inp_csa, plan_csa, "csa", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_hca, plan_hca, "hca", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_lid, plan_lid, "lid", debug > 0, ubatch->n_tokens, n_stream);
}

bool llm_graph_input_dsv4::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    this->mctx = mctx;
    inp_raw->mctx = mctx->get_raw();

    bool res = true;

    const auto & plan_csa = mctx->get_csa_plan(params.ubatch);
    const auto & plan_hca = mctx->get_hca_plan(params.ubatch);
    const auto & plan_lid = mctx->get_lid_plan(params.ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    const auto * raw_ctx = mctx->get_raw();
    inp_raw->mctx = raw_ctx;

    if (inp_raw->self_k_idxs && inp_raw->self_k_idxs->buffer) {
        res &= inp_raw->self_k_idxs->ne[0] == raw_ctx->get_n_write();
    }
    if (inp_raw->self_attn_mask.raw && inp_raw->self_attn_mask.raw->buffer) {
        res &= dsv4_can_reuse_raw_kq_mask(inp_raw->self_attn_mask.raw, raw_ctx, params.ubatch, n_stream);
    }

    res &= dsv4_can_reuse_comp_input(inp_csa, plan_csa, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_hca, plan_hca, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_lid, plan_lid, params.ubatch.n_tokens, n_stream);

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_attn_mask.raw);

    const int64_t n_enc    = cross_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(cross_attn_mask.raw->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    const auto fill_mask = [&](auto * data) {
        using T = std::remove_reference_t<decltype(*data)>;
        for (int i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");
            for (int j = 0; j < n_enc; ++j) {
                float f = -INFINITY;

                for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                    const llama_seq_id seq_id = ubatch->seq_id[i][s];

                    if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                        f = 0.0f;
                    }
                }

                data[i*n_enc + j] = llama_cast<T>(f);
            }
        }
    };

    if (cross_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) cross_attn_mask.raw->data);
    } else {
        fill_mask((float *) cross_attn_mask.raw->data);
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

    // kv_rows and the mask stay unallocated if all attention layers have their own (e.g. qwen4exp QSA)
    mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && (inp_rs->s_copy->buffer || !getenv("PHONE_STATE_VIEW"))) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    return res;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    // leave the mask unallocated if all attention layers have their own (e.g. glm5-next DSA)
    if (inp_attn->self_attn_mask.raw->buffer) {
        mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && (inp_rs->s_copy->buffer || !getenv("PHONE_STATE_VIEW"))) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    return res;
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask.raw->buffer) {
        attn_ctx->get_base()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_attn_mask_swa.raw && inp_attn->self_attn_mask_swa.raw->buffer) {
        attn_ctx->get_swa()->set_input_attn_mask(inp_attn->self_attn_mask_swa, ubatch, cparams.causal_attn);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && (inp_rs->s_copy->buffer || !getenv("PHONE_STATE_VIEW"))) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, attn_ctx->get_base(), params.ubatch, params.cparams);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask_swa, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    return res;
}

void llm_graph_input_mem_hybrid_iswa_rel::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask.raw->buffer) {
        attn_ctx->get_base()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos->buffer) {
        attn_ctx->get_base()->set_input_relative_pos(self_rel_pos, ubatch, extent);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_attn_mask_swa.raw && inp_attn->self_attn_mask_swa.raw->buffer) {
        attn_ctx->get_swa()->set_input_attn_mask(inp_attn->self_attn_mask_swa, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos_swa->buffer) {
        attn_ctx->get_swa()->set_input_relative_pos(self_rel_pos_swa, ubatch, extent_swa);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && (inp_rs->s_copy->buffer || !getenv("PHONE_STATE_VIEW"))) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa_rel::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // the masks are always dense, see build_inp_mem_hybrid_iswa_rel()

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask.raw, attn_ctx->get_base(), params.ubatch, params.cparams);

    res &= self_rel_pos->ne[0] == attn_ctx->get_base()->get_n_kv();
    res &= self_rel_pos->ne[1] == params.ubatch.n_tokens;

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask_swa.raw, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= self_rel_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
    res &= self_rel_pos_swa->ne[1] == params.ubatch.n_tokens;

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    return res;
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<llama_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];

        if (sampler->iface->backend_set_input) {
            sampler->iface->backend_set_input(sampler);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * LLAMA_GRAPH_RESULT_DEBUG = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = LLAMA_GRAPH_RESULT_DEBUG ? atoi(LLAMA_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::set_max_nodes(int64_t max_nodes) {
    this->max_nodes = max_nodes;
}

void llm_graph_result::reset() {
    t_inp_tokens  = nullptr;
    t_inp_embd    = nullptr;
    t_logits      = nullptr;
    t_embd        = nullptr;
    t_embd_pooled = nullptr;
    t_embd_span   = nullptr;
    t_h_nextn     = nullptr;

    t_layer_inp.resize(LLAMA_MAX_LAYERS + 1);
    std::fill(t_layer_inp.begin(), t_layer_inp.end(), nullptr);

    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();
    t_sampling_all.clear();
    t_moe_ids.clear();

    params = {};

    inputs.clear();
    fused_nodes.clear();
    hdmd_inputs.clear();

    const size_t meta_size = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (meta_size != buf_compute_meta_size) {
        // not make_unique: it would zero the whole reserve and make its pages resident
        buf_compute_meta.reset(new uint8_t[meta_size]);
        buf_compute_meta_size = meta_size;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta_size,
        /*.mem_buffer =*/ buf_compute_meta.get(),
        /*.no_alloc   =*/ true,
    };

    ctx_compute.reset(ggml_init(params));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch) {
    for (auto & input : inputs) {
        input->set_input(ubatch);
    }
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    if (t_logits != nullptr) {
        ggml_set_output(t_logits);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_pooled != nullptr) {
        ggml_set_output(t_embd_pooled);
    }
    if (t_embd_span != nullptr) {
        ggml_set_output(t_embd_span);
    }
    if (t_h_nextn != nullptr) {
        ggml_set_output(t_h_nextn);
    }
    {
        const auto & embeddings_layer_inp = params.cparams.embeddings_layer_inp;
        for (size_t il = 0; il < embeddings_layer_inp.size() && !params.cparams.embeddings_layer_inp_dev; ++il) {
            if (embeddings_layer_inp[il]) {
                GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
                ggml_set_output(t_layer_inp[il]);
            }
        }
    }
    // the chains are read on the host after compute, so keep every one alive
    for (auto * tensor : t_sampling_all) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::add_fused_node(llm_graph_fused_node result) {
    fused_nodes.push_back(result);
}

ggml_tensor * llm_graph_result::get_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot) const {
    const auto it = hdmd_inputs.find({ cur, rot });
    return it == hdmd_inputs.end() ? nullptr : it->second;
}

void llm_graph_result::set_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot, ggml_tensor * res) {
    hdmd_inputs[{ cur, rot }] = res;
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    model            (*params.model),
    hparams          (model.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    prec_policy      (model.prec_policy),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer()),
    n_layer_nextn    (hparams.n_layer_nextn),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (hparams.n_expert_used()),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    cvec             (params.cvec),
    loras            (params.loras),
    mctx             (params.mctx),
    cross            (params.cross),
    moe_cache        (params.moe_cache),
    hdmd             (model.hdmd.rot.empty() ? nullptr : &model.hdmd),
    layer_inp_dev    (params.layer_inp_dev),
    layer_inp_src    (params.layer_inp_src),
    h_nextn_dev      (params.h_nextn_dev),
    h_nextn_src      (params.h_nextn_src),
    w_scales         (params.w_scales),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
    }

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }
}



ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}

ggml_tensor * llm_graph_context::build_hadamard_input(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    if (!hdmd) {
        return cur;
    }
    const auto it = hdmd->rot.find(w);
    if (it == hdmd->rot.end()) {
        return cur;
    }
    const auto & t = it->second;
    if (ggml_tensor * x = res->get_hdmd_input(cur, t.rot)) {
        return x;
    }
    ggml_tensor * x = cur;
    if (t.perm_rep > 1) {
        // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order
        x = ggml_is_contiguous(x) ? x : ggml_cont(ctx0, x);
        const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
        x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
    }
    if (t.signs) {
        x = ggml_mul(ctx0, x, t.signs);
    }
    x = llama_mul_mat_hadamard(ctx0, x, t.rot);
    res->set_hdmd_input(cur, t.rot, x);
    return x;
}

static ggml_tensor * build_rope_impl(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, const llama_hparams & hparams, const llama_rope_params & rp) {
    if (rp.n_rot == 0) {
        return cur;
    }

    if (rp.type & GGML_ROPE_TYPE_MROPE) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        return ggml_rope_multi(ctx, cur, pos, rp.factors,
                rp.n_rot, sections, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    return ggml_rope_ext(ctx, cur, pos, rp.factors,
            rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
}

ggml_tensor * llm_graph_context::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    return build_rope_impl(ctx0, cur, pos, hparams, model.get_rope_params(cparams, il));
}

ggml_tensor * llm_graph_context::build_rope_indexer(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    const llama_rope_params rp = model.get_rope_params_indexer(cparams, il);

    ggml_tensor * res = build_rope_impl(ctx0, cur, pos, hparams, rp);

    return rp.n_rot > 0 && rp.n_offs > 0 ? ggml_rope_set_offset(res, rp.n_offs) : res;
}

ggml_tensor * llm_graph_context::get_weight_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get(w) : nullptr;
    // weights shared from the target model
    if (s == nullptr && cparams.ctx_other) {
        s = llama_get_model(cparams.ctx_other)->w_scales.get(w);
    }
    return s;
}

ggml_tensor * llm_graph_context::get_input_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get_input(w) : nullptr;
    // weights shared from the target model
    if (s == nullptr && cparams.ctx_other) {
        s = llama_get_model(cparams.ctx_other)->w_scales.get_input(w);
    }
    return s;
}

ggml_tensor * llm_graph_context::build_lora_mm(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    if(getenv("PHONE_FOUR_ROW_PROJECTIONS") && cur->ne[1]==8 && cur->ne[2]==1 && cur->ne[3]==1 &&
       w->ne[2]==1 && w->ne[3]==1 && cur->nb[0]==ggml_type_size(cur->type)){
        // Keep the usual four-column Metal dot product while the expert bank,
        // routing and recurrent attention can still process eight input tokens.
        auto *x0=ggml_view_2d(ctx0,cur,cur->ne[0],4,cur->nb[1],0);
        auto *x1=ggml_view_2d(ctx0,cur,cur->ne[0],4,cur->nb[1],4*cur->nb[1]);
        auto *a=build_lora_mm(w,x0);
        auto *b=build_lora_mm(w,x1);
        static bool used=false;if(!used){used=true;puts("four_row_projections=1");}
        return ggml_concat(ctx0,a,b,1);
    }
    // a Hadamard-folded weight reads the transformed input; a LoRA delta lives in the primal basis and reads `cur`
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);
    auto *core=w;
    if((cur_mm->ne[1]<=(getenv("PHONE_PREFILL_EIGHT")?8:5) || getenv("PHONE_WIDE_BF16_ROUTER")) && !model.phone_short_routers.empty()){
        auto found=model.phone_short_routers.find(w);
        if(found!=model.phone_short_routers.end())core=found->second;
    }
    ggml_tensor * res = ggml_mul_mat_ext(ctx0, core, cur_mm, get_weight_scale(w), get_input_scale(w));

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    prec_policy.apply(res, w);
    if(cur->ne[1]>8 && getenv("PHONE_WIDE_FP32_INPUT")){
        // Half inputs select the tensor-core kernels. The router and the hyper-connection
        // streams stay in f32: half streams raise the long-prompt NLL.
        const bool dense_half=getenv("PHONE_WIDE_DENSE_F16")!=nullptr;
        const bool half=dense_half && !strstr(w->name,"hc_") && !strstr(w->name,"ffn_gate_inp");
        ggml_prec_set_src(res,half?GGML_PREC_F16:GGML_PREC_F32,1);
    }

    if(cur_mm->type==GGML_TYPE_F32 && ggml_is_contiguous(cur_mm) && cur_mm->ne[1]<=5 &&
       cur_mm->ne[2]==1 && cur_mm->ne[3]==1 && !model.phone_dense_tiles.empty()){
        auto tile=model.phone_dense_tiles.find(w);
        if(tile!=model.phone_dense_tiles.end()){
            ggml_tensor *args[]={tile->second,cur_mm};
            auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                const auto *x=(const float *)dst->src[1]->data;
                const auto *bytes=(const uint8_t *)dst->src[0]->data;
                const int blocks=dst->src[1]->ne[0]/32,height=dst->ne[0];
                const auto *scales=(const ggml_fp16_t *)(bytes+size_t(height)*blocks*16);
                for(int t=0;t<dst->ne[1];++t)for(int row=ith;row<height;row+=nth){
                    float sum=0;
                    for(int b=0;b<blocks;++b){
                        const int p=(row/4*blocks+b)*4+row%4;
                        const float d=ggml_fp16_to_fp32(scales[p]);
                        const float *in=x+(t*blocks+b)*32;
                        for(int j=0;j<16;++j){
                            const auto v=bytes[p*16+j];
                            sum+=d*((int(v&15)-8)*in[j]+(int(v>>4)-8)*in[j+16]);
                        }
                    }
                    ((float *)dst->data)[t*height+row]=sum;
                }
            };
            res=ggml_custom_4d(ctx0,GGML_TYPE_F32,w->ne[1],cur_mm->ne[1],1,1,args,2,cpu,1,nullptr);
            res->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]=0x51425434;
        }
    }
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

        ggml_tensor * ab_cur = ggml_mul_mat(
                ctx0, lw->b,
                ggml_mul_mat(ctx0, lw->a, cur)
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

llm_graph_amax_src1 llm_graph_context::build_amax_src1_f16(
          ggml_tensor * cur) const {
    llm_graph_amax_src1 result = {
        /*.res     =*/ cur,
        /*.scale_s =*/ nullptr,
    };

    const int64_t n_embd = cur->ne[0];

    // amax = max|cur| along the rows for each [expert, token] -> [1, n_expert, n_tokens]
    ggml_tensor * ab = ggml_abs(ctx0, cur);
    ggml_tensor * amax = ggml_pool_1d(ctx0, ab, GGML_OP_POOL_MAX, n_embd, n_embd, 0);

    // ref: https://github.com/ggml-org/llama.cpp/pull/26223
    constexpr float k_log2_e = 1.4426950408889634f; // 1 / ln(2)
    constexpr float k_ln_2   = 0.6931471805599453f;

    ggml_tensor * e;
    // note: this can technically be:
    // e = ggml_scale(ctx0, amax, 1.0f/32768.0f);
    // but we leave x32 headroom for the F16 sums of 32 values in Q8 activation blocks
    e = ggml_scale(ctx0, amax, 1.0f/1024.0f);
    e = ggml_log  (ctx0, e);
    e = ggml_scale(ctx0, e, k_log2_e);
    e = ggml_ceil (ctx0, e);
    e = ggml_clamp(ctx0, e, 0.0f, 127.0f);
    e = ggml_scale(ctx0, e, k_ln_2);
    e = ggml_exp  (ctx0, e);

    result = {
        /*.res     =*/ ggml_div(ctx0, cur, e),
        /*.scale_s =*/ e,
    };

    return result;
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids,
          ggml_tensor * slots,
                 bool   cached) const {
    if(w->type==GGML_TYPE_I8 && getenv("PHONE_FLASH_ROUTER") && strncmp(w->name,"blk.40.",7)==0){
        GGML_ASSERT(!slots && loras->empty() && cur->ne[0]%32==0 && w->ne[0]==cur->ne[0]/32*10);
        auto *which=slots?slots:ids;
        GGML_ASSERT(cur->type==GGML_TYPE_F32 && which->type==GGML_TYPE_I32 && ggml_is_contiguous(w));
        auto cpu=[](ggml_tensor *out,int ith,int nth,void *){
            const auto *w=out->src[0],*x=out->src[1],*ids=out->src[2];
            for(int t=0;t<out->ne[2];++t)for(int e=0;e<out->ne[1];++e){
                int id=*(const int32_t*)((const char*)ids->data+t*ids->nb[1]+e*ids->nb[0]);
                const auto *v=(const float*)((const char*)x->data+t*x->nb[2]+(e%x->ne[1])*x->nb[1]);
                for(int r=ith;r<w->ne[1];r+=nth){
                    const auto *row=(const uint8_t*)w->data+id*w->nb[2]+r*w->nb[1];
                    float sum=0;
                    for(int j=0;j<x->ne[0];++j){
                        const auto *g=row+10*(j/32);ggml_fp16_t h;memcpy(&h,g,2);
                        sum+=v[j]*ggml_fp16_to_fp32(h)*(((g[2+j%32/4]>>(2*(j%4)))&3)-1.5f);
                    }
                    ((float*)out->data)[(t*out->ne[1]+e)*w->ne[1]+r]=sum;
                }
            }
        };
        ggml_tensor *args[]={w,cur,which};
        auto *out=ggml_custom_4d(ctx0,GGML_TYPE_F32,w->ne[1],which->ne[0],which->ne[1],1,args,3,cpu,4,nullptr);
        out->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51423253;
        return out;
    }
    ggml_tensor * w_s = get_weight_scale(w);
    ggml_tensor * x_s = get_input_scale(w);
    // as in build_lora_mm: the folded weight reads the transformed input, the LoRA delta reads `cur`
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);
    // the experts in the MoE cache are selected by their slots
    ggml_tensor * res = slots == nullptr ?
        ggml_mul_mat_id_ext(ctx0, w, cur_mm, ids, w_s, x_s) :
        ggml_mul_mat_id_ext(ctx0, cached ? moe_cache->get_experts(w) : w, cur_mm, slots,
            w_s ? (cached ? moe_cache->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : w_s) : nullptr,
            x_s ? (cached ? moe_cache->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : x_s) : nullptr);

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    // after the NVFP4 default, so that the policy can request a higher precision
    prec_policy.apply(res, w);
    if(ids->ne[1]>8 && getenv("PHONE_WIDE_FP32_INPUT")){
        const bool half=ids->ne[1]>=128 && w->type==GGML_TYPE_Q4_0 && getenv("PHONE_WIDE_EXPERT_F16");
        ggml_prec_set_src(res,half?GGML_PREC_F16:GGML_PREC_F32,1);
    }

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float alpha = lora.first->alpha;
        const float rank  = (float) lw->b->ne[0];
        const float scale = alpha ? lora.second * alpha / rank : lora.second;

        ggml_tensor * ab_cur = ggml_mul_mat_id(
                ctx0, lw->b,
                ggml_mul_mat_id(ctx0, lw->a, cur, ids),
                ids
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:       cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS:   cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            {
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
                cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            } break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}


llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    return build_qkv(layer, cur,
            n_embd_head, n_head,
            n_embd_head, n_head_kv,
            n_embd_head, n_head_kv,
            il);
}

llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape) const {
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        } else if (layer.wq_b && layer.wk_b && layer.wv_b) {
            // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
            ggml_tensor * qkv_b = ggml_concat(ctx0, ggml_concat(ctx0, layer.wq_b, layer.wk_b, 0), layer.wv_b, 0);
            qkv = ggml_add(ctx0, qkv, qkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_view_3d(ctx0, qkv, n_embd_head_q, n_head_q, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_q), qkv->nb[1], 0);
            Kcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head_k, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_k), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_3d(ctx0, qkv, n_embd_head_v, n_head_v, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_v), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        } else {
            Qcur = ggml_view_2d(ctx0, qkv, n_embd_q, n_tokens, qkv->nb[1], 0);
            Kcur = ggml_view_2d(ctx0, qkv, n_embd_k, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_2d(ctx0, qkv, n_embd_head_v * n_head_v, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        }
        if (!reshape) {
            Qcur = ggml_cont(ctx0, Qcur);
            Kcur = ggml_cont(ctx0, Kcur);
            Vcur = ggml_cont(ctx0, Vcur);
        }
    } else {
        // separate Q/K/V path
        Qcur = build_lora_mm(layer.wq, cur);
        if (reshape) {
            cb(Qcur, "Qcur", il);
        }
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            if (reshape) {
                cb(Qcur, "Qcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_lora_mm(layer.wk, cur);
        if (reshape) {
            cb(Kcur, "Kcur", il);
        }
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            if (reshape) {
                cb(Kcur, "Kcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_lora_mm(layer.wv, cur);
        if (reshape) {
            cb(Vcur, "Vcur", il);
        }
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            if (reshape) {
                cb(Vcur, "Vcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_q, n_head_q, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_k, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_v, n_tokens);
        }
    }

    if (reshape) {
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    return { Qcur, Kcur, Vcur };
}


ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const {
    const llm_arch arch = model.arch;

    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = build_lora_mm(gate, tmp);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = build_lora_mm(gate, cur);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                if (il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0)) {
                            cur = ggml_swiglu_clamp(ctx0, cur, tmp, limit);
                        } else {
                            tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                            cb(tmp, "ffn_up_clamped", il);
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_silu_clamped", il);
                            cur = ggml_mul(ctx0, gate_act, tmp);
                        }
                        cb(cur, "ffn_swiglu_limited", il);
                        type_gate = LLM_FFN_SEQ;
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_GELU_ERF:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_erf", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu_erf(ctx0, cur);
                cb(cur, "ffn_gelu_erf", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_reglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_reglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);

                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_sqr(relu)", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx0, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            if (gate && type_gate == LLM_FFN_PAR) {
                // same alpha/limit constants as gpt-oss
                const float alpha = 1.702f;
                const float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                GGML_ABORT("LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
            } break;
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_GEGLU_ERF:
            {
                cur = ggml_geglu_erf(ctx0, cur);
                cb(cur, "ffn_geglu_erf", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        case LLM_FFN_SITU:
            GGML_ABORT("not yet supported");
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
        cur = build_lora_mm(down, cur);
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
         llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        selected_experts_in,
        post_exp_norm,
        post_exp_norm_eps
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,
         ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,
         ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,
         ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
        llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps) const {
    const llm_arch arch = model.arch;
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    if(arch==LLM_ARCH_QWEN4EXP && n_tokens>8 && il>=0 && (getenv("PHONE_PROMPT_MASS") || std::getenv("PHONE_PREFILL_BANK") || std::getenv("PHONE_TEE_PROMPT"))){
        auto &s=phone_router_layers.at(il);
        s.index=il;s.used=n_expert_used;s.weights={up_exps,gate_exps,down_exps,gate_up_exps};
    }
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        logits = build_lora_mm(gate_inp, cur); // [n_expert, n_tokens]
        cb(logits, "ffn_moe_logits", il);
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);
    if(arch==LLM_ARCH_QWEN4EXP && n_tokens>8 && il>=0 && getenv("PHONE_SEED_SCORES") &&
       !getenv("PHONE_SEED_FORECAST") && probs->ne[0]==256)phone_seed_scores(il,probs);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    if (arch == LLM_ARCH_QWEN4EXP && n_tokens == 1 && selected_experts_in == nullptr &&
        il >= 0 && size_t(il) < phone_router_layers.size()) {
        const char * width = std::getenv("PHONE_ROUTER_WIDTH");
        const bool prefetch = std::getenv("PHONE_ROUTER_PREFETCH") != nullptr;
        const bool predict = std::getenv("PHONE_ROUTER_LOOKAHEAD") != nullptr;
        if ((width && std::atoi(width) >= n_expert_used) || prefetch || predict) {
            auto & state = phone_router_layers[il];
            state.index = il;
            state.used = n_expert_used;
            state.prefetch = prefetch;
            state.weights = {up_exps, gate_exps, down_exps, gate_up_exps};
            auto * gate = predict && size_t(il+1) < model.layers.size() ? model.layers[il+1].ffn_gate_inp : nullptr;
            if (gate && gate->ne[0] == cur->ne[0]) {
                auto * forecast = build_lora_mm(gate, cur);
                auto * ids = ggml_argsort_top_k(ctx0, forecast, n_expert_used);
                selection_probs = ggml_map_custom2(ctx0, selection_probs, ids, phone_predict_router, 1, &state);
            } else {
                selection_probs = ggml_map_custom1(ctx0, selection_probs, phone_block_router, 1, &state);
            }
        }
    }

    if (arch == LLM_ARCH_QWEN4EXP && (n_tokens==1 || (std::getenv("PHONE_BLOCK_VERIFY") && n_tokens<=8)) && std::getenv("PHONE_MILLIE_ADMISSION") && il >= 0 && (!std::getenv("PHONE_DRAFT_GPU") || il<int(hparams.n_layer()))) {
        auto & state = phone_router_layers.at(il);
        state.used = n_expert_used;
        state.weights = {up_exps, gate_exps, down_exps, gate_up_exps};
        state.index=il;
        if(std::getenv("PHONE_JOIN_ROUTERS")) {
            auto * predicted=state.next_forecast;
            state.next_forecast=nullptr;
            if(state.shared_work){
                ggml_build_forward_expand(gf,probs);
                if(predicted)ggml_build_forward_expand(gf,predicted);
                if(il==0){
                    static std::atomic<unsigned> widths{0};
                    unsigned width=unsigned(state.shared_work->ne[1]);
                    if(width<32 && !(widths.fetch_or(1u<<width)&(1u<<width)))printf("shared_before_route_width=%u\n",width);
                }
                auto *shared=state.shared_work;
                if(getenv("PHONE_SHARED_POST") && shared->op==GGML_OP_MUL && shared->src[1]->op==GGML_OP_UNARY &&
                   ggml_get_unary_op(shared->src[1])==GGML_UNARY_OP_SIGMOID){
                    // Submit both shared projections during the read window.
                    // The final multiply can be combined with the routed output.
                    ggml_build_forward_expand(gf,shared->src[0]);
                    ggml_build_forward_expand(gf,shared->src[1]->src[0]);
                }else ggml_build_forward_expand(gf,shared);
                state.shared_work=nullptr;
            }
            probs=predicted ? ggml_map_custom2(ctx0,probs,predicted,phone_current_and_next,1,&state)
                            : ggml_map_custom1(ctx0,probs,phone_current_slots,1,&state);
            if(std::getenv("PHONE_ROUTER_EVENT")) probs->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]=0x51424b31;
            if(std::getenv("PHONE_PIPE")) {
                state.bridge={il,predicted ? state.forecast_dest : -1,&state,phone_early_pipe,phone_observe_pipe,phone_predict_rows,phone_publish_rows,phone_bank_ready,phone_publish_pipe,phone_complete_rows,phone_wait_reads,phone_down_ready,phone_all_reads,phone_incoming_count};
                auto * bridge=&state.bridge;
                static_assert(sizeof(ggml_custom2_op_t)+16<=32,"map parameters overlap the bridge");
                memcpy(reinterpret_cast<char *>(probs->op_params)+32,&bridge,sizeof(bridge));
            }
            selection_probs=probs;
            if(std::getenv("PHONE_COMPACT_SORT") && std::getenv("PHONE_GPU_BANK") && std::getenv("PHONE_PIPE")){
                phone_create_banks(state);
                selection_probs=ggml_view_2d(ctx0,probs,state.direct_weights?256:state.elastic_base?64:state.slot_owner.size(),probs->ne[1],probs->nb[1],0);
            }
        } else {
            selection_probs = ggml_map_custom1(ctx0, selection_probs, phone_final_scores, 1, &state);
        }
    }

    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    ggml_tensor * fast_weights=nullptr;
    if(getenv("PHONE_INLINE_TOP") && getenv("PHONE_PIPE") && getenv("PHONE_COMPLETE_MAP") &&
       (!getenv("PHONE_ROUTE_AUDIT") || getenv("PHONE_CACHE_TRACE")) && !getenv("PHONE_BLOCK_BUDGET") && !getenv("PHONE_LAG_ADMIT") &&
       !selected_experts && probs->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424b31 &&
       gating_op==LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX && norm_w && n_expert_used==8 && probs->ne[0]==256){
        auto & router = phone_router_layers.at(il);
        phone_create_banks(router);
        probs->op_params[12]=router.direct_weights ? 256 : router.elastic_base ? 64 : int(router.slot_owner.size());
        probs->op_params[10]=0x51425450;
        memcpy(probs->op_params+11,&hparams.expert_weights_norm_eps,sizeof(float));
        selected_experts=ggml_view_2d(ctx0,probs,8,n_tokens,8*sizeof(int32_t),0);
        selected_experts->type=GGML_TYPE_I32;
        fast_weights=ggml_view_3d(ctx0,probs,1,8,n_tokens,sizeof(float),8*sizeof(float),8*n_tokens*sizeof(float));
    }
    if(std::getenv("PHONE_TOP_ROUTES") && std::getenv("PHONE_PIPE") && arch==LLM_ARCH_QWEN4EXP && n_tokens<=5 &&
       n_expert_used==8 && norm_w && !selected_experts && selection_probs->type==GGML_TYPE_F32 &&
       selection_probs->ne[0]<=256 && selection_probs->ne[0]>=8 && gating_op==LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX){
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            auto *src=dst->src[0];
            float epsilon;memcpy(&epsilon,dst->op_params+8,sizeof(float));
            auto *out=(float *)dst->data;
            for(int t=ith;t<dst->ne[1];t+=nth){
                auto *v=(const float *)((const char *)src->data+t*src->nb[1]);
                std::array<int,256> order;std::iota(order.begin(),order.end(),0);
                if(dst->op_params[9])for(int j=0;j<8;++j)order[j]=int(v[128+j]);
                std::partial_sort(order.begin(),order.begin()+8,order.begin()+(dst->op_params[9]?8:src->ne[0]),
                    [&](int a,int b){return v[a]==v[b]?a<b:v[a]>v[b];});
                float sum=0;for(int i=0;i<8;++i)sum+=v[order[i]];
                for(int i=0;i<8;++i){out[8*t+i]=order[i];out[8*(dst->ne[1]+t)+i]=v[order[i]]/(epsilon>0?sum+epsilon:std::max(sum,6.103515625e-5f));}
            }
        };
        const bool have_winners=n_tokens>1 && std::getenv("PHONE_WINNER_IDS") && std::getenv("PHONE_ROW_SELECTIVE") && std::getenv("PHONE_ROW_ROUTING") && probs->ne[0]==256;
        ggml_tensor *args[]={have_winners?probs:selection_probs};
        auto *both=ggml_custom_4d(ctx0,GGML_TYPE_F32,8,n_tokens,2,1,args,1,cpu,1,nullptr);
        memcpy(both->op_params+8,&hparams.expert_weights_norm_eps,sizeof(float));
        both->op_params[9]=have_winners;
        both->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]=0x51425238;
        selected_experts=ggml_cast(ctx0,ggml_view_2d(ctx0,both,8,n_tokens,both->nb[1],0),GGML_TYPE_I32);
        fast_weights=ggml_view_3d(ctx0,both,1,8,n_tokens,sizeof(float),both->nb[1],both->nb[2]);
    }
    if (selected_experts == nullptr) {
        selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
    }
    if(arch==LLM_ARCH_QWEN4EXP && n_tokens>8 && il>0 && il<int(hparams.n_layer()) && std::getenv("PHONE_SEED_PROMPT")){
        auto &state=phone_router_layers.at(il);state.index=il;state.used=n_expert_used;
        state.weights={up_exps,gate_exps,down_exps,gate_up_exps};
        selected_experts=ggml_map_custom1(ctx0,selected_experts,phone_seed_from_prompt,1,&state);
    }
    if (arch==LLM_ARCH_QWEN4EXP && n_tokens>8 && il>=0 && getenv("PHONE_CAPTURE_BANK")) {
        auto &state=phone_router_layers.at(il);
        state.index=il;
        state.used=n_expert_used;
        state.weights={up_exps,gate_exps,down_exps,gate_up_exps};
        state.prompt_ids=selected_experts;
        ggml_set_output(selected_experts);
        if(selected_experts->view_src)ggml_set_output(selected_experts->view_src);
    }
    cb(selected_experts, "ffn_moe_topk", il);

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        // TODO: Use scalar div instead when/if implemented
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
        probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
    } else {
        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    }

    ggml_tensor * weights = fast_weights ? fast_weights : ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);


    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w && !fast_weights) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        if (arch == LLM_ARCH_DEEPSEEK41) {
            // model.py Gate.forward: weights / (sum + 1e-20); the sum can fall below the F16 clamp below
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, 1e-20f);
        } else if (hparams.expert_weights_norm_eps > 0.0f) {
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, hparams.expert_weights_norm_eps);
        } else {
            // Avoid division by zero, clamp to smallest number representable by F16
            weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        }
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    if(arch==LLM_ARCH_QWEN4EXP && il>0 && n_tokens>8 && getenv("PHONE_PROMPT_MASS")){
        auto &s=phone_router_layers.at(il);
        s.mass_ids=selected_experts;s.mass_weights=weights;
        ggml_set_output(selected_experts);ggml_set_output(weights);
        if(getenv("PHONE_PROMPT_TEE"))
            selected_experts=ggml_map_custom2(ctx0,selected_experts,weights,phone_stage_mass_order,1,&s);
    }
    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    // benchmark only: the expert GEMMs use random ids, the router above is not changed
    if (cparams.moe_random_routing && n_expert == hparams.n_expert && n_expert_used <= hparams.n_expert_used_max() && n_tokens <= ubatch.n_tokens) {
        // fused top-k kernels write the router ids together with the weights, so keep the ids alive until here
        // the empty get_rows is skipped by the backends, it only adds this dependency
        ggml_build_forward_expand(gf, ggml_get_rows(ctx0, weights, ggml_view_2d(ctx0, selected_experts, 0, n_tokens, selected_experts->nb[1], 0)));

        selected_experts = build_inp_moe_ids(n_expert_used, n_tokens);

        // host experts: compute the ids on the device, as the router ids are, because the MoE cache and the expert copy read them there
        if (down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer)) {
            selected_experts = ggml_cont(ctx0, selected_experts);
        }
    }

    // compute the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part (the router can read a different tensor)
    ggml_build_forward_expand(gf, cur);

    // the experts of host-resident layers may be read from the MoE cache (see llama_moe_cache::build_lookup)
    const llama_moe_cache_lookup cache = moe_cache == nullptr ? llama_moe_cache_lookup{} :
        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, weight_before_ffn }, selected_experts);

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    // the experts selected by mm_ids, up to the down projection, from the MoE cache if cached
    // ids are the selected experts, for the biases and scales
    if (arch==LLM_ARCH_QWEN4EXP && (n_tokens==1 || (std::getenv("PHONE_BLOCK_VERIFY") && n_tokens<=8)) && std::getenv("PHONE_GPU_BANK") && (!std::getenv("PHONE_DRAFT_GPU") || il<int(hparams.n_layer()))) {
        auto & state=phone_router_layers.at(il);
        GGML_ASSERT(state.used==n_expert_used && cache.slots==nullptr);
        phone_create_banks(state);
        if(!std::getenv("PHONE_JOIN_ROUTERS")) selected_experts=ggml_map_custom1(ctx0,selected_experts,phone_map_slots,1,&state);
        up_exps=state.banks[0]; gate_exps=state.banks[1]; down_exps=state.banks[2]; gate_up_exps=state.combined_gate_up?state.combined_gate_up:state.banks[3];
    }
    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached) {
        ggml_tensor * up = nullptr;

        if (gate_up_exps) {
            // merged gate_up path: one mul_mat_id, then split into gate and up views
            ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, ids, mm_ids, cached); // [n_ff*2, n_expert_used, n_tokens]
            cb(gate_up, "ffn_moe_gate_up", il);

            if (gate_up_exps_b) {
                gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, ids);
                cb(gate_up, "ffn_moe_gate_up_biased", il);
            }

            const int64_t n_ff = gate_up->ne[0] / 2;
            cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
            cb(cur, "ffn_moe_gate", il);
            up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            cb(up, "ffn_moe_up", il);
        } else {
            // separate gate and up path
            up = build_lora_mm_id(up_exps, cur, ids, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
            cb(up, "ffn_moe_up", il);

            if (up_exps_b) {
                up = ggml_add_id(ctx0, up, up_exps_b, ids);
                cb(up, "ffn_moe_up_biased", il);
            }

            if (gate_exps) {
                cur = build_lora_mm_id(gate_exps, cur, ids, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
                cb(cur, "ffn_moe_gate", il);
            } else {
                cur = up;
            }

            if (gate_exps_b) {
                cur = ggml_add_id(ctx0, cur, gate_exps_b, ids);
                cb(cur, "ffn_moe_gate_biased", il);
            }
        }

        const bool has_gate = gate_exps || gate_up_exps;

        switch (type_op) {
            case LLM_FFN_SILU:
                if (gate_exps) {
                    if (il >= 0) {
                        const float limit = hparams.swiglu_clamp_exp[il];
                        constexpr float eps = 1e-6f;
                        if (limit > eps) {
                            if (arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0) || arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
                                cur = ggml_swiglu_clamp(ctx0, cur, up, limit);
                            } else {
                                up = ggml_clamp(ctx0, up, -limit, limit);
                                cb(up, "ffn_moe_up_clamped", il);
                                ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                                cb(gate_act, "ffn_moe_silu", il);
                                gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                                cb(gate_act, "ffn_moe_silu_clamped", il);
                                cur = ggml_mul(ctx0, gate_act, up);
                            }
                            cb(cur, "ffn_moe_swiglu_limited", il);
                            break;
                        }
                    }
                }

                if (has_gate) {
                    auto *mm=cur->view_src;
                    const bool split=getenv("PHONE_DIRECT_GATE") && arch==LLM_ARCH_QWEN4EXP && il>=0 &&
                        (phone_router_layers.at(il).direct_weights || phone_router_layers.at(il).page_sources[0] || phone_router_layers.at(il).interleaved_gate) && cur->op==GGML_OP_MUL_MAT_ID && up->op==GGML_OP_MUL_MAT_ID &&
                        cur->src[1]==up->src[1] && cur->src[2]==up->src[2] && ggml_are_same_shape(cur->src[0],up->src[0]) &&
                        cur->src[0]->type==up->src[0]->type;
                    const bool joined=getenv("PHONE_GATE_DOT") && mm && mm==up->view_src && mm->op==GGML_OP_MUL_MAT_ID &&
                        cur->view_offs==0 && up->view_offs==cur->ne[0]*sizeof(float);
                    if(split)mm=cur;
                    if((split || joined) && arch==LLM_ARCH_QWEN4EXP && (n_tokens<=5 ||
                       (n_tokens==8 && getenv("PHONE_EXPERT_EIGHT") && mm->src[2]->view_src &&
                        mm->src[2]->view_src->op_params[10]==0x51425450)) && mm->src[0]->type==GGML_TYPE_Q4_0 &&
                       mm->src[1]->type==GGML_TYPE_F32 && mm->src[1]->nb[0]==4 && mm->src[0]->ne[0]==2048 &&
                       cur->ne[0]==512 && cur->ne[1]==8){
                        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                            auto *w=dst->src[0],*x=dst->src[1],*ids=dst->src[2];
                            const auto unpack=ggml_get_type_traits(w->type)->to_float;
                            std::array<float,2048> row;
                            for(int t=0;t<dst->ne[2];++t)for(int e=ith;e<8;e+=nth){
                                auto id=*(int32_t *)((char *)ids->data+t*ids->nb[1]+e*ids->nb[0]);
                                auto *input=(float *)((char *)x->data+t*x->nb[2]+(e%x->ne[1])*x->nb[1]);
                                auto *out=(float *)((char *)dst->data+t*dst->nb[2]+e*dst->nb[1]);
                                if(id<0){std::fill_n(out,512,0.0f);continue;}
                                for(int r=0;r<512;++r){
                                    float values[2]={};
                                    for(int h=0;h<2;++h){
                                        auto *base=h && dst->src[3]?dst->src[3]:w;
                                        int index=r+(dst->src[3]?0:h*512);
                                        unpack((char*)base->data+id*base->nb[2]+index*base->nb[1],row.data(),2048);
                                        for(int j=0;j<2048;++j)values[h]+=row[j]*input[j];
                                    }
                                    out[r]=values[1]*(values[0]/(1.0f+std::exp(-values[0])));
                                }
                            }
                        };
                        ggml_tensor *args[]={mm->src[0],mm->src[1],mm->src[2],split?up->src[0]:nullptr};
                        cur=ggml_custom_4d(ctx0,GGML_TYPE_F32,512,8,cur->ne[2],1,args,split?4:3,cpu,GGML_N_TASKS_MAX,nullptr);
                        cur->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]=0x51424744;
                    }else cur = ggml_swiglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_swiglu", il);
                } else {
                    cur = ggml_silu(ctx0, cur);
                    cb(cur, "ffn_moe_silu", il);
                } break;
            case LLM_FFN_SITU:
                {
                    // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
                    GGML_ASSERT(has_gate);
                    const float beta = hparams.situ_beta;
                    const float lb   = hparams.situ_linear_beta;

                    ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/beta)), beta);
                    act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, cur));
                    if (lb > 0.0f) {
                        up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
                    }
                    cur = ggml_mul(ctx0, act, up);
                    cb(cur, "ffn_moe_situ", il);
                } break;
            case LLM_FFN_GELU:
                if (has_gate) {
                    cur = ggml_geglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_geglu", il);
                } else {
                    cur = ggml_gelu(ctx0, cur);
                    cb(cur, "ffn_moe_gelu", il);
                } break;
            case LLM_FFN_SWIGLU_OAI_MOE:
                {
                    // TODO: move to hparams?
                    constexpr float alpha = 1.702f;
                    constexpr float limit = 7.0f;
                    cur = ggml_swiglu_oai(ctx0, cur, up, alpha, limit);
                    cb(cur, "ffn_moe_swiglu_oai", il);
                } break;
            case LLM_FFN_RELU:
                if (has_gate) {
                    cur = ggml_reglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_reglu", il);
                } else {
                    cur = ggml_relu(ctx0, cur);
                    cb(cur, "ffn_moe_relu", il);
                } break;
            case LLM_FFN_RELU_SQR:
                if (has_gate) {
                    // TODO: add support for gated squared relu
                    GGML_ABORT("fatal error: gated squared relu not implemented");
                } else {
                    cur = ggml_relu(ctx0, cur);
                    cur = ggml_sqr(ctx0, cur);
                    cb(cur, "ffn_moe_relu_sqr", il);
                } break;
            default:
                GGML_ABORT("fatal error");
        }

        // TODO: this graph-level rescaling should only be applied when the corresponding backend does not support
        //       ggml_prec_set_src(experts, GGML_PREC_BF16, 1);
        //       the amax op cannot be split across devices, so these architectures are denied -sm tensor [TAG_MOE_AMAX_SCALE]
        //       ref: https://github.com/ggml-org/llama.cpp/pull/30656#issuecomment-6269597922
        const bool use_amax = llm_arch_mmid_down_bf16(arch) && prec_policy.get_src1(down_exps) != GGML_PREC_BF16;

        llm_graph_amax_src1 amax_src1 = { nullptr, nullptr };

        if (use_amax) {
            amax_src1 = build_amax_src1_f16(cur);
            cur = amax_src1.res;
        }

        ggml_tensor * experts = build_lora_mm_id(down_exps, cur, ids, mm_ids, cached); // [n_embd, n_expert_used, n_tokens]
        const bool tile_scalar=getenv("PHONE_EXPERT_TILES") && cur->ne[2]==1;
        auto *tile_ids=experts->op==GGML_OP_MUL_MAT_ID?experts->src[2]:nullptr;
        const bool tile_four=getenv("PHONE_EXPERT_BLOCK") && cur->ne[2]==4 && tile_ids && tile_ids->view_src &&
            tile_ids->view_src->op_params[10]==0x51425450 && !tile_ids->view_offs && ggml_is_contiguous(tile_ids) &&
            getenv("PHONE_ROUTE_GROUP_MAP") && !getenv("PHONE_INDIRECT_GROUPS");
        if((tile_scalar || tile_four) && !getenv("PHONE_TILE_EXPERTS") && cur->op==GGML_OP_CUSTOM &&
           cur->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424744 && experts->op==GGML_OP_MUL_MAT_ID &&
           experts->src[1]==cur && experts->src[2]==cur->src[2] && cur->ne[0]==512 && cur->ne[1]==8 &&
           experts->ne[0]==2048 && cur->src[0]->type==GGML_TYPE_Q4_0 &&
           experts->src[0]->type==GGML_TYPE_Q4_0 && cur->src[1]->ne[0]==2048 && cur->src[1]->nb[0]==4 &&
           cur->src[2]->type==GGML_TYPE_I32 && cur->src[2]->nb[0]==4 &&
           (!cur->src[3] || (cur->src[3]->type==GGML_TYPE_Q4_0 && cur->src[3]->nb[1]==cur->src[0]->nb[1] &&
                              cur->src[3]->nb[2]==cur->src[0]->nb[2]))){
            auto *gate=cur->src[0],*up=cur->src[3]?cur->src[3]:gate;
            ggml_tensor *inputs[]={gate,up,experts->src[0],cur->src[1],cur->src[2]};
            auto reference=[](ggml_tensor *out,int ith,int nth,void*){
                auto *g=out->src[0],*u=out->src[1],*d=out->src[2],*x=out->src[3];
                const int *ids=(const int *)out->src[4]->data;
                const auto dequant=ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float;
                std::array<float,2048> tmp;
                int nt=out->ne[2],slab=16/out->ne[3];
                for(int job=ith;job<out->ne[3]*8*nt;job+=nth){
                    int tile=job/(8*nt),rank=job%8,t=(job/8)%nt,id=ids[t*out->src[4]->nb[1]/4+rank];auto *dst=(float *)out->data+job*2048;
                    if(id<0){std::fill(dst,dst+2048,0.f);continue;}
                    const float *v=(const float *)((const char *)x->data+t*x->nb[2]+(rank%x->ne[1])*x->nb[1]);
                    float h[128];
                    for(int j=0;j<32*slab;++j){
                        int r=tile*32*slab+j;
                        dequant((const char*)g->data+id*g->nb[2]+r*g->nb[1],tmp.data(),2048);
                        float a=std::inner_product(tmp.begin(),tmp.end(),v,0.f);
                        dequant((const char*)u->data+id*u->nb[2]+(r+(out->op_params[8]?512:0))*u->nb[1],tmp.data(),2048);
                        float b=std::inner_product(tmp.begin(),tmp.end(),v,0.f);
                        h[j]=b*(a/(1.f+std::exp(-a)));
                    }
                    for(int r=0;r<2048;++r){
                        const char *base=(const char*)d->data+id*d->nb[2];
                        float sum=0;
                        for(int block=0;block<slab;++block){
                        int k=tile*slab+block;
                        if(out->op_params[9]){
                            const char *stripe=base+(out->op_params[9]==2?k*256+r/8:(r/8)*16+k)*144;
                            alignas(16) char q[18];
                            memcpy(q,stripe+128+2*(r%8),2);memcpy(q+2,stripe+16*(r%8),16);
                            dequant(q,tmp.data(),32);
                        }else dequant(base+r*d->nb[1]+k*18,tmp.data(),32);
                        sum+=std::inner_product(h+32*block,h+32*block+32,tmp.begin(),0.f);
                        }
                        dst[r]=sum;
                    }
                }
            };
            const int requested=tile_scalar && getenv("PHONE_EXPERT_SLAB")?atoi(getenv("PHONE_EXPERT_SLAB")):1;
            const int slab=requested==2 || requested==4?requested:1;
            auto *parts=ggml_custom_4d(ctx0,GGML_TYPE_F32,2048,8,cur->ne[2],16/slab,inputs,5,reference,GGML_N_TASKS_MAX,nullptr);
            parts->op_params[8]=cur->src[3]==nullptr;
            parts->op_params[9]=strncmp(experts->src[0]->name,"resident.k8.",12)==0?2:
                strncmp(experts->src[0]->name,"resident.tile8.",15)==0?1:0;
            parts->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51455450;
            ggml_tensor *sum_args[]={parts};
            auto sum=[](ggml_tensor *dst,int ith,int nth,void*){
                const float *v=(const float *)dst->src[0]->data;int n=ggml_nelements(dst);
                for(int i=ith;i<n;i+=nth){float a=v[i];for(int k=1;k<dst->src[0]->ne[3];++k)a+=v[k*n+i];((float*)dst->data)[i]=a;}
            };
            experts=ggml_custom_4d(ctx0,GGML_TYPE_F32,2048,8,cur->ne[2],1,sum_args,1,sum,GGML_N_TASKS_MAX,nullptr);
            experts->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51455453;
        }
        cb(experts, "ffn_moe_down", il);

        if (amax_src1.scale_s) {
            experts = ggml_mul(ctx0, experts, amax_src1.scale_s);
        }

        return experts;
    };

    ggml_tensor * experts = cache.slots == nullptr ?
        build_experts(cur, selected_experts, nullptr, true) :
        moe_cache->build_experts(*this, cache, cur, selected_experts,
                [](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data) {
                    return (*static_cast<decltype(build_experts) *>(user_data))(cur, ids, mm_ids, cached);
                }, &build_experts);

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    // an expert output can be scaled by a norm weight, then normalized, before the router weights apply
    // ergo: each expert has its own norm weight [n_embd, n_expert], applied after the norm
    if (post_exp_norm && arch != LLM_ARCH_ERGO) {
        experts = ggml_mul(ctx0, experts, post_exp_norm);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        cb(experts, "ffn_moe_post_exp_norm", il);
    } else if (post_exp_norm) {
        GGML_ASSERT(post_exp_norm->ne[1] == n_expert);
        ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
        ids = ggml_reshape_1d(ctx0, ids, n_expert_used * n_tokens);
        ggml_tensor * norm_w = ggml_get_rows(ctx0, post_exp_norm, ids); // [n_embd, n_expert_used * n_tokens]
        norm_w = ggml_reshape_3d(ctx0, norm_w, experts->ne[0], n_expert_used, n_tokens);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        experts = ggml_mul(ctx0, experts, norm_w);
        cb(experts, "ffn_moe_post_exp_norm", il);
    }

    if((std::getenv("PHONE_DOWN_REDUCE") || (n_tokens==1 && getenv("PHONE_STRIP_MIX"))) && arch==LLM_ARCH_QWEN4EXP && !weight_before_ffn &&
       n_tokens<=5 && n_expert_used==8 && experts->op==GGML_OP_MUL_MAT_ID && !experts->src[3] &&
       experts->src[0]->type==GGML_TYPE_Q4_0 && experts->src[0]->ne[0]==512 &&
       experts->src[1]->type==GGML_TYPE_F32 && experts->src[1]->ne[1]==8 && experts->src[1]->nb[0]==4 &&
       experts->src[2]->nb[0]==4 && n_embd%4==0 && ggml_is_contiguous(weights)){
        ggml_tensor *inputs[]={experts->src[0],experts->src[1],experts->src[2],weights};
        auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
            auto *w=dst->src[0],*x=dst->src[1],*ids=dst->src[2];
            const auto *probs=(const float *)dst->src[3]->data;
            float unpack[512];
            auto dequant=ggml_get_type_traits(w->type)->to_float;
            for(int t=0;t<dst->ne[1];++t)for(int r=ith;r<dst->ne[0];r+=nth){
                float sum=0;
                for(int e=0;e<8;++e){
                    int id=((const int *)((const char *)ids->data+t*ids->nb[1]))[e];
                    if(id<0)continue;
                    dequant((const char *)w->data+id*w->nb[2]+r*w->nb[1],unpack,512);
                    auto *v=(const float *)((const char *)x->data+t*x->nb[2]+e*x->nb[1]);
                    float dot=0;for(int k=0;k<512;++k)dot+=v[k]*unpack[k];
                    sum+=dot*probs[t*8+e];
                }
                ((float *)dst->data)[t*dst->ne[0]+r]=sum;
            }
        };
        auto *out=ggml_custom_4d(ctx0,GGML_TYPE_F32,n_embd,n_tokens,1,1,inputs,4,cpu,1,nullptr);
        out->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]=0x51424438;
        cb(out,"ffn_moe_out",il);
        return out;
    }
    if ((std::getenv("PHONE_WEIGHTED_SUM") || (n_tokens==4 && getenv("PHONE_RANK_POST_FOUR"))) && arch==LLM_ARCH_QWEN4EXP && !weight_before_ffn &&
        n_expert_used==8 && n_tokens<=5 && n_embd%4==0 && experts->type==GGML_TYPE_F32 &&
        weights->type==GGML_TYPE_F32 && ggml_is_contiguous(experts) && ggml_is_contiguous(weights)) {
        ggml_tensor *inputs[]={experts,weights};
        auto cpu=[](ggml_tensor *out,int ith,int nth,void *){
            const auto *v=(const float *)out->src[0]->data;
            const auto *w=(const float *)out->src[1]->data;
            auto *dst=(float *)out->data;
            const int width=out->ne[0];
            for(int t=0;t<out->ne[1];++t)for(int i=ith;i<width;i+=nth){
                float sum=v[t*8*width+i]*w[t*8];
                for(int j=1;j<8;++j)sum+=v[(t*8+j)*width+i]*w[t*8+j];
                dst[t*width+i]=sum;
            }
        };
        auto *out=ggml_custom_4d(ctx0,GGML_TYPE_F32,n_embd,n_tokens,1,1,inputs,2,cpu,1,nullptr);
        out->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]=0x51425338;
        cb(out,"ffn_moe_out",il);
        return out;
    }
    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }

    ggml_build_forward_expand(gf, experts);

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

    assert(n_expert_used > 0);

    // order the views before the adds
    // Use per-layer n_expert_used to bound the graph even during warmup (avoids
    // the large-add-nodes issue for uniform arches; for Puzzle the per-layer
    // value is correct). ref: https://github.com/ggml-org/llama.cpp/pull/14753
    const uint32_t n_expert_used_il = hparams.n_expert_used(il);
    for (uint32_t i = 0; i < n_expert_used_il; ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

        ggml_build_forward_expand(gf, cur_experts[i]);
    }

    // aggregate experts
    ggml_tensor * moe_out = cur_experts[0];

    for (uint32_t i = 1; i < n_expert_used_il; ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);

        ggml_build_forward_expand(gf, moe_out);
    }

    if (n_expert_used_il == 1) {
        // avoid returning a non-contiguous tensor
        moe_out = ggml_cont(ctx0, moe_out);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd, float tok_scale) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    // mixed path (ubatch.is_mixed()): set_rows the token rows into a copy of the embd rows, with its own inputs as select branches must not share tensors
    // TODO: use inp->tokens and inp->embd once ggml_build_forward_select allows it
    const bool has_mixed = llm_arch_supports_mixed_batch(model.arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;

    const int64_t n_tok_rows = has_mixed ? llm_graph_n_tok_rows(ubatch) : 0;

    // we have 3 standard paths to produce the input embeddings for the first layer:
    // - embd0: extract from the token embeddings weight (`tok_embd`) using the input token ids
    // - embd1: pass raw embeddings, skipping the `tok_embd`
    // - embd2: mixed path of both tokens ids + raw embeddings (if supported)
    ggml_tensor * embd0 = nullptr;
    ggml_tensor * embd1 = nullptr;
    ggml_tensor * embd2 = nullptr;

    // construct the input tensors
    {
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        cb(inp->tokens, "inp_tokens", -1);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->embd, "inp_embd", -1);
        ggml_set_input(inp->embd);

        if (has_mixed) {
            inp->mixed_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tok_rows);
            cb(inp->mixed_tokens, "inp_mixed_tokens", -1);
            ggml_set_input(inp->mixed_tokens);
        }
    }

    // the embeddings placeholders for the 3 paths
    // we use ggml_build_forward_order to make the GET_ROWS ops stick at the beginning of the compute graph
    // this way the embeddings remain in the host buffer, and the GET_ROWS run before any other computations
    {
        embd0 = ggml_get_rows(ctx0, tok_embd, inp->tokens);
        ggml_build_forward_order(gf, embd0);

        embd1 = inp->embd;

        if (has_mixed) {
            embd2 = ggml_get_rows(ctx0, tok_embd, inp->mixed_tokens);
            ggml_build_forward_order(gf, embd2);
        }
    }

    // helper for extracting token embeddings with lora and padding
    // TODO: when lora is active, this is likely going to cause issues similar to https://github.com/ggml-org/llama.cpp/pull/30160
    //       need to add lora tests and refactor the logic to make the lora GET_ROWS go at the front of the graph
    auto build_tok = [&](ggml_tensor * cur, ggml_tensor * ids) {
        // a Hadamard-latent table stores rotated rows: restore the primal basis, h = s * (H z)
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd); it != hdmd->inv.end()) {
                cur = llama_mul_mat_hadamard(ctx0, cur, it->second.rot);
                if (it->second.signs) {
                    cur = ggml_mul(ctx0, cur, it->second.signs);
                }
            }
        }

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_scale(ctx0, ggml_mul_mat(
                        ctx0, lw->b, // non-transposed lora_b
                        ggml_get_rows(ctx0, lw->a, ids)
                        ), scale);

            cur = ggml_add(ctx0, cur, inpL_delta);
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }

        return cur;
    };

    // select one of the 3 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 3> inps = {};

    // token embeddings path (ubatch.token != nullptr)
    inps[0] = build_tok(embd0, inp->tokens);

    // vector embeddings path (ubatch.embd != nullptr)
    inps[1] = embd1;

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    if (has_mixed) {
        inp->mixed_slots = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tok_rows);
        cb(inp->mixed_slots, "inp_mixed_slots", -1);
        ggml_set_input(inp->mixed_slots);

        inp->mixed_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->mixed_embd, "inp_mixed_embd", -1);
        ggml_set_input(inp->mixed_embd);

        // note: set_rows writes into its destination, so it gets a copy of the input
        ggml_tensor * embd_mixed = build_tok(embd2, inp->mixed_tokens);
        inps[2] = ggml_set_rows(ctx0, ggml_dup(ctx0, inp->mixed_embd), embd_mixed, inp->mixed_slots);

        assert(ggml_are_same_shape (inps[0], inps[2]));
        assert(ggml_are_same_stride(inps[0], inps[2]));
    }

    const int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // NOTE: For deepstack models, only apply scale to token inputs (ie text-only input).
    //  Raw embeddings are assumed to be multimodal inputs that should not be scaled.
    const bool scale_tok_only = hparams.f_embedding_scale != 0.0f && hparams.n_deepstack_layers > 0;

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f && !scale_tok_only) {
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    // scale the token rows only, applied after the select so that the graph is the same for any batch contents
    inp->scale_tok = tok_scale*(scale_tok_only ? hparams.f_embedding_scale : 1.0f);
    if (inp->scale_tok != 1.0f) {
        inp->scale_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, ubatch.n_tokens);
        cb(inp->scale_rows, "inp_scale_rows", -1);
        ggml_set_input(inp->scale_rows);

        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_mul(ctx0, cur, inp->scale_rows);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_embd_state(llm_graph_input_embd_h * inp, int64_t n_embd_state) const {
    if (ubatch.data && !ubatch.data->embd_state_row.empty()) {
        GGML_ASSERT(h_nextn_src != nullptr && h_nextn_src->ne[0] == n_embd_state);

        inp->h_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->h_rows);
        ggml_set_name(inp->h_rows, "mtp_h_rows");

        return ggml_get_rows(ctx0, h_nextn_src, inp->h_rows);
    }

    ggml_tensor * h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_state, n_tokens);
    ggml_set_input(h);
    ggml_set_name(h, "mtp_h_input");

    return h;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd(), hparams.rope_section_order);

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);
    cb(cur, "inp_pos", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset, hparams.attn_temp_pow);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);
    cb(cur, "inp_attn_scale", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //if (n_outputs < n_tokens) {
    //    return nullptr;
    //}

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);
    ggml_set_name(cur, "out_ids");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, llm_graph_n_pooled(cparams, ubatch));
    ggml_set_input(cur);
    ggml_set_name(cur, "mean");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, model.arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, llm_graph_n_pooled(cparams, ubatch));
    ggml_set_input(cur);
    ggml_set_name(cur, "cls");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_moe_ids(int64_t n_used, int64_t n_rows) const {
    auto & ts = res->t_moe_ids;

    if (ts.empty()) {
        auto inp = std::make_unique<llm_graph_input_moe_ids>(hparams.n_expert);

        auto & cur = inp->ids;

        cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, hparams.n_expert_used_max(), n_tokens);
        ggml_set_input(cur);
        cb(cur, "inp_moe_ids", -1);

        ts.push_back(cur);

        res->add_input(std::move(inp));
    }

    // one tensor per shape: each distinct tensor is copied to the device on each ubatch
    for (auto * t : ts) {
        if (t->ne[0] == n_used && t->ne[1] == n_rows) {
            return t;
        }
    }

    ts.push_back(ggml_view_2d(ctx0, ts[0], n_used, n_rows, ts[0]->nb[1], 0));

    return ts.back();
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    auto & cur = inp->cross_embd;

    // if we have the output embeddings from the encoder, use them directly
    // TODO: needs more work to be correct, for now just use the tensor shape
    //if (cross->t_embd) {
    //    cur = ggml_view_tensor(ctx0, cross->t_embd);

    //    return cur;
    //}

    const auto n_embd = !cross->v_embd.empty() ? cross->n_embd : hparams.n_embd_inp();
    const auto n_enc  = !cross->v_embd.empty() ? cross->n_enc  : hparams.n_ctx_train;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_enc);
    ggml_set_input(cur);
    ggml_set_name(cur, "cross_embd");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_enc");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    const auto n_kv = mctx_cur->get_n_kv();

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_dec");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_permute   (ctx0, pos_bias, 2, 0, 1, 3);
    pos_bias = ggml_cont      (ctx0, pos_bias);

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_mask,
         ggml_tensor * kv_rows,
         ggml_tensor * bias,
         ggml_tensor * bias_idxs,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
             int64_t   n_kv_max,
               float   kq_scale,
                 int   il,
         ggml_tensor * k_scale,
         ggml_tensor * v_scale) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // split the batch into streams if needed
    const auto n_stream = kv_rows ? kv_rows->ne[1] : k->ne[3];

    // the stream dim steps over one stream's worth of dim-2 (tokens): (ne[2]/n_stream) rows of stride nb[2].
    // q->nb[3]/n_stream only equals that for a contiguous q; nope-only MLA (glm5-next) passes a permuted
    // q_absorbed where nb[3] != ne[2]*nb[2], so using nb[3] read another head's queries for streams s >= 1.
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2]*(q->ne[2]/n_stream), 0);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    ggml_tensor * cur;

    const bool use_flash_attn = cparams.flash_attn && (!bias || bias_idxs);
    GGML_ASSERT(use_flash_attn || kv_rows == nullptr);
    if (use_flash_attn) {
        GGML_ASSERT(!bias || bias_idxs);

        if (k_scale) {
            q = ggml_mul(ctx0, q, k_scale);
        }

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }

        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        if (kv_rows) {
            cur = ggml_flash_attn_ext_rows(ctx0, q, k, v, kq_mask, kv_rows, kq_scale, hparams.f_max_alibi_bias,
                                           hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        } else {
            cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                      hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        }
        res->add_fused_node({kv_rows ? LLM_FUSED_OP_FLASH_ATTN_KV_ROWS : LLM_FUSED_OP_FLASH_ATTN, cur, il});

        ggml_flash_attn_ext_set_bias(cur, bias, bias_idxs);
        ggml_flash_attn_ext_set_sinks(cur, sinks);
        GGML_ASSERT(n_kv_max >= 0 && n_kv_max <= INT32_MAX);
        ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));
        ggml_prec_set_acc(cur, GGML_PREC_F32);

        if (v_mla) {
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is inefficient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = build_lora_mm(v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = build_lora_mm(v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        if (v_scale) {
            cur = ggml_mul(ctx0, cur, v_scale);
        }
    } else {
        // add the bias to the mask
        if (bias) {
            ggml_tensor * bias_dense = bias;
            if (bias_idxs) {
                // convert the indexed bias to dense
                ggml_tensor * bias_table = ggml_cont(ctx0, ggml_permute(ctx0, bias, 1, 0, 2, 3));
                bias_dense = ggml_get_rows(ctx0, bias_table, bias_idxs);
                bias_dense = ggml_reshape_4d(ctx0, bias_dense, q->ne[2], bias_idxs->ne[0], q->ne[1], n_stream);
                bias_dense = ggml_permute(ctx0, bias_dense, 2, 0, 1, 3);
            }
            bias_dense = ggml_cast(ctx0, bias_dense, kq_mask->type);
            cb(bias_dense, "kq_bias", il);
            kq_mask = ggml_add(ctx0, bias_dense, kq_mask);
            cb(kq_mask, "kq_mask_bias", il);
        }
        // A cache without an exported scale uses a unit scale.
        if ((ggml_needs_scale(k->type) && !k_scale) || (ggml_needs_scale(v->type) && !v_scale)) {
            ggml_tensor * unit_scale = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), 1.0f);
            if (ggml_needs_scale(k->type) && !k_scale) {
                k_scale = unit_scale;
            }
            if (ggml_needs_scale(v->type) && !v_scale) {
                v_scale = unit_scale;
            }
        }
        ggml_tensor * kq = ggml_mul_mat_ext(ctx0, k, q, k_scale, nullptr);
        cb(kq, "kq", il);

        ggml_prec_set_acc(kq, GGML_PREC_BF16);

        if (model.arch == LLM_ARCH_GROK) {
            // need to do the following:
            // multiply by attn_output_multiplier
            // and then :
            // kq = 30 * tanh(kq / 30)
            // before the softmax below

            kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled", il);
        }

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            // note: avoid this branch
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat_ext(ctx0, v, kq, v_scale, nullptr);
        cb(kqv, "kqv", il);

        // for MLA with the absorption optimization, we need to "decompress" from MQA back to MHA
        if (v_mla) {
            kqv = build_lora_mm(v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // recombine streams
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    ggml_build_forward_expand(gf, cur);

    return cur;
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // note: there is no KV cache, so the KV values are the tokens of the batch, padded like the KV cache (see llama_kv_cache::get_n_kv)
    const int64_t n_kv = GGML_PAD(n_tokens, 256);

    inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
    ggml_set_input(inp->self_attn_mask.raw);
    cb(inp->self_attn_mask.raw, "self_kq_mask", -1);

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
        ggml_set_input(inp->self_attn_mask_swa.raw);
    } else {
        inp->self_attn_mask_swa.raw = nullptr;
    }

    return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_UNUSED(n_tokens);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // [TAG_NO_CACHE_PAD]
    // TODO: if ubatch.equal_seqs() == true, we can split the three tensors below into ubatch.n_seqs_unq streams
    //       but it might not be worth it: https://github.com/ggml-org/llama.cpp/pull/15636
    //assert(!ubatch.equal_seqs() || (k_cur->ne[3] == 1 && k_cur->ne[3] == ubatch.n_seqs_unq));

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    // the KV values and the KQ bias are padded with zeros up to the KV dimension of the mask
    const int64_t n_kv_pad = kq_mask->ne[0] - k->ne[2];

    k = ggml_pad(ctx0, k, 0, 0, n_kv_pad, 0);
    v = ggml_pad(ctx0, v, 0, 0, n_kv_pad, 0);

    if (kq_b) {
        kq_b = ggml_pad(ctx0, kq_b, n_kv_pad, 0, 0, 0);
    }

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_k_rot();
    inp->self_v_rot = mctx_cur->get_v_rot();

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

static void build_attn_scale_kv_inputs(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        ggml_tensor * & k,
        ggml_tensor * & v,
        int32_t il) {
    if (k) {
        if (ggml_tensor * scale = mctx->get_k_scale(il)) {
            k = ggml_div(ctx, k, scale);
        }
    }

    if (v) {
        if (ggml_tensor * scale = mctx->get_v_scale(il)) {
            v = ggml_div(ctx, v, scale);
        }
    }
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il) const {
    GGML_ASSERT(v_mla == nullptr);

    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    const auto * mctx_cur = inp->mctx;

    build_attn_scale_kv_inputs(ctx0, mctx_cur, k_cur, v_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    ggml_tensor * q = q_cur;
    ggml_tensor * k;
    ggml_tensor * v;

    if (cparams.training) {
        GGML_ASSERT(mctx_cur->get_n_kv() == n_tokens);

        k = k_cur;
        v = v_cur;
    } else {
        {
            const auto & k_idxs = inp->get_k_idxs();
            const auto & v_idxs = inp->get_v_idxs();

            ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
            ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
        }

        k = mctx_cur->get_k(ctx0, il);
        v = mctx_cur->get_v(ctx0, il);
    }

    const auto & kq_mask = inp->self_attn_mask.raw;
    const auto & kv_rows = inp->self_attn_mask.rows;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k> build_attn_inp_k_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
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

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->self_attn_mask.raw;
    const auto & kv_rows = inp->self_attn_mask.rows;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_fused_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    top_k = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);

    ggml_tensor * cur = ggml_top_k_mask(ctx0, kq_mask, top_k, nullptr, nullptr, nullptr);
    res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, cur, il});

    return cur;
}

ggml_tensor * llm_graph_context::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    if (cparams.fused_top_k_mask) {
        return build_fused_top_k_mask(kq_mask, top_k, il);
    }

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    return ggml_add(ctx0, kq_mask_top_k, kq_mask);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_cur = inp->mctx->get_mla();

    // store to KV cache
    // note: k_cur is null for layers that reuse the KV cache of another layer
    if (k_cur) {
        const auto & k_idxs = inp->get_k_idxs_mla();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    // top_k indexes the cells, and the indexer mask of the same type is built the same way
    // let's use it, so when no other layer reads the MLA mask is not allocated
    ggml_tensor * kq_mask = inp->self_attn_mask_mla.raw;
    if (inp->self_attn_mask_lid.raw->type == kq_mask->type) {
        kq_mask = inp->self_attn_mask_lid.raw;
    }

    ggml_tensor * kq_mask_top_k = build_top_k_mask(kq_mask, top_k, il);

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);

    // MLA: V is a view of the first n_embd_v elements of K
    const int64_t n_embd_v = v_cur ? v_cur->ne[0] : v_mla->ne[0];
    ggml_tensor * v = ggml_view_4d(ctx0, k, n_embd_v, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask_top_k, nullptr, kq_b, nullptr, sinks, v_mla, top_k->ne[0], kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// the iswa build_attn with the KQ mask and kv_rows given by the caller, which has to keep them in sync
static ggml_tensor * build_attn_iswa_impl(
        const llm_graph_context & gctx,
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_mask,
        ggml_tensor * kv_rows,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il,
        ggml_tensor * bias = nullptr,
        ggml_tensor * bias_idxs = nullptr) {
    ggml_context * ctx0 = gctx.ctx0;
    ggml_cgraph  * gf   = gctx.gf;

    const auto & hparams = gctx.hparams;
    const auto & cparams = gctx.cparams;

    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];
    auto * v_rot = is_swa ? inp->self_v_rot_swa[il] : inp->self_v_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
        }
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    build_attn_scale_kv_inputs(ctx0, mctx_cur, k_cur, v_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    // whole seq fits into batch in training mode
    const bool use_kv_cur = cparams.training && k_cur && v_cur;
    if (use_kv_cur) {
        GGML_ASSERT(mctx_cur->get_n_kv() == gctx.n_tokens);
    }

    const bool store_kv = !use_kv_cur || hparams.n_layer_kv_from_start >= 0;

    // optionally store to KV cache
    if (store_kv && k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    if (store_kv && v_cur) {
        const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = use_kv_cur ? k_cur : mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = use_kv_cur ? v_cur : mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = gctx.build_attn_mha(q, k, v, kq_mask, kv_rows, bias, bias_idxs, sinks, v_mla, 0, kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    gctx.cb(cur, "kqv_out", il);

    if (v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
    }

    if (wo) {
        cur = gctx.build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw  : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    return build_attn_iswa_impl(*this, inp, wo, wo_b, q_cur, k_cur, v_cur, kq_mask, kv_rows, sinks, v_mla, kq_scale, il, kq_b, nullptr);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // optionally store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // MLA-style attention: the cached K is used as V
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (k_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, k_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    inp->cross_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_attn_mask.raw);

    return (llm_graph_input_attn_cross *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & kq_mask = inp->cross_attn_mask.raw;
    const auto & kv_rows = inp->cross_attn_mask.rows;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k_dsa> build_attn_inp_k_dsa_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_dsa_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs_mla = mctx_cur->get_mla()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_mla.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_mla(), ubatch, cparams);
    }

    {
        inp->self_k_idxs_lid = mctx_cur->get_lid()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_lid.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_lid(), ubatch, cparams, true);

        inp->self_k_rot_lid = mctx_cur->get_lid()->get_k_rot();
    }

    return inp;
}

llm_graph_input_attn_k_dsa * llm_graph_context::build_attn_inp_k_dsa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_context *>(mctx);

    auto inp = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k_dsa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_dsa_iswa * llm_graph_context::build_attn_inp_k_dsa_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx);

    auto inp_dsa = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_dsa());

    // build_attn_inp_k_impl rejects SWA caches, so construct the input directly
    auto inp_swa = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur->get_swa());

    inp_swa->self_k_idxs = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

    inp_swa->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa_iswa>(std::move(inp_dsa), std::move(inp_swa), mctx_cur);

    return (llm_graph_input_attn_k_dsa_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_kv_msa * llm_graph_context::build_attn_inp_kv_msa(bool msa_enabled) const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_msa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_msa>(hparams, cparams, mctx_cur);

    const auto * mctx_base = mctx_cur->get_base();
    const auto * mctx_idx  = mctx_cur->get_idx();

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_base->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_base->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_base, ubatch, cparams);
    }

    inp->self_k_rot = mctx_base->get_k_rot();
    inp->self_v_rot = mctx_base->get_v_rot();

    if (msa_enabled) {
        inp->self_k_idxs_idx = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    }

    return (llm_graph_input_attn_kv_msa *) res->add_input(std::move(inp));
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();
    inp->self_v_rot = mctx_cur->get_base()->get_v_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();
    inp->self_v_rot_swa = mctx_cur->get_swa()->get_v_rot();

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_iswa * llm_graph_context::build_attn_inp_k_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_k_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();

    return (llm_graph_input_attn_k_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_dsv4 * llm_graph_context::build_inp_dsv4() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    auto inp_raw = std::make_unique<llm_graph_input_dsv4_raw>(cparams, raw_ctx);

    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    inp_raw->self_k_idxs = raw_ctx->build_input_k_idxs(ctx0, ubatch);
    inp_raw->self_attn_mask.raw = dsv4_build_raw_kq_mask(ctx0, raw_ctx, ubatch, cparams, n_stream);

    inp_raw->self_k_rot = raw_ctx->get_k_rot();
    auto inp = std::make_unique<llm_graph_input_dsv4>(cparams, std::move(inp_raw), mctx_cur);

    dsv4_build_comp_inputs(ctx0, inp->inp_csa, mctx_cur->get_csa_plan(ubatch), "csa", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_hca, mctx_cur->get_hca_plan(ubatch), "hca", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_lid, mctx_cur->get_lid_plan(ubatch), "lid", cparams, n_stream);
    inp->inp_csa.k_rot = mctx_cur->get_csa()->get_k_rot();
    inp->inp_hca.k_rot = mctx_cur->get_hca()->get_k_rot();
    inp->inp_lid.k_rot = mctx_cur->get_lid()->get_k_rot();

    return (llm_graph_input_dsv4 *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy,
        ggml_tensor * state_copy_main,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   in_place,
               bool   from_cache) const {

    GGML_UNUSED(rs_size);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    if(getenv("PHONE_RS_TRACE") && state_size==524288){
        static unsigned seen=0;const unsigned key=1u<<(int(in_place)*2+int(rs_zero<0));
        if(!(seen&key) && (seen|=key))printf("build_rs_state in_place=%d from_cache=%d getter=%d rs_zero=%d n_rs=%u n_seqs=%d copy_ne=%lld\n",
                        int(in_place),int(from_cache),int(bool(get_state_rows)),rs_zero,n_rs,n_seqs,(long long)state_copy->ne[0]);
    }
    if(getenv("PHONE_STATE_VIEW") && in_place && from_cache && !get_state_rows &&
       rs_zero<0 && n_rs==uint32_t(n_seqs)){
        // set_inputs still publishes the row indices on graphs that take the identity path.
        ggml_build_forward_expand(gf,state_copy->view_src?state_copy->view_src:state_copy);
        auto *current=ggml_view_2d(ctx0,states,state_size,n_seqs,states->nb[1],rs_head*states->nb[1]);
        ggml_build_forward_expand(gf,current);
        static bool seen=false;
        if(!seen){seen=true;printf("in_place_state_view=1\n");}
        return current;
    }
    // Clear a single state which will then be copied to the other cleared states.
    // Note that this is a no-op when the view is zero-sized.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // one gather of the states i0..n_rs (ubatch states then extra states), sized by n_rs so the reserve covers every split
    // {state_size, rs_size} -> {state_size, n_rs - i0}
    const int64_t i0 = n_rs - state_copy->ne[0];

    ggml_tensor * states_all = ggml_get_rows(ctx0, states, state_copy);

    ggml_tensor * output_states;
    if (get_state_rows) {
        output_states = get_state_rows(ctx0, states, state_copy_main);
    } else if (!from_cache) {
        // rollback snapshots: the states are never in place, so the readers read the gathered states directly
        output_states = ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
    } else {
        // move the gathered states into their cells, the readers then read them from the cache
        // when the states are already in place the gather and the move have no rows, so the graph only changes in size
        const int64_t n_move = in_place ? 0 : n_seqs;
        ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                ggml_view_2d(ctx0, states_all, state_size, n_move, states_all->nb[1], 0),
                ggml_view_2d(ctx0, states,     state_size, n_move, states->nb[1],     rs_head*states->nb[1])));
        // view of the cache: all readers must run after the move and before the new states are stored over it
        output_states = ggml_view_2d(ctx0, states, state_size, n_seqs, states->nb[1], rs_head*states->nb[1]);
    }
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0)*states_all->nb[1]);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);
    ggml_set_name(inp->s_copy, "rs_s_copy");

    inp->s_copy_main = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_tail = ggml_view_1d(ctx0, inp->s_copy, n_rs - 1, inp->s_copy->nb[0]);

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();

    inp->rs_in_place = mctx_cur->get_rs_in_place();
    inp->s_copy_rows = ggml_view_1d(ctx0, inp->s_copy, inp->rs_in_place ? 0 : n_rs, 0);

    inp->has_rep = mctx_cur->get_rs_replay();
    if (inp->has_rep) {
        // the widest conv window of the model: the delta-net conv, or the PLE n-gram conv (qwen4exp)
        const int64_t n_conv_r = hparams.ssm_d_conv - 1;
        const int64_t n_conv_p = hparams.ple_conv_state() > 0 ? (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size : 0;

        inp->n_conv = std::max(n_conv_r, n_conv_p);
        inp->n_pend = cparams.n_rs_seq + 1;

        inp->rep_cols = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp->n_conv, n_seqs);
        ggml_set_input(inp->rep_cols);
        ggml_set_name(inp->rep_cols, "rs_rep_cols");

        const auto win = [&](int64_t n) {
            return n == inp->n_conv ? inp->rep_cols : ggml_view_2d(ctx0, inp->rep_cols, n, n_seqs, inp->rep_cols->nb[1], 0);
        };

        inp->rep_cols_r = win(n_conv_r);
        inp->rep_cols_p = n_conv_p > 0 ? win(n_conv_p) : nullptr;

        inp->rep_n = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seqs);
        ggml_set_input(inp->rep_n);
        ggml_set_name(inp->rep_n, "rs_rep_n");
        if(getenv("PHONE_DELTA_RESIDUAL") && ubatch.n_seqs==1 && ubatch.n_seq_tokens==4){
            inp->delta_ticket=ggml_new_tensor_1d(ctx0,GGML_TYPE_I32,3);
            ggml_set_name(inp->delta_ticket,"rs_delta_request");ggml_set_input(inp->delta_ticket);
        }
    }

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   gathered) const {
    const auto * kv_state = inp->mctx;

    const bool in_place = inp->rs_in_place && !get_state_rows && !gathered;

    // the snapshot mode is fixed per context, so the graph shape is stable
    const bool from_cache = !gathered && !kv_state->get_rs_snapshots();
    GGML_ASSERT(get_state_rows || !from_cache || s->type == GGML_TYPE_F32); // the states are read from the cache, the gather is F32

    // a custom getter reads the states of the ubatch straight from the cache, so the gather skips the first
    // state: it still holds the n_rs - n_seqs extra states and copies no state of a single sequence ubatch
    ggml_tensor * state_copy = get_state_rows ? inp->s_copy_tail : from_cache ? inp->s_copy_rows : inp->s_copy;

    return build_rs(s, state_copy, inp->s_copy_main, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_state_rows, in_place, from_cache);
}

void llm_graph_context::build_conv_state_store(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
        ggml_tensor * conv_x,
            int64_t   n_cols,
             size_t   offs) const {
    const auto * mctx_cur = inp->mctx;

    const int64_t n        = conv_x->ne[0] - n_cols; // n_seq_tokens
    const int64_t channels = conv_x->ne[1];
    const int64_t n_seqs   = conv_x->ne[2];

    const size_t row_size  = s->nb[1];
    const size_t cell_offs = mctx_cur->get_head()*row_size + offs;

    if (cparams.n_rs_seq == 0) {
        ggml_tensor * last = ggml_view_3d(ctx0, conv_x,
                n_cols, channels, n_seqs,
                conv_x->nb[1], conv_x->nb[2],
                ggml_row_size(conv_x->type, n));

        ggml_tensor * cell = ggml_view_2d(ctx0, s,
                n_cols*channels, n_seqs,
                row_size, cell_offs);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
        return;
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS]
    // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
    //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument
    // a rollback of k tokens reads slot k, and the memory allows k < n only (see rs_max), so slots from n on are left unwritten
    const int64_t K  = (int64_t) cparams.n_rs_seq + 1;
    const int64_t Kw = std::min(n, K);

    // each conv layer builds its own slot order {K-1, ..., 0}, on the device of the layer, and takes its tail
    // {Kw-1, ..., 0}; the size K never depends on the ubatch, so the reserved graph covers them all
    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));
    s_slot_rev = ggml_cast(ctx0, s_slot_rev, GGML_TYPE_I32);
    cb(s_slot_rev, "s_slot_rev", -1);

    ggml_tensor * slot_order = ggml_view_1d(ctx0, s_slot_rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));

    // window w starts at column n - (Kw - 1) + w (ascending time) and is rollback slot Kw - 1 - w,
    // consecutive windows start one element apart, so they overlap
    ggml_tensor * windows = ggml_view_4d(ctx0, conv_x,
            n_cols, Kw, channels, n_seqs,
            ggml_element_size(conv_x), conv_x->nb[1], conv_x->nb[2],
            ggml_row_size(conv_x->type, n - (Kw - 1)));

    // [n_cols, slot, channel, seq] view of the cells of this ubatch
    ggml_tensor * slots = ggml_view_4d(ctx0, s,
            n_cols, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;

    const int64_t n_seqs  = ubatch.n_seqs;

    ggml_tensor * token_shift_all = mctx_cur->get_r_l(il);

    ggml_tensor * token_shift = build_rs(
            inp, token_shift_all,
            hparams.n_embd_r(), n_seqs);

    token_shift = ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, token_shift_count, n_seqs);

    return token_shift;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;
    const auto n_embd = hparams.n_embd;

    const int64_t n_seqs = ubatch.n_seqs;

    const auto kv_head = mctx_cur->get_head();

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
        ggml_view_1d(ctx0, mctx_cur->get_r_l(il), hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*kv_head*ggml_element_size(mctx_cur->get_r_l(il)))
    );
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask = build_attn_inp_attn_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot = attn_ctx->get_base()->get_v_rot();

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->get_v_rot();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa_rel * llm_graph_context::build_inp_mem_hybrid_iswa_rel(
        uint32_t extent,
        uint32_t extent_swa) const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    // dense masks: the bias is gathered by the distance to each cell of the K/V view
    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot = attn_ctx->get_base()->get_v_rot();

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->get_v_rot();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa_rel>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur, extent, extent_swa);

    inp->self_rel_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_base()->get_n_kv(), ubatch.n_tokens);
    ggml_set_input(inp->self_rel_pos);
    ggml_set_name(inp->self_rel_pos, "attn_inp_rel_pos");

    inp->self_rel_pos_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_swa()->get_n_kv(), ubatch.n_tokens);
    ggml_set_input(inp->self_rel_pos_swa);
    ggml_set_name(inp->self_rel_pos_swa, "attn_inp_rel_pos_swa");

    return (llm_graph_input_mem_hybrid_iswa_rel *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_mem_hybrid_iswa_rel * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * bias,
        ggml_tensor * sinks,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * inp_attn = inp->get_attn();

    const auto & attn_mask = is_swa ? inp_attn->self_attn_mask_swa : inp_attn->self_attn_mask;

    GGML_ASSERT(attn_mask.rows == nullptr);
    ggml_tensor * bias_idxs = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;

    return build_attn_iswa_impl(*this, inp_attn, wo, wo_b, q_cur, k_cur, v_cur, attn_mask.raw, nullptr,
            sinks, nullptr, kq_scale, il, bias, bias_idxs);
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    const bool is_span = cur == res->t_embd_span;

    if (dense_2) {
        cur = build_lora_mm(dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = build_lora_mm(dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    if (is_span) {
        res->t_embd_span = cur;
    }
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    const llm_arch arch = model.arch;

    if (!cparams.embeddings) {
        // a graph without logits still computes t_embd, so that it is never empty
        if (res->t_logits == nullptr && res->t_embd != nullptr) {
            ggml_build_forward_expand(gf, res->t_embd);
        }
        return;
    }

    ggml_tensor * inp = res->t_embd;

    //// find result_norm tensor for input
    //for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
    //    inp = ggml_graph_node(gf, i);
    //    if (strcmp(inp->name, "result_norm") == 0 || strcmp(inp->name, "result_embd") == 0) {
    //        break;
    //    }

    //    inp = nullptr;
    //}

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
            {
                ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_RANK:
            {
                if (hparams.pooling_type_cls == LLAMA_POOLING_TYPE_MEAN) {
                    // modern bert with classifier_pooling = "mean" builds mean first then applies prediction head and classifier
                    // https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/modular_modernbert.py#L1404-1411
                    ggml_tensor * inp_mean = build_inp_mean();
                    cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
                } else {
                    ggml_tensor * inp_cls = build_inp_cls();
                    cur = ggml_get_rows(ctx0, inp, inp_cls);
                }

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = build_lora_mm(cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    cur = ggml_unary(ctx0, cur, hparams.act_cls);
                    if (cls_norm) {
                        // head norm
                        cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                    }
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = build_lora_mm(cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL) {
                    cur = ggml_soft_max(ctx0, cur);
                }
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    // a model with its own head has set it already
    if (res->t_embd_span == nullptr && !llm_graph_pooling_spans(cparams, ubatch).empty()) {
        res->t_embd_span = cur;
    }

    ggml_build_forward_expand(gf, cur);
}

static bool phone_bound_head(const ggml_tensor *logits,const llama_ubatch &batch,const std::map<llama_seq_id,llama_sampler *> &samplers){
    const bool four=batch.n_tokens==4 && getenv("PHONE_BOUND_FOUR");
    if((!four && !getenv("PHONE_BOUND_HEAD")) || !getenv("PHONE_BATCH_GREEDY") || !getenv("PHONE_TOKEN_ONLY") ||
       !logits || logits->op!=GGML_OP_MUL_MAT || (!four && batch.n_tokens!=1) || !batch.output || !batch.output[0] ||
       batch.n_seq_id[0]!=1 || samplers.size()!=1 || batch.seq_id[0][0]!=samplers.begin()->first)return false;
    for(int j=0;j<batch.n_tokens;++j)
        if(!batch.output[j] || batch.n_seq_id[j]!=1 || batch.seq_id[j][0]!=samplers.begin()->first)return false;
    auto *chain=samplers.begin()->second;
    auto *member=llama_sampler_chain_get(chain,0);
    const auto *w=logits->src[0],*x=logits->src[1];
    return member && llama_sampler_chain_n(chain)==1 && std::string(llama_sampler_name(member))=="+greedy" &&
           w->type==GGML_TYPE_Q4_0 && !strcmp(w->name,"output.weight") && ggml_is_contiguous(w) &&
           w->ne[0]==2048 && w->ne[1]==248320 && ggml_nrows(w)==248320 &&
           x->type==GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_nelements(x)==2048*batch.n_tokens;
}

void llm_graph_context::build_logits() const {
    // a pooled embeddings context outputs one vector per sequence, so its graph skips the LM head
    if (cparams.embeddings && pooling_type != LLAMA_POOLING_TYPE_NONE) {
        res->t_logits = nullptr;
    }

    // the models declare t_logits without expanding it, so the LM head is computed only when it is expanded here
    if (res->t_logits != nullptr && !phone_bound_head(res->t_logits,ubatch,samplers)) {
        ggml_build_forward_expand(gf, res->t_logits);
    }
}

void llm_graph_context::build_layer_inp_dev() const {
    if (!cparams.embeddings_layer_inp_dev || layer_inp_dev == nullptr) {
        return;
    }

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    // row layout: [layer_0 | layer_1 | ...] in ascending layer id order
    int64_t col = 0;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }

        ggml_tensor * src = res->t_layer_inp[il];
        GGML_ASSERT(src != nullptr && "layer input tensor is null");
        GGML_ASSERT(src->ne[0] == n_embd);

        ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1], layer_inp_dev->nb[1], col*n_embd*ggml_element_size(layer_inp_dev));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, src, n_embd, n_tokens), inp->idxs));
        col++;
    }
    GGML_ASSERT(col*n_embd == layer_inp_dev->ne[0]);

    res->add_input(std::move(inp));
}

void llm_graph_context::build_h_nextn_dev() const {
    ggml_tensor * src = res->t_h_nextn;
    if (h_nextn_dev == nullptr || src == nullptr) {
        return;
    }

    // the device buffer is only enabled for the unmasked extraction, which has a row per batch token
    GGML_ASSERT(src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens);

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, h_nextn_dev, ggml_reshape_2d(ctx0, src, src->ne[0], n_tokens), inp->idxs));

    res->add_input(std::move(inp));
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);
    res->add_input(std::move(inp_sampling));

    std::map<llama_seq_id, std::vector<uint32_t>> sampling_rows;
    uint32_t n_rows = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampling_rows[ubatch.seq_id[i][0]].push_back(n_rows++);
        }
    }

    res->t_sampled.resize(n_rows, nullptr);
    res->t_sampled_probs.resize(n_rows, nullptr);
    res->t_sampled_logits.resize(n_rows, nullptr);
    res->t_candidates.resize(n_rows, nullptr);

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    if (std::getenv("PHONE_BATCH_GREEDY") && n_rows>0 && n_rows<=5 &&
        n_rows==ubatch.n_tokens && samplers.size()==1 && sampling_rows.size()==1 &&
        sampling_rows.begin()->first==samplers.begin()->first && res->t_logits->ne[1]==n_rows) {
        auto *chain=samplers.begin()->second;
        auto *member=llama_sampler_chain_get(chain,0);
        if (member && llama_sampler_chain_n(chain)==1 && std::string(llama_sampler_name(member))=="+greedy") {
            auto *greedy_logits=res->t_logits;
            if(phone_bound_head(greedy_logits,ubatch,samplers)){
                auto cpu=[](ggml_tensor *dst,int ith,int nth,void *){
                    const auto *w=dst->src[0];
                    const float *x=(const float *)dst->src[1]->data;
                    std::array<float,2048> row;
                    for(int e=ith;e<w->ne[1];e+=nth){
                        ggml_get_type_traits(w->type)->to_float((const char *)w->data+e*w->nb[1],row.data(),2048);
                        for(int t=0;t<dst->src[1]->ne[1];++t)((float*)dst->data)[248320*t+e]=std::inner_product(row.begin(),row.end(),x+t*2048,0.f);
                    }
                };
                ggml_tensor *args[]={greedy_logits->src[0],greedy_logits->src[1]};
                auto *bounded=ggml_custom_4d(ctx0,GGML_TYPE_F32,(248320+8)*n_rows,1,1,1,args,2,cpu,4,nullptr);
                bounded->op_params[GGML_MAX_OP_PARAMS/4-1]=0x51424248;
                greedy_logits=ggml_view_2d(ctx0,bounded,248320,n_rows,248320*sizeof(float),0);
                res->t_logits=nullptr;
            }
            auto *tokens=ggml_argmax(ctx0,greedy_logits);
            ggml_set_name(tokens,"phone_greedy_tokens");
            ggml_build_forward_expand(gf,tokens);
            res->t_sampling_all.push_back(tokens);
            for(uint32_t i=0;i<n_rows;++i){
                auto *view=ggml_view_1d(ctx0,tokens,1,i*sizeof(int32_t));
                ggml_build_forward_expand(gf,view);
                res->t_sampled[i]=view;
                res->t_sampling_all.push_back(view);
            }
            return;
        }
    }

    // the padding row gives the chains without a row of the ubatch a valid input, even with no output at all
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & entry : samplers) {
        if (entry.second->iface->backend_reset) {
            entry.second->iface->backend_reset(entry.second);
        }
    }

    static const std::vector<uint32_t> no_rows;

    // every sampler builds n_outputs_max_per_seq chains, like the reserve, so the graph keeps its topology
    // whatever rows the ubatch outputs: a chain without a row works on the first row and is not selected
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        const auto & rows = it != sampling_rows.end() ? it->second : no_rows;

        for (uint32_t i = 0; i < cparams.n_outputs_max_per_seq; ++i) {
            const bool     active = i < rows.size();
            const uint32_t row    = active ? rows[i] : 0;
            const int      i_out  = active ? 1       : 0;

            ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], row * logits_t->nb[1]);
            ggml_format_name(logits_seq, "logits_seq_%d_%u", seq_id, i);

            struct llama_sampler_data data = {
                /*.logits       =*/ logits_seq,
                /*.probs        =*/ nullptr,
                /*.sampled      =*/ nullptr,
                /*.candidates   =*/ nullptr,
            };

            assert(sampler->iface->backend_apply);
            sampler->iface->backend_apply(sampler, ctx0, gf, &data);

            if (data.sampled     != nullptr) { res->t_sampling_all.push_back(data.sampled);     }
            if (data.probs       != nullptr) { res->t_sampling_all.push_back(data.probs);       }
            if (data.logits      != nullptr) { res->t_sampling_all.push_back(data.logits);      }
            if (data.candidates  != nullptr) { res->t_sampling_all.push_back(data.candidates);  }

            if (data.sampled != nullptr) {
                if (active) {
                    res->t_sampled[row] = data.sampled;
                }
                outs[1] = data.sampled;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.probs != nullptr) {
                if (active) {
                    res->t_sampled_probs[row] = data.probs;
                }
                outs[1] = data.probs;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.logits != nullptr) {
                if (active) {
                    res->t_sampled_logits[row] = data.logits;
                }
                outs[1] = data.logits;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.candidates != nullptr) {
                if (active) {
                    res->t_candidates[row] = data.candidates;
                }
                outs[1] = data.candidates;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }
        }
    }

    // TODO: Call backend_accept after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        if (it == sampling_rows.end()) {
            continue;
        }

        for (uint32_t row : it->second) {
            ggml_tensor * selected_token = res->t_sampled[row];
            if (selected_token != nullptr && sampler->iface->backend_accept) {
                sampler->iface->backend_accept(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);

    return relative_bucket;
}
