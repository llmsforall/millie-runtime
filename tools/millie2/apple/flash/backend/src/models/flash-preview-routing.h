#pragma once
#include "flash-residency.h"
#include <algorithm>
#include <array>
#include <cstdio>
#ifdef _WIN32
#include <filesystem>
#endif
#include <limits>
#include <memory>
#include <numeric>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace flash_preview {
struct state {
    double residency_bias=0.5;
    bool exempt_one=false;
    // Nonresident candidates that share the resident bonus (0, 1 or more).
    int exempt_count=0;
    std::array<int,256> age{};
    int position=0;
    bool order_valid=false;
    std::array<int,adapter_expert_count> recent{};
    std::array<std::array<int,adapter_expert_count>,6> recent_history{};
    unsigned saved_order=0;
    bool record_order=false;
    std::array<std::array<int,256>,6> history{};
    int history_start=-1;
    bool delta_history=false;
    struct change {int id,previous;};
    std::array<std::array<change,8>,5> undo{};
    void save_change(int ordinal,int id) {
        if(delta_history)undo.at(position-history_start)[ordinal]={id,age[id]};
    }
    void undo_row(std::array<int,256> &values,int row) const {
        for(const auto &change:undo.at(row))values[change.id]=change.previous;
    }
    std::vector<float> a,b,transposed_a,transposed_b;
};

static std::unique_ptr<std::array<state,40>> load_layers() {
        // The full model's routing histories exceed an iOS worker thread's stack.
        auto storage=std::make_unique<std::array<state,40>>();
        auto &result=*storage;
#ifdef _WIN32
        auto *file=_wfopen(std::filesystem::u8path(std::getenv("PHONE_FLASH_ROUTER")).c_str(),L"rb");
#else
        auto *file=std::fopen(std::getenv("PHONE_FLASH_ROUTER"),"rb");
#endif
        GGML_ASSERT(file);
        const char *setting=std::getenv("PHONE_BIAS");
        const double bias=setting?std::strtod(setting,nullptr):0.5;
        GGML_ASSERT(std::isfinite(bias));
        const bool extend_seeds=resident_count(trained_seed_count)>trained_seed_count;
        for (auto &layer:result) {
            layer.residency_bias=bias;
            layer.exempt_one=std::getenv("PHONE_FLASH_ONE_EXEMPT")!=nullptr;
            layer.exempt_count=layer.exempt_one;
            if(const char *count=std::getenv("PHONE_FLASH_EXEMPTS")){
                layer.exempt_count=std::clamp(std::atoi(count),0,8);
                layer.exempt_one=layer.exempt_count>0;
            }
            layer.age.fill(-1000000000);
            for (int j=0;j<trained_seed_count;++j) {
                int id=std::fgetc(file);
                GGML_ASSERT(id>=0 && layer.age[id]==-1000000000);
                layer.age[id]=-1-j;
            }
            if(extend_seeds){
                int next=-1-trained_seed_count;
                for(int &age:layer.age)if(age==-1000000000)age=next--;
            }
        }
        for (int i=1;i<40;++i) {
            for (auto *matrix:{&result[i].a,&result[i].b}) {
                matrix->resize(matrix==&result[i].a?8*2048:256*8);
                GGML_ASSERT(std::fread(matrix->data(),sizeof(float),matrix->size(),file)==matrix->size());
            }
        }
        if(getenv("PHONE_WIDE_SIMD_FORECAST")){
            for(int il=1;il<40;++il){
                auto &layer=result[il];
                layer.transposed_a.resize(layer.a.size());layer.transposed_b.resize(layer.b.size());
                for(int rank=0;rank<8;++rank){
                    for(int k=0;k<2048;++k)layer.transposed_a[k*8+rank]=layer.a[rank*2048+k];
                    for(int e=0;e<256;++e)layer.transposed_b[rank*256+e]=layer.b[e*8+rank];
                }
            }
        }
        GGML_ASSERT(std::fgetc(file)==EOF);
        std::fclose(file);
        return storage;
}

static std::array<state,40> & layers() {
    static auto all=load_layers();
    return *all;
}

#if defined(__aarch64__)
// Seed the exact top eight from the previous row. A rounded float block maximum
// below the rounded threshold can never win the original double comparison.
static std::array<int,8> warm_top8(const state &layer,const float *prediction,int cutoff){
    struct pick {double value;int id;bool resident;};
    auto better=[](const pick &a,const pick &b){
        return a.value!=b.value?a.value>b.value:a.resident!=b.resident?a.resident:a.id<b.id;
    };
    auto make=[&](int e){
        bool hot=layer.age[e]>=cutoff;
        return pick{double(prediction[e])+(hot?0.5:0.),e,hot};
    };
    std::array<pick,8> best;
    for(int j=0;j<8;++j)best[j]=make(layer.recent[j]);
    std::sort(best.begin(),best.end(),better);
    const int32x4_t limit=vdupq_n_s32(cutoff);
    const uint32x4_t bit=vreinterpretq_u32_f32(vdupq_n_f32(0.5f));
    auto bound=[&](int e){
        const auto resident=vcgeq_s32(vld1q_s32(layer.age.data()+e),limit);
        return vaddq_f32(vld1q_f32(prediction+e),vreinterpretq_f32_u32(vandq_u32(resident,bit)));
    };
    for(int base=0;base<256;base+=16){
        auto a=vmaxq_f32(bound(base),bound(base+4));
        auto b=vmaxq_f32(bound(base+8),bound(base+12));
        if(vmaxvq_f32(vmaxq_f32(a,b))<float(best[7].value))continue;
        for(int e=base;e<base+16;++e){
            pick p=make(e);
            if(!better(p,best[7]) || std::find(layer.recent.begin(),layer.recent.begin()+8,e)!=layer.recent.begin()+8)continue;
            int j=7;
            while(j>0 && better(p,best[j-1])){best[j]=best[j-1];--j;}
            best[j]=p;
        }
    }
    std::array<int,8> ids;for(int j=0;j<8;++j)ids[j]=best[j].id;
    return ids;
}

// Eight disjoint index classes each supply one maximum. Their minimum is a
// lower bound on the eighth score. Keep all ties at that rounded bound, then
// compare the survivors using the model's original FP64 bias and tie breaks.
template<bool EXTRA_BOUND=false>
static std::array<int,8> threshold_top8(const state &layer,const float *prediction,int cutoff){
    alignas(16) float rounded[256];
    const auto limit=vdupq_n_s32(cutoff);
    const auto bit=vreinterpretq_u32_f32(vdupq_n_f32(.5f));
    float32x4_t high[2]={vdupq_n_f32(-INFINITY),vdupq_n_f32(-INFINITY)};
    float32x4_t second[2]={high[0],high[1]};
    for(int i=0;i<256;i+=8)for(int j=0;j<2;++j){
        const int k=i+4*j;
        auto in=vcgeq_s32(vld1q_s32(layer.age.data()+k),limit);
        auto x=vaddq_f32(vld1q_f32(prediction+k),vreinterpretq_f32_u32(vandq_u32(in,bit)));
        vst1q_f32(rounded+k,x);
        if constexpr(EXTRA_BOUND)second[j]=vmaxq_f32(second[j],vminq_f32(high[j],x));
        high[j]=vmaxq_f32(high[j],x);
    }
    float32x4_t edge=vdupq_n_f32(vminvq_f32(vminq_f32(high[0],high[1])));
    if constexpr(EXTRA_BOUND){
        // Each of four disjoint classes supplies at least two scores at its second-highest value.
        const auto second_of_four=vmaxq_f32(vminq_f32(high[0],high[1]),vmaxq_f32(second[0],second[1]));
        edge=vmaxq_f32(edge,vdupq_n_f32(vminvq_f32(second_of_four)));
    }
    const uint32x4_t nibble={1,2,4,8};
    std::array<int,256> pool;int n=0;
    for(int i=0;i<256;i+=16){
        unsigned bits=0;
        for(int j=0;j<4;++j){
            auto mask=vcgeq_f32(vld1q_f32(rounded+i+4*j),edge);
            bits|=vaddvq_u32(vandq_u32(mask,nibble))<<(4*j);
        }
        while(bits){pool[n++]=i+__builtin_ctz(bits);bits&=bits-1;}
    }
    GGML_ASSERT(n>=8);
    auto better=[&](int l,int r){
        if constexpr(EXTRA_BOUND)if(rounded[l]!=rounded[r])return rounded[l]>rounded[r];
        bool a=layer.age[l]>=cutoff,b=layer.age[r]>=cutoff;
        double x=double(prediction[l])+(a?.5:0.),y=double(prediction[r])+(b?.5:0.);
        return x!=y?x>y:a!=b?a:l<r;
    };
    if(n>8)std::nth_element(pool.begin(),pool.begin()+8,pool.begin()+n,better);
    std::array<int,8> result;std::copy_n(pool.begin(),8,result.begin());return result;
}
#endif
// The strongest nonresident candidates by forecast score, best first. Each
// receives the resident bonus but must still win selection.
struct exemptions {
    std::array<int,8> ids{};
    int count=0;
    bool contains(int e) const {
        for(int i=0;i<count;++i)if(ids[i]==e)return true;
        return false;
    }
};
static exemptions exempt_experts(const state &layer,const float *prediction,int cutoff) {
    exemptions result;
    const int wanted=layer.exempt_one?std::max(1,layer.exempt_count):0;
    if(!wanted)return result;
    for(int e=0;e<256;++e) {
        if(layer.age[e]>=cutoff)continue;
        int at=result.count;
        if(at==wanted && !(prediction[e]>prediction[result.ids[at-1]]))continue;
        if(at<wanted)++result.count;else at=wanted-1;
        while(at>0 && prediction[e]>prediction[result.ids[at-1]]){result.ids[at]=result.ids[at-1];--at;}
        result.ids[at]=e;
    }
    return result;
}
static int advance(state &layer,const float *prediction) {
        const int residents=resident_count(64);
        if (getenv("PHONE_FAST_FLASH_MASK")) {
            if (!layer.order_valid) {
                std::array<int,256> ids;
                std::iota(ids.begin(),ids.end(),0);
                std::partial_sort(ids.begin(),ids.begin()+residents,ids.end(),[&](int a,int b){return layer.age[a]>layer.age[b];});
                std::copy_n(ids.begin(),residents,layer.recent.begin());
                layer.order_valid=true;
            }
            const int cutoff=layer.age[layer.recent[residents-1]];
            const auto exempt=exempt_experts(layer,prediction,cutoff);
            std::array<int,8> winners{};
#if defined(__aarch64__)
            if(!layer.exempt_one && layer.residency_bias==0.5 && getenv("PHONE_BOUNDED_TOP8")){
                winners=threshold_top8<true>(layer,prediction,cutoff);
                static bool seen=false;if(!seen){seen=true;puts("two_bound_exact_top8=1");}
            }else if(!layer.exempt_one && layer.residency_bias==0.5 && getenv("PHONE_THRESHOLD_TOP8")){
                winners=threshold_top8(layer,prediction,cutoff);
                static bool seen=false;if(!seen){seen=true;puts("threshold_exact_top8=1");}
            }else if(!layer.exempt_one && layer.residency_bias==0.5 && !getenv("PHONE_DISABLE_WARM_TOP8")){
                winners=warm_top8(layer,prediction,cutoff);
            }else
#endif
            {
            std::array<double,256> biased;
            for(int e=0;e<256;++e)biased[e]=double(prediction[e])+((layer.age[e]>=cutoff || exempt.contains(e))?layer.residency_bias:0.0);
            auto better=[&](int a,int b) {
                if(biased[a]!=biased[b])return biased[a]>biased[b];
                bool ra=layer.age[a]>=cutoff,rb=layer.age[b]>=cutoff;
                return ra!=rb?ra:a<b;
            };
            winners={0,1,2,3,4,5,6,7};
            std::make_heap(winners.begin(),winners.end(),better);
            for(int e=8;e<256;++e)if(better(e,winners.front())){
                std::pop_heap(winners.begin(),winners.end(),better);
                winners.back()=e;
                std::push_heap(winners.begin(),winners.end(),better);
            }
            }
            std::sort(winners.begin(),winners.end(),[&](int a,int b){
                return prediction[a]!=prediction[b]?prediction[a]>prediction[b]:a<b;
            });
            std::array<int,adapter_expert_count> next{};
            std::copy(winners.begin(),winners.end(),next.begin());
            const int fresh=layer.position*8;
            for(int j=0;j<8;++j){layer.save_change(j,winners[j]);layer.age[winners[j]]=fresh+7-j;}
            int n=8;
            for(int i=0;i<residents && n<residents;++i){
                const int expert=layer.recent[i];
                if(layer.age[expert]<fresh)next[n++]=expert;
            }
            layer.recent=next;
            ++layer.position;
            if(layer.record_order){
                unsigned row=layer.position-layer.history_start;
                layer.recent_history.at(row)=next;layer.saved_order|=1u<<row;
            }
            if(layer.history_start>=0 && !layer.delta_history)layer.history.at(layer.position-layer.history_start)=layer.age;
            return layer.age[layer.recent[residents-1]];
        }
        std::array<int,256> order;
        std::iota(order.begin(),order.end(),0);
        auto by_age=[&](int l,int r){return layer.age[l]>layer.age[r];};
        std::nth_element(order.begin(),order.begin()+residents-1,order.end(),by_age);
        int cutoff=layer.age[order[residents-1]];
        const auto exempt=exempt_experts(layer,prediction,cutoff);
        auto biased=[&](int l,int r){
            bool hl=layer.age[l]>=cutoff,hr=layer.age[r]>=cutoff;
            double sl=double(prediction[l])+layer.residency_bias*(hl || exempt.contains(l)),sr=double(prediction[r])+layer.residency_bias*(hr || exempt.contains(r));
            return sl!=sr?sl>sr:hl!=hr?hl:l<r;
        };
        std::partial_sort(order.begin(),order.begin()+8,order.end(),biased);
        for(int i=0;i<8;++i) {
            int id=order[i],rank=0;
            for(int j=0;j<8;++j)rank+=prediction[id]>prediction[order[j]] ||
                (prediction[id]==prediction[order[j]] && id<order[j]);
            layer.save_change(i,id);layer.age[id]=8*layer.position+rank;
        }
        ++layer.position;
        if(layer.history_start>=0 && !layer.delta_history)layer.history.at(layer.position-layer.history_start)=layer.age;
        std::nth_element(order.begin(),order.begin()+residents-1,order.end(),by_age);
        cutoff=layer.age[order[residents-1]];
        return cutoff;
}

struct forecast_adapter {
    ggml_tensor *a=nullptr,*b=nullptr,*weight=nullptr;
    ggml_context *adapter_context=nullptr,*weight_context=nullptr;
    ggml_backend_buffer_t adapter_buffer=nullptr,weight_buffer=nullptr;
};
static std::array<forecast_adapter,40> forecast_tensors;
static void release_forecast_tensors() {
    for (auto &item : forecast_tensors) {
        if(item.adapter_buffer)ggml_backend_buffer_free(item.adapter_buffer);
        if(item.weight_buffer)ggml_backend_buffer_free(item.weight_buffer);
        if(item.adapter_context)ggml_free(item.adapter_context);
        if(item.weight_context)ggml_free(item.weight_context);
        item={};
    }
}
static forecast_adapter &adapter(int il) {
    auto &out=forecast_tensors.at(il);
    if(!out.a){
        auto *ctx=ggml_init({2*ggml_tensor_overhead()+256,nullptr,true});
        out.a=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2048,8);
        out.b=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,8,256);
        ggml_set_name(out.a,"flash_forecast_a");ggml_set_name(out.b,"flash_forecast_b");
        auto *dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        auto *buf=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_dev_buffer_type(dev));
        out.adapter_context=ctx;out.adapter_buffer=buf;
        GGML_ASSERT(buf);ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(out.a,layers()[il].a.data(),0,2048*8*sizeof(float));
        ggml_backend_tensor_set(out.b,layers()[il].b.data(),0,256*8*sizeof(float));
    }
    return out;
}
static ggml_tensor *forecast_weight(int il,ggml_tensor *gate) {
    auto &out=forecast_tensors.at(il);
    if(out.weight)return out.weight;
    auto &layer=layers().at(il);
    GGML_ASSERT(il>0 && gate->type==GGML_TYPE_F32 && gate->ne[0]==2048 && gate->ne[1]==256);
    std::vector<float> w(256*2048);
    ggml_backend_tensor_get(gate,w.data(),0,w.size()*sizeof(float));
    for(int e=0;e<256;++e) for(int r=0;r<8;++r) {
        const float b=layer.b[e*8+r];
        for(int i=0;i<2048;++i) w[e*2048+i]+=b*layer.a[r*2048+i];
    }
    ggml_context *wc=ggml_init({2*ggml_tensor_overhead(),nullptr,true});
    auto *tensor=ggml_new_tensor_2d(wc,GGML_TYPE_F32,2048,256);
    auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    auto buf=ggml_backend_alloc_ctx_tensors_from_buft(wc,ggml_backend_dev_buffer_type(dev));
    GGML_ASSERT(buf);
    ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tensor,w.data(),0,w.size()*sizeof(float));
    out.weight_context=wc;out.weight_buffer=buf;out.weight=tensor;
    return tensor;
}
static inline void mask_logits_row(float *dst, const float *act, const int *age, int cutoff) {
#if defined(__aarch64__)
    const int32x4_t vcut = vdupq_n_s32(cutoff);
    const float32x4_t vneginf = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    for (int e = 0; e < 256; e += 16) {
        vst1q_f32(dst + e +  0, vbslq_f32(vcgeq_s32(vld1q_s32(age + e +  0), vcut), vld1q_f32(act + e +  0), vneginf));
        vst1q_f32(dst + e +  4, vbslq_f32(vcgeq_s32(vld1q_s32(age + e +  4), vcut), vld1q_f32(act + e +  4), vneginf));
        vst1q_f32(dst + e +  8, vbslq_f32(vcgeq_s32(vld1q_s32(age + e +  8), vcut), vld1q_f32(act + e +  8), vneginf));
        vst1q_f32(dst + e + 12, vbslq_f32(vcgeq_s32(vld1q_s32(age + e + 12), vcut), vld1q_f32(act + e + 12), vneginf));
    }
#else
    for (int e = 0; e < 256; ++e) dst[e] = age[e] >= cutoff ? act[e] : -std::numeric_limits<float>::infinity();
#endif
}

#if defined(__aarch64__)
static inline void compute_four_predictions(const ggml_tensor *out, const state &layer, int first, float *pred_base) {
    const float *inputs[4], *forecast[4];
    for (int row = 0; row < 4; ++row) {
        auto data = [&](int idx) {
            const auto *src = out->src[idx];
            return reinterpret_cast<const float *>(static_cast<const char *>(src->data) + (first + row) * src->nb[1]);
        };
        inputs[row] = data(2);
        forecast[row] = data(1);
    }
    float32x4_t lo[4] = {}, hi[4] = {};
    for (int k = 0; k < 2048; ++k) {
        const float *w = layer.transposed_a.data() + k * 8;
        const auto lower = vld1q_f32(w), upper = vld1q_f32(w + 4);
        for (int row = 0; row < 4; ++row) {
            lo[row] = vfmaq_n_f32(lo[row], lower, inputs[row][k]);
            hi[row] = vfmaq_n_f32(hi[row], upper, inputs[row][k]);
        }
    }
    for (int row = 0; row < 4; ++row) {
        float hidden[8];
        vst1q_f32(hidden, lo[row]);
        vst1q_f32(hidden + 4, hi[row]);
        float *prediction = pred_base + size_t(first + row) * 256;
        for (int e = 0; e < 256; e += 4) {
            auto sum = vdupq_n_f32(0);
            for (int k = 0; k < 8; ++k) sum = vfmaq_n_f32(sum, vld1q_f32(layer.transposed_b.data() + 256 * k + e), hidden[k]);
            vst1q_f32(prediction + e, vaddq_f32(vld1q_f32(forecast[row] + e), sum));
        }
    }
}

static void route_four_rows(ggml_tensor *out,state &layer,int first){
    float pred4[4 * 256];
    compute_four_predictions(out, layer, first, pred4 - size_t(first) * 256);
    for(int row=0;row<4;++row){
        const auto *src0 = out->src[0];
        const float *act = reinterpret_cast<const float *>(static_cast<const char *>(src0->data) + (first + row) * src0->nb[1]);
        int cutoff = advance(layer, pred4 + row * 256);
        auto *dst = reinterpret_cast<float *>(static_cast<char *>(out->data) + (first + row) * out->nb[1]);
        mask_logits_row(dst, act, layer.age.data(), cutoff);
    }
}
#endif
static void route(ggml_tensor *out,int ith,int,void *opaque) {
    // The residency list advances in token order and has a single writer.
    if (ith != 0) return;
    auto &layer=*static_cast<state *>(opaque);
    int t=0;
#if defined(__aarch64__)
    if(out->ne[1]>8 && out->src[2] && !layer.transposed_a.empty()){
#ifdef __APPLE__
        const int n_four = int(out->ne[1]) / 4;
        if (n_four >= 8) {
            static thread_local std::vector<float> pred_scratch;
            const size_t needed = size_t(n_four * 4) * 256;
            if (pred_scratch.size() < needed) pred_scratch.resize(needed);
            struct pred_ctx { const ggml_tensor *out; const state *layer; float *pred; int n_four; int lanes; };
            const int lanes = std::min<int>(6, (n_four + 3) / 4);
            pred_ctx ctx{out, &layer, pred_scratch.data(), n_four, lanes};
            dispatch_apply_f(size_t(lanes), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, [](void *arg, size_t lane) {
                const auto &c = *static_cast<const pred_ctx *>(arg);
                const int b0 = (c.n_four * int(lane)) / c.lanes;
                const int b1 = (c.n_four * (int(lane) + 1)) / c.lanes;
                for (int b = b0; b < b1; ++b) {
                    compute_four_predictions(c.out, *c.layer, b * 4, c.pred);
                }
            });
            const auto *src0 = out->src[0];
            const int n_done = n_four * 4;
            for (int r = 0; r < n_done; ++r) {
                const float *act = reinterpret_cast<const float *>(static_cast<const char *>(src0->data) + r * src0->nb[1]);
                const int cutoff = advance(layer, pred_scratch.data() + size_t(r) * 256);
                float *dst = reinterpret_cast<float *>(static_cast<char *>(out->data) + r * out->nb[1]);
                mask_logits_row(dst, act, layer.age.data(), cutoff);
            }
            t = n_done;
        } else
#endif
        {
            for(;t+4<=out->ne[1];t+=4)route_four_rows(out,layer,t);
        }
    }
#endif
    for(;t<out->ne[1];++t) {
        auto row=[&](int i) {
            const auto *s=out->src[i];
            GGML_ASSERT(s->type==GGML_TYPE_F32 && s->nb[0]==sizeof(float));
            return reinterpret_cast<const float *>(static_cast<const char *>(s->data)+t*s->nb[1]);
        };
        const float *actual=row(0);
        if (!out->src[1] && !out->src[2]) {
            int cutoff = advance(layer, actual);
            float *dest = reinterpret_cast<float *>(static_cast<char *>(out->data) + t * out->nb[1]);
            mask_logits_row(dest, actual, layer.age.data(), cutoff);
            continue;
        }
        std::array<float,256> prediction;
        std::copy_n(out->src[1]?row(1):actual,256,prediction.begin());
        if(out->src[2]) {
            const auto *input=row(2);
#if defined(__aarch64__)
            if(!layer.transposed_a.empty()){
                float32x4_t lo=vdupq_n_f32(0),hi=vdupq_n_f32(0);
                for(int k=0;k<2048;++k){
                    const float *weights=layer.transposed_a.data()+k*8;
                    lo=vfmaq_n_f32(lo,vld1q_f32(weights),input[k]);
                    hi=vfmaq_n_f32(hi,vld1q_f32(weights+4),input[k]);
                }
                float hidden[8];vst1q_f32(hidden,lo);vst1q_f32(hidden+4,hi);
                for(int e=0;e<256;e+=4){
                    auto sum=vdupq_n_f32(0);
                    for(int k=0;k<8;++k)sum=vfmaq_n_f32(sum,vld1q_f32(layer.transposed_b.data()+256*k+e),hidden[k]);
                    vst1q_f32(prediction.data()+e,vaddq_f32(vld1q_f32(prediction.data()+e),sum));
                }
            }else
#endif
            {
#if !defined(__aarch64__)
            if(!layer.transposed_a.empty()){
                // Independent ranks vectorize without reassociating the 2048 input terms.
                std::array<float,8> hidden{};
                for(int k=0;k<2048;++k)
                    for(int r=0;r<8;++r)
                        hidden[r]+=input[k]*layer.transposed_a[k*8+r];
                std::array<float,256> delta{};
                for(int r=0;r<8;++r)
                    for(int e=0;e<256;++e)
                        delta[e]+=hidden[r]*layer.transposed_b[r*256+e];
                for(int e=0;e<256;++e)prediction[e]+=delta[e];
            }else
#endif
            {
            std::array<float,8> hidden;
            for(int r=0;r<8;++r)hidden[r]=std::inner_product(input,input+2048,layer.a.data()+2048*r,0.f);
            for(int e=0;e<256;++e)prediction[e]+=std::inner_product(hidden.begin(),hidden.end(),layer.b.data()+8*e,0.f);
            }
            }
        }
        int cutoff=advance(layer,prediction.data());
        float *dest=reinterpret_cast<float *>(static_cast<char *>(out->data)+t*out->nb[1]);
        mask_logits_row(dest, actual, layer.age.data(), cutoff);
    }
}

static ggml_tensor *masked(ggml_context *ctx,int il,ggml_tensor *actual,ggml_tensor *forecast,ggml_tensor *early) {
    GGML_ASSERT(actual->ne[0]==256 && (!il || (forecast && early && early->ne[1]==actual->ne[1])));
    ggml_tensor *args[]={actual,forecast,early};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,256,actual->ne[1],1,1,args,il?3:1,route,1,&layers().at(il));
}
}
