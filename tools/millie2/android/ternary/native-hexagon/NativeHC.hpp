#pragma once
#include "Runtime.hpp"

namespace millie_htp {
struct NativeHCOutputView {float*values;float*factors;size_t rows;};
template<class Input> inline std::pair<Vec,Vec> native_hc(Runtime &runtime, const Input &input, const std::string &prefix, bool injection, const std::vector<std::string> &post_names = {}, std::vector<Vec> *post_outputs = nullptr, bool post_shared = false, bool post_admission = false, RoutedHC *routed = nullptr, CachedHCGraph **deferred = nullptr, NativeHCOutputView *result_view = nullptr) {
    PhaseTimer timer(runtime.phases, "native_hc_inclusive");
    if (input.empty() || input.size() % 10240) throw std::runtime_error("Native HC input extent");
    size_t n = input.size() / 10240;
    if(result_view&&(n<512||result_view->rows!=n||!result_view->values||bool(result_view->factors)!=injection||!post_names.empty()||routed||deferred))throw std::runtime_error("Direct HC output view extent/mode");
    if(!post_names.empty()&&!post_outputs)throw std::runtime_error("HC projections require an output destination");
    if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_UNPAD")?nullptr:MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PAD_SMALL")){size_t padded=std::stoul(v);if(padded<8||padded>32)throw std::runtime_error("Invalid small HC padding");if(n<padded){Vec x(padded*10240);std::copy(input.begin(),input.end(),x.begin());auto result=native_hc(runtime,x,prefix,injection,post_names,post_outputs,post_shared,post_admission,routed);result.first.resize(n*2560);if(injection)result.second.resize(n*4);if(post_outputs){if(post_shared){(*post_outputs)[0].resize(n*512);(*post_outputs)[1].resize(n*2560);(*post_outputs)[2].resize(n);}else for(size_t i=0;i<post_names.size();++i)(*post_outputs)[i].resize(n*runtime.manifest.at("tensors").at(post_names[i]).at("logical_shape").at(0).get<size_t>());}return result;}}

    if(deferred&&(n>5||routed||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_UNPAD")||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CACHE_HC_GRAPHS")))throw std::runtime_error("Deferred HC requires cached unpadded graph with at most five rows");
    const bool native_norm = MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_NATIVE_NORM") != nullptr;
    const bool direct_norm = !native_norm && MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DIRECT_HC_NORM");
    Vec normalized;
    if (!native_norm && !direct_norm) normalized = runtime.norm(input, prefix + ".hc_norm.weight", 2560);
    auto &down = runtime.dense_weight(prefix + ".input_mix_weight_down.weight", n > 1 || MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_UNPAD"));
    auto &up = runtime.dense_weight(prefix + ".input_mix_weight_up.weight", n > 1 || MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_UNPAD"));
    DenseWeight *inject_weight = injection ? &runtime.dense_weight(prefix + ".block_inject_weight.weight", n > 1 || MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_UNPAD")) : nullptr;
    if (down.rows != 320 || down.cols != 10240 || up.rows != 10240 || up.cols != 320 ||
        (injection && (inject_weight->rows != 4 || inject_weight->cols != 10240)))
        throw std::runtime_error("Native HC weight extent");

    std::vector<DenseWeight*> post_weights;std::vector<size_t> post_rows;size_t post_n=n;
    if(!post_names.empty()) {
        if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_SLABS"))throw std::runtime_error("HC projections require non-evicting dense slabs");
        for(auto&name:post_names){size_t rows=n;bool unpadded=(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX")&&runtime.manifest.at("tensors").at(name).at("kind")=="q4")||(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_UNPAD_RAW")&&runtime.manifest.at("tensors").at(name).at("kind")=="raw");
            if(!unpadded)if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PAD_SMALL")){size_t pad=std::stoul(v);if(pad<8||pad>32)throw std::runtime_error("HC projection padding");rows=std::max(n,pad);}
            auto&w=runtime.dense_weight(name,rows>1||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX"));if(w.cols!=2560)throw std::runtime_error("HC projection input shape");post_weights.push_back(&w);post_rows.push_back(rows);post_n=std::max(post_n,rows);
        }
    }
    DenseWeight*shared_down=nullptr;
    if(post_shared){
        if(post_names.size()!=4||!injection||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX")||post_weights[1]->rows!=640||post_weights[2]->rows!=640||post_weights[3]->rows!=1)throw std::runtime_error("HC shared projection shape");
        auto name=post_names[1];auto at=name.rfind(".gate_proj.weight");if(at==std::string::npos)throw std::runtime_error("HC shared projection name");name.replace(at,std::string::npos,".down_proj.weight");shared_down=&runtime.dense_weight(name,true);
        if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_JOINT_INDIVIDUAL_PADDING")){post_rows[1]=post_rows[2]=post_rows[3];post_n=std::max(post_n,post_rows[3]);}
    }
    DenseWeight *adapter_a=nullptr,*adapter_b=nullptr;
    if(post_admission){
        if(post_shared||injection||post_names.size()!=1||post_weights[0]->rows!=512)throw std::runtime_error("HC admission adapter graph shape");
        auto base=post_names[0];auto at=base.rfind(".gate.weight");if(at==std::string::npos)throw std::runtime_error("HC admission adapter name");base.resize(at);
        adapter_a=&runtime.adapter_weight(base+".skip_router_lora_A.weight");adapter_b=&runtime.adapter_weight(base+".skip_router_lora_B.weight");
        if(adapter_a->cols!=2560||adapter_a->rows!=8||adapter_b->cols!=8||adapter_b->rows!=512)throw std::runtime_error("HC admission adapter dimensions");
    }
    if(routed&&(n!=1||!post_shared||!routed->up||!routed->down||routed->candidates.size()<10||routed->candidates.size()>512))throw std::runtime_error("HC routed scalar extent");
    const bool cached = MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CACHE_HC_GRAPHS") && n <= 5;
    if(cached && !MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_SLABS")) throw std::runtime_error("HC graph cache requires non-evicting dense slabs");
    std::string key = prefix + "#" + std::to_string(n) + "#" + std::to_string(injection);for(auto&name:post_names)key+="#"+name;if(post_shared)key+="#shared";if(post_admission)key+="#admission-f32";if(routed)key+="#routed:"+std::to_string(reinterpret_cast<uintptr_t>(routed->up))+":"+std::to_string(routed->candidates.size());if(routed&&routed->early)key+="#early";if(deferred)key+="#deferred";
    for(auto*w:post_weights)if(w->tensor->type==GGML_TYPE_I32){key+="#compact128";break;}
    if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_DUAL"))key+="#dual";
    std::unique_ptr<CachedHCGraph> transient;
    CachedHCGraph *entry = nullptr;
    if(cached) {
        auto &slot = runtime.hc_graphs[key];if(!slot)slot=std::make_unique<CachedHCGraph>();entry=slot.get();
    } else {transient=std::make_unique<CachedHCGraph>();entry=transient.get();}
    if(!entry->graph) {
    auto graph_start = Clock::now();
    auto *ctx = entry->storage.ctx;
    auto rounded = [&](ggml_tensor *tensor) {
        return ggml_cast(ctx, ggml_cast(ctx, tensor, GGML_TYPE_BF16), GGML_TYPE_F32);
    };
    auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 10240, n);
    ggml_set_input(x);
    auto *uploaded_x = x;
    ggml_tensor *norm_weights = nullptr;
    Vec shifted_weights;
    if (native_norm) {
        const auto &weights = runtime.weight(prefix + ".hc_norm.weight");
        if (weights.size() != 10240) throw std::runtime_error("HC native norm weight extent");
        shifted_weights = weights;
        for (auto &value : shifted_weights) value += 1.f;
        norm_weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 10240, 1);
        ggml_set_input(norm_weights);
        auto *streams = ggml_reshape_2d(ctx, x, 2560, n * 4);
        auto *norm = ggml_reshape_2d(ctx, ggml_rms_norm(ctx, streams, 1e-6f), 10240, n);
        x = rounded(ggml_mul(ctx, norm, norm_weights));
    }
    auto *d = ggml_mul_mat(ctx, down.tensor, x);
    if (MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_FUSED_ACTIVATION")) {
        using Factory = ggml_tensor *(*)(ggml_context *, ggml_tensor *);
        static void *library = dlopen("libggml-hexagon.so", RTLD_NOW | RTLD_LOCAL);
        static auto factory = library ? reinterpret_cast<Factory>(dlsym(library, "ggml_backend_hexagon_millie_hc_activation")) : nullptr;
        if (!factory) throw std::runtime_error("Custom HC activation factory unavailable");
        d = factory(ctx, d);
    } else {
        d = rounded(d);
        d = rounded(ggml_scale(ctx, d, 0.25f));
        d = rounded(ggml_mul(ctx, d, rounded(ggml_sigmoid(ctx, d))));
    }
    auto *raw_mix = ggml_mul_mat(ctx, up.tensor, d);
    ggml_tensor *output = nullptr;
    if (MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_MIX_KERNEL")) {
        using Factory = ggml_tensor *(*)(ggml_context *, ggml_tensor *, ggml_tensor *);
        static void *library = dlopen("libggml-hexagon.so", RTLD_NOW | RTLD_LOCAL);
        static auto factory = library ? reinterpret_cast<Factory>(dlsym(library, "ggml_backend_hexagon_millie_hc_mix")) : nullptr;
        if (!factory) throw std::runtime_error("Custom HC mix kernel factory unavailable");
        output = factory(ctx, raw_mix, x);
    } else {
        auto *mix = rounded(raw_mix);
        auto *products = rounded(ggml_mul(ctx, rounded(ggml_sigmoid(ctx, mix)), x));
        ggml_tensor *sum = nullptr;
        for (size_t stream = 0; stream < 4; stream++) {
            auto *part = ggml_cont(ctx, ggml_view_2d(ctx, products, 2560, n, 10240 * sizeof(float), stream * 2560 * sizeof(float)));
            sum = sum ? ggml_add(ctx, sum, part) : part;
        }
        output = ggml_cast(ctx, ggml_scale(ctx, sum, 0.25f), GGML_TYPE_BF16);
    }
    ggml_set_output(output);
    ggml_tensor *inject = nullptr;
    if (injection) {
        auto *projection = ggml_mul_mat(ctx, inject_weight->tensor, x);
        if((n==1 || (n>=2 && n<=5 && MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_HC_INJECTION_BATCH4"))) && projection->ne[0]==32 && MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_HC_INJECTION")) {
            using Factory=ggml_tensor*(*)(ggml_context*,ggml_tensor*);
            static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
            static auto factory=lib?reinterpret_cast<Factory>(dlsym(lib,"ggml_backend_hexagon_millie_hc_injection")):nullptr;
            if(!factory)throw std::runtime_error("HC injection factory unavailable");
            inject=factory(ctx,projection);
        } else {
        auto *projected = rounded(projection);
        auto *first = ggml_cont(ctx, ggml_view_2d(ctx, projected, 4, n, inject_weight->padded * sizeof(float), 0));
        inject = rounded(ggml_scale(ctx, first, 0.25f));
        inject = ggml_cast(ctx, ggml_scale(ctx, rounded(ggml_sigmoid(ctx, inject)), 2.0f), GGML_TYPE_BF16);
        }
        ggml_set_output(inject);
    }
    std::vector<ggml_tensor*> post_raw,post_tensors;
    if(!post_weights.empty()) {
        auto *project_input=ggml_cast(ctx,output,GGML_TYPE_F32);
        auto *padded_input=post_n>n?ggml_pad(ctx,project_input,0,post_n-n,0,0):project_input;
        for(size_t i=0;i<post_weights.size();++i){
            if(n==1&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_DUAL")&&i+1<post_weights.size()&&post_weights[i]->tensor->type==GGML_TYPE_I32&&post_weights[i+1]->tensor->type==GGML_TYPE_I32){auto pair=runtime.compact_dual_product(ctx,post_weights[i]->tensor,post_weights[i+1]->tensor,project_input);post_raw.push_back(pair.first);post_raw.push_back(pair.second);i++;}
            else post_raw.push_back(runtime.dense_product(ctx,post_weights[i]->tensor,post_rows[i]>n?padded_input:project_input));
        }
        auto append=[&](ggml_tensor*raw,DenseWeight*w){auto*cropped=(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_SKIP_IDENTITY_COPY")&&raw->ne[0]==int64_t(w->rows)&&raw->ne[1]==int64_t(n)&&ggml_is_contiguous(raw))?raw:ggml_cont(ctx,ggml_view_2d(ctx,raw,w->rows,n,w->padded*sizeof(float),0));auto*y=ggml_cast(ctx,cropped,GGML_TYPE_BF16);ggml_set_output(y);post_tensors.push_back(y);};
        if(post_shared){
            using Factory=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto activation=lib?reinterpret_cast<Factory>(dlsym(lib,"ggml_backend_hexagon_millie_shared_activation")):nullptr;if(!activation)throw std::runtime_error("HC shared activation factory unavailable");
            auto*act=activation(ctx,post_raw[1],post_raw[2]);if(act->ne[1]!=int64_t(n))act=ggml_cont(ctx,ggml_view_2d(ctx,act,640,n,640*sizeof(float),0));auto*shared=ggml_mul_mat(ctx,shared_down->tensor,act);
            append(post_raw[0],post_weights[0]);append(shared,shared_down);append(post_raw[3],post_weights[3]);
        }else for(size_t i=0;i<post_weights.size();++i)append(post_raw[i],post_weights[i]);
    }
    if(post_admission){
        auto*hidden=ggml_mul_mat(ctx,adapter_a->tensor,ggml_cast(ctx,output,GGML_TYPE_F32));
        auto*correction=ggml_mul_mat(ctx,adapter_b->tensor,hidden);
        post_tensors[0]=ggml_add(ctx,ggml_cast(ctx,post_tensors[0],GGML_TYPE_F32),correction);ggml_set_output(post_tensors[0]);
    }
    ggml_tensor *route_candidates=nullptr,*route_ids=nullptr,*routed_output=nullptr;
    if(routed){
        route_candidates=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,routed->candidates.size(),1);ggml_set_input(route_candidates);
        using Factory=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*);
        static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
        static auto topk=lib?reinterpret_cast<Factory>(dlsym(lib,"ggml_backend_hexagon_millie_resident_topk")):nullptr;
        static auto activation=lib?reinterpret_cast<Factory>(dlsym(lib,"ggml_backend_hexagon_millie_expert_activation")):nullptr;
        if(!topk||!activation)throw std::runtime_error("HC routed factories unavailable");
        if(routed->early){if(routed->selected.size()!=10)throw std::runtime_error("Early HC active extent");route_ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,10,1);ggml_set_input(route_ids);}
        else route_ids=topk(ctx,ggml_cast(ctx,post_tensors[0],GGML_TYPE_F32),route_candidates);
        ggml_set_output(route_ids);
        auto*expert_input=ggml_cast(ctx,ggml_cast(ctx,ggml_cast(ctx,output,GGML_TYPE_F32),GGML_TYPE_F16),GGML_TYPE_F32);
        expert_input=ggml_reshape_3d(ctx,expert_input,2560,1,1);
        auto*expert_up=ggml_mul_mat_id(ctx,routed->up,expert_input,route_ids);
        auto*activated=activation(ctx,expert_up,runtime.expert_table());
        routed_output=ggml_mul_mat_id(ctx,routed->down,activated,route_ids);ggml_set_output(routed_output);
    }
    auto *graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, output);
    if (inject) ggml_build_forward_expand(graph, inject);
    // Keep independent projections adjacent so the backend can group them.
    for(auto*t:post_raw)ggml_build_forward_expand(graph,t);
    for(auto*t:post_tensors)ggml_build_forward_expand(graph,t);
    if(routed_output)ggml_build_forward_expand(graph,routed_output);
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        auto *node = ggml_graph_node(graph, i);
        if (!ggml_backend_dev_supports_op(ggml_backend_get_device(runtime.ops.backend), node))
            throw std::runtime_error(std::string("Native HC unsupported operation: ")+prefix+" "+ggml_op_name(node->op)+" src0="+(node->src[0]?std::string(ggml_type_name(node->src[0]->type))+":"+std::to_string(node->src[0]->ne[0])+"x"+std::to_string(node->src[0]->ne[1]):"none")+" src1="+(node->src[1]?std::string(ggml_type_name(node->src[1]->type))+":"+std::to_string(node->src[1]->ne[0])+"x"+std::to_string(node->src[1]->ne[1]):"none"));
    }
    runtime.phases["native_hc_graph_build"] += seconds(graph_start);
    if(cached) {
        constexpr size_t capacity=16*1024*1024;
        auto type=ggml_backend_get_default_buffer_type(runtime.ops.backend);
        if(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,type)>capacity)throw std::runtime_error("HC cached graph exceeds shared buffer");
        auto&buffer=(deferred&&!injection)?runtime.hc_admission_buffer:runtime.hc_graph_buffer;
        if(!buffer){buffer=ggml_backend_alloc_buffer(runtime.ops.backend,capacity);if(!buffer)throw std::runtime_error("HC cached buffer allocation");}
        auto allocator=ggml_tallocr_new(buffer);
        for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t)) {
            if(t->view_src)ggml_backend_view_init(t);
            else if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("HC cached tensor allocation");
        }
        using MarkStatic=void(*)(ggml_cgraph*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<MarkStatic>(dlsym(lib,"ggml_backend_hexagon_millie_static_graph")):nullptr;
        if(!mark)throw std::runtime_error("HC static graph factory unavailable");mark(graph);
        // Only ordinary four/five-row HC graphs have immutable tensor addresses.
        // Recurrent graphs with pointer-based snapshot restore are never registered.
        if(((n==4||n==5)|| (n<=3&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREPARED_HC_ALL_SMALL")))&&!routed&&!deferred&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREPARED_SMALL_HC")){
            auto prepare=reinterpret_cast<MarkStatic>(dlsym(lib,"ggml_backend_hexagon_millie_prepare_static_graph"));
            if(!prepare)throw std::runtime_error("Selective HC preparation unavailable");prepare(graph);
        }
    } else runtime.allocate_hc_graph(graph);
    entry->graph=graph;entry->input=uploaded_x;entry->norm_weights=norm_weights;entry->shifted_weights=std::move(shifted_weights);entry->output=output;entry->inject=inject;entry->projections=std::move(post_tensors);entry->route_candidates=route_candidates;entry->route_ids=route_ids;entry->routed_output=routed_output;
    }
    auto *uploaded_x=entry->input,*norm_weights=entry->norm_weights,*output=entry->output,*inject=entry->inject;
    auto *graph=entry->graph;const auto &shifted_weights=entry->shifted_weights;
    if (direct_norm) {
        if (uploaded_x->type != GGML_TYPE_F32 || !ggml_is_contiguous(uploaded_x) ||
            !uploaded_x->data || ggml_nbytes(uploaded_x) != input.size() * sizeof(float))
            throw std::runtime_error("Direct HC normalization input layout");
        // Activation set_tensor is a plain memcpy for this non-tiled F32 input.
        // Produce the same normalized values directly in the shared buffer.
        runtime.norm(input, prefix + ".hc_norm.weight", 2560, true,
                     static_cast<float *>(uploaded_x->data));
    }
    auto start = Clock::now();
    if (!direct_norm) ggml_backend_tensor_set(uploaded_x, native_norm ? input.data() : normalized.data(), 0, input.size() * sizeof(float));
    if (norm_weights) ggml_backend_tensor_set(norm_weights, shifted_weights.data(), 0, shifted_weights.size() * sizeof(float));
    if(routed)ggml_backend_tensor_set(entry->route_candidates,routed->candidates.data(),0,routed->candidates.size()*4);
    if(routed&&routed->early)ggml_backend_tensor_set(entry->route_ids,routed->selected.data(),0,10*4);
    if(deferred){*deferred=entry;return {}; }
    if (ggml_backend_graph_compute(runtime.ops.backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("Native HC execution");
    ggml_backend_synchronize(runtime.ops.backend);
    if(routed){
        auto*ids=static_cast<const int32_t*>(entry->route_ids->data);routed->selected.assign(ids,ids+10);
        routed->values=static_cast<const float*>(entry->routed_output->data);
        if(ggml_nbytes(entry->routed_output)!=10*2560*4||!native_all_finite(routed->values,10*2560))throw std::runtime_error("HC routed output extent/finite");
    }
    runtime.phases["native_hc_compute_upload"] += seconds(start);
    auto expand = [&](ggml_tensor *tensor, size_t count, float*destination=nullptr) {
        if(tensor->type==GGML_TYPE_F32){if(!ggml_is_contiguous(tensor)||ggml_nbytes(tensor)!=count*4)throw std::runtime_error("HC FP32 output extent");auto*source=static_cast<const float*>(tensor->data);if(!native_all_finite(source,count))throw std::runtime_error("Nonfinite HC FP32 output");if(destination){memcpy(destination,source,count*4);return Vec{};}return Vec(source,source+count);}
        if (!ggml_is_contiguous(tensor) || tensor->type != GGML_TYPE_BF16 || ggml_nbytes(tensor) != count * 2)
            throw std::runtime_error("Native HC output extent");
        auto *source = static_cast<const uint16_t *>(tensor->data);
        Vec values;if(!destination){values.resize(count);destination=values.data();}
        if(((n==4||n==5)|| (n<=3&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_ALL_SMALL_EXPAND")))&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_SMALL_HC_SERIAL_EXPAND")){
            // Small B4/B5 outputs: avoid waking the CPU pool for pure bit expansion.
            size_t i=0;
            for(;i+8<=count;i+=8){auto bits=vld1q_u16(source+i);vst1q_f32(destination+i,vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits),16)));vst1q_f32(destination+i+4,vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bits),16)));}
            for(;i<count;i++){uint32_t bits=uint32_t(source[i])<<16;memcpy(destination+i,&bits,4);}
            return values;
        }
        runtime.pool.run((count + 4095) / 4096, [&](size_t block) {
            for (size_t i = block * 4096; i < std::min(count, (block + 1) * 4096); i++) {
                uint32_t bits = uint32_t(source[i]) << 16;
                memcpy(destination + i, &bits, sizeof(bits));
            }
        });
        return values;
    };
    auto expand_start = Clock::now();
    Vec result = expand(output, n * 2560,result_view?result_view->values:nullptr), factors;
    if (inject) factors = expand(inject, n * 4,result_view?result_view->factors:nullptr);
    if(post_outputs){if(post_shared){post_outputs->resize(3);(*post_outputs)[0]=expand(entry->projections.at(0),n*post_weights[0]->rows);(*post_outputs)[1]=expand(entry->projections.at(1),n*2560);(*post_outputs)[2]=expand(entry->projections.at(2),n);}else{post_outputs->resize(post_weights.size());for(size_t i=0;i<post_weights.size();++i)(*post_outputs)[i]=expand(entry->projections.at(i),n*post_weights[i]->rows);}}
    runtime.phases["native_hc_output_expand"] += seconds(expand_start);
    runtime.matrix_seconds += seconds(start);
    runtime.linear_calls += (injection ? 3 : 2) + post_weights.size();
    return {std::move(result), std::move(factors)};
}
inline std::pair<Vec,Vec> read_deferred_hc(Runtime&runtime,CachedHCGraph*entry,std::vector<Vec>&projections){
    auto expand=[&](ggml_tensor*t){
        if(!t||!ggml_is_contiguous(t))throw std::runtime_error("Deferred HC output layout");
        size_t count=ggml_nelements(t);Vec out(count);
        if(t->type==GGML_TYPE_F32){auto*src=static_cast<const float*>(t->data);if(!native_all_finite(src,count))throw std::runtime_error("Deferred HC nonfinite output");std::copy_n(src,count,out.data());}
        else if(t->type==GGML_TYPE_BF16){auto*src=static_cast<const uint16_t*>(t->data);runtime.pool.run((count+4095)/4096,[&](size_t block){for(size_t i=block*4096;i<std::min(count,(block+1)*4096);i++){uint32_t bits=uint32_t(src[i])<<16;memcpy(out.data()+i,&bits,4);}});}
        else throw std::runtime_error("Deferred HC output type");
        return out;
    };
    projections.clear();for(auto*t:entry->projections)projections.push_back(expand(t));
    return {expand(entry->output),entry->inject?expand(entry->inject):Vec{}};
}
inline void compute_hc_pair(Runtime&runtime,const std::string&key,CachedHCGraph*admission,CachedHCGraph*current){
    auto&slot=runtime.hc_pair_graphs[key];if(!slot)slot=std::make_unique<CachedHCGraph>();
    if(!slot->graph){
        slot->graph=ggml_new_graph_custom(slot->storage.ctx,256,false);
        for(auto*entry:{admission,current})for(int i=0;i<ggml_graph_n_nodes(entry->graph);i++)ggml_build_forward_expand(slot->graph,ggml_graph_node(entry->graph,i));
        using Mark=void(*)(ggml_cgraph*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<Mark>(dlsym(lib,"ggml_backend_hexagon_millie_static_graph")):nullptr;
        if(!mark)throw std::runtime_error("Paired HC static graph factory");mark(slot->graph);
    }
    PhaseTimer timer(runtime.phases,"native_hc_pair_compute");
    if(ggml_backend_graph_compute(runtime.ops.backend,slot->graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Paired HC execution");ggml_backend_synchronize(runtime.ops.backend);
}

}
