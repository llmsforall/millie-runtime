#pragma once
#include "Runtime.hpp"
#include "KVSelectedUnion.hpp"
#include "KVAttentionOrder.hpp"
#include "KVSerialRows.hpp"
namespace millie_htp {
class ResidentAttention {
    const size_t capacity; const size_t max_tokens;
    // Shared scratch is valid only when every call supplies all selected rows.
    // It never owns canonical KV and needs no per-layer verification rollback.
    const bool explicit_rows_only;
    struct Graph {
        Context storage{65536};
        ggml_tensor *q=nullptr, *mask=nullptr, *out=nullptr;
        ggml_cgraph *graph=nullptr;
        size_t tokens=0, length=0;
    };
    Context kv_storage{4096};
    ggml_tensor *keys=nullptr, *values=nullptr;
    std::unique_ptr<Graph> cached,cached_rotated;
    size_t loaded=0, initialized=0;
    std::vector<uint32_t> uploaded_rows;
    void invalidate_uploaded_rows(size_t past){for(auto&id:uploaded_rows)if(id>=past)id=UINT32_MAX;}
    std::vector<uint32_t> slot_by_row;
    ggml_backend_buffer_t graph_buffer=nullptr;
    const size_t graph_capacity;
public:
    explicit ResidentAttention(ggml_backend_t backend,size_t maximum_tokens=5,bool require_explicit_rows=false,size_t key_capacity=0):capacity(key_capacity?key_capacity:getenv("MILLIE_HEXAGON_BOUNDED_KV")?(maximum_tokens==5?12288:((maximum_tokens*2051+63)/64)*64):8192),max_tokens(maximum_tokens),explicit_rows_only(require_explicit_rows),graph_capacity(maximum_tokens==5?512*1024:std::max(size_t(8*1024*1024),((maximum_tokens*capacity*2+maximum_tokens*6144*8+1024*1024+1024*1024-1)/(1024*1024))*(1024*1024))) {
        if(max_tokens!=5&&max_tokens!=8&&max_tokens!=16&&max_tokens!=32&&max_tokens!=64&&max_tokens!=128)throw std::runtime_error("Resident attention batch5/8/16/32/64/128");
        if(key_capacity&&(!require_explicit_rows||!getenv("MILLIE_HEXAGON_BOUNDED_KV")||key_capacity%64||key_capacity>((maximum_tokens*2051+63)/64)*64))throw std::runtime_error("Resident attention explicit key capacity");
        keys=ggml_new_tensor_4d(kv_storage.ctx,GGML_TYPE_F16,256,capacity,2,1);
        values=ggml_new_tensor_4d(kv_storage.ctx,GGML_TYPE_F16,256,capacity,2,1);
        kv_storage.allocate(backend);
        graph_buffer=ggml_backend_alloc_buffer(backend,graph_capacity);
        if(!graph_buffer)throw std::runtime_error("Resident attention scratch allocation");
    }
    ~ResidentAttention(){cached.reset();cached_rotated.reset();if(graph_buffer)ggml_backend_buffer_free(graph_buffer);}
    size_t maximum_query_rows()const{return max_tokens;}
    size_t maximum_key_rows()const{return capacity;}
    void discard_after(size_t past){invalidate_uploaded_rows(past);loaded=std::min(loaded,past);}
    void rewind(size_t past){
        if(past>loaded)throw std::runtime_error("Resident KV rollback extends history");
        invalidate_uploaded_rows(past);loaded=past;
    }
    static std::vector<uint32_t> selected_union(const std::vector<uint32_t>&selected,size_t past,size_t tokens){
        return kv_selected_union(selected,past,tokens);
    }
    void run(Runtime&runtime,const Vec&query,const Vec&key_history,const Vec&value_history,
             const std::vector<uint32_t>&selected,size_t past,size_t tokens,Vec&output,bool rotate_output=false){
        if(tokens>1&&tokens<=4&&getenv("MILLIE_Q3_SERIAL_ATTENTION")){
            if(query.size()!=tokens*6144||key_history.size()!=(past+tokens)*512||value_history.size()!=key_history.size()||(!selected.empty()&&selected.size()!=tokens*2051))throw std::runtime_error("Serial attention batch extent");
            output.resize(tokens*6144);
            for(size_t t=0;t<tokens;t++){
                Vec q(query.begin()+t*6144,query.begin()+(t+1)*6144),k(key_history.begin(),key_history.begin()+(past+t+1)*512),v(value_history.begin(),value_history.begin()+(past+t+1)*512),row;
                std::vector<uint32_t>ids;if(!selected.empty())ids.assign(selected.begin()+t*2051,selected.begin()+(t+1)*2051);
                run(runtime,q,k,v,ids,past+t,1,row,rotate_output);
                if(row.size()!=6144)throw std::runtime_error("Serial attention row output extent");std::copy(row.begin(),row.end(),output.begin()+t*6144);
            }
            return;
        }
        if(!getenv("MILLIE_HEXAGON_BOUNDED_KV")||past+tokens<=2048){run_rows(runtime,query,key_history,value_history,selected,past,tokens,output,{},nullptr,nullptr,rotate_output);return;}
        auto ids=selected_union(selected,past,tokens);Vec k(ids.size()*512),v(k.size());
        for(size_t i=0;i<ids.size();i++){
            if(size_t(ids[i]+1)*512>key_history.size()||key_history.size()!=value_history.size())throw std::runtime_error("Bounded KV source extent");
            std::copy_n(key_history.data()+size_t(ids[i])*512,512,k.data()+i*512);std::copy_n(value_history.data()+size_t(ids[i])*512,512,v.data()+i*512);
        }
        run_rows(runtime,query,k,v,selected,past,tokens,output,ids,nullptr,nullptr,rotate_output);
    }
    void run_rows(Runtime&runtime,const Vec&query,const Vec&key_history,const Vec&value_history,
             const std::vector<uint32_t>&selected,size_t past,size_t tokens,Vec&output,const std::vector<uint32_t>&row_ids={},const std::vector<_Float16>*packed_rows=nullptr,const std::vector<const _Float16*>*row_views=nullptr,bool rotate_output=false) {
        if(explicit_rows_only&&row_ids.empty())throw std::runtime_error("Shared attention requires a complete explicit row set");
        size_t total=past+tokens, quantum=getenv("MILLIE_HEXAGON_RESIDENT_KV_BUCKET")?std::stoul(getenv("MILLIE_HEXAGON_RESIDENT_KV_BUCKET")):1;
        if(quantum!=1&&quantum!=64&&quantum!=128)throw std::runtime_error("Resident attention bucket must be1,64,or128");
        size_t rows=row_ids.empty()?total:row_ids.size();
        size_t length=(rows+quantum-1)/quantum*quantum;
        if(!tokens||tokens>max_tokens||length>capacity||query.size()!=tokens*6144||
           (row_views?row_views->size()!=rows:packed_rows?packed_rows->size()!=rows*1024:(key_history.size()!=rows*512||value_history.size()!=rows*512)))
            throw std::runtime_error("Resident attention input extent");
        if(tokens>1&&tokens<=4&&!row_ids.empty()&&getenv("MILLIE_Q3_SERIAL_ATTENTION")){
            PhaseTimer timer(runtime.phases,"resident_kv_serial_rows");
            auto plan=kv_serial_rows(selected,row_ids,past,tokens);output.resize(tokens*6144);
            for(size_t t=0;t<tokens;t++){
                const auto&part=plan[t];Vec q(query.begin()+t*6144,query.begin()+(t+1)*6144),k,v,row;
                std::vector<const _Float16*>views;
                if(packed_rows||row_views){
                    views.reserve(part.rows.size());
                    for(size_t slot:part.source_slots)views.push_back(row_views?(*row_views)[slot]:packed_rows->data()+slot*1024);
                }else{
                    k.resize(part.rows.size()*512);v.resize(k.size());
                    for(size_t i=0;i<part.source_slots.size();i++){
                        size_t slot=part.source_slots[i];std::copy_n(key_history.data()+slot*512,512,k.data()+i*512);std::copy_n(value_history.data()+slot*512,512,v.data()+i*512);
                    }
                }
                run_rows(runtime,q,k,v,part.selected,past+t,1,row,part.rows,nullptr,(packed_rows||row_views)?&views:nullptr,rotate_output);
                if(row.size()!=6144)throw std::runtime_error("Serial explicit attention row extent");
                std::copy(row.begin(),row.end(),output.begin()+t*6144);
            }
            return;
        }
        // Diagnostic only: capture a few real sparse selections for offline
        // block-locality analysis. Never enabled in timing or normal profiles.
        if(tokens>=32&&!row_ids.empty()&&!selected.empty())if(const char*path=getenv("MILLIE_KV_ATTENTION_CAPTURE")){
            static unsigned captured=0;
            if(captured<8){
                std::ofstream file(std::string(path)+"-"+std::to_string(captured++)+".bin",std::ios::binary);
                const uint32_t header[]={0x4d4b5653,1,uint32_t(tokens),uint32_t(past),uint32_t(rows),uint32_t(selected.size())};
                file.write(reinterpret_cast<const char*>(header),sizeof(header));
                file.write(reinterpret_cast<const char*>(row_ids.data()),row_ids.size()*sizeof(uint32_t));
                file.write(reinterpret_cast<const char*>(selected.data()),selected.size()*sizeof(uint32_t));
                if(!file)throw std::runtime_error("Attention selection diagnostic capture failed");
            }
        }
        auto&selected_cache=rotate_output?cached_rotated:cached;
        if(!selected_cache||selected_cache->tokens!=tokens||selected_cache->length!=length) {
            auto entry=std::make_unique<Graph>();auto*ctx=entry->storage.ctx;
            entry->tokens=tokens;entry->length=length;
            entry->q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,256,tokens,24,1);
            entry->mask=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,length,tokens,1,1);
            auto*k=ggml_view_4d(ctx,keys,256,length,2,1,keys->nb[1],keys->nb[2],keys->nb[3],0);
            auto*v=ggml_view_4d(ctx,values,256,length,2,1,values->nb[1],values->nb[2],values->nb[3],0);
            entry->out=ggml_flash_attn_ext(ctx,entry->q,k,v,entry->mask,1.f/16,0,0);
            if(rotate_output){
                using MarkTransform=void(*)(ggml_tensor*);
                static void*library=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
                static auto mark_transform=library?reinterpret_cast<MarkTransform>(dlsym(library,"ggml_backend_hexagon_millie_attention_hadamard64")):nullptr;
                if(!mark_transform)throw std::runtime_error("Fused attention Hadamard backend required");
                mark_transform(entry->out);
            }

            ggml_set_output(entry->out);entry->graph=ggml_new_graph_custom(ctx,32,false);
            ggml_build_forward_expand(entry->graph,entry->out);
            for(int i=0;i<ggml_graph_n_nodes(entry->graph);++i)
                if(!ggml_backend_dev_supports_op(ggml_backend_get_device(runtime.ops.backend),ggml_graph_node(entry->graph,i)))
                    throw std::runtime_error("Resident attention graph unsupported");
            auto type=ggml_backend_get_default_buffer_type(runtime.ops.backend);
            if(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,type)>graph_capacity)throw std::runtime_error("Resident attention scratch extent");
            auto allocator=ggml_tallocr_new(graph_buffer);
            for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t)) {
                if(t->view_src)ggml_backend_view_init(t);
                else if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Resident attention tensor allocation");
            }
            using MarkStatic=void(*)(ggml_cgraph*);
            static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
            static auto mark=lib?reinterpret_cast<MarkStatic>(dlsym(lib,"ggml_backend_hexagon_millie_static_graph")):nullptr;
            if(!mark)throw std::runtime_error("Resident attention graph factory unavailable");
            if(quantum>1)mark(entry->graph);selected_cache=std::move(entry);
        }
        auto&e=*selected_cache;
        {
            PhaseTimer timer(runtime.phases,"resident_kv_upload");
            std::vector<uint32_t> row_order;
            const bool cluster=getenv("MILLIE_KV_ATTENTION_CLUSTER")&&(tokens==64||tokens==128)&&past>=131072&&!row_ids.empty();
            if(cluster){
                PhaseTimer order_timer(runtime.phases,"kv_attention_cluster_order");
                row_order=clustered_attention_order(row_ids,selected,past,tokens,slot_by_row);
            }
            auto*pk=static_cast<_Float16*>(keys->data);auto*pv=static_cast<_Float16*>(values->data);
            if(initialized<length) {
                for(size_t h=0;h<2;++h) {
                    size_t offset=(h*capacity+initialized)*256, count=(length-initialized)*256;
                    std::fill_n(pk+offset,count,(_Float16)0);std::fill_n(pv+offset,count,(_Float16)0);
                }
                initialized=length;
            }
            // CPU history remains canonical for state export and resynchronization.
            size_t first=row_ids.empty()?std::min(loaded,past):0;
            const bool reuse_rows=getenv("MILLIE_KV_REUSE_UPLOADED_SLOTS")&&max_tokens==5&&!explicit_rows_only&&!cluster&&!row_ids.empty()&&(packed_rows||row_views)&&tokens<=4;
            const bool verify_reuse=getenv("MILLIE_KV_VERIFY_UPLOADED_SLOTS")!=nullptr;
            if(!reuse_rows)uploaded_rows.clear();
            else{if(past<loaded)invalidate_uploaded_rows(past);if(uploaded_rows.size()<rows)uploaded_rows.resize(rows,UINT32_MAX);}
            if(packed_rows||row_views){for(size_t t=first;t<rows;t++){
                size_t source_row=cluster?row_order[t]:t;
                const bool skip=reuse_rows&&uploaded_rows[t]==row_ids[t]&&row_ids[t]<past;
                if(skip&&!verify_reuse){runtime.phases["resident_kv_reused_rows"]+=1;continue;}
                for(size_t h=0;h<2;h++){
                    size_t dst=(h*capacity+t)*256,src=source_row*1024+h*256;
                    const _Float16*source=row_views?(*row_views)[source_row]+h*256:packed_rows->data()+src;
                    if(skip){if(memcmp(pk+dst,source,256*2)||memcmp(pv+dst,source+512,256*2))throw std::runtime_error("Uploaded KV slot cache mismatch");}
                    else{memcpy(pk+dst,source,256*2);memcpy(pv+dst,source+512,256*2);}
                }
                if(reuse_rows)uploaded_rows[t]=row_ids[t];
                if(reuse_rows)runtime.phases[skip?"resident_kv_reused_rows":"resident_kv_uploaded_rows"]+=1;
            }}else{
            for(size_t t=first;t<rows;++t)for(size_t h=0;h<2;++h)for(size_t j=0;j<256;++j) {
                size_t src=(cluster?row_order[t]:t)*512+h*256+j,dst=(h*capacity+t)*256+j;
                pk[dst]=(_Float16)key_history[src];pv[dst]=(_Float16)value_history[src];
            }
            }
            loaded=total;
            auto*pq=static_cast<float*>(e.q->data);auto*mask=static_cast<_Float16*>(e.mask->data);
            const bool direct_slots=!row_ids.empty()&&
                (cluster||(tokens>5&&getenv("MILLIE_KV_DIRECT_SLOT_MAP"))||
                 (tokens<=5&&explicit_rows_only&&total>2048&&getenv("MILLIE_KV_DIRECT_SLOT_MAP_DECODE")));
            const bool check_direct_slots=direct_slots&&getenv("MILLIE_KV_DIRECT_SLOT_MAP_CHECK");
            if(direct_slots){
                // Do not clear a context-sized array for every query group.
                // Validate every lookup against this group's row_ids instead,
                // so stale entries from previous groups/layers cannot be used.
                if(slot_by_row.size()<total)slot_by_row.resize(total,UINT32_MAX);
                for(size_t slot=0;slot<rows;slot++){
                    uint32_t id=row_ids[slot];
                    if(id>=total||(slot&&id<=row_ids[slot-1]))throw std::runtime_error("Direct KV slot map extent/order");
                    if(!cluster)slot_by_row[id]=slot;
                }
                runtime.phases["kv_direct_slot_map_rows"]+=rows;
                if(check_direct_slots&&total>2048)runtime.phases["kv_direct_slot_map_checked_queries"]+=std::min(tokens,total-2048);
            }
            for(size_t h=0;h<24;++h)for(size_t t=0;t<tokens;++t)for(size_t j=0;j<256;++j)
                pq[(h*tokens+t)*256+j]=float((_Float16)query[(t*24+h)*256+j]);
            std::fill_n(mask,tokens*length,(_Float16)-INFINITY);
            for(size_t t=0;t<tokens;++t) {
                size_t count=past+t+1;auto*row=mask+t*length;
                if(count<=2048){if(row_ids.empty())std::fill_n(row,count,(_Float16)0);else for(size_t j=0;j<rows;j++)if(row_ids[j]<count)row[j]=0;}
                else {
                    if(selected.size()!=tokens*2051)throw std::runtime_error("Resident attention sparse extent");
                    for(size_t j=0;j<2048+count%4;++j) {
                        uint32_t id=selected[t*2051+j];
                        size_t slot=id;
                        if(direct_slots){
                            if(id>=count||id>=slot_by_row.size())throw std::runtime_error("Resident attention sparse index");
                            slot=slot_by_row[id];
                            if(slot>=rows||row_ids[cluster?row_order[slot]:slot]!=id)throw std::runtime_error("Sparse KV missing selected row");
                            if(check_direct_slots&&(cluster?row_order[slot]:slot)!=size_t(std::lower_bound(row_ids.begin(),row_ids.end(),id)-row_ids.begin()))throw std::runtime_error("Direct KV slot differs from binary search");
                        }else if(!row_ids.empty()){auto it=std::lower_bound(row_ids.begin(),row_ids.end(),id);if(it==row_ids.end()||*it!=id)throw std::runtime_error("Sparse KV missing selected row");slot=it-row_ids.begin();}
                        if(size_t(id)>=count||row[slot]==0)throw std::runtime_error("Resident attention sparse index");
                        row[slot]=0;
                    }
                }
            }
        }
        {
            PhaseTimer timer(runtime.phases,"resident_kv_attention");
            if(ggml_backend_graph_compute(runtime.ops.backend,e.graph)!=GGML_STATUS_SUCCESS)
                throw std::runtime_error("Resident attention execution failed");
            ggml_backend_synchronize(runtime.ops.backend);
            const auto*data=static_cast<const float*>(e.out->data);
            if(!native_all_finite(data,tokens*6144))throw std::runtime_error("Nonfinite resident attention");
            output.assign(data,data+tokens*6144);
        }
    }
};
}
