#pragma once
namespace millie_htp {
// Replay prepared recurrent inputs directly, preserving only the initial state.
inline void replay_device_prefix(std::array<std::unique_ptr<Recurrent>,48>&layers,uint32_t accepted){
 if(!accepted){for(auto&r:layers)if(r){r->initial_snapshot();r->resident_slot=1;r->dirty=true;}return;}
 ggml_init_params params{2*1024*1024,nullptr,true};
 auto deleter=[](ggml_context*c){ggml_free(c);};
 std::unique_ptr<ggml_context,decltype(deleter)> owner(ggml_init(params),deleter);
 auto*ctx=owner.get();if(!ctx)throw std::runtime_error("Replay graph metadata allocation");
 auto*graph=ggml_new_graph_custom(ctx,512,false);ggml_backend_t backend=nullptr;
 auto bind=[](ggml_tensor*t,ggml_backend_buffer_t buffer,void*data){
  t->buffer=buffer;t->data=data;
  if(ggml_backend_buffer_init_tensor(buffer,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Replay tensor alias initialization");
 };
 for(auto&r:layers)if(r){
  if(accepted>=r->n)throw std::runtime_error("Replay prefix extent");backend=r->backend;
  auto leaf=[&](ggml_tensor*original){
   auto*t=ggml_new_tensor_4d(ctx,original->type,original->ne[0],original->ne[1],accepted,1);
   bind(t,original->buffer,original->data);return t;
  };
  auto*initial=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,128,128,48,1);
  bind(initial,r->out->buffer,r->initial_snapshot());
  auto*out=ggml_gated_delta_net(ctx,leaf(r->q),leaf(r->k),leaf(r->v),leaf(r->gate),leaf(r->beta),initial,1);
  // Output rows occupy discarded verification outputs; the state lands in slot0.
  bind(out,r->out->buffer,static_cast<float*>(r->out->data)+size_t(r->n-accepted)*6144);
  if(!ggml_backend_dev_supports_op(ggml_backend_get_device(backend),out))throw std::runtime_error("Replay graph unsupported");
  ggml_set_output(out);ggml_build_forward_expand(graph,out);
 }
 if(!backend||ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Batch replay execution failed");
 ggml_backend_synchronize(backend);
 for(auto&r:layers)if(r){r->resident_slot=0;r->dirty=true;}
}
inline void Model::begin_verification(uint32_t tokens){
 if(verification||!tokens||tokens>5||shard.active()||expert_gpu.threshold||partition_weight_reads||early_expert_ids||
    getenv("MILLIE_HEXAGON_LAYER_STREAMING")||getenv("MILLIE_HEXAGON_HC_ROUTED_EXPERTS")||
    !getenv("MILLIE_HEXAGON_RECURRENT_SNAPSHOTS")||!getenv("MILLIE_HEXAGON_RESIDENT_RECURRENT")||
    !getenv("MILLIE_HEXAGON_RESIDENT_KV")||!getenv("MILLIE_HEXAGON_PERSISTENT_EXPERT_BATCH4"))
  throw std::runtime_error("Verification requires unsharded resident NPU snapshots and batch expert banks");
 auto record=std::make_unique<VerificationRecord>();record->position=position;record->tokens=tokens;record->history_size=history.size();
 for(unsigned layer=0;layer<48;layer++){
  if(kv_bias()&&layer%4==3)record->kv_routes[layer].assign(tokens+1,kv_logical[layer]);
  record->routes[layer].push_back(caches[layer]);record->index_initial[layer]=index_tail[layer];record->index_size[layer]=packed_index_active[layer]?packed_index_keys[layer].size():index_keys[layer].size();
 }
 verification=std::move(record);
}
inline void Model::finish_verification(uint32_t accepted){
 if(!verification||accepted>verification->tokens||position!=verification->position+verification->tokens)
  throw std::runtime_error("Verification completion extent");
 if(resident_ready.valid())resident_ready.get();if(down_ready.valid())down_ready.get();
 auto&record=*verification;
 if(accepted<record.tokens){
  const size_t keep=record.position+accepted;
  const bool batch_replay=getenv("MILLIE_HEXAGON_REPLAY_SNAPSHOTS")&&getenv("MILLIE_HEXAGON_BATCH_REPLAY");
  if(batch_replay)replay_device_prefix(resident_recurrent,accepted);
  for(unsigned layer=0;layer<48;layer++){
   if(record.routes[layer].size()!=record.tokens+1)throw std::runtime_error("Verification routing history missing");
   caches[layer]=record.routes[layer][accepted];
   if(kv_bias()&&layer%4==3)kv_logical[layer]=record.kv_routes[layer].at(accepted);
   if(layer%4!=3){
    auto&sequence=record.conv_sequence[layer];
    if(sequence.size()!=size_t(record.tokens+3)*10240||!resident_recurrent[layer])throw std::runtime_error("Verification recurrent history missing");
    conv_state[layer].assign(sequence.begin()+size_t(accepted)*10240,sequence.begin()+size_t(accepted+3)*10240);
    if(batch_replay){
     // Device replay already restored the chosen state.
    }else if(getenv("MILLIE_HEXAGON_REPLAY_SNAPSHOTS")){
     auto*initial=resident_recurrent[layer]->initial_snapshot();
     if(accepted){
      auto&qk=record.replay_qk[layer];auto&conv=record.replay_conv[layer];auto&gb=record.replay_gb[layer];
      if(qk.size()!=size_t(record.tokens)*4096||conv.size()!=size_t(record.tokens)*10240||gb.size()!=size_t(record.tokens)*96)throw std::runtime_error("Recurrent replay input extent");
      if(!runtime.ops.recurrent)runtime.ops.recurrent=std::make_unique<Recurrent>(runtime.ops.backend);
      runtime.ops.recurrent->replay_only=true;Vec discarded(size_t(accepted)*6144);
      MillieHexagonDeltaRequest request{accepted,qk.data(),conv.data(),gb.data(),initial,discarded.data()};runtime.ops.recurrent->run(request,false);
     }
     resident_recurrent[layer]->restore_replayed(initial);
    }else resident_recurrent[layer]->restore_prefix(accepted);
   }else{
    if((disk_kv[layer]?disk_kv[layer]->size()!=position:(key_state[layer].size()!=size_t(position)*512||value_state[layer].size()!=size_t(position)*512))||
       record.index_raw[layer].size()!=size_t(record.tokens)*128)throw std::runtime_error("Verification attention history extent");
    if(gpu_index[layer])gpu_index[layer]->truncate(keep/4);
    if(disk_kv[layer])disk_kv[layer]->truncate(keep);else{key_state[layer].resize(keep*512);value_state[layer].resize(keep*512);}
    if(resident_attention[layer])resident_attention[layer]->rewind(keep);
    index_tail[layer]=record.index_initial[layer];if(index_tail[layer].empty())index_tail[layer].resize(4*128);
    for(uint32_t t=0;t<accepted;t++)std::copy_n(record.index_raw[layer].data()+size_t(t)*128,128,index_tail[layer].data()+size_t((record.position+t)%4)*128);
    size_t key_count=record.index_size[layer]+((keep/4)-(record.position/4))*128;
    if(packed_index_active[layer]){if(key_count>packed_index_keys[layer].size())throw std::runtime_error("Packed index rollback extent");packed_index_keys[layer].resize(key_count);}else{if(key_count>index_keys[layer].size())throw std::runtime_error("Verification index history extends keys");index_keys[layer].resize(key_count);}
    // Imported packed checkpoint bytes remain a historical snapshot unless
    // capture is enabled; only the live capture grows with the KV vectors.
    if(getenv("MILLIE_HEXAGON_CAPTURE_Q8_STATE"))for(auto&packed:checkpoint_kv[layer])if(!packed.empty()){
     if(packed.size()!=size_t(position)*544)throw std::runtime_error("Verification packed KV extent");
     memmove(packed.data()+keep*272,packed.data()+size_t(position)*272,keep*272);packed.resize(keep*544);
    }
   }
  }
  if(record.ple_sequence.size()!=size_t(record.tokens+9)*10240||history.size()!=record.history_size+record.tokens)
   throw std::runtime_error("Verification PLE history extent");
  ple_state.assign(record.ple_sequence.begin()+size_t(accepted)*10240,record.ple_sequence.begin()+size_t(accepted+9)*10240);
  history.resize(record.history_size+accepted);position=keep;
 }
 planned_layer=48;planned_ids.clear();planned_load_ids.clear();planned_bank_upload=false;resident_layer=48;resident_ids.clear();
 verification.reset();
}
}
