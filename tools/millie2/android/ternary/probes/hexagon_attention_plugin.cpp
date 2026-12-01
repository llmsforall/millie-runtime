#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-alloc.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <memory>
#include <vector>
#include <dlfcn.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "../native-opencl/src/HexagonAttentionABI.hpp"
namespace {
template<class T> T *native_mapped(ggml_tensor*t,ggml_type type,size_t count){
 if(!t||t->type!=type||!ggml_is_contiguous(t)||!t->data||ggml_nbytes(t)!=count*sizeof(T))throw std::runtime_error("Native mapped activation extent/type");
 return static_cast<T*>(t->data);
}
inline bool native_all_finite(const float*values,size_t count){
 size_t i=0;
#if defined(__aarch64__)
 uint32x4_t bad=vdupq_n_u32(0),mask=vdupq_n_u32(0x7fffffff),inf=vdupq_n_u32(0x7f800000);
 for(;i+16<=count;i+=16){
  for(unsigned j=0;j<4;++j){auto bits=vandq_u32(vreinterpretq_u32_f32(vld1q_f32(values+i+j*4)),mask);bad=vorrq_u32(bad,vcgeq_u32(bits,inf));}
 }
 if(vmaxvq_u32(bad))return false;
#endif
 for(;i<count;++i)if(!std::isfinite(values[i]))return false;
 return true;
}
inline bool native_copy_finite(float*destination,const float*source,size_t count){
 size_t i=0;
#if defined(__aarch64__)
 uint32x4_t bad[4]={vdupq_n_u32(0),vdupq_n_u32(0),vdupq_n_u32(0),vdupq_n_u32(0)};
 auto mask=vdupq_n_u32(0x7fffffff),inf=vdupq_n_u32(0x7f800000);
 for(;i+16<=count;i+=16){
#pragma unroll
  for(unsigned j=0;j<4;j++){auto value=vld1q_f32(source+i+j*4);vst1q_f32(destination+i+j*4,value);bad[j]=vorrq_u32(bad[j],vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(value),mask),inf));}
 }
 if(vmaxvq_u32(vorrq_u32(vorrq_u32(bad[0],bad[1]),vorrq_u32(bad[2],bad[3]))))return false;
#endif
 for(;i<count;i++){destination[i]=source[i];if(!std::isfinite(source[i]))return false;}return true;
}
struct RecurrentArena {
 static constexpr size_t slots_per_buffer=12;
 const size_t slot_bytes;size_t slot_used_peak=0;
 ggml_backend_t backend;ggml_backend_buffer_t buffers[3]={};
 explicit RecurrentArena(ggml_backend_t b,uint32_t max_rows=5):slot_bytes(getenv("MILLIE_HEXAGON_REPLAY_SNAPSHOTS")?8*1024*1024:getenv("MILLIE_HEXAGON_RECURRENT_SNAPSHOTS")?(getenv("MILLIE_HEXAGON_COMPACT_B4_RECURRENT_ARENA")&&max_rows<=4?16:20)*1024*1024:4*1024*1024),backend(b){}
 ~RecurrentArena(){for(auto b:buffers)if(b)ggml_backend_buffer_free(b);}
 void allocate(ggml_context*ctx,ggml_tensor*state,ggml_tensor*out,size_t output_count,unsigned slot){
  if(slot>=36)throw std::runtime_error("Recurrent arena slot extent");
  auto&buffer=buffers[slot/slots_per_buffer];if(!buffer){buffer=ggml_backend_alloc_buffer(backend,slot_bytes*slots_per_buffer);if(!buffer)throw std::runtime_error("Recurrent arena allocation failed");}
  auto allocator=ggml_tallocr_new(buffer);size_t first=(slot%slots_per_buffer)*slot_bytes;allocator.offset=first;
  for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t)){
   if(t==state)continue;
   if(t->view_src)ggml_backend_view_init(t);
   else if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Recurrent arena tensor allocation");
   if(allocator.offset>first+slot_bytes)throw std::runtime_error("Recurrent arena slot overflow");
   slot_used_peak=std::max(slot_used_peak,allocator.offset-first);
  }
  state->data=static_cast<char*>(out->data)+output_count*4;state->buffer=out->buffer;
  if(ggml_backend_buffer_init_tensor(state->buffer,state)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Recurrent arena state initialization");
 }
};
struct RecurrentPost {const float*z;const float*norm;const float*table;ggml_tensor*weight;float*output;};
struct Recurrent {
 bool direct=getenv("MILLIE_HEXAGON_DIRECT_NATIVE_IO")!=nullptr;
 ggml_backend_t backend;ggml_context*ctx=nullptr;ggml_backend_buffer_t buffer=nullptr;ggml_cgraph*graph=nullptr;
 ggml_tensor*q=nullptr,*k=nullptr,*v=nullptr,*gate=nullptr,*beta=nullptr,*state=nullptr,*out=nullptr;uint32_t n=0,snapshots=1;
 ggml_tensor*post_z=nullptr,*post_norm=nullptr,*post_table=nullptr,*post_out=nullptr,*post_weight=nullptr;bool post_constants=false;
 std::vector<float>hq,hk,hv,hg,hb,result;
 std::shared_ptr<RecurrentArena>arena;unsigned arena_slot=0;
 bool replay_only=false;bool resident_valid=false,dirty=false,marked=false;uint32_t resident_slot=0,snapshot_origin=0;
 bool cyclic_snapshots()const{return getenv("MILLIE_HEXAGON_CYCLIC_SNAPSHOTS")&&n>=2&&n<=5&&snapshots==n+1;}
 explicit Recurrent(ggml_backend_t b,std::shared_ptr<RecurrentArena>a=nullptr,unsigned slot=0):backend(b),arena(std::move(a)),arena_slot(slot){}
 void clear(){if(buffer)ggml_backend_buffer_free(buffer);if(ctx)ggml_free(ctx);buffer=nullptr;ctx=nullptr;graph=nullptr;resident_valid=false;dirty=false;marked=false;resident_slot=0;snapshot_origin=0;post_z=post_norm=post_table=post_out=post_weight=nullptr;post_constants=false;}
 ~Recurrent(){clear();}
 void shape(uint32_t tokens,const RecurrentPost*post=nullptr){
  if((getenv("MILLIE_HEXAGON_POINTER_RESTORE")||getenv("MILLIE_HEXAGON_CYCLIC_SNAPSHOTS"))&&(!direct||getenv("MILLIE_HEXAGON_PREPARED_BATCHES")))throw std::runtime_error("Pointer restore requires direct IO and dynamic batch tensor descriptors");
  if(tokens==n&&graph&&post_weight==(post?post->weight:nullptr))return;clear();n=tokens;post_weight=post?post->weight:nullptr;if(!n||n>4096)throw std::runtime_error("Experimental recurrent token extent unsupported");
  ggml_init_params params{1024*1024,nullptr,true};ctx=ggml_init(params);if(!ctx)throw std::runtime_error("Recurrent graph allocation failed");
  q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,128,48,n,1);k=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,128,48,n,1);v=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,128,48,n,1);
  gate=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,1,48,n,1);beta=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,1,48,n,1);state=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,128,128,48,1);
  snapshots=!replay_only&&getenv("MILLIE_HEXAGON_RECURRENT_SNAPSHOTS")&&n<=5?(getenv("MILLIE_HEXAGON_REPLAY_SNAPSHOTS")?2:n+1):1;
  if(snapshots==2&&getenv("MILLIE_HEXAGON_REPLAY_SNAPSHOTS")){using Cap=bool(*)();static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto cap=lib?reinterpret_cast<Cap>(dlsym(lib,"ggml_backend_hexagon_millie_replay_snapshots_v232")):nullptr;if(!cap||!cap())throw std::runtime_error("Replay requires v232 backend");}
  out=ggml_gated_delta_net(ctx,q,k,v,gate,beta,state,snapshots);ggml_set_name(out,"millie_recurrent_output_and_state");ggml_set_output(out);
  if(!ggml_backend_dev_supports_op(ggml_backend_get_device(backend),out))throw std::runtime_error("Native recurrent shape unsupported");
  graph=ggml_new_graph_custom(ctx,32,false);ggml_build_forward_expand(graph,out);
  if(post){
   using Factory=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*,ggml_tensor*,ggml_tensor*);
   static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto factory=lib?reinterpret_cast<Factory>(dlsym(lib,"ggml_backend_hexagon_millie_delta_gate")):nullptr;
   if(!factory||!direct||!arena||n>5)throw std::runtime_error("Fused recurrent gate requires factory, direct IO and arena");
   auto*raw=ggml_view_2d(ctx,out,128,size_t(n)*48,128*4,0);
   post_z=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,128,size_t(n)*48);post_norm=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,128);post_table=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,65536);
   auto*gated=factory(ctx,raw,post_z,post_norm,post_table);
   auto*projection_input=ggml_reshape_2d(ctx,gated,6144,n);
   if(post_weight->type==GGML_TYPE_I32){
    using CompactFactory=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*);
    static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
    static auto compact=lib?reinterpret_cast<CompactFactory>(dlsym(lib,"ggml_backend_hexagon_millie_q4_compact_probe")):nullptr;
    if(n!=1||!compact)throw std::runtime_error("Compact recurrent projection requires scalar factory");
    post_out=compact(ctx,post_weight,projection_input);
   }else post_out=ggml_mul_mat(ctx,post_weight,projection_input);ggml_set_output(post_out);ggml_set_name(post_out,"millie_recurrent_gate_projection");ggml_build_forward_expand(graph,post_out);
  }
  if(arena){if(n>5)throw std::runtime_error("Recurrent arena supports at most5tokens");arena->allocate(ctx,state,out,size_t(n)*6144,arena_slot);}else{buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);if(!buffer)throw std::runtime_error("Recurrent NPU buffer allocation failed");}
  if(!direct){hq.resize(size_t(n)*6144);hk.resize(hq.size());hv.resize(hq.size());hg.resize(size_t(n)*48);hb.resize(hg.size());result.resize(hq.size()+size_t(snapshots)*48*128*128);}
  if(ggml_nbytes(out)!=(size_t(n)*6144+size_t(snapshots)*48*128*128)*4)throw std::runtime_error("Recurrent output ABI mismatch");
 }
 float*initial_snapshot(){if(!resident_valid||!out||snapshots!=2||!getenv("MILLIE_HEXAGON_REPLAY_SNAPSHOTS"))throw std::runtime_error("Replay initial snapshot unavailable");return static_cast<float*>(out->data)+size_t(n)*6144+size_t(48)*128*128;}
 void restore_replayed(const float*values){ggml_backend_tensor_set(out,values,size_t(n)*6144*4,size_t(48)*128*128*4);resident_slot=0;dirty=true;}
 void restore_prefix(uint32_t accepted){
  if(!resident_valid||!out||accepted>n||snapshots!=n+1)throw std::runtime_error("Recurrent rollback snapshot extent");
  const size_t count=size_t(n)*6144,state_count=size_t(48)*128*128;
  if(cyclic_snapshots())resident_slot=(snapshot_origin+accepted)%(n+1);
  else if(getenv("MILLIE_HEXAGON_POINTER_RESTORE"))resident_slot=n-accepted;
  else{if(accepted!=n){auto*values=static_cast<float*>(out->data);memcpy(values+count,values+count+size_t(n-accepted)*state_count,state_count*4);}resident_slot=0;}
  dirty=true;
 }
 void sync_state(float*destination){
  if(dirty){ggml_backend_tensor_get(out,destination,(size_t(n)*6144+size_t(resident_slot)*48*128*128)*4,size_t(48)*128*128*4);if(!native_all_finite(destination,size_t(48)*128*128))throw std::runtime_error("Nonfinite exported recurrent state");dirty=false;}
 }
 void run(const MillieHexagonDeltaRequest&r,bool resident=false,const RecurrentPost*post=nullptr){
  if(n!=r.tokens||post_weight!=(post?post->weight:nullptr)||(!resident&&resident_slot))sync_state(r.state);
  shape(r.tokens,post);
  if(post){ggml_backend_tensor_set(post_z,post->z,0,size_t(n)*6144*4);if(!post_constants){ggml_backend_tensor_set(post_norm,post->norm,0,128*4);ggml_backend_tensor_set(post_table,post->table,0,65536*4);post_constants=true;}}
  const size_t count=size_t(n)*6144,gate_count=size_t(n)*48,state_count=48*128*128;
  float *pq=direct?native_mapped<float>(q,GGML_TYPE_F32,count):hq.data(),*pk=direct?native_mapped<float>(k,GGML_TYPE_F32,count):hk.data(),*pv=direct?native_mapped<float>(v,GGML_TYPE_F32,count):hv.data();
  float *pg=direct?native_mapped<float>(gate,GGML_TYPE_F32,gate_count):hg.data(),*pb=direct?native_mapped<float>(beta,GGML_TYPE_F32,gate_count):hb.data();
  for(uint32_t t=0;t<n;t++)for(uint32_t h=0;h<48;h++){
   float decay=r.gb[size_t(t)*96+h];if(!std::isfinite(decay)||decay<0||decay>1)throw std::runtime_error("Invalid recurrent decay");
   pg[size_t(t)*48+h]=std::log(decay);pb[size_t(t)*48+h]=r.gb[size_t(t)*96+48+h];
   for(uint32_t j=0;j<128;j++){size_t index=(size_t(t)*48+h)*128+j;pq[index]=r.qk[size_t(t)*4096+(h/3)*128+j]*std::sqrt(128.f);pk[index]=r.qk[size_t(t)*4096+2048+(h/3)*128+j];pv[index]=r.conv[size_t(t)*10240+4096+h*128+j];}
  }
  if(!direct){ggml_backend_tensor_set(q,hq.data(),0,count*4);ggml_backend_tensor_set(k,hk.data(),0,count*4);ggml_backend_tensor_set(v,hv.data(),0,count*4);ggml_backend_tensor_set(gate,hg.data(),0,gate_count*4);ggml_backend_tensor_set(beta,hb.data(),0,gate_count*4);}
  if(resident){
   // Each head is read into VTCM before its own updated state is written.
   // Keep the input at the output-state address; CPU state remains mirrored below.
   state->data=static_cast<char*>(out->data)+(count+size_t(resident_slot)*state_count)*4;state->buffer=out->buffer;
  }
  if(!resident||!resident_valid)ggml_backend_tensor_set(state,r.state,0,state_count*4);
  // Final state is slot0 and intermediate states are in reverse order.
  // The paired v190 DSP can preserve the initial state in slot n during its
  // existing load. Otherwise retain the CPU copy for zero-accept rollback.
  const bool cyclic=cyclic_snapshots();
  if(cyclic){
   using Capability=bool(*)();static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
   static auto capable=lib?reinterpret_cast<Capability>(dlsym(lib,"ggml_backend_hexagon_millie_cyclic_snapshots_v192")):nullptr;
   if(!resident||!arena||!capable||!capable())throw std::runtime_error("Cyclic snapshots require resident arena and paired v192 backend");
   snapshot_origin=resident_slot;
  }
  bool dsp_initial=!cyclic&&getenv("MILLIE_HEXAGON_DSP_INITIAL_SNAPSHOT")&&n>=2&&n<=5&&snapshots==n+1;
  if(dsp_initial){
   using Capability=bool(*)();static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
   static auto capable=lib?reinterpret_cast<Capability>(dlsym(lib,"ggml_backend_hexagon_millie_initial_snapshot_v190")):nullptr;
   if(!capable||!capable())throw std::runtime_error("DSP initial snapshot requires paired v190 backend");
  }
  if(snapshots==n+1&&!dsp_initial&&!cyclic&&!getenv("MILLIE_HEXAGON_REPLAY_SNAPSHOTS")){
   auto*destination=static_cast<char*>(out->data)+(count+size_t(n)*state_count)*4;
   if(destination!=state->data)memcpy(destination,state->data,state_count*4);
  }
  if(!marked&&getenv("MILLIE_HEXAGON_CACHE_RECURRENT_GRAPHS")){
   using MarkStatic=void(*)(ggml_cgraph*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
   static auto mark=lib?reinterpret_cast<MarkStatic>(dlsym(lib,"ggml_backend_hexagon_millie_static_graph")):nullptr;
   if(!mark)throw std::runtime_error("Recurrent static graph factory unavailable");mark(graph);marked=true;
  }
  if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Native recurrent execution failed");ggml_backend_synchronize(backend);
  resident_slot=cyclic?(snapshot_origin+n)%(n+1):0;
  const float *values=nullptr;
  if(direct)values=native_mapped<float>(out,GGML_TYPE_F32,count+size_t(snapshots)*state_count);
  else{ggml_backend_tensor_get(out,result.data(),0,result.size()*4);values=result.data();}
  if(!post&&getenv("MILLIE_HEXAGON_FUSED_STATE_COPY_CHECK")&&!(resident&&getenv("MILLIE_HEXAGON_LAZY_RECURRENT_STATE"))){
   bool finite_output=native_copy_finite(r.output,values,count);
   bool finite_state=native_copy_finite(r.state,values+count+size_t(resident_slot)*state_count,state_count);
   if(!finite_output||!finite_state)throw std::runtime_error("Nonfinite copied recurrent output/state");
   dirty=false;resident_valid=resident;return;
  }
  size_t checked_count=resident&&getenv("MILLIE_HEXAGON_LAZY_RECURRENT_STATE")&&getenv("MILLIE_HEXAGON_RECURRENT_VALIDATE_ON_SYNC")?count:count+size_t(snapshots)*state_count;
  if(getenv("MILLIE_HEXAGON_VECTOR_FINITE_CHECK")){if(!native_all_finite(values,checked_count))throw std::runtime_error("Nonfinite recurrent output/state");}else for(size_t i=0;i<checked_count;i++)if(!std::isfinite(values[i]))throw std::runtime_error("Nonfinite recurrent output/state");
  if(post){const auto*projected=native_mapped<float>(post_out,GGML_TYPE_F32,size_t(n)*2560);if(!native_all_finite(projected,size_t(n)*2560))throw std::runtime_error("Nonfinite recurrent projection");for(size_t i=0;i<size_t(n)*2560;i++){uint32_t bits;memcpy(&bits,projected+i,4);bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000;memcpy(post->output+i,&bits,4);}}
  else memcpy(r.output,values,count*4);dirty=true;
  if(!resident||!getenv("MILLIE_HEXAGON_LAZY_RECURRENT_STATE")){memcpy(r.state,values+count+size_t(resident_slot)*state_count,state_count*4);dirty=false;}
  resident_valid=resident;
 }
};
struct Attention {
 bool direct=getenv("MILLIE_HEXAGON_DIRECT_NATIVE_IO")!=nullptr;
 ggml_backend_t backend=nullptr;ggml_context*ctx=nullptr;ggml_backend_buffer_t buffer=nullptr;ggml_cgraph*graph=nullptr;
 ggml_tensor*q=nullptr,*k=nullptr,*v=nullptr,*mask=nullptr,*out=nullptr;uint32_t n=0,length=0;
 std::vector<float>host_q;std::vector<_Float16>host_k,host_v,host_mask;
 std::unique_ptr<Recurrent>recurrent;
 Attention(){if(!getenv("GGML_HEXAGON_POWER_MODE"))setenv("GGML_HEXAGON_POWER_MODE","balanced",1);auto dev=ggml_backend_dev_by_name("HTP0");if(!dev)throw std::runtime_error("HTP0 unavailable; no CPU fallback");backend=ggml_backend_dev_init(dev,nullptr);if(!backend)throw std::runtime_error("HTP0 initialization failed");}
 void clear(){if(buffer)ggml_backend_buffer_free(buffer);if(ctx)ggml_free(ctx);buffer=nullptr;ctx=nullptr;graph=nullptr;}
 ~Attention(){recurrent.reset();clear();if(backend)ggml_backend_free(backend);}
 void shape(uint32_t tokens,uint32_t kv_length){
  if(tokens==n&&kv_length==length&&graph)return;clear();n=tokens;length=kv_length;
  if(!n||n>(getenv("MILLIE_HEXAGON_LARGE_PREFILL")?8192:4096)||!length||length>8192)throw std::runtime_error("Experimental NPU attention shape outside tested allocation bounds");
  ggml_init_params params{1024*1024,nullptr,true};ctx=ggml_init(params);if(!ctx)throw std::runtime_error("Graph context allocation failed");
  q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,256,n,24,1);k=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,256,length,2,1);v=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,256,length,2,1);mask=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,length,n,1,1);
  ggml_set_name(q,"millie_query");ggml_set_name(k,"millie_quantized_key");ggml_set_name(v,"millie_quantized_value");ggml_set_name(mask,"millie_causal_sparse_mask");
  out=ggml_flash_attn_ext(ctx,q,k,v,mask,1.f/16,0,0);ggml_set_name(out,"millie_attention_output");ggml_set_output(out);
  if(!ggml_backend_dev_supports_op(ggml_backend_get_device(backend),out))throw std::runtime_error("Native attention shape unsupported");
  graph=ggml_new_graph_custom(ctx,32,false);ggml_build_forward_expand(graph,out);buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);if(!buffer)throw std::runtime_error("NPU buffer allocation failed");
 }
 void run(const MillieHexagonAttentionRequest&r){
  if(r.past+r.tokens!=r.kv_length)throw std::runtime_error("Unexpected attention cache extent");shape(r.tokens,r.kv_length);
  const size_t query_count=size_t(n)*6144,kv_count=size_t(length)*512,mask_count=size_t(n)*length;
  if(!direct){host_q.resize(query_count);host_k.resize(kv_count);host_v.resize(kv_count);host_mask.resize(mask_count);}
  float *pq=direct?native_mapped<float>(q,GGML_TYPE_F32,query_count):host_q.data();
  _Float16 *pk=direct?native_mapped<_Float16>(k,GGML_TYPE_F16,kv_count):host_k.data(),*pv=direct?native_mapped<_Float16>(v,GGML_TYPE_F16,kv_count):host_v.data(),*pm=direct?native_mapped<_Float16>(mask,GGML_TYPE_F16,mask_count):host_mask.data();
  for(uint32_t h=0;h<24;h++)for(uint32_t t=0;t<n;t++)for(uint32_t j=0;j<256;j++)pq[(size_t(h)*n+t)*256+j]=float((_Float16)r.q[(size_t(t)*24+h)*256+j]);
  for(size_t j=0;j<kv_count;j++){pk[j]=(_Float16)r.k[j];pv[j]=(_Float16)r.v[j];}
  std::fill_n(pm,mask_count,(_Float16)-INFINITY);
  for(uint32_t t=0;t<n;t++){uint32_t count=r.past+t+1;auto*row=pm+size_t(t)*length;if(count<=2048)std::fill_n(row,count,(_Float16)0);else{if(!r.selected)throw std::runtime_error("Missing sparse selections");uint32_t selected=2048+count%4;for(uint32_t j=0;j<selected;j++){uint32_t token=r.selected[size_t(t)*2051+j];if(token>=count)throw std::runtime_error("Sparse attention token out of range");if(row[token]==0)throw std::runtime_error("Duplicate sparse attention token");row[token]=0;}}}
  if(!direct){ggml_backend_tensor_set(q,host_q.data(),0,host_q.size()*4);ggml_backend_tensor_set(k,host_k.data(),0,host_k.size()*2);ggml_backend_tensor_set(v,host_v.data(),0,host_v.size()*2);ggml_backend_tensor_set(mask,host_mask.data(),0,host_mask.size()*2);}
  if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("NPU graph execution failed");ggml_backend_synchronize(backend);ggml_backend_tensor_get(out,r.output,0,query_count*4);
  for(size_t j=0;j<query_count;j++)if(!std::isfinite(r.output[j]))throw std::runtime_error("Nonfinite NPU attention output");
 }
};
void error_text(char*dst,uint32_t size,const char*text){if(dst&&size)snprintf(dst,size,"%s",text);}
}
extern "C" void*millie_hexagon_attention_create(char*error,uint32_t size){try{return new Attention;}catch(const std::exception&e){error_text(error,size,e.what());return nullptr;}}
extern "C" int millie_hexagon_attention_run(void*context,const MillieHexagonAttentionRequest*request,char*error,uint32_t size){try{if(!context||!request)throw std::runtime_error("Null NPU attention argument");static_cast<Attention*>(context)->run(*request);return 0;}catch(const std::exception&e){error_text(error,size,e.what());return 1;}}
extern "C" void millie_hexagon_attention_destroy(void*context){delete static_cast<Attention*>(context);}
extern "C" int millie_hexagon_attention_prepare(void*context,uint32_t tokens,uint32_t length,MillieHexagonAttentionLayout*layout,char*error,uint32_t size){try{
 if(!context||!layout)throw std::runtime_error("Null native attention layout argument");auto&ops=*static_cast<Attention*>(context);ops.shape(tokens,length);
 static void*rpc=dlopen("libcdsprpc.so",RTLD_NOW|RTLD_LOCAL);if(!rpc)throw std::runtime_error("Cannot load rpcmem interface");auto to_fd=(int(*)(void*))dlsym(rpc,"rpcmem_to_fd");if(!to_fd)throw std::runtime_error("rpcmem_to_fd unavailable");
 auto*base=static_cast<uint8_t*>(ggml_backend_buffer_get_base(ops.buffer));int fd=to_fd(base);if(fd<0)throw std::runtime_error("Native attention allocation has no exportable fd");auto offset=[&](ggml_tensor*t){return uint64_t(static_cast<uint8_t*>(t->data)-base);};
 *layout={fd,tokens,length,ggml_backend_buffer_get_size(ops.buffer),offset(ops.q),offset(ops.k),offset(ops.v),offset(ops.mask),offset(ops.out)};return 0;
 }catch(const std::exception&e){error_text(error,size,e.what());return 1;}}
extern "C" int millie_hexagon_attention_execute_prepared(void*context,char*error,uint32_t size){try{
 if(!context)throw std::runtime_error("Null prepared attention context");auto&ops=*static_cast<Attention*>(context);if(!ops.graph)throw std::runtime_error("Attention layout not prepared");
 if(ggml_backend_graph_compute(ops.backend,ops.graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Prepared native attention failed");ggml_backend_synchronize(ops.backend);return 0;
 }catch(const std::exception&e){error_text(error,size,e.what());return 1;}}
extern "C" int millie_hexagon_delta_run(void*context,const MillieHexagonDeltaRequest*request,char*error,uint32_t size){try{if(!context||!request)throw std::runtime_error("Null recurrent NPU argument");auto&ops=*static_cast<Attention*>(context);if(!ops.recurrent)ops.recurrent=std::make_unique<Recurrent>(ops.backend);ops.recurrent->run(*request);return 0;}catch(const std::exception&e){error_text(error,size,e.what());return 1;}}
