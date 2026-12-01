#include "TwoSlotPreparation.hpp"
#include "NativeQ3ToIQ4.hpp"
#include "CompactExpertWeights.hpp"
#include "CompactDownExpertWeights.hpp"
#pragma once
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "ConfigEnv.hpp"
#include "ReferenceAttentionMath.hpp"
#include "ReferenceMoeMath.hpp"
#include <nlohmann/json.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <numeric>
#include <thread>
#include <unistd.h>
#include "../probes/TernaryQ2.hpp"
#include "PackedHalf.hpp"
#include "Q3.hpp"
#include "NativeQ3Tiles.hpp"
#include "BulkWeights.hpp"
#include "Q3ReadAhead.hpp"
#include "CompactQ4.hpp"
#include "../native-opencl/src/DiskWeights.hpp"
#include "../probes/hexagon_attention_plugin.cpp"
#include "../source/millie-runtime/tools/millie2/vulkan/ExpertCache.hpp"
namespace millie_htp {
using J=nlohmann::json;using Vec=std::vector<float>;using Clock=std::chrono::steady_clock;
struct FloatRowsView {
 const float*values;size_t count;
 const float*data()const{return values;}size_t size()const{return count;}
 bool empty()const{return count==0;}
 const float*begin()const{return values;}const float*end()const{return values+count;}
 float operator[](size_t i)const{return values[i];}
};
inline double seconds(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
struct PhaseTimer {std::map<std::string,double>&totals;std::string name;Clock::time_point start=Clock::now();PhaseTimer(std::map<std::string,double>&t,std::string n):totals(t),name(std::move(n)){}~PhaseTimer(){totals[name]+=seconds(start);}};
inline float bf(float value){return bf_round(value);}
inline float hf(float value){return half_round(value);}
inline float sigmoid(float value){return 1.f/(1.f+std::exp(-value));}
class Pool {
 std::vector<std::thread>workers;std::mutex mutex;std::condition_variable ready,finished;
 std::function<void(size_t)>job;std::atomic<size_t>next{0};size_t count=0,chunk=1,max_chunk=1,serial_limit=32;unsigned generation=0,remaining=0;bool stop=false;size_t inline_limit=0;std::exception_ptr error;
 void work(){try{for(;;){size_t i=next.fetch_add(chunk,std::memory_order_relaxed);if(i>=count)break;for(size_t end=std::min(count,i+chunk);i<end;i++)job(i);}}catch(...){std::lock_guard<std::mutex>lock(mutex);if(!error)error=std::current_exception();next=count;}}
public:
 explicit Pool(unsigned threads=8){inline_limit=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_POOL_INLINE_SINGLE")?1:0;if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_POOL_INLINE_MAX")){inline_limit=std::stoul(v);if(!inline_limit||inline_limit>4)throw std::runtime_error("CPU pool inline maximum outside 1..4");}if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_POOL_SERIAL_LIMIT")){serial_limit=std::stoul(v);if(!serial_limit||serial_limit>4096)throw std::runtime_error("CPU pool serial limit outside 1..4096");}if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_POOL_GRAIN")){max_chunk=std::stoul(v);if(!max_chunk||max_chunk>256)throw std::runtime_error("CPU pool grain outside 1..256");}if(!threads||threads>8)throw std::runtime_error("Native CPU threads must be 1..8");for(unsigned i=1;i<threads;i++)workers.emplace_back([this]{unsigned seen=0;for(;;){std::unique_lock<std::mutex>lock(mutex);ready.wait(lock,[&]{return stop||generation!=seen;});if(stop)return;seen=generation;lock.unlock();work();lock.lock();if(--remaining==0)finished.notify_one();}});}
 void run(size_t n,std::function<void(size_t)>fn,bool force=false){if((inline_limit&&n<=inline_limit)||(n<serial_limit&&!force)){for(size_t i=0;i<n;i++)fn(i);return;}std::unique_lock<std::mutex>lock(mutex);job=std::move(fn);count=n;chunk=std::min(max_chunk,std::max(size_t(1),n/((workers.size()+1)*8)));next=0;error=nullptr;remaining=workers.size();generation++;ready.notify_all();lock.unlock();work();lock.lock();finished.wait(lock,[&]{return remaining==0;});job={};if(error)std::rethrow_exception(error);}
 ~Pool(){{std::lock_guard<std::mutex>lock(mutex);stop=true;}ready.notify_all();for(auto&worker:workers)worker.join();}
};
struct Context {
 ggml_context*ctx=nullptr;ggml_backend_buffer_t buffer=nullptr;
 explicit Context(size_t bytes=1024*1024){ggml_init_params params{bytes,nullptr,true};ctx=ggml_init(params);if(!ctx)throw std::runtime_error("Native model graph context allocation failed");}
 ~Context(){if(buffer)ggml_backend_buffer_free(buffer);if(ctx)ggml_free(ctx);}
 Context(const Context&)=delete;
 void allocate(ggml_backend_t backend){buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);if(!buffer)throw std::runtime_error("Native model tensor buffer allocation failed");}
};
struct CachedJointGraph {
 Context storage{256*1024};ggml_cgraph*graph=nullptr;ggml_tensor*x=nullptr;std::vector<ggml_tensor*>ys;
};
struct RoutedHC {
 ggml_tensor *up=nullptr,*down=nullptr;
 std::vector<int32_t>candidates,selected;
 bool early=false;
 const float*values=nullptr;
};
struct CachedHCGraph {
 Context storage{256*1024};ggml_cgraph*graph=nullptr;
 ggml_tensor*input=nullptr,*norm_weights=nullptr,*output=nullptr,*inject=nullptr;std::vector<ggml_tensor*>projections;
 Vec shifted_weights;
 ggml_tensor *route_candidates=nullptr,*route_ids=nullptr,*routed_output=nullptr;
};
struct DenseWeight {
 Context storage{4096};ggml_tensor*tensor=nullptr;uint32_t rows=0,cols=0,padded=0;uint64_t used=0,cache_bytes=0;bool prefix_temporary=false;std::vector<uint8_t>prefix_metadata;
};
struct CachedDenseGraph {
 Context storage{65536};ggml_tensor *x=nullptr,*y=nullptr;ggml_cgraph *graph=nullptr;
};
struct CachedRoutedGraph {
 Context storage{65536};ggml_tensor *x=nullptr,*ids=nullptr,*y=nullptr,*mix=nullptr,*raw_y=nullptr;ggml_cgraph *graph=nullptr;
};
struct DenseSlab {
 ggml_backend_buffer_t buffer=nullptr;ggml_tallocr allocator{};size_t capacity=0;
 ~DenseSlab(){if(buffer)ggml_backend_buffer_free(buffer);}
};
struct Q3DeviceBank {
 std::unique_ptr<Context> storage;
 std::array<ggml_tensor*,2> tensors{};
 std::array<int,512> slots;
 std::array<uint32_t,512> ids;
 std::array<uint64_t,512> used{};
 Q3DeviceBank(){slots.fill(-1);ids.fill(512);}
};
class Runtime {
 std::map<const ggml_tensor*,std::unique_ptr<CachedRoutedGraph>> routed_graphs;
 std::map<std::pair<const ggml_tensor*,size_t>,std::unique_ptr<CachedRoutedGraph>> fused_routed_graphs;
 std::map<std::pair<const ggml_tensor*,size_t>,std::unique_ptr<CachedRoutedGraph>> q3_native_graphs;
 std::unique_ptr<Context> expert_activation_storage;ggml_tensor*expert_activation_table=nullptr;
 ggml_backend_buffer_t routed_graph_buffer=nullptr;
 std::vector<std::unique_ptr<DenseSlab>> dense_slabs;
 std::vector<std::unique_ptr<DenseSlab>> prefix_dense_slabs;
 std::map<std::string,std::unique_ptr<CachedDenseGraph>> dense_graphs;
 ggml_backend_buffer_t dense_graph_buffer=nullptr;
 ggml_gallocr_t hc_allocator=nullptr;unsigned hc_allocator_uses=0;ggml_backend_buffer_t scratch=nullptr;size_t scratch_bytes=0;unsigned scratch_uses=0;uint64_t tick=0,dense_bytes=0;std::map<std::string,std::unique_ptr<DenseWeight>>dense;
 std::map<std::string,std::unique_ptr<DenseWeight>>adapter_weights;
 std::map<std::string,Vec>raw;std::array<std::unique_ptr<Context>,2>expert_banks;std::array<ggml_tensor*,2>expert_tensors{};
public:
 std::map<std::string,std::unique_ptr<CachedJointGraph>>joint_graphs;
 std::map<std::string,std::unique_ptr<CachedHCGraph>>hc_graphs,hc_pair_graphs;ggml_backend_buffer_t hc_graph_buffer=nullptr,hc_admission_buffer=nullptr;
 const unsigned reference_attention_bf16=reference_attention_mode();
 const unsigned reference_moe=reference_moe_mode();
 const bool native_q3_a16=MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_A16")!=nullptr;
 const bool source_score_copy=MILLIE_VERIFY_ENV("MILLIE_Q3_SOURCE_SCORE_COPY")!=nullptr;
 bool native_tiled_experts=false;std::map<std::string,double>phases;J manifest,expert_index;Pool pool;Attention ops;millie_vk::DiskWeights disk;std::unique_ptr<millie_vk::DiskWeights>expert_disk;std::unique_ptr<millie_vk::DiskWeights>compact_disk;J compact_index;std::unique_ptr<BulkWeights>bulk;std::unique_ptr<BulkWeights>prepared_resident_bulk;std::atomic<uint64_t>prepared_resident_read_bytes{0},prepared_resident_converted_blobs{0};
 std::unique_ptr<BulkWeights>q3_native_bulk;J q3_native_index;
 std::unique_ptr<Q3ReadAhead>q3_read_ahead;
 std::array<std::unique_ptr<Q3DeviceBank>,48> q3_device_banks;
 std::vector<std::unique_ptr<DenseSlab>> q3_device_slabs;
 const unsigned q3_prefill_capacity=[](){
  const char*value=MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_CACHE_SLOTS");if(!value)return 0u;
  size_t consumed=0;unsigned long n=std::stoul(value,&consumed);if(consumed!=strlen(value)||(n!=64&&n!=128&&n!=256&&n!=512))throw std::runtime_error("Prefill cache slots must be64/128/256/512");return unsigned(n);
 }();
 bool q3_prefill_active=false;
 unsigned q3_prefill_layer=48;uint64_t q3_prefill_layer_resets=0,q3_prefill_peak_slab_bytes=0;
 std::unique_ptr<Q3DeviceBank>q3_prefill_bank;
 std::unique_ptr<uint8_t[]>q3_matrix_read_buffer;size_t q3_matrix_read_capacity=0;
 // Separate up/down banks: asynchronous CPU writers never touch the DSP reader's bank.
 struct MatrixPrepStats {double read=0,transcode=0;size_t bytes=0;};
 std::array<std::unique_ptr<Context>,2>q3_matrix_pipeline_storage;
 std::array<ggml_tensor*,2>q3_matrix_pipeline_weights{};
 std::unique_ptr<uint8_t[]>q3_matrix_pipeline_source;size_t q3_matrix_pipeline_capacity=0,q3_matrix_pipeline_prep_experts=512;
 std::unique_ptr<Pool>q3_matrix_pipeline_pool;std::future<MatrixPrepStats>q3_matrix_pipeline_pending;
 unsigned q3_matrix_pipeline_layer=48;bool q3_matrix_pipeline_down=false;
 unsigned q3_matrix_pipeline_last_layer=47;

 std::vector<std::unique_ptr<DenseSlab>>q3_prefill_slabs;

 uint64_t q3_device_tick=0,q3_device_misses=0,q3_device_hits=0,q3_device_weight_bytes=0;
 std::map<std::string,std::vector<uint8_t>> external_weights;
 std::atomic<uint64_t>read_bytes{0};uint64_t dense_limit=uint64_t(2048)*1024*1024,linear_calls=0;double weight_seconds=0,matrix_seconds=0;
 explicit Runtime(const std::string&model,const std::string&manifest_path):pool(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CPU_THREADS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CPU_THREADS")):8),disk(model,uint64_t(MILLIE_VERIFY_ENV("MILLIE_Q3_BULK_READ")?64:MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREPACKED_EXPERTS")?128:256)*1024*1024,64*1024){std::ifstream file(manifest_path);file>>manifest;if((reference_attention_bf16&4)&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_ATTENTION_OUT_HADAMARD"))throw std::runtime_error("Reference output BF16 requires explicit pre-Hadamard rounding");if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_CACHE_MIB"))dense_limit=std::stoull(v)*1024*1024;
  if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREPACKED_COMPACT_Q4")){
   std::string path=v;std::ifstream file(path+".json");file>>compact_index;struct stat source{},encoded{};
   if(stat(model.c_str(),&source)||stat((path+".bin").c_str(),&encoded)||compact_index.at("format")!="millie-compact-q4-128-v1"||compact_index.at("source_size")!=source.st_size||compact_index.at("source_mtime")!=source.st_mtime||compact_index.at("file_bytes")!=encoded.st_size)throw std::runtime_error("Compact prepack provenance mismatch");
   if(compact_index.at("tensors").size()!=133)throw std::runtime_error("Incomplete compact projection index");
   for(auto&item:compact_index.at("tensors").items()){
    const auto&t=manifest.at("tensors").at(item.key());const auto&e=item.value();auto shape=t.at("logical_shape").get<std::vector<uint32_t>>();
    if(!compact_q4_projection_name(item.key())||t.at("kind")!="q4"||shape.size()!=2||shape[0]%32||shape[1]%128||t.at("offset")!=e.at("source_offset")||t.at("nbytes")!=e.at("source_nbytes")||t.at("logical_shape")!=e.at("logical_shape")||e.at("nbytes").get<uint64_t>()!=uint64_t(shape[0]/32)*(shape[1]/128)*2368)throw std::runtime_error("Compact prepack tensor mismatch");
    uint64_t offset=e.at("offset"),bytes=e.at("nbytes");if(offset>uint64_t(encoded.st_size)||bytes>uint64_t(encoded.st_size)-offset)throw std::runtime_error("Compact prepack range");
   }
   compact_disk=std::make_unique<millie_vk::DiskWeights>(path+".bin",uint64_t(64)*1024*1024,64*1024);
  }
  if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREPACKED_EXPERTS")){std::string path=v;std::ifstream f(path+".json");f>>expert_index;native_tiled_experts=expert_index.at("format")=="millie-native-tiled-q2-v1";if(native_tiled_experts&&expert_index.at("layout_backend")!="llama-b11887-htp-v81")throw std::runtime_error("Native expert layout version mismatch");struct stat source{},encoded{};if(stat(model.c_str(),&source)||stat((path+".bin").c_str(),&encoded)||(!native_tiled_experts&&expert_index.at("format")!="millie-lossless-q2-v1")||expert_index.at("source_size")!=source.st_size||expert_index.at("source_mtime")!=source.st_mtime||expert_index.at("file_bytes")!=encoded.st_size)throw std::runtime_error("Prepacked expert provenance mismatch");
   if(expert_index.at("tensors").size()!=96)throw std::runtime_error("Incomplete prepacked expert index");for(auto&item:expert_index.at("tensors").items()){const auto&t=manifest.at("tensors").at(item.key());const auto&e=item.value();if(t.at("offset")!=e.at("source_offset")||t.at("nbytes")!=e.at("source_nbytes")||t.at("logical_shape")!=e.at("logical_shape")||e.at("nbytes").get<uint64_t>()!=t.at("nbytes").get<uint64_t>()/802*1152)throw std::runtime_error("Prepacked expert tensor mismatch");}
   expert_disk=std::make_unique<millie_vk::DiskWeights>(path+".bin",uint64_t(128)*1024*1024,64*1024);if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_BULK_EXPERT_READ")){if(!native_tiled_experts)throw std::runtime_error("Bulk reads require native tiled experts");bulk=std::make_unique<BulkWeights>(path+".bin");}
  }
  if(const char*value=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREPACKED_COMPACT_BOTH_EXPERTS")){
   if(!native_tiled_experts||!bulk||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_STABLE_EXPERT_SLOTS")||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BANKS")||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_ROUTED_EXPERTS")||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BATCH4")||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_ROUTED_EXPERTS"))throw std::runtime_error("Compact resident configuration unsupported");
   const std::string path=value,source=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREPACKED_EXPERTS");J prepared;std::ifstream f(path+".json");f>>prepared;struct stat original{},encoded{};
   if(stat((source+".bin").c_str(),&original)||stat((path+".bin").c_str(),&encoded)||prepared.at("format")!="millie-native-compact-both-v1"||prepared.at("up_expert_stride")!=millie_compact::original_bytes||prepared.at("up_expert_payload_bytes")!=millie_compact::payload_bytes||prepared.at("verified_up_experts")!=48*512||prepared.at("source_tiled_file_size")!=original.st_size||prepared.at("source_tiled_file_mtime")!=original.st_mtime||prepared.at("file_bytes")!=encoded.st_size||encoded.st_size!=original.st_size||prepared.at("expert_stride")!=millie_compact_down::original_bytes||prepared.at("expert_payload_bytes")!=millie_compact_down::payload_bytes||prepared.at("verified_experts")!=48*512||prepared.at("tensors")!=expert_index.at("tensors"))throw std::runtime_error("Compact resident provenance mismatch");
   prepared_resident_bulk=std::make_unique<BulkWeights>(path+".bin");
  }
  if(const char*value=MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_PREPACK")){
   if(!MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_TILES")||!MILLIE_VERIFY_ENV("MILLIE_Q3_DEVICE_CACHE")||expert_disk)throw std::runtime_error("Native Q3 prepack requires native device cache");
   std::string path=value;std::ifstream file(path+".json");file>>q3_native_index;struct stat original{},encoded{};
   if(stat(model.c_str(),&original)||stat((path+".bin").c_str(),&encoded)||q3_native_index.at("format")!="millie-q3-native-tiles-v1"||q3_native_index.at("model_sha256")!=manifest.at("model_sha256")||q3_native_index.at("source_size")!=original.st_size||q3_native_index.at("source_mtime")!=original.st_mtime||q3_native_index.at("file_bytes")!=encoded.st_size||q3_native_index.at("verified_experts")!=48*512*2||q3_native_index.at("full_write_readback_byte_equivalence")!=true||q3_native_index.at("tensors").size()!=96)throw std::runtime_error("Native Q3 prepack identity");
   for(unsigned layer=0;layer<48;layer++)for(unsigned phase=0;phase<2;phase++){
    std::string name="model.language_model.layers."+std::to_string(layer)+".mlp.experts."+(phase?"down_proj":"gate_up_proj");const auto&t=manifest.at("tensors").at(name);const auto&e=q3_native_index.at("tensors").at(name);uint64_t bytes=t.at("nbytes").get<uint64_t>()/1570*1600,offset=e.at("offset");
    if(t.at("kind")!="q3"||e.at("source_offset")!=t.at("offset")||e.at("source_nbytes")!=t.at("nbytes")||e.at("logical_shape")!=t.at("logical_shape")||e.at("nbytes")!=bytes||e.at("expert_stride")!=bytes/512||offset%4096||offset>uint64_t(encoded.st_size)||bytes>uint64_t(encoded.st_size)-offset)throw std::runtime_error("Native Q3 prepack tensor range");
   }
   q3_native_bulk=std::make_unique<BulkWeights>(path+".bin");
  }
  if(MILLIE_VERIFY_ENV("MILLIE_Q3_BULK_READ")){
   if(expert_disk||bulk)throw std::runtime_error("Q3 source bulk mode cannot use prepacked expert file");bulk=std::make_unique<BulkWeights>(model);
  }
 }
 ~Runtime(){q3_matrix_pipeline_clear(false);q3_device_clear();expert_activation_storage.reset();joint_graphs.clear();hc_pair_graphs.clear();hc_graphs.clear();if(hc_admission_buffer)ggml_backend_buffer_free(hc_admission_buffer);if(hc_graph_buffer)ggml_backend_buffer_free(hc_graph_buffer);clear_resident_graphs();dense_graphs.clear();if(dense_graph_buffer)ggml_backend_buffer_free(dense_graph_buffer);if(hc_allocator)ggml_gallocr_free(hc_allocator);for(auto&bank:expert_banks)bank.reset();adapter_weights.clear();dense.clear();dense_slabs.clear();prefix_dense_slabs.clear();if(scratch)ggml_backend_buffer_free(scratch);}
 void forget_routed_weights(const ggml_tensor*first,const ggml_tensor*second){
  ggml_backend_synchronize(ops.backend);
  for(auto it=fused_routed_graphs.begin();it!=fused_routed_graphs.end();)
   if(it->first.first==first||it->first.first==second)it=fused_routed_graphs.erase(it);else ++it;
  routed_graphs.erase(first);routed_graphs.erase(second);
 }
 void clear_resident_graphs(){for(auto it=hc_graphs.begin();it!=hc_graphs.end();)if(it->first.find("#routed:")!=std::string::npos)it=hc_graphs.erase(it);else ++it;fused_routed_graphs.clear();routed_graphs.clear();q3_native_graphs.clear();if(routed_graph_buffer){ggml_backend_buffer_free(routed_graph_buffer);routed_graph_buffer=nullptr;}}
 const ggml_tensor*existing_expert_bank(bool down)const{return expert_tensors[down];}
 ggml_tensor*expert_bank(bool down,uint32_t required=512){
  uint32_t capacity=512;if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_EXPERT_BANKS")){capacity=16;while(capacity<required)capacity*=2;if(capacity>512)throw std::runtime_error("Expert bank capacity outside model range");if(expert_banks[down]&&(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_REUSE_EXPERT_BANKS")?expert_tensors[down]->ne[2]<capacity:expert_tensors[down]->ne[2]!=capacity)){expert_banks[down].reset();expert_tensors[down]=nullptr;}}
  if(!native_tiled_experts)throw std::runtime_error("Native bank requires tiled experts");if(!expert_banks[down]){PhaseTimer timer(phases,"native_bank_initialize");expert_banks[down]=std::make_unique<Context>();auto&bank=*expert_banks[down];auto*w=ggml_new_tensor_3d(bank.ctx,GGML_TYPE_Q2_0,down?640:2560,down?2560:1280,capacity);bank.allocate(ops.backend);ggml_backend_buffer_set_usage(bank.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_REUSE_EXPERT_BANKS")){
   // Only explicitly filled active slots are referenced by the routed graph.
   using MarkNative=bool(*)(ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<MarkNative>(dlsym(lib,"ggml_backend_hexagon_millie_native_q2")):nullptr;if(!mark||!mark(w))throw std::runtime_error("Native Q2 bank factory unavailable");
  }else{std::vector<uint8_t>zeros(ggml_nbytes(w),0);ggml_backend_tensor_set(w,zeros.data(),0,zeros.size());}expert_tensors[down]=w;}return expert_tensors[down];
 }
 void pointwise(size_t count,const std::function<void(size_t,size_t)>&fn){
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PARALLEL_POINTWISE"))pool.run((count+4095)/4096,[&](size_t block){fn(block*4096,std::min(count,(block+1)*4096));});
  else fn(0,count);
 }
 void release_hc_scratch(){
  PhaseTimer timer(phases,"release_hc_scratch");
  // Only transient, synchronized HC graphs use this allocator. Cached small
  // graphs have separate storage; their state and buffers remain valid.
  if(hc_allocator){ggml_gallocr_free(hc_allocator);hc_allocator=nullptr;hc_allocator_uses=0;}
 }
 void release_prefill_scratch(){
  PhaseTimer timer(phases,"release_prefill_scratch");
  // Persistent recurrent and KV state live in Model's CPU vectors. These
  // synchronized backend allocations hold only replaceable graph scratch.
  if(hc_allocator){ggml_gallocr_free(hc_allocator);hc_allocator=nullptr;hc_allocator_uses=0;}
  if(scratch){ggml_backend_buffer_free(scratch);scratch=nullptr;scratch_bytes=0;scratch_uses=0;}
  ops.clear();if(ops.recurrent)ops.recurrent->clear();
 }
 void release_mtp_prefix_buffers(){ggml_backend_synchronize(ops.backend);release_prefill_scratch();for(auto&bank:expert_banks)bank.reset();expert_tensors={};}
 void reset_stats(){phases.clear();read_bytes=linear_calls=0;weight_seconds=matrix_seconds=0;disk.reset_stats();if(expert_disk)expert_disk->reset_stats();if(bulk)bulk->reset_stats();if(prepared_resident_bulk)prepared_resident_bulk->reset_stats();}
 void mark_compact_resident(ggml_tensor*w,unsigned down){
  if(!prepared_resident_bulk)return;
  if(down>1)throw std::runtime_error("Invalid compact expert phase");
  using Mark=bool(*)(ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static Mark markers[2]={lib?reinterpret_cast<Mark>(dlsym(lib,"ggml_backend_hexagon_millie_compact_q2")):nullptr,lib?reinterpret_cast<Mark>(dlsym(lib,"ggml_backend_hexagon_millie_compact_q2_down")):nullptr};auto mark=markers[down];
  if(!mark||!mark(w))throw std::runtime_error("Compact resident marker unavailable");
 }
 void read_resident_experts(const std::vector<millie_vk::DiskWeights::Range>&ranges){
  if(!prepared_resident_bulk){read_experts(ranges);return;}
  prepared_resident_bulk->read_many(ranges);uint64_t bytes=0;for(const auto&r:ranges)bytes+=r.bytes;prepared_resident_read_bytes.fetch_add(bytes,std::memory_order_relaxed);
 }
 void read_experts(const std::vector<millie_vk::DiskWeights::Range>&ranges){if(bulk)bulk->read_many(ranges);else (expert_disk?*expert_disk:disk).read_many(ranges);}
 void allocate_hc_graph(ggml_cgraph*graph,const char*phase="native_hc_allocation"){
  PhaseTimer timer(phases,phase);if(!hc_allocator||hc_allocator_uses>=128){if(hc_allocator)ggml_gallocr_free(hc_allocator);hc_allocator=ggml_gallocr_new(ggml_backend_get_default_buffer_type(ops.backend));hc_allocator_uses=0;}if(!hc_allocator||!ggml_gallocr_alloc_graph(hc_allocator,graph))throw std::runtime_error("Native HC graph allocation");hc_allocator_uses++;
 }
 void allocate_prefill_graph(Context&context,ggml_cgraph*graph,size_t rows){
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_SHARED_ARENA")){
   size_t minimum=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_SHARED_ARENA_MIN_ROWS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_SHARED_ARENA_MIN_ROWS")):8192;
   if(minimum<512||minimum>16384)throw std::runtime_error("Shared prefill arena minimum must be512..16384");
   if(rows>=minimum){
    // Large HC/dense calls are synchronous and return owned CPU outputs.
    // Reuse their graph allocator; no output view survives the next call.
    if(scratch){ggml_backend_buffer_free(scratch);scratch=nullptr;scratch_bytes=0;scratch_uses=0;}
    allocate_hc_graph(graph,"activation_allocation");return;
   }
  }
  allocate_scratch(context);
 }
 void allocate_scratch(Context&context){
  PhaseTimer timer(phases,"activation_allocation");if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_REUSE_ACTIVATIONS")){context.allocate(ops.backend);return;}
  auto type=ggml_backend_get_default_buffer_type(ops.backend);size_t needed=ggml_backend_alloc_ctx_tensors_from_buft_size(context.ctx,type);if(!needed)throw std::runtime_error("Native scratch size failed");
  // The backend retains per-tensor metadata until buffer destruction. Recycle
  // periodically to bound that metadata while amortizing FastRPC mappings.
  if(!scratch||needed>scratch_bytes||scratch_uses>=128){if(scratch)ggml_backend_buffer_free(scratch);scratch=nullptr;scratch_bytes=16*1024*1024;while(scratch_bytes<needed)scratch_bytes*=2;if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_TIGHT_SCRATCH")&&needed>size_t(512)*1024*1024)scratch_bytes=((needed+size_t(32)*1024*1024-1)/(size_t(32)*1024*1024))*(size_t(32)*1024*1024);scratch=ggml_backend_alloc_buffer(ops.backend,scratch_bytes);if(!scratch)throw std::runtime_error("Native scratch allocation failed");scratch_uses=0;}
  auto allocator=ggml_tallocr_new(scratch);for(auto*t=ggml_get_first_tensor(context.ctx);t;t=ggml_get_next_tensor(context.ctx,t)){if(t->data||t->view_src)throw std::runtime_error("Unexpected scratch alias");if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Native scratch tensor allocation failed");}scratch_uses++;
 }
 std::vector<uint8_t>read(const std::string&name,uint64_t start=0,uint64_t bytes=0){PhaseTimer timer(phases,"read_inclusive");const auto&t=manifest.at("tensors").at(name);uint64_t length=t.at("nbytes");if(!bytes)bytes=length-start;if(start>length||bytes>length-start)throw std::runtime_error("Weight read bounds: "+name);if(auto it=external_weights.find(name);it!=external_weights.end())return {it->second.begin()+start,it->second.begin()+start+bytes};std::vector<uint8_t>out(bytes);uint64_t offset=t.at("offset").get<uint64_t>()+start;disk.read_many({{offset,out.data(),size_t(bytes)}});read_bytes+=bytes;return out;}
 Vec decode(const std::string&name){const auto&t=manifest.at("tensors").at(name);auto bytes=read(name);auto shape=t.at("logical_shape").get<std::vector<size_t>>();size_t count=1;for(auto n:shape)count*=n;Vec out(count);std::string kind=t.at("kind"),type=t.at("ggml_type");
  if(kind=="raw"){if(type=="F32")memcpy(out.data(),bytes.data(),count*4);else if(type=="BF16"){for(size_t j=0;j<count;j++){uint16_t b;memcpy(&b,bytes.data()+j*2,2);uint32_t bits=uint32_t(b)<<16;memcpy(&out[j],&bits,4);}}else throw std::runtime_error("Unsupported raw tensor: "+name);}
  else{if(kind!="q4"&&kind!="ternary"&&kind!="binary"&&kind!="q3")throw std::runtime_error("Unsupported weight format: "+name);pool.run((count+4095)/4096,[&](size_t block){for(size_t j=block*4096;j<std::min(count,(block+1)*4096);j++)out[j]=native_unpack(bytes.data(),uint32_t(j),kind);});}return out;
 }
 const Vec&weight(const std::string&name){auto it=raw.find(name);if(it==raw.end())it=raw.emplace(name,decode(name)).first;return it->second;}
 Vec row(const std::string&name,uint64_t row_index){const auto&t=manifest.at("tensors").at(name);uint32_t width=t.at("logical_shape").at(1);uint64_t flat=row_index*width,sw=t.at("super_weights"),sb=t.at("super_bytes"),first=flat/sw,last=(flat+width+sw-1)/sw;auto bytes=read(name,first*sb,(last-first)*sb);Vec out(width);for(uint32_t j=0;j<width;j++)out[j]=bf(native_unpack(bytes.data(),uint32_t(flat-first*sw+j),t.at("kind")));return out;}
 std::vector<Vec>rows(const std::vector<std::pair<std::string,uint64_t>>&requests){
  PhaseTimer timer(phases,"batched_row_gather");struct Row{uint32_t width,first;std::string kind;std::vector<uint8_t>bytes;};std::vector<Row>packed;packed.reserve(requests.size());std::vector<millie_vk::DiskWeights::Range>ranges;ranges.reserve(requests.size());
  for(auto&request:requests){const auto&t=manifest.at("tensors").at(request.first);uint32_t width=t.at("logical_shape").at(1);if(request.second>=t.at("logical_shape").at(0).get<uint64_t>())throw std::runtime_error("Embedding row outside tensor");uint64_t flat=request.second*width,sw=t.at("super_weights"),sb=t.at("super_bytes"),first=flat/sw,last=(flat+width+sw-1)/sw;packed.push_back({width,uint32_t(flat-first*sw),t.at("kind").get<std::string>(),std::vector<uint8_t>((last-first)*sb)});auto&row=packed.back();ranges.push_back({t.at("offset").get<uint64_t>()+first*sb,row.bytes.data(),row.bytes.size()});read_bytes+=row.bytes.size();}
  disk.read_many(ranges);std::vector<Vec>out(requests.size());pool.run(requests.size(),[&](size_t index){const auto&row=packed[index];out[index].resize(row.width);for(uint32_t j=0;j<row.width;j++)out[index][j]=bf(native_unpack(row.bytes.data(),row.first+j,row.kind));});return out;
 }
 bool small_batch_seen=false;size_t current_batch_tokens=0;
 bool compact_projection_name(const std::string&name)const{
  return (MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_HEAD")&&name=="lm_head.weight")||
   (MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_OUTPUTS")&&(name.find(".linear_attn.out_proj.weight")!=std::string::npos||name.find(".self_attn.o_proj.weight")!=std::string::npos))||
   (MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_INPUTS")&&(name.find(".linear_attn.in_proj_qkv.weight")!=std::string::npos||name.find(".linear_attn.in_proj_z.weight")!=std::string::npos||name.find(".self_attn.q_proj.weight")!=std::string::npos));
 }
 void reuse_prefix_dense(){
  struct Reuse {std::string key,name;DenseWeight*weight;};std::vector<Reuse>work;
  for(auto&entry:dense)if(entry.second->prefix_temporary){
   auto&w=*entry.second;
   if(std::string(ggml_type_name(w.tensor->type))!="millie_q4g16_a8"||w.rows%32||w.cols%128||w.rows!=w.padded||w.prefix_metadata.size()!=size_t(w.rows/32)*(w.cols/128)*320)throw std::runtime_error("Prefix reuse requires original tiled Q4 A8 weights and metadata");
   bool owned=false;for(auto&slab:prefix_dense_slabs)owned|=w.tensor->buffer==slab->buffer;if(!owned)throw std::runtime_error("Prefix reuse slab ownership");
   auto name=entry.first.substr(0,entry.first.find('#'));if(dense.count(name+"#compact128"))throw std::runtime_error("Compact projection already exists before prefix reuse");
   work.push_back({entry.first,std::move(name),&w});
  }
  auto started=Clock::now();
  pool.run(work.size(),[&](size_t i){auto&w=*work[i].weight;compact_q4_in_place(static_cast<uint8_t*>(w.tensor->data),size_t(w.rows/32)*(w.cols/128),w.prefix_metadata);});
  uint64_t bytes=0;
  for(auto&item:work){
   auto&old=*item.weight;size_t packed_bytes=size_t(old.rows/32)*(old.cols/128)*2368;
   if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VERIFY_PREFIX_REUSE")){
    if(!compact_disk)throw std::runtime_error("Prefix reuse verification requires prepacked reference");
    const auto&entry=compact_index.at("tensors").at(item.name);std::vector<uint8_t>reference(packed_bytes);compact_disk->read_many({{entry.at("offset").get<uint64_t>(),reference.data(),packed_bytes}});
    if(memcmp(reference.data(),old.tensor->data,packed_bytes))throw std::runtime_error("In-place compact weight mismatch: "+item.name);
   }
   auto weight=std::make_unique<DenseWeight>();weight->rows=weight->padded=old.rows;weight->cols=old.cols;weight->cache_bytes=old.cache_bytes;weight->used=++tick;
   weight->tensor=ggml_new_tensor_2d(weight->storage.ctx,GGML_TYPE_I32,size_t(old.cols/128)*592,old.rows/32);ggml_set_name(weight->tensor,item.name.c_str());
   if(ggml_backend_tensor_alloc(old.tensor->buffer,weight->tensor,old.tensor->data)!=GGML_STATUS_SUCCESS)throw std::runtime_error("In-place compact tensor binding failed");
   // Initialize backend weight flags without re-copying the already coherent
   // shared buffer. I32 weights have no backend packing transform.
   uint8_t first=*static_cast<uint8_t*>(weight->tensor->data);ggml_backend_tensor_set(weight->tensor,&first,0,1);
   bytes+=packed_bytes;dense.erase(item.key);dense.emplace(item.name+"#compact128",std::move(weight));
  }
  phases["compact_prefix_reuse"]+=seconds(started);
  std::cerr<<"compact-prefix-reuse "<<J{{"weights",work.size()},{"packed_bytes",bytes},{"seconds",seconds(started)},{"verified",MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VERIFY_PREFIX_REUSE")!=nullptr}}.dump()<<std::endl;
 }
 void begin_batch(size_t tokens){
  if(!small_batch_seen&&tokens==1&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RELEASE_PREFIX_DENSE")){
   bool temporary=false;for(auto&entry:dense)temporary|=entry.second->prefix_temporary;
   if(temporary){
    if(!dense_graphs.empty()||!joint_graphs.empty()||!hc_graphs.empty()||!hc_pair_graphs.empty())throw std::runtime_error("Prefix weight release requires no cached dense graphs");
    ggml_backend_synchronize(ops.backend);if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_REUSE_PREFIX_DENSE")){reuse_prefix_dense();}else{uint64_t released=0;size_t count=0;
    for(auto it=dense.begin();it!=dense.end();){
     if(it->second->prefix_temporary){bool owned=false;for(auto&slab:prefix_dense_slabs)owned|=it->second->tensor->buffer==slab->buffer;if(!owned)throw std::runtime_error("Temporary prefix weight must belong to prefix slabs");released+=it->second->cache_bytes;dense_bytes-=it->second->cache_bytes;it=dense.erase(it);count++;}else ++it;
    }
    size_t capacity=0;for(auto&slab:prefix_dense_slabs)capacity+=slab->capacity;prefix_dense_slabs.clear();
    std::cerr<<"compact-prefix-release "<<J{{"weights",count},{"bytes",released},{"slab_bytes",capacity}}.dump()<<std::endl;
    }
   }
  }
  if(tokens<=8)small_batch_seen=true;
  current_batch_tokens=tokens;scalar_decode=tokens==1;
 }
 void allocate_dense_storage(DenseWeight&w){
  // Keep initial large-prefix copies in their own slabs. The scalar transition
  // releases this group only before any small-batch graph has been cached.
  w.prefix_temporary=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RELEASE_PREFIX_DENSE")&&!small_batch_seen&&current_batch_tokens>8&&w.tensor->type!=GGML_TYPE_I32&&compact_projection_name(ggml_get_name(w.tensor));
  auto&slabs=w.prefix_temporary?prefix_dense_slabs:dense_slabs;
  if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_SLABS")){w.storage.allocate(ops.backend);w.cache_bytes=ggml_backend_buffer_get_size(w.storage.buffer);return;}
  const size_t alignment=ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(ops.backend));
  const size_t bytes=ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(ops.backend),w.tensor);
  const size_t needed=(bytes+alignment-1)/alignment*alignment;
  if(slabs.empty()||slabs.back()->allocator.offset+needed>slabs.back()->capacity){
   auto slab=std::make_unique<DenseSlab>();slab->capacity=std::max(size_t(128)*1024*1024,(needed+65535)/65536*65536);
   slab->buffer=ggml_backend_alloc_buffer(ops.backend,slab->capacity);if(!slab->buffer)throw std::runtime_error("Dense slab allocation failed");
   ggml_backend_buffer_set_usage(slab->buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);slab->allocator=ggml_tallocr_new(slab->buffer);slabs.push_back(std::move(slab));
  }
  if(ggml_tallocr_alloc(&slabs.back()->allocator,w.tensor)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Dense slab tensor allocation failed");
  w.cache_bytes=needed;
 }
 bool scalar_decode=false;
 DenseWeight&dense_weight(const std::string&name,bool tiled){
  if(scalar_decode&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_INPUTS")&&(name.find(".linear_attn.in_proj_qkv.weight")!=std::string::npos||name.find(".linear_attn.in_proj_z.weight")!=std::string::npos||name.find(".self_attn.q_proj.weight")!=std::string::npos))return compact_q4_weight(name);

  bool compact=tiled&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NATIVE_Q4")&&manifest.at("tensors").at(name).at("kind")=="q4";if(compact)if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_F16_DENSE_MAX_ELEMENTS")){const auto&shape=manifest.at("tensors").at(name).at("logical_shape");compact=shape.at(0).get<uint64_t>()*shape.at(1).get<uint64_t>()>std::stoull(v);}
  if(compact&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_F16_HC")&&name.find(".input_mix_weight_")!=std::string::npos)compact=false;
  const bool expanded=compact&&current_batch_tokens<=5&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_A8")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_EXPAND_Q4_HC")&&name.find(".input_mix_weight_")!=std::string::npos;
  auto cache_key=name+(compact?(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_A8")?"#millie-q4-a8":"#millie-q4"):tiled?"#tiled":"#row-major");if(expanded)cache_key+="#expanded";auto it=dense.find(cache_key);if(it!=dense.end()){it->second->used=++tick;return *it->second;}
  auto start=Clock::now();auto shape=manifest.at("tensors").at(name).at("logical_shape").get<std::vector<uint32_t>>();if(shape.size()!=2||shape[1]%32)throw std::runtime_error("Native dense shape unsupported: "+name);
  uint64_t bytes=uint64_t((shape[0]+31)/32*32)*shape[1]*(expanded?36:compact?20:64)/32;
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_SLABS")&&dense_bytes+bytes>dense_limit)throw std::runtime_error("Dense slabs require the complete dense working set to fit the cache limit");
  while(!dense.empty()&&dense_bytes+bytes>dense_limit){auto victim=std::min_element(dense.begin(),dense.end(),[](auto&a,auto&b){return a.second->used<b.second->used;});dense_bytes-=victim->second->cache_bytes;dense_graphs.clear();if(dense_graph_buffer){ggml_backend_buffer_free(dense_graph_buffer);dense_graph_buffer=nullptr;}dense.erase(victim);}
  auto w=std::make_unique<DenseWeight>();w->rows=shape[0];w->cols=shape[1];w->padded=(w->rows+31)/32*32;w->used=++tick;
  auto prepare_start=Clock::now();
  if(compact){
   auto packed=read(name);if(packed.size()/290*512!=size_t(w->rows)*w->cols)throw std::runtime_error("Native Q4 extent mismatch");
   std::vector<uint8_t>encoded(size_t(w->padded)*w->cols/32*20,0);
   pool.run((packed.size()/290+31)/32,[&](size_t group){for(size_t packet=group*32;packet<std::min(packed.size()/290,(group+1)*32);packet++)q4_packet_group16(packed.data()+packet*290,encoded.data()+packet*320);});
   if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_REUSE_PREFIX_DENSE")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RELEASE_PREFIX_DENSE")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_A8")&&!small_batch_seen&&current_batch_tokens>8&&compact_projection_name(name))w->prefix_metadata=compact_q4_metadata(packed,w->rows,w->cols,pool);
   std::vector<uint8_t>().swap(packed);
   if(expanded){std::vector<uint8_t>wide(encoded.size()/20*36);pool.run(encoded.size()/20,[&](size_t block){const auto*src=encoded.data()+block*20;auto*dst=wide.data()+block*36;memcpy(dst,src,4);for(size_t j=0;j<16;j++){dst[4+j]=uint8_t(int(src[4+j]&15)*2-15);dst[20+j]=uint8_t(int(src[4+j]>>4)*2-15);}});encoded=std::move(wide);}
   phases["dense_read_decode"]+=seconds(prepare_start);auto upload_start=Clock::now();
   using Factory=ggml_tensor*(*)(ggml_context*,int64_t,int64_t);static void*library=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto factory=library?reinterpret_cast<Factory>(dlsym(library,MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_A8")?"ggml_backend_hexagon_millie_q4_a8_weight":"ggml_backend_hexagon_millie_q4_weight")):nullptr;
   static auto expanded_factory=library?reinterpret_cast<Factory>(dlsym(library,"ggml_backend_hexagon_millie_q4_a8_exp_weight")):nullptr;auto selected_factory=expanded?expanded_factory:factory;if(!selected_factory)throw std::runtime_error("Native Millie Q4 factory unavailable");w->tensor=selected_factory(w->storage.ctx,w->cols,w->padded);ggml_set_name(w->tensor,name.c_str());allocate_dense_storage(*w);ggml_backend_buffer_set_usage(w->tensor->buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);ggml_backend_tensor_set(w->tensor,encoded.data(),0,encoded.size());
   if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VERIFY_Q4_PACK")){std::vector<uint8_t>roundtrip(encoded.size());ggml_backend_tensor_get(w->tensor,roundtrip.data(),0,roundtrip.size());if(roundtrip!=encoded)throw std::runtime_error("Native Millie Q4 repack roundtrip mismatch");}
   phases["dense_allocation_upload"]+=seconds(upload_start);dense_bytes+=w->cache_bytes;auto&result=*w;dense.emplace(cache_key,std::move(w));weight_seconds+=seconds(start);return result;
  }
  std::vector<_Float16>half(size_t(w->padded)*w->cols,0);
  if(manifest.at("tensors").at(name).at("kind")=="q4"){auto packed=read(name);if(packed.size()/290*512!=size_t(w->rows)*w->cols)throw std::runtime_error("Native Q4 extent mismatch");pool.run((packed.size()/290+31)/32,[&](size_t group){for(size_t packet=group*32;packet<std::min(packed.size()/290,(group+1)*32);packet++)q4_packet_half(packed.data()+packet*290,half.data()+packet*512);});}
  else{auto values=decode(name);pool.run((values.size()+4095)/4096,[&](size_t block){for(size_t j=block*4096;j<std::min(values.size(),(block+1)*4096);j++)half[j]=(_Float16)values[j];});}
  phases["dense_read_decode"]+=seconds(prepare_start);auto upload_start=Clock::now();w->tensor=ggml_new_tensor_2d(w->storage.ctx,GGML_TYPE_F16,w->cols,w->padded);ggml_set_name(w->tensor,name.c_str());allocate_dense_storage(*w);if(tiled)ggml_backend_buffer_set_usage(w->tensor->buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);ggml_backend_tensor_set(w->tensor,half.data(),0,half.size()*2);phases["dense_allocation_upload"]+=seconds(upload_start);dense_bytes+=w->cache_bytes;auto&result=*w;dense.emplace(cache_key,std::move(w));weight_seconds+=seconds(start);return result;
 }
 DenseWeight&compact_q4_weight(const std::string&name){
  if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_SLABS")||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_A8"))throw std::runtime_error("Compact Q4 requires non-evicting slabs and A8");
  const auto key=name+"#compact128";auto found=dense.find(key);if(found!=dense.end())return *found->second;
  const auto shape=manifest.at("tensors").at(name).at("logical_shape").get<std::vector<uint32_t>>();uint32_t rows=shape[0],cols=shape[1];
  if(rows%32||cols%128||manifest.at("tensors").at(name).at("kind")!="q4")throw std::runtime_error("Compact Q4 weight shape");
  size_t bytes=size_t(rows/32)*(cols/128)*2368;if(dense_bytes+bytes>dense_limit)throw std::runtime_error("Compact Q4 exceeds dense cache limit");auto start=Clock::now();std::vector<uint8_t>packed;
  if(compact_disk){
   PhaseTimer timer(phases,"compact_prepacked_read");const auto&entry=compact_index.at("tensors").at(name);
   if(entry.at("nbytes").get<uint64_t>()!=bytes)throw std::runtime_error("Compact prepacked weight extent");
   packed.resize(bytes);compact_disk->read_many({{entry.at("offset").get<uint64_t>(),packed.data(),bytes}});read_bytes+=bytes;
  }else{auto raw=read(name);packed=pack_compact_q4(raw,rows,cols,pool);}
  phases["dense_read_decode"]+=seconds(start);auto upload=Clock::now();
  auto weight=std::make_unique<DenseWeight>();weight->rows=weight->padded=rows;weight->cols=cols;weight->used=++tick;weight->tensor=ggml_new_tensor_2d(weight->storage.ctx,GGML_TYPE_I32,size_t(cols/128)*592,rows/32);ggml_set_name(weight->tensor,name.c_str());allocate_dense_storage(*weight);ggml_backend_tensor_set(weight->tensor,packed.data(),0,packed.size());dense_bytes+=weight->cache_bytes;phases["dense_allocation_upload"]+=seconds(upload);weight_seconds+=seconds(start);auto&result=*weight;dense.emplace(key,std::move(weight));return result;
 }
 std::pair<ggml_tensor*,ggml_tensor*>compact_dual_product(ggml_context*ctx,ggml_tensor*first,ggml_tensor*second,ggml_tensor*x){
  using Factory=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*,ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto factory=lib?reinterpret_cast<Factory>(dlsym(lib,"ggml_backend_hexagon_millie_q4_compact_dual")):nullptr;
  if(!factory||first->type!=GGML_TYPE_I32||second->type!=GGML_TYPE_I32||x->ne[1]!=1)throw std::runtime_error("Compact dual projection factory");auto*y=factory(ctx,first,second,x);int64_t a=first->ne[1]*32,b=second->ne[1]*32;
  return {ggml_view_2d(ctx,y,a,1,a*4,0),ggml_view_2d(ctx,y,b,1,b*4,a*4)};
 }
 ggml_tensor*dense_product(ggml_context*ctx,ggml_tensor*w,ggml_tensor*x){
  if(w->type!=GGML_TYPE_I32)return ggml_mul_mat(ctx,w,x);
  using Factory=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto factory=lib?reinterpret_cast<Factory>(dlsym(lib,"ggml_backend_hexagon_millie_q4_compact_probe")):nullptr;if(!factory||x->ne[1]!=1)throw std::runtime_error("Compact Q4 product requires scalar input");return factory(ctx,w,x);
 }
 Vec cached_linear(const Vec&input,const std::string&name,DenseWeight&w,bool rounded){
  const size_t n=input.size()/w.cols;const std::string key=name+"#"+std::to_string(n);
  auto found=dense_graphs.find(key);
  if(found==dense_graphs.end()){
   auto entry=std::make_unique<CachedDenseGraph>();auto*ctx=entry->storage.ctx;
   entry->x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,w.cols,n);ggml_set_input(entry->x);
   if(w.tensor->type==GGML_TYPE_I32){using Factory=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto factory=lib?reinterpret_cast<Factory>(dlsym(lib,"ggml_backend_hexagon_millie_q4_compact_probe")):nullptr;if(!factory||n!=1)throw std::runtime_error("Compact Q4 scalar factory");entry->y=factory(ctx,w.tensor,entry->x);}else entry->y=ggml_mul_mat(ctx,w.tensor,entry->x);ggml_set_output(entry->y);
   if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),entry->y))throw std::runtime_error("Cached dense unsupported");
   entry->graph=ggml_new_graph_custom(ctx,32,false);ggml_build_forward_expand(entry->graph,entry->y);
   if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_SHARED_GRAPH_BUFFER")){
    constexpr size_t capacity=16*1024*1024;
    auto type=ggml_backend_get_default_buffer_type(ops.backend);
    size_t needed=ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,type);
    if(needed>capacity)throw std::runtime_error("Cached dense graph exceeds shared activation buffer");
    if(!dense_graph_buffer){dense_graph_buffer=ggml_backend_alloc_buffer(ops.backend,capacity);if(!dense_graph_buffer)throw std::runtime_error("Cached dense shared buffer allocation");}
    // Sequential graph calls consume their output before the next upload.
    // Preserve tensor addresses across calls while sharing the same storage.
    auto allocator=ggml_tallocr_new(dense_graph_buffer);
    for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t))if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Cached dense shared tensor allocation");
   }else entry->storage.allocate(ops.backend);
   using MarkStatic=void(*)(ggml_cgraph*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<MarkStatic>(dlsym(lib,"ggml_backend_hexagon_millie_static_graph")):nullptr;
   if(!mark)throw std::runtime_error("Static graph backend factory unavailable");mark(entry->graph);
   found=dense_graphs.emplace(key,std::move(entry)).first;
  }
  auto&e=*found->second;auto start=Clock::now();ggml_backend_tensor_set(e.x,input.data(),0,input.size()*4);
  auto compute_start=Clock::now();if(ggml_backend_graph_compute(ops.backend,e.graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Cached dense compute failed");ggml_backend_synchronize(ops.backend);
  phases["dense_compute"]+=seconds(compute_start);if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PROFILE_DENSE"))phases["dense_op:"+name]+=seconds(compute_start);
  const auto*source=static_cast<const float*>(e.y->data);
  const size_t output_rows=(name=="lm_head.weight"&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HEAD_DIRECT_COMPACT"))?std::min(size_t(w.rows),size_t(248320)):size_t(w.rows);
  Vec output(n*output_rows);
  for(size_t t=0;t<n;++t){if(rounded)copy_bf16_rounded(source+t*w.padded,output.data()+t*output_rows,output_rows);else memcpy(output.data()+t*output_rows,source+t*w.padded,output_rows*sizeof(float));}
  matrix_seconds+=seconds(start);linear_calls++;return output;
 }
 Vec linear(const Vec&input,const std::string&name,bool rounded=true,size_t split_block=0,Vec*second=nullptr){PhaseTimer timer(phases,"linear_inclusive");
  if(split_block){size_t cols=manifest.at("tensors").at(name).at("logical_shape").at(1),rows=manifest.at("tensors").at(name).at("logical_shape").at(0);if(!second||second==&input||input.size()/cols<=8||rows%(2*split_block)||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NPU_DENSE_ROUND"))throw std::runtime_error("Split dense output extent or mode");}
  if((MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_HEAD")&&name=="lm_head.weight")||(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_OUTPUTS")&&(name.find(".linear_attn.out_proj.weight")!=std::string::npos||name.find(".self_attn.o_proj.weight")!=std::string::npos))){size_t cols=manifest.at("tensors").at(name).at("logical_shape").at(1);if(input.size()==cols){auto&w=compact_q4_weight(name);return cached_linear(input,name+"#compact128",w,rounded);}}

  if(const char*v=(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX")&&manifest.at("tensors").at(name).at("kind")=="q4")?nullptr:MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PAD_SMALL")){size_t cols=manifest.at("tensors").at(name).at("logical_shape").at(1),rows=manifest.at("tensors").at(name).at("logical_shape").at(0),n=input.size()/cols,padded=std::stoul(v);if(!n||input.size()%cols||padded<8||padded>32)throw std::runtime_error("Invalid small dense padding");if(n<padded){Vec x(padded*cols);std::copy(input.begin(),input.end(),x.begin());auto y=linear(x,name,rounded);y.resize(n*rows);return y;}}

  uint32_t logical_cols=manifest.at("tensors").at(name).at("logical_shape").at(1);if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_TRACE_OPS"))std::cerr<<"native-linear-begin name="<<name<<" n="<<input.size()/logical_cols<<" dense_bytes="<<dense_bytes<<"\n";auto&w=dense_weight(name,input.size()/logical_cols>1||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX"));if(input.size()%w.cols)throw std::runtime_error("Native linear input shape: "+name);uint32_t n=input.size()/w.cols;if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CACHE_DENSE_GRAPHS")&&n<=8&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NPU_DENSE_ROUND"))return cached_linear(input,name,w,rounded);Context context;auto*x=ggml_new_tensor_2d(context.ctx,GGML_TYPE_F32,w.cols,n);ggml_set_input(x);auto*y=dense_product(context.ctx,w.tensor,x);bool npu_round=rounded&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NPU_DENSE_ROUND");if(npu_round)y=ggml_cast(context.ctx,y,GGML_TYPE_BF16);ggml_set_output(y);
  if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),y))throw std::runtime_error("Native dense operation unsupported: "+name);
  auto*graph=ggml_new_graph_custom(context.ctx,32,false);ggml_build_forward_expand(graph,y);allocate_prefill_graph(context,graph,n);auto start=Clock::now();ggml_backend_tensor_set(x,input.data(),0,input.size()*4);phases["dense_input_upload"]+=seconds(start);auto compute_start=Clock::now();if(ggml_backend_graph_compute(ops.backend,graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Native linear execution failed: "+name);ggml_backend_synchronize(ops.backend);phases["dense_compute"]+=seconds(compute_start);if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PROFILE_DENSE"))phases["dense_op:"+name]+=seconds(compute_start);auto get_start=Clock::now();
  if(npu_round){if(y->type!=GGML_TYPE_BF16||!ggml_is_contiguous(y)||!y->data)throw std::runtime_error("Native rounded output layout unsupported");auto round_start=Clock::now();const auto*source=static_cast<const uint16_t*>(y->data);Vec output(size_t(n)*w.rows);pool.run(n,[&](size_t t){for(uint32_t row=0;row<w.rows;row++){uint32_t bits=uint32_t(source[t*w.padded+row])<<16;memcpy(output.data()+t*w.rows+row,&bits,4);}});phases["dense_bf16_expand"]+=seconds(round_start);matrix_seconds+=seconds(start);linear_calls++;return output;}
  Vec padded;const float*source=nullptr;
  // The Hexagon backend exposes its CPU-mapped FastRPC allocation through data.
  // Computation has synchronized above; keep the graph and scratch alive until
  // every CPU reader finishes. Only contiguous F32 activation outputs qualify.
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DIRECT_DENSE_OUTPUT")){if(y->type!=GGML_TYPE_F32||!ggml_is_contiguous(y)||!y->data)throw std::runtime_error("Direct dense output layout unsupported");source=static_cast<const float*>(y->data);}
  else{padded.resize(size_t(n)*w.padded);ggml_backend_tensor_get(y,padded.data(),0,padded.size()*4);source=padded.data();}
  phases["dense_output_download"]+=seconds(get_start);auto round_start=Clock::now();
  if(split_block){
   // Split the synchronized backend output directly into two row-major arrays.
   // Rounding is identical to the ordinary output path; no combined host copy.
   size_t width=w.rows/2;Vec output(size_t(n)*width);second->resize(size_t(n)*width);
   bool vector_round=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VECTOR_DENSE_ROUND")!=nullptr;
   pool.run(n,[&](size_t t){for(size_t first=0;first<width;first+=split_block){
    const float*src=source+t*w.padded+first*2;
    float*a=output.data()+t*width+first,*b=second->data()+t*width+first;
    if(vector_round&&rounded){copy_bf16_rounded(src,a,split_block);copy_bf16_rounded(src+split_block,b,split_block);}
    else for(size_t j=0;j<split_block;j++){a[j]=rounded?bf(src[j]):src[j];b[j]=rounded?bf(src[split_block+j]):src[split_block+j];}
   }});
   phases["dense_output_round"]+=seconds(round_start);matrix_seconds+=seconds(start);linear_calls++;return output;
  }
  Vec output(size_t(n)*w.rows);bool vector_round=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VECTOR_DENSE_ROUND")!=nullptr;uint32_t grain=1;if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_ROUND_GRAIN")){grain=std::stoul(v);if(!grain||grain>256)throw std::runtime_error("Dense rounding grain outside 1..256");grain=std::min(grain,std::max(1u,n/32));}pool.run((n+grain-1)/grain,[&](size_t task){for(size_t t=task*grain;t<std::min<size_t>(n,(task+1)*grain);t++){if(vector_round){if(rounded)copy_bf16_rounded(source+t*w.padded,output.data()+t*w.rows,w.rows);else memcpy(output.data()+t*w.rows,source+t*w.padded,size_t(w.rows)*4);}else for(uint32_t row=0;row<w.rows;row++){float value=source[t*w.padded+row];output[t*w.rows+row]=rounded?bf(value):value;}}});phases["dense_output_round"]+=seconds(round_start);matrix_seconds+=seconds(start);linear_calls++;return output;
 }
 std::vector<Vec> cached_joint_linear(const Vec&input,const std::vector<std::string>&names,const std::vector<DenseWeight*>&weights){
  if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_SLABS"))throw std::runtime_error("Joint graph cache requires non-evicting dense slabs");
  const size_t n=input.size()/weights[0]->cols;bool mixed=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_JOINT_INDIVIDUAL_PADDING")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX");std::string key=std::to_string(n)+(mixed?"#individual":"");for(auto&name:names)key+="#"+name;for(auto*w:weights)if(w->tensor->type==GGML_TYPE_I32){key+="#compact128";break;}if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_DUAL"))key+="#dual";
  auto&slot=joint_graphs[key];
  if(!slot){
   auto entry=std::make_unique<CachedJointGraph>();auto*ctx=entry->storage.ctx;
   entry->x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,weights[0]->cols,n);ggml_set_input(entry->x);entry->graph=ggml_new_graph_custom(ctx,64,false);
   ggml_tensor*padded_input=nullptr;size_t pad=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PAD_SMALL")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PAD_SMALL")):n;
   auto append_projection=[&](ggml_tensor*y){ggml_set_output(y);entry->ys.push_back(y);ggml_build_forward_expand(entry->graph,y);};
   for(size_t i=0;i<weights.size();++i){auto*w=weights[i];auto*x=entry->x;
    if(n==1&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_DUAL")&&i+1<weights.size()&&w->tensor->type==GGML_TYPE_I32&&weights[i+1]->tensor->type==GGML_TYPE_I32){auto pair=compact_dual_product(ctx,w->tensor,weights[i+1]->tensor,x);append_projection(pair.first);append_projection(pair.second);i++;continue;}
    if(mixed&&n<pad&&manifest.at("tensors").at(names[i]).at("kind")!="q4"){if(!padded_input)padded_input=ggml_pad(ctx,entry->x,0,pad-n,0,0);x=padded_input;}auto*y=dense_product(ctx,w->tensor,x);if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),y))throw std::runtime_error("Cached joint projection unsupported");append_projection(y);
   }
   for(int i=0;i<ggml_graph_n_nodes(entry->graph);++i)if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),ggml_graph_node(entry->graph,i)))throw std::runtime_error("Cached mixed joint graph unsupported");
   constexpr size_t capacity=16*1024*1024;auto type=ggml_backend_get_default_buffer_type(ops.backend);
   if(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,type)>capacity)throw std::runtime_error("Cached joint projection exceeds buffer");
   if(!dense_graph_buffer){dense_graph_buffer=ggml_backend_alloc_buffer(ops.backend,capacity);if(!dense_graph_buffer)throw std::runtime_error("Cached joint buffer allocation");}
   auto allocator=ggml_tallocr_new(dense_graph_buffer);for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t))if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Cached joint tensor allocation");
   using MarkStatic=void(*)(ggml_cgraph*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<MarkStatic>(dlsym(lib,"ggml_backend_hexagon_millie_static_graph")):nullptr;if(!mark)throw std::runtime_error("Joint static graph factory unavailable");mark(entry->graph);slot=std::move(entry);
  }
  auto&e=*slot;auto start=Clock::now();ggml_backend_tensor_set(e.x,input.data(),0,input.size()*4);auto compute_start=Clock::now();
  if(ggml_backend_graph_compute(ops.backend,e.graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Cached joint compute failed");ggml_backend_synchronize(ops.backend);phases["dense_compute"]+=seconds(compute_start);
  std::vector<Vec>out(weights.size());for(size_t i=0;i<weights.size();++i){auto&w=*weights[i];out[i].resize(n*w.rows);const auto*src=static_cast<const float*>(e.ys[i]->data);for(size_t t=0;t<n;++t)copy_bf16_rounded(src+t*w.padded,out[i].data()+t*w.rows,w.rows);}
  matrix_seconds+=seconds(start);linear_calls+=weights.size();return out;
 }
 std::vector<Vec> fused_shared_expert(const Vec&input,const std::string&prefix){
  if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_SLABS")||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX")||input.size()%2560)throw std::runtime_error("Fused shared expert configuration");
  size_t n=input.size()/2560;if(!n||n>5)throw std::runtime_error("Fused shared expert batch");
  std::array<std::string,4>names={prefix+".shared_expert.gate_proj.weight",prefix+".shared_expert.up_proj.weight",prefix+".shared_expert.down_proj.weight",prefix+".shared_expert_gate.weight"};
  std::array<DenseWeight*,4>w;for(size_t i=0;i<4;++i)w[i]=&dense_weight(names[i],true);
  if(w[0]->rows!=640||w[1]->rows!=640||w[2]->rows!=2560||w[2]->cols!=640||w[3]->rows!=1)throw std::runtime_error("Fused shared weight shape");
  bool individual=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_JOINT_INDIVIDUAL_PADDING");size_t pad=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PAD_SMALL")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PAD_SMALL")):n;pad=std::max(n,pad);if(pad>32)throw std::runtime_error("Fused shared padding");
  std::string key=prefix+"#shared#"+std::to_string(n)+(individual?"#individual":"");auto&slot=joint_graphs[key];
  if(!slot){
   auto e=std::make_unique<CachedJointGraph>();auto*ctx=e->storage.ctx;e->x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2560,n);ggml_set_input(e->x);
   auto*padded=pad>n?ggml_pad(ctx,e->x,0,pad-n,0,0):e->x;auto*project_input=individual?e->x:padded;
   auto*g=ggml_mul_mat(ctx,w[0]->tensor,project_input);auto*u=ggml_mul_mat(ctx,w[1]->tensor,project_input);auto*factor=ggml_mul_mat(ctx,w[3]->tensor,padded);
   auto rounded=[&](ggml_tensor*t){return ggml_cast(ctx,ggml_cast(ctx,t,GGML_TYPE_BF16),GGML_TYPE_F32);};
   ggml_tensor*act=nullptr;if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_SHARED_ACTIVATION_KERNEL")){
    using Factory=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto factory=lib?reinterpret_cast<Factory>(dlsym(lib,"ggml_backend_hexagon_millie_shared_activation")):nullptr;if(!factory)throw std::runtime_error("Shared activation factory unavailable");act=factory(ctx,g,u);
   }else{auto*gate=rounded(g);auto*up=rounded(u);act=rounded(ggml_mul(ctx,rounded(ggml_mul(ctx,gate,rounded(ggml_sigmoid(ctx,gate)))),up));}
   if(act->ne[1]!=int64_t(n))act=ggml_cont(ctx,ggml_view_2d(ctx,act,640,n,640*sizeof(float),0));
   auto*out=ggml_mul_mat(ctx,w[2]->tensor,act);ggml_set_output(out);ggml_set_output(factor);e->ys={out,factor};e->graph=ggml_new_graph_custom(ctx,128,false);
   for(auto*t:{g,u,factor,out})ggml_build_forward_expand(e->graph,t);
   for(int i=0;i<ggml_graph_n_nodes(e->graph);++i)if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),ggml_graph_node(e->graph,i)))throw std::runtime_error("Fused shared graph unsupported");
   constexpr size_t capacity=16*1024*1024;auto type=ggml_backend_get_default_buffer_type(ops.backend);if(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,type)>capacity)throw std::runtime_error("Fused shared scratch extent");
   if(!dense_graph_buffer){dense_graph_buffer=ggml_backend_alloc_buffer(ops.backend,capacity);if(!dense_graph_buffer)throw std::runtime_error("Fused shared scratch allocation");}auto allocator=ggml_tallocr_new(dense_graph_buffer);for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t)){if(t->view_src)ggml_backend_view_init(t);else if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Fused shared tensor allocation");}
   using MarkStatic=void(*)(ggml_cgraph*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<MarkStatic>(dlsym(lib,"ggml_backend_hexagon_millie_static_graph")):nullptr;if(!mark)throw std::runtime_error("Fused shared graph factory unavailable");mark(e->graph);slot=std::move(e);
  }
  auto&e=*slot;auto start=Clock::now();ggml_backend_tensor_set(e.x,input.data(),0,input.size()*4);if(ggml_backend_graph_compute(ops.backend,e.graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Fused shared execution");ggml_backend_synchronize(ops.backend);phases["dense_compute"]+=seconds(start);
  std::vector<Vec>out(2);for(size_t i=0;i<2;++i){auto*weight=w[i?3:2];out[i].resize(n*weight->rows);auto*src=static_cast<const float*>(e.ys[i]->data);for(size_t t=0;t<n;++t)copy_bf16_rounded(src+t*weight->padded,out[i].data()+t*weight->rows,weight->rows);}matrix_seconds+=seconds(start);linear_calls+=4;return out;
 }
 std::vector<Vec> joint_linear(const Vec&input,const std::vector<std::string>&names){
  if(names.empty())throw std::runtime_error("Empty joint projection list");
  uint32_t cols=manifest.at("tensors").at(names[0]).at("logical_shape").at(1);size_t n=input.size()/cols,upper_bytes=0;
  if(!n||input.size()%cols)throw std::runtime_error("Joint projection input shape");
  // Preserve the established padded F16 path for non-Q4 weights in a mixed
  // group. Otherwise grouping alone would switch their accumulation kernel.
  if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PAD_SMALL")){
   size_t pad=std::stoul(v);if(pad<8||pad>32)throw std::runtime_error("Joint projection padding");
   bool needs_padding=false;for(auto&name:names)needs_padding|=manifest.at("tensors").at(name).at("kind")!="q4";
   bool individual=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_JOINT_INDIVIDUAL_PADDING")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CACHE_JOINT_GRAPHS")&&n<=8;
   if(n<pad&&needs_padding&&!individual){Vec padded(pad*cols);std::copy(input.begin(),input.end(),padded.begin());auto out=joint_linear(padded,names);for(size_t i=0;i<out.size();++i)out[i].resize(n*manifest.at("tensors").at(names[i]).at("logical_shape").at(0).get<size_t>());return out;}
  }
  for(auto&name:names){auto shape=manifest.at("tensors").at(name).at("logical_shape").get<std::vector<uint32_t>>();if(shape.size()!=2||shape[1]!=cols)throw std::runtime_error("Joint projection weight shape");upper_bytes+=size_t((shape[0]+31)/32*32)*cols*2;}
  if(upper_bytes>dense_limit)throw std::runtime_error("Joint projection working set exceeds cache");
  std::vector<DenseWeight*>weights;for(auto&name:names)weights.push_back(&dense_weight(name,n>1||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX")));
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CACHE_JOINT_GRAPHS")&&n<=8)return cached_joint_linear(input,names,weights);
  Context context;auto*x=ggml_new_tensor_2d(context.ctx,GGML_TYPE_F32,cols,n);ggml_set_input(x);auto*graph=ggml_new_graph_custom(context.ctx,64,false);std::vector<ggml_tensor*>ys;
  for(auto*w:weights){auto*y=ggml_mul_mat(context.ctx,w->tensor,x);ggml_set_output(y);if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),y))throw std::runtime_error("Joint projection unsupported");ys.push_back(y);ggml_build_forward_expand(graph,y);}
  allocate_prefill_graph(context,graph,n);auto start=Clock::now();ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
  auto compute_start=Clock::now();if(ggml_backend_graph_compute(ops.backend,graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Joint projection compute failed");ggml_backend_synchronize(ops.backend);phases["dense_compute"]+=seconds(compute_start);
  std::vector<Vec>out(names.size());for(size_t i=0;i<names.size();++i){auto&w=*weights[i];out[i].resize(n*w.rows);const auto*src=static_cast<const float*>(ys[i]->data);for(size_t t=0;t<n;++t)copy_bf16_rounded(src+t*w.padded,out[i].data()+t*w.rows,w.rows);}
  matrix_seconds+=seconds(start);linear_calls+=names.size();return out;
 }
 std::array<Vec,4> delta_projections(const Vec&input,const std::string&prefix){
  PhaseTimer timer(phases,"delta_joint_projections");
  const std::array<std::string,4> names={prefix+".in_proj_qkv.weight",prefix+".in_proj_z.weight",prefix+".in_proj_a.weight",prefix+".in_proj_b.weight"};
  if(input.empty()||input.size()%2560)throw std::runtime_error("Joint delta input extent");
  size_t n=input.size()/2560,weight_bytes=0;
  for(const auto&name:names){auto shape=manifest.at("tensors").at(name).at("logical_shape").get<std::vector<uint32_t>>();if(shape.size()!=2||shape[1]!=2560)throw std::runtime_error("Joint delta weight shape");weight_bytes+=size_t((shape[0]+31)/32*32)*2560*2;}
  // The four most recently used weights must all remain resident in the LRU.
  if(weight_bytes>dense_limit)throw std::runtime_error("Dense cache too small for joint delta projections");
  std::array<DenseWeight*,4> weights;for(size_t i=0;i<4;i++)weights[i]=&dense_weight(names[i],n>1||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX"));
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CACHE_JOINT_GRAPHS")&&n<=8&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NPU_DENSE_ROUND")){
   auto out=cached_joint_linear(input,{names.begin(),names.end()},{weights.begin(),weights.end()});return {std::move(out[0]),std::move(out[1]),std::move(out[2]),std::move(out[3])};
  }
  Context context;auto*x=ggml_new_tensor_2d(context.ctx,GGML_TYPE_F32,2560,n);ggml_set_input(x);
  auto*graph=ggml_new_graph_custom(context.ctx,64,false);std::array<ggml_tensor*,4> ys;
  bool npu_round=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NPU_DENSE_ROUND")!=nullptr||
      (n>=512&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_DELTA_NPU_ROUND"));
  for(size_t i=0;i<4;i++){ys[i]=ggml_mul_mat(context.ctx,weights[i]->tensor,x);if(npu_round)ys[i]=ggml_cast(context.ctx,ys[i],GGML_TYPE_BF16);ggml_set_output(ys[i]);ggml_build_forward_expand(graph,ys[i]);}
  for(int i=0;i<ggml_graph_n_nodes(graph);i++){auto*node=ggml_graph_node(graph,i);if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),node))throw std::runtime_error("Joint delta operation unsupported");}
  allocate_prefill_graph(context,graph,n);auto start=Clock::now();ggml_backend_tensor_set(x,input.data(),0,input.size()*4);phases["dense_input_upload"]+=seconds(start);
  auto compute_start=Clock::now();if(ggml_backend_graph_compute(ops.backend,graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Joint delta execution failed");ggml_backend_synchronize(ops.backend);phases["dense_compute"]+=seconds(compute_start);
  std::array<Vec,4> outputs;auto round_start=Clock::now();
  for(size_t i=0;i<4;i++){auto*w=weights[i];auto*y=ys[i];if(!ggml_is_contiguous(y)||!y->data||y->type!=(npu_round?GGML_TYPE_BF16:GGML_TYPE_F32))throw std::runtime_error("Joint delta output layout");outputs[i].resize(n*w->rows);
   const bool vector_delta_round=n>=512&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VECTOR_DELTA_ROUND");
   pool.run(n,[&](size_t t){
    if(vector_delta_round&&!npu_round){copy_bf16_rounded(static_cast<const float*>(y->data)+t*w->padded,outputs[i].data()+t*w->rows,w->rows);return;}
    for(size_t row=0;row<w->rows;row++){if(npu_round){uint32_t bits=uint32_t(static_cast<const uint16_t*>(y->data)[t*w->padded+row])<<16;memcpy(outputs[i].data()+t*w->rows+row,&bits,4);}else outputs[i][t*w->rows+row]=bf(static_cast<const float*>(y->data)[t*w->padded+row]);}});
  }
  phases[npu_round?"dense_bf16_expand":"dense_output_round"]+=seconds(round_start);matrix_seconds+=seconds(start);linear_calls+=4;return outputs;
 }
 template<class Input> Vec norm(const Input&input,const std::string&name,uint32_t width,bool shift=true,float*destination=nullptr){PhaseTimer timer(phases,"norm_cpu");const auto&w=weight(name);if(input.size()%width)throw std::runtime_error("Norm shape");Vec out;if(!destination)out.resize(input.size());float*output=destination?destination:out.data();
#if defined(__aarch64__)
  unsigned row_group=4;if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NORM_ROW_GROUP")){row_group=std::stoul(v);if(row_group!=4&&row_group!=8&&row_group!=16)throw std::runtime_error("Norm row group must be4,8,16");}if((input.size()/width)%row_group)row_group=4;
  if((MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NORM_FOUR_ROWS")||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NORM_ROW_GROUP"))&&width%8==0&&(input.size()/width)%4==0){
   pool.run(input.size()/width/row_group,[&](size_t group){float sums[16];const float*src=input.data()+group*row_group*width;if(row_group==16)norm_group_row_sums<16>(src,width,sums);else if(row_group==8)norm_group_row_sums<8>(src,width,sums);else norm_four_row_sums(src,width,sums);
    for(size_t lane=0;lane<row_group;lane++){size_t row=group*row_group+lane;float inv=1.f/std::sqrt(sums[lane]/width+1e-6f);size_t offset=0,weight_offset=(row*width)%w.size();
     while(offset<width){size_t count=std::min<size_t>(width-offset,w.size()-weight_offset);const float*src=input.data()+row*width+offset;const float*weights=w.data()+weight_offset;float*dst=output+row*width+offset;for(size_t j=0;j<count;j++)dst[j]=bf(src[j]*inv*(weights[j]+float(shift)));offset+=count;weight_offset=0;}
    }
   });return out;
  }
#endif
  pool.run(input.size()/width,[&](size_t row){float sum=0;for(uint32_t j=0;j<width;j++){float v=input[row*width+j];sum+=v*v;}float inv=1.f/std::sqrt(sum/width+1e-6f);
   if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NORM_SPANS")){
    // Keep the scalar reduction and arithmetic order; only hoist periodic
    // weight addressing out of the element loop so it can vectorize.
    size_t offset=0,weight_offset=(row*width)%w.size();
    while(offset<width){size_t count=std::min<size_t>(width-offset,w.size()-weight_offset);const float*src=input.data()+row*width+offset;const float*weights=w.data()+weight_offset;float*dst=output+row*width+offset;
     for(size_t j=0;j<count;j++)dst[j]=bf(src[j]*inv*(weights[j]+float(shift)));
     offset+=count;weight_offset=0;
    }
   }else for(uint32_t j=0;j<width;j++){size_t at=row*width+j;output[at]=bf(input[at]*inv*(w[at%w.size()]+float(shift)));}});return out;}
 DenseWeight&adapter_weight(const std::string&name){
  auto&slot=adapter_weights[name];if(!slot){auto w=std::make_unique<DenseWeight>();auto shape=manifest.at("tensors").at(name).at("logical_shape").get<std::vector<uint32_t>>();
   if(shape.size()!=2||manifest.at("tensors").at(name).at("kind")!="raw")throw std::runtime_error("FP32 admission adapter shape/type");
   w->rows=w->padded=shape[0];w->cols=shape[1];const auto&values=weight(name);if(values.size()!=size_t(w->rows)*w->cols)throw std::runtime_error("FP32 adapter extent");
   w->tensor=ggml_new_tensor_2d(w->storage.ctx,GGML_TYPE_F32,w->cols,w->rows);w->storage.allocate(ops.backend);
   // Leave this buffer untiled: the backend's weight tiling converts FP32 to FP16.
   ggml_backend_tensor_set(w->tensor,values.data(),0,values.size()*4);slot=std::move(w);
  }return *slot;
 }
 Vec adapter(const Vec&input,const std::string&name){PhaseTimer timer(phases,"adapter_cpu");
  // These tiny skip-router matrices are stored asF32. Keep their F32 arithmetic
  // on the CPU instead of silently rounding the admission adapter toFP16.
  auto shape=manifest.at("tensors").at(name).at("logical_shape").get<std::vector<uint32_t>>();uint32_t rows=shape[0],cols=shape[1];const auto&w=weight(name);if(input.size()%cols)throw std::runtime_error("Adapter input shape");size_t n=input.size()/cols;Vec out(n*rows);
  const bool adapter_neon=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_ADAPTER_NEON")!=nullptr;
  size_t grain=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_ADAPTER_GRAIN64")&&cols<=64?64:1;
  if(adapter_neon){pool.run((n*rows+grain-1)/grain,[&](size_t task){for(size_t at=task*grain;at<std::min(n*rows,(task+1)*grain);at++){size_t t=at/rows,row=at%rows;float sums[8]{};uint32_t j=0;
#if defined(__aarch64__)
   if(adapter_neon){float32x4_t lo=vdupq_n_f32(0),hi=vdupq_n_f32(0);for(;j+8<=cols;j+=8){lo=vfmaq_f32(lo,vld1q_f32(input.data()+t*cols+j),vld1q_f32(w.data()+row*cols+j));hi=vfmaq_f32(hi,vld1q_f32(input.data()+t*cols+j+4),vld1q_f32(w.data()+row*cols+j+4));}vst1q_f32(sums,lo);vst1q_f32(sums+4,hi);}
#endif
   for(;j<cols;j++)sums[j%8]+=input[t*cols+j]*w[row*cols+j];float sum=0;for(float v:sums)sum+=v;out[at]=sum;}});return out;}
  pool.run((n*rows+grain-1)/grain,[&](size_t task){for(size_t at=task*grain;at<std::min(n*rows,(task+1)*grain);at++){size_t t=at/rows,row=at%rows;float sums[8]{};for(uint32_t j=0;j<cols;j++)sums[j%8]+=input[t*cols+j]*w[row*cols+j];float sum=0;for(float v:sums)sum+=v;out[at]=sum;}});return out;
 }
 Vec cached_routed(const Vec&input,const std::vector<int32_t>&ids,ggml_tensor*w,bool down,const std::function<void()>&overlap,const std::function<void(const float*,size_t)>&consume){
  if(ids.size()!=10||input.size()!=size_t(w->ne[0])*(down?10:1))throw std::runtime_error("Cached routed scalar shape");
  auto found=routed_graphs.find(w);
  if(found==routed_graphs.end()){
   auto entry=std::make_unique<CachedRoutedGraph>();auto*ctx=entry->storage.ctx;
   entry->x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,w->ne[0],down?10:1,1);entry->ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,10,1);ggml_set_input(entry->x);ggml_set_input(entry->ids);
   entry->y=ggml_mul_mat_id(ctx,w,entry->x,entry->ids);ggml_set_output(entry->y);
   if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),entry->y))throw std::runtime_error("Cached routed unsupported");
   entry->graph=ggml_new_graph_custom(ctx,32,false);ggml_build_forward_expand(entry->graph,entry->y);
   constexpr size_t capacity=8*1024*1024;auto type=ggml_backend_get_default_buffer_type(ops.backend);
   if(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,type)>capacity)throw std::runtime_error("Cached routed scratch capacity");
   if(!routed_graph_buffer){routed_graph_buffer=ggml_backend_alloc_buffer(ops.backend,capacity);if(!routed_graph_buffer)throw std::runtime_error("Cached routed scratch allocation");}
   auto allocator=ggml_tallocr_new(routed_graph_buffer);for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t))if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Cached routed tensor allocation");
   using MarkStatic=void(*)(ggml_cgraph*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<MarkStatic>(dlsym(lib,"ggml_backend_hexagon_millie_static_graph")):nullptr;if(!mark)throw std::runtime_error("Cached routed static factory unavailable");mark(entry->graph);
   found=routed_graphs.emplace(w,std::move(entry)).first;
  }
  auto&e=*found->second;auto start=Clock::now();ggml_backend_tensor_set(e.x,input.data(),0,input.size()*4);ggml_backend_tensor_set(e.ids,ids.data(),0,ids.size()*4);if(overlap)overlap();
  if(ggml_backend_graph_compute(ops.backend,e.graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Cached routed execution failed");ggml_backend_synchronize(ops.backend);
  const auto*values=static_cast<const float*>(e.y->data);size_t count=10*w->ne[1];matrix_seconds+=seconds(start);linear_calls++;if(consume){consume(values,count);return {};}
  return Vec(values,values+count);
 }
 ggml_tensor*expert_table(){
  if(!expert_activation_storage){
   expert_activation_storage=std::make_unique<Context>(4096);expert_activation_table=ggml_new_tensor_1d(expert_activation_storage->ctx,GGML_TYPE_F32,65536);expert_activation_storage->allocate(ops.backend);
   Vec table(65536);for(uint32_t i=0;i<65536;++i){uint16_t bits=i;_Float16 h;memcpy(&h,&bits,2);table[i]=hf(sigmoid(float(h)));}ggml_backend_tensor_set(expert_activation_table,table.data(),0,table.size()*4);
  }
  return expert_activation_table;
 }
 Vec fused_routed(const Vec&input,const std::vector<int32_t>&ids,ggml_tensor*w,ggml_tensor*down_bank,const std::function<void()>&overlap,const std::function<void(const float*,size_t)>&consume,const Vec*mixture=nullptr){
  size_t n=ids.size()/10;auto key=std::make_pair(static_cast<const ggml_tensor*>(w),n+(mixture?8:0));
  if(!n||n>5||ids.size()!=n*10||input.size()!=n*2560||w->ne[0]!=2560||w->ne[1]!=1280||down_bank->ne[0]!=640||down_bank->ne[1]!=2560)throw std::runtime_error("Cached routed scalar shape");
  if(mixture&&(n!=4||mixture->size()!=40))throw std::runtime_error("NPU mixture shape");
  expert_table();
  auto found=fused_routed_graphs.find(key);
  if(found==fused_routed_graphs.end()){
   auto entry=std::make_unique<CachedRoutedGraph>();auto*ctx=entry->storage.ctx;
   entry->x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,w->ne[0],1,n);entry->ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,10,n);ggml_set_input(entry->x);ggml_set_input(entry->ids);
   using Factory=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*);static void*activation_lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto activation=activation_lib?reinterpret_cast<Factory>(dlsym(activation_lib,"ggml_backend_hexagon_millie_expert_activation")):nullptr;if(!activation)throw std::runtime_error("Expert activation factory unavailable");
   auto*up=ggml_mul_mat_id(ctx,w,entry->x,entry->ids);auto*act=activation(ctx,up,expert_activation_table);entry->y=ggml_mul_mat_id(ctx,down_bank,act,entry->ids);entry->raw_y=entry->y;
   if(mixture){
    entry->mix=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,10,n);ggml_set_input(entry->mix);
    static auto mix_factory=activation_lib?reinterpret_cast<Factory>(dlsym(activation_lib,"ggml_backend_hexagon_millie_routed_mix")):nullptr;if(!mix_factory)throw std::runtime_error("NPU routed mix factory missing");
    entry->y=mix_factory(ctx,entry->y,entry->mix);
   }
   ggml_set_output(entry->y);
   if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),entry->y))throw std::runtime_error("Cached routed unsupported");
   entry->graph=ggml_new_graph_custom(ctx,32,false);ggml_build_forward_expand(entry->graph,entry->y);
   for(int i=0;i<ggml_graph_n_nodes(entry->graph);++i)if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),ggml_graph_node(entry->graph,i)))throw std::runtime_error("Fused expert graph unsupported");
   constexpr size_t capacity=8*1024*1024;auto type=ggml_backend_get_default_buffer_type(ops.backend);
   if(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,type)>capacity)throw std::runtime_error("Cached routed scratch capacity");
   if(!routed_graph_buffer){routed_graph_buffer=ggml_backend_alloc_buffer(ops.backend,capacity);if(!routed_graph_buffer)throw std::runtime_error("Cached routed scratch allocation");}
   auto allocator=ggml_tallocr_new(routed_graph_buffer);for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t))if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Cached routed tensor allocation");
   using MarkStatic=void(*)(ggml_cgraph*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<MarkStatic>(dlsym(lib,"ggml_backend_hexagon_millie_static_graph")):nullptr;if(!mark)throw std::runtime_error("Cached routed static factory unavailable");mark(entry->graph);
   found=fused_routed_graphs.emplace(key,std::move(entry)).first;
  }
  auto&e=*found->second;auto start=Clock::now();ggml_backend_tensor_set(e.x,input.data(),0,input.size()*4);ggml_backend_tensor_set(e.ids,ids.data(),0,ids.size()*4);if(mixture)ggml_backend_tensor_set(e.mix,mixture->data(),0,mixture->size()*4);if(overlap)overlap();
  if(ggml_backend_graph_compute(ops.backend,e.graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Cached routed execution failed");ggml_backend_synchronize(ops.backend);
  const auto*values=static_cast<const float*>(e.y->data);size_t count=n*(mixture?1:10)*down_bank->ne[1];
  if(mixture&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VALIDATE_ROUTED_MIX")){
   const auto*raw=static_cast<const float*>(e.raw_y->data);
   for(size_t row=0;row<n;++row)for(size_t col=0;col<2560;++col){float sum=0;for(size_t slot=0;slot<10;++slot)sum+=hf(raw[(row*10+slot)*2560+col])*(*mixture)[row*10+slot];float expected=bf(sum);if(memcmp(&expected,values+row*2560+col,4))throw std::runtime_error("NPU mixture mismatch at "+std::to_string(row)+":"+std::to_string(col));}
  }
matrix_seconds+=seconds(start);linear_calls++;if(consume){consume(values,count);return {};}
  return Vec(values,values+count);
 }
 Vec native_q3_fused(const Vec&input,const std::vector<int32_t>&ids,ggml_tensor*up_bank,ggml_tensor*down_bank){
  PhaseTimer timer(phases,"q3_single_graph_projection");size_t n=ids.size()/10;
  if(native_q3_a16||reference_moe||!n||n>32||ids.size()!=n*10||input.size()!=n*2560||up_bank->type!=GGML_TYPE_I32||down_bank->type!=GGML_TYPE_I32||up_bank->ne[0]!=8000||up_bank->ne[1]!=40||down_bank->ne[0]!=2000||down_bank->ne[1]!=80||up_bank->ne[2]!=down_bank->ne[2])throw std::runtime_error("Single-graph Q3 A8 shape/mode");
  expert_table();auto key=std::make_pair(static_cast<const ggml_tensor*>(up_bank),n);auto found=fused_routed_graphs.find(key);
  if(found==fused_routed_graphs.end()){
   auto entry=std::make_unique<CachedRoutedGraph>();auto*ctx=entry->storage.ctx;
   entry->x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,2560,1,n);entry->ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,10,n);ggml_set_input(entry->x);ggml_set_input(entry->ids);
   using Projection=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*,ggml_tensor*);using Activation=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*);using Mark=void(*)(ggml_cgraph*);
   static void*library=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
   static auto projection=library?reinterpret_cast<Projection>(dlsym(library,"ggml_backend_hexagon_millie_q3_native_projection")):nullptr;
   static auto activation=library?reinterpret_cast<Activation>(dlsym(library,"ggml_backend_hexagon_millie_expert_activation")):nullptr;
   static auto mark=library?reinterpret_cast<Mark>(dlsym(library,"ggml_backend_hexagon_millie_static_graph")):nullptr;
   if(!projection||!activation||!mark)throw std::runtime_error("Single-graph Q3 factories unavailable");
   auto*up=projection(ctx,up_bank,entry->x,entry->ids);auto*act=activation(ctx,up,expert_activation_table);entry->y=projection(ctx,down_bank,act,entry->ids);
   if(!entry->y||ggml_nelements(entry->y)!=n*25600)throw std::runtime_error("Single-graph Q3 output extent");ggml_set_output(entry->y);
   entry->graph=ggml_new_graph_custom(ctx,32,false);ggml_build_forward_expand(entry->graph,entry->y);
   for(int i=0;i<ggml_graph_n_nodes(entry->graph);i++)if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),ggml_graph_node(entry->graph,i)))throw std::runtime_error("Single-graph Q3 operation unsupported");
   constexpr size_t capacity=8*1024*1024;auto type=ggml_backend_get_default_buffer_type(ops.backend);if(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,type)>capacity)throw std::runtime_error("Single-graph Q3 scratch exceeds8MiB");
   if(!routed_graph_buffer){routed_graph_buffer=ggml_backend_alloc_buffer(ops.backend,capacity);if(!routed_graph_buffer)throw std::runtime_error("Single-graph Q3 scratch allocation");}
   auto allocator=ggml_tallocr_new(routed_graph_buffer);for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t))if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Single-graph Q3 tensor allocation");
   mark(entry->graph);found=fused_routed_graphs.emplace(key,std::move(entry)).first;
  }
  auto&entry=*found->second;auto started=Clock::now();ggml_backend_tensor_set(entry.x,input.data(),0,input.size()*4);ggml_backend_tensor_set(entry.ids,ids.data(),0,ids.size()*4);
  if(ggml_backend_graph_compute(ops.backend,entry.graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Single-graph Q3 execution");ggml_backend_synchronize(ops.backend);matrix_seconds+=seconds(started);linear_calls++;
  const auto*values=static_cast<const float*>(entry.y->data);return Vec(values,values+n*25600);
 }
 Vec native_q3_routed(const Vec&input,const std::vector<int32_t>&ids,ggml_tensor*w,bool down,const std::function<void(const float*,size_t)>&consume){
  PhaseTimer timer(phases,"q3_native_projection");
  unsigned n=ids.size()/10,cols=down?640:2560;if(!n||n>4||ids.size()!=n*10||input.size()!=size_t(cols)*n*(down?10:1))throw std::runtime_error("Native Q3 routed input shape");
  auto key=std::make_pair(static_cast<const ggml_tensor*>(w),size_t(n));auto found=q3_native_graphs.find(key);
  if(found==q3_native_graphs.end()){
   auto entry=std::make_unique<CachedRoutedGraph>();auto*ctx=entry->storage.ctx;
   entry->x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,cols,down?10:1,n);entry->ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,10,n);ggml_set_input(entry->x);ggml_set_input(entry->ids);
   using Factory=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*,ggml_tensor*);static void*library=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);auto factory=library?reinterpret_cast<Factory>(dlsym(library,native_q3_a16?"ggml_backend_hexagon_millie_q3_native_a16_projection":"ggml_backend_hexagon_millie_q3_native_projection")):nullptr;
   if(!factory)throw std::runtime_error("Native Q3 projection factory unavailable");entry->y=factory(ctx,w,entry->x,entry->ids);if(!entry->y||!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),entry->y))throw std::runtime_error("Native Q3 cached op unsupported");ggml_set_output(entry->y);
   entry->graph=ggml_new_graph_custom(ctx,32,false);ggml_build_forward_expand(entry->graph,entry->y);constexpr size_t capacity=8*1024*1024;auto type=ggml_backend_get_default_buffer_type(ops.backend);
   if(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,type)>capacity)throw std::runtime_error("Native Q3 graph exceeds shared activation buffer");
   if(!routed_graph_buffer){routed_graph_buffer=ggml_backend_alloc_buffer(ops.backend,capacity);if(!routed_graph_buffer)throw std::runtime_error("Native Q3 activation allocation");}
   auto allocator=ggml_tallocr_new(routed_graph_buffer);for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t))if(ggml_tallocr_alloc(&allocator,t)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Native Q3 activation tensor allocation");
   using Mark=void(*)(ggml_cgraph*);auto mark=reinterpret_cast<Mark>(dlsym(library,"ggml_backend_hexagon_millie_static_graph"));if(!mark)throw std::runtime_error("Native Q3 static graph marker unavailable");mark(entry->graph);found=q3_native_graphs.emplace(key,std::move(entry)).first;
  }
  auto&entry=*found->second;auto begin=Clock::now();ggml_backend_tensor_set(entry.x,input.data(),0,input.size()*4);ggml_backend_tensor_set(entry.ids,ids.data(),0,ids.size()*4);
  if(ggml_backend_graph_compute(ops.backend,entry.graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Native Q3 cached execution failed");ggml_backend_synchronize(ops.backend);matrix_seconds+=seconds(begin);linear_calls++;
  size_t count=ggml_nelements(entry.y);const auto*values=static_cast<const float*>(entry.y->data);if(consume){consume(values,count);return {};}return Vec(values,values+count);
 }

 bool q3_read_ahead_enabled()const{return MILLIE_VERIFY_ENV("MILLIE_Q3_READ_AHEAD")!=nullptr;}
 void q3_start_read_ahead(unsigned layer,const std::vector<uint32_t>&logical){
  if(!q3_native_bulk||!MILLIE_VERIFY_ENV("MILLIE_Q3_FUSED_WAVES")||!MILLIE_VERIFY_ENV("MILLIE_Q3_DIRECT_NATIVE_READ")||!MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_TILES")||!MILLIE_VERIFY_ENV("MILLIE_Q3_DEVICE_CACHE"))throw std::runtime_error("Q3 read-ahead requires direct native device banks");
  PhaseTimer timer(phases,"q3_read_ahead_plan");
  std::vector<uint32_t>missing;const auto&bank=q3_device_banks.at(layer);
  for(auto id:logical){if(id>=512)throw std::runtime_error("Q3 read-ahead logical ID");if(!bank||bank->slots[id]<0)missing.push_back(id);}
  std::array<uint64_t,2>offset;std::array<size_t,2>stride;
  for(unsigned phase=0;phase<2;phase++){std::string name="model.language_model.layers."+std::to_string(layer)+".mlp.experts."+(phase?"down_proj":"gate_up_proj");const auto&meta=q3_native_index.at("tensors").at(name);offset[phase]=meta.at("offset");stride[phase]=meta.at("expert_stride");}
  if(!q3_read_ahead)q3_read_ahead=std::make_unique<Q3ReadAhead>();
  if(MILLIE_VERIFY_ENV("MILLIE_Q3_DIRECT_PREFETCH")&&bank&&!missing.empty()){
   PhaseTimer direct_timer(phases,"q3_direct_prefetch_plan");auto slots=bank->slots;auto ids=bank->ids;auto used=bank->used;const unsigned capacity=q3_device_capacity();std::array<bool,512>protected_ids{};for(auto id:logical)protected_ids.at(id)=true;uint64_t tick=++q3_device_tick;std::array<std::vector<uint8_t*>,2>targets;
   for(auto expert:missing){unsigned slot=capacity;for(unsigned i=0;i<capacity;i++)if(ids[i]==512){slot=i;break;}if(slot==capacity)for(unsigned i=0;i<capacity;i++)if(!protected_ids[ids[i]]&&(slot==capacity||used[i]<used[slot]))slot=i;if(slot==capacity)throw std::runtime_error("Direct Q3 prefetch has no evictable slot");if(ids[slot]<512)slots[ids[slot]]=-1;ids[slot]=expert;slots[expert]=slot;used[slot]=tick;for(unsigned phase=0;phase<2;phase++){if(ggml_nbytes(bank->tensors[phase])/capacity!=stride[phase])throw std::runtime_error("Direct Q3 prefetch stride");targets[phase].push_back((uint8_t*)bank->tensors[phase]->data+size_t(slot)*stride[phase]);}}
   q3_read_ahead->start(layer,missing,offset,stride,*q3_native_bulk,&targets);bank->slots=slots;bank->ids=ids;bank->used=used;q3_device_misses+=missing.size();q3_device_weight_bytes+=missing.size()*(stride[0]+stride[1]);read_bytes+=missing.size()*(stride[0]+stride[1]);
  }else q3_read_ahead->start(layer,missing,offset,stride,*q3_native_bulk);
 }
 void q3_finish_read_ahead(unsigned layer){if(q3_read_ahead){PhaseTimer timer(phases,"q3_read_ahead_finish_wait");q3_read_ahead->finish(layer);}}
 unsigned q3_device_capacity()const{
  if(q3_prefill_active)return q3_prefill_capacity;
  static const unsigned capacity=[](){unsigned n=MILLIE_VERIFY_ENV("MILLIE_Q3_DEVICE_SLOTS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_Q3_DEVICE_SLOTS")):16;if(n<10||n>512)throw std::runtime_error("Q3 physical slots outside tensor/cache extent10..512");return n;}();return capacity;
 }
 void q3_prefill_release(){
  q3_matrix_pipeline_clear();
  q3_matrix_read_buffer.reset();q3_matrix_read_capacity=0;
  if(!q3_prefill_bank)return;
  ggml_backend_synchronize(ops.backend);q3_native_graphs.clear();forget_routed_weights(q3_prefill_bank->tensors[0],q3_prefill_bank->tensors[1]);q3_prefill_bank.reset();q3_prefill_slabs.clear();q3_prefill_layer=48;
 }
 void q3_device_clear(){
  q3_matrix_pipeline_clear();
  q3_matrix_read_buffer.reset();q3_matrix_read_capacity=0;
  if(q3_read_ahead)q3_read_ahead->clear();
  if(!q3_prefill_bank&&std::none_of(q3_device_banks.begin(),q3_device_banks.end(),[](const auto&bank){return bool(bank);}))return;
  ggml_backend_synchronize(ops.backend);clear_resident_graphs();
  q3_prefill_bank.reset();q3_prefill_slabs.clear();q3_prefill_layer=48;for(auto&bank:q3_device_banks)bank.reset();q3_device_slabs.clear();
 }
 J q3_device_stats()const{
  size_t bytes=0,banks=0;for(const auto&slab:q3_device_slabs)bytes+=slab->capacity;for(const auto&bank:q3_device_banks)banks+=bool(bank);
  size_t prefill_bytes=0;for(const auto&slab:q3_prefill_slabs)prefill_bytes+=slab->capacity;
  return J{{"read_ahead_enabled",q3_read_ahead_enabled()},{"read_ahead_bytes",q3_read_ahead?q3_read_ahead->read_bytes:0},{"read_ahead_used_bytes",q3_read_ahead?q3_read_ahead->used_bytes:0},{"read_ahead_direct_bytes",q3_read_ahead?q3_read_ahead->direct_bytes:0},{"read_ahead_peak_staged_bytes",q3_read_ahead?q3_read_ahead->peak_bytes:0},{"read_ahead_work_seconds",q3_read_ahead?q3_read_ahead->read_seconds:0},{"prefill_cache_slots",q3_prefill_capacity},{"prefill_slab_bytes",prefill_bytes},{"prefill_peak_slab_bytes",q3_prefill_peak_slab_bytes},{"prefill_layer_resets",q3_prefill_layer_resets},{"layers",banks},{"slab_bytes",bytes},{"expert_hits",q3_device_hits},{"expert_misses",q3_device_misses},{"source_weight_bytes",q3_device_weight_bytes},{"physical_slots_per_layer",q3_device_capacity()}};
 }

 void q3_matrix_pipeline_finish(){
  if(!q3_matrix_pipeline_pending.valid())return;
  auto t=Clock::now();auto stats=q3_matrix_pipeline_pending.get();
  phases["q3_matrix_pipeline_wait"]+=seconds(t);phases["q3_matrix_pipeline_read_work"]+=stats.read;
  phases["q3_matrix_pipeline_transcode_work"]+=stats.transcode;read_bytes+=stats.bytes;
 }
 void q3_matrix_pipeline_clear(bool propagate=true){
  std::exception_ptr error;try{q3_matrix_pipeline_finish();}catch(...){error=std::current_exception();}
  if(q3_matrix_pipeline_weights[0]||q3_matrix_pipeline_weights[1])forget_routed_weights(q3_matrix_pipeline_weights[0],q3_matrix_pipeline_weights[1]);
  q3_matrix_pipeline_weights.fill(nullptr);for(auto&storage:q3_matrix_pipeline_storage)storage.reset();
  q3_matrix_pipeline_source.reset();q3_matrix_pipeline_capacity=0;q3_matrix_pipeline_pool.reset();q3_matrix_pipeline_layer=48;
  if(error&&propagate)std::rethrow_exception(error);
 }
 void q3_matrix_pipeline_allocate(){
  if(q3_matrix_pipeline_weights[0])return;
  if(!q3_native_bulk)throw std::runtime_error("Matrix pipeline requires native prepack");
  using Mark=bool(*)(ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
  static auto mark=lib?reinterpret_cast<Mark>(dlsym(lib,"ggml_backend_hexagon_millie_q3cb1358_native_iq4")):nullptr;
  for(unsigned phase=0;phase<2;phase++){
   auto storage=std::make_unique<Context>();unsigned cols=phase?640:2560,rows=phase?2560:1280;
   auto*w=ggml_new_tensor_3d(storage->ctx,GGML_TYPE_IQ4_NL,cols,rows,512);storage->allocate(ops.backend);
   ggml_backend_buffer_set_usage(storage->buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
   if(!mark||!mark(w)||ggml_nbytes(w)!=size_t(512)*cols*rows/4096*2304)throw std::runtime_error("Matrix pipeline bank extent/tag");
   q3_matrix_pipeline_weights[phase]=w;q3_matrix_pipeline_storage[phase]=std::move(storage);
  }
  // Only one preparation job exists, so its raw source storage can be shared.
  q3_matrix_pipeline_prep_experts=512;
  if(const char*value=MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_PREP_EXPERTS")){
   q3_matrix_pipeline_prep_experts=std::stoul(value);
   if(q3_matrix_pipeline_prep_experts<1||q3_matrix_pipeline_prep_experts>512)throw std::runtime_error("Matrix preparation chunk outside1..512 experts");
  }
  q3_matrix_pipeline_capacity=q3_matrix_pipeline_prep_experts*1280*2560/4096*1600;
  if(q3_matrix_pipeline_prep_experts<512&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_OVERLAP_PREP"))q3_matrix_pipeline_capacity*=2;
  phases["q3_matrix_pipeline_peak_read_scratch_bytes"]=std::max(phases["q3_matrix_pipeline_peak_read_scratch_bytes"],double(q3_matrix_pipeline_capacity));
  q3_matrix_pipeline_source.reset(new uint8_t[q3_matrix_pipeline_capacity]);q3_matrix_pipeline_pool=std::make_unique<Pool>(4);
 }
 void q3_matrix_pipeline_start(unsigned layer,bool down){
  if(q3_matrix_pipeline_pending.valid()||layer>=48)throw std::runtime_error("Matrix pipeline preparation sequencing");
  q3_matrix_pipeline_allocate();
  std::string name="model.language_model.layers."+std::to_string(layer)+".mlp.experts."+(down?"down_proj":"gate_up_proj");
  const auto&meta=q3_native_index.at("tensors").at(name);size_t stride=meta.at("expert_stride");uint64_t offset=meta.at("offset");
  unsigned cols=down?640:2560,rows=down?2560:1280;size_t bytes=512*stride;
  if(stride%1600||stride/1600*4096!=size_t(cols)*rows||std::min(size_t(512),q3_matrix_pipeline_prep_experts)*stride>q3_matrix_pipeline_capacity)throw std::runtime_error("Matrix pipeline native extent");
  auto*source=q3_matrix_pipeline_source.get();auto*destination=static_cast<uint8_t*>(q3_matrix_pipeline_weights[down]->data);
  q3_matrix_pipeline_layer=layer;q3_matrix_pipeline_down=down;
  const size_t prep_experts=q3_matrix_pipeline_prep_experts;
  phases["q3_matrix_pipeline_preparation_chunks"]+=(512+prep_experts-1)/prep_experts;
  const bool overlap=prep_experts<512&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_OVERLAP_PREP");
  if(overlap)++phases["q3_matrix_pipeline_overlapped_preparations"];
  q3_matrix_pipeline_pending=std::async(std::launch::async,[this,offset,bytes,stride,prep_experts,source,destination,overlap]{
   MatrixPrepStats stats;stats.bytes=bytes;
   const size_t slot_bytes=prep_experts*1280*2560/4096*1600,chunks=(512+prep_experts-1)/prep_experts;
   auto read=[&](size_t chunk,unsigned slot){
    const size_t first=chunk*prep_experts,count=std::min(prep_experts,size_t(512)-first);
    auto t=Clock::now();q3_native_bulk->read_many({{offset+first*stride,source+slot*slot_bytes,count*stride}});stats.read+=seconds(t);
   };
   auto convert=[&](size_t chunk,unsigned slot){
    const size_t first=chunk*prep_experts,count=std::min(prep_experts,size_t(512)-first);
    auto t=Clock::now();native_q3_to_iq4_tiles(source+slot*slot_bytes,destination+first*(stride/1600)*2304,count*stride/1600,*q3_matrix_pipeline_pool);stats.transcode+=seconds(t);
   };
   if(overlap)two_slot_preparation(chunks,read,convert);
   else for(size_t chunk=0;chunk<chunks;chunk++){read(chunk,0);convert(chunk,0);}
   return stats;
  });
 }
 Vec q3_matrix_pipeline_routed(unsigned layer,const std::vector<uint32_t>&active,const Vec&input,const std::vector<int32_t>&mapped,bool down,const std::function<void(const float*,size_t)>&consume){
  PhaseTimer timer(phases,"q3_matrix_pipeline_inclusive");
  if(!q3_matrix_pipeline_pending.valid()||q3_matrix_pipeline_layer!=layer||q3_matrix_pipeline_down!=down){
   q3_matrix_pipeline_finish();q3_matrix_pipeline_start(layer,down);
  }
  q3_matrix_pipeline_finish();
  std::vector<int32_t>global(mapped.size());for(size_t i=0;i<mapped.size();i++)global[i]=active.at(mapped[i]);
  auto*w=q3_matrix_pipeline_weights[down];
  // Start the next phase only after the current bank is ready. Its destination
  // is the other bank; routed() synchronizes DSP completion before returning.
  if(!down)q3_matrix_pipeline_start(layer,true);
  else if(layer<q3_matrix_pipeline_last_layer)q3_matrix_pipeline_start(layer+1,false);
  phases["q3_matrix_pipeline_calls"]++;
  return routed(input,global,{},down?2560:1280,down?640:2560,512,down,{},{},consume,w);
 }
 Vec q3_prefill_native_matrix_routed(unsigned layer,const std::vector<uint32_t>&active,const Vec&input,const std::vector<int32_t>&mapped,bool down,const std::function<void(const float*,size_t)>&consume={}){
  if(!q3_native_bulk||active.empty()||active.size()>512)throw std::runtime_error("Native matrix requires verified Q3 native prepack");
  unsigned cols=down?640:2560,rows=down?2560:1280;std::string name="model.language_model.layers."+std::to_string(layer)+".mlp.experts."+(down?"down_proj":"gate_up_proj");const auto&meta=q3_native_index.at("tensors").at(name);size_t stride=meta.at("expert_stride");
  if(stride%1600||stride/1600*4096!=size_t(cols)*rows)throw std::runtime_error("Native matrix source stride");
  Context weights;auto*w=ggml_new_tensor_3d(weights.ctx,GGML_TYPE_IQ4_NL,cols,rows,active.size());weights.allocate(ops.backend);ggml_backend_buffer_set_usage(weights.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  using Mark=bool(*)(ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<Mark>(dlsym(lib,"ggml_backend_hexagon_millie_q3cb1358_native_iq4")):nullptr;
  if(!mark||!mark(w)||ggml_nbytes(w)!=active.size()*(stride/1600)*2304)throw std::runtime_error("Native matrix destination allocation/layout");
  size_t source_bytes=active.size()*stride;std::vector<uint8_t>encoded;uint8_t*source=nullptr;
  {PhaseTimer timer(phases,"q3_prefill_matrix_read_storage_prepare");if(MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_REUSE_READ")){
   if(q3_matrix_read_capacity<source_bytes){size_t capacity=std::max(source_bytes,size_t(512)*1280*2560/4096*1600);auto next=std::unique_ptr<uint8_t[]>(new uint8_t[capacity]);q3_matrix_read_buffer=std::move(next);q3_matrix_read_capacity=capacity;phases["q3_prefill_matrix_read_buffer_grows"]++;phases["q3_prefill_matrix_peak_read_buffer_bytes"]=std::max(phases["q3_prefill_matrix_peak_read_buffer_bytes"],double(capacity));}
   source=q3_matrix_read_buffer.get();
  }else{encoded.resize(source_bytes);source=encoded.data();}}
  // All source_bytes are filled by checked synchronous reads below; retained
  // capacity beyond this span is never passed to the layout converter.
  std::vector<millie_vk::DiskWeights::Range>ranges;uint64_t base=meta.at("offset");for(size_t i=0;i<active.size();i++)ranges.push_back({base+size_t(active[i])*stride,source+i*stride,stride});
  {PhaseTimer timer(phases,"q3_prefill_matrix_native_read");q3_native_bulk->read_many(ranges);}read_bytes+=source_bytes;
  {PhaseTimer timer(phases,"q3_prefill_matrix_transcode");native_q3_to_iq4_tiles(source,static_cast<uint8_t*>(w->data),source_bytes/1600,pool);}
  {PhaseTimer timer(phases,"q3_prefill_matrix_read_storage_release");std::vector<uint8_t>().swap(encoded);}phases["q3_prefill_matrix_calls"]++;
  return routed(input,mapped,{},rows,cols,active.size(),down,{},{},consume,w);
 }
 Vec q3_prefill_matrix_routed(unsigned layer,const std::vector<uint32_t>&active,const Vec&input,const std::vector<int32_t>&mapped,bool down,const std::function<void(const float*,size_t)>&consume={}){
  PhaseTimer timer(phases,"q3_prefill_matrix_inclusive");size_t n=mapped.size()/10;unsigned cols=down?640:2560,rows=down?2560:1280;
  if(layer>=48||n<=5||n>q3_maximum_wave_rows()||mapped.size()!=n*10||input.size()!=n*(down?6400:2560)||active.empty()||active.size()>512||native_tiled_experts||reference_moe||!MILLIE_VERIFY_ENV("MILLIE_Q3_IQ4_CARRIER"))throw std::runtime_error("Prefill matrix Q3 input extent/mode");
  std::array<bool,512>unique{};for(auto id:active){if(id>=512||unique[id])throw std::runtime_error("Prefill matrix active expert IDs");unique[id]=true;}
  for(auto slot:mapped)if(slot<0||size_t(slot)>=active.size())throw std::runtime_error("Prefill matrix expert mapping");
  size_t pipeline_min_rows=2048;
  if(const char*value=MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_PIPELINE_MIN_ROWS")){
   pipeline_min_rows=std::stoul(value);
   if(pipeline_min_rows<128||pipeline_min_rows>16384)throw std::runtime_error("Matrix pipeline minimum rows outside128..16384");
  }
  if(MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_PIPELINE")&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_NATIVE_IQ4")&&n>=pipeline_min_rows)return q3_matrix_pipeline_routed(layer,active,input,mapped,down,consume);
  if(q3_matrix_pipeline_weights[0])q3_matrix_pipeline_clear();
  if(MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_NATIVE_IQ4"))return q3_prefill_native_matrix_routed(layer,active,input,mapped,down,consume);
  std::string name="model.language_model.layers."+std::to_string(layer)+".mlp.experts."+(down?"down_proj":"gate_up_proj");const auto&meta=manifest.at("tensors").at(name);
  size_t total_bytes=meta.at("nbytes");if(meta.at("kind")!="q3"||meta.at("logical_shape").at(0)!=512||total_bytes%512)throw std::runtime_error("Prefill matrix source format");size_t stride=total_bytes/512;
  if(stride%1570||stride/1570*4096!=size_t(cols)*rows)throw std::runtime_error("Prefill matrix source stride");
  std::vector<uint8_t>packed(active.size()*stride);std::vector<millie_vk::DiskWeights::Range>ranges;uint64_t base=meta.at("offset");for(size_t i=0;i<active.size();i++)ranges.push_back({base+size_t(active[i])*stride,packed.data()+i*stride,stride});
  {PhaseTimer read_timer(phases,"q3_prefill_matrix_read");read_experts(ranges);}read_bytes+=packed.size();phases["q3_prefill_matrix_calls"]++;
  return routed(input,mapped,packed,rows,cols,active.size(),down,{},{},consume);
 }
 Vec q3_device_routed(unsigned layer,const std::vector<uint32_t>&active,const Vec&input,const std::vector<int32_t>&mapped,bool down,const std::function<void(const float*,size_t)>&consume={},std::vector<int32_t>*prepared_ids=nullptr){
  unsigned capacity=q3_device_capacity();bool native=MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_TILES")!=nullptr;
  const size_t mapped_limit=q3_prefill_active&&native&&prepared_ids&&!down&&!native_q3_a16&&!reference_moe?320:40;
  if(layer>=48||active.empty()||active.size()>capacity||mapped.empty()||mapped.size()>mapped_limit||mapped.size()%10||!MILLIE_VERIFY_ENV("MILLIE_Q3_IQ4_CARRIER"))throw std::runtime_error("Q3 device cache extent/mode");
  PhaseTimer inclusive(phases,"q3_device_inclusive");
  if(!q3_prefill_active&&q3_read_ahead&&q3_read_ahead->direct(layer)){PhaseTimer wait_timer(phases,"q3_direct_prefetch_wait");q3_read_ahead->wait(layer);q3_read_ahead->use_direct(layer,active);}
  using Mark=bool(*)(ggml_tensor*);static void*library=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
  static auto mark=library?reinterpret_cast<Mark>(dlsym(library,native?"ggml_backend_hexagon_millie_q3_native_bank":"ggml_backend_hexagon_millie_q3cb1358_native_iq4")):nullptr;
  if(!mark)throw std::runtime_error("Q3 native bank marker unavailable");
  if(!q3_prefill_active)q3_prefill_release();
  if(q3_prefill_active&&q3_prefill_layer!=layer){
   if(q3_prefill_bank){q3_prefill_bank->slots.fill(-1);q3_prefill_bank->ids.fill(512);q3_prefill_bank->used.fill(0);}
   q3_prefill_layer=layer;++q3_prefill_layer_resets;
  }
  auto&entry=q3_prefill_active?q3_prefill_bank:q3_device_banks[layer];
  auto&slabs=q3_prefill_active?q3_prefill_slabs:q3_device_slabs;
  if(!entry){
   PhaseTimer timer(phases,"q3_device_bank_allocate");auto bank=std::make_unique<Q3DeviceBank>();bank->storage=std::make_unique<Context>(65536);
   for(unsigned phase=0;phase<2;phase++)bank->tensors[phase]=native?ggml_new_tensor_3d(bank->storage->ctx,GGML_TYPE_I32,((phase?640:2560)/128)*400,(phase?2560:1280)/32,capacity):ggml_new_tensor_3d(bank->storage->ctx,GGML_TYPE_IQ4_NL,phase?640:2560,phase?2560:1280,capacity);
   auto type=ggml_backend_get_default_buffer_type(ops.backend);size_t alignment=ggml_backend_buft_get_alignment(type);std::array<size_t,2>sizes{};
   for(unsigned phase=0;phase<2;phase++){size_t bytes=ggml_backend_buft_get_alloc_size(type,bank->tensors[phase]);sizes[phase]=(bytes+alignment-1)/alignment*alignment;}
   for(unsigned phase=0;phase<2;phase++){
    if(slabs.empty()||slabs.back()->allocator.offset+sizes[phase]>slabs.back()->capacity){
     auto slab=std::make_unique<DenseSlab>();slab->capacity=(q3_prefill_active?1:2)*(sizes[0]+sizes[1]);slab->buffer=ggml_backend_alloc_buffer(ops.backend,slab->capacity);
     if(!slab->buffer)throw std::runtime_error("Q3 device slab allocation failed");ggml_backend_buffer_set_usage(slab->buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);slab->allocator=ggml_tallocr_new(slab->buffer);slabs.push_back(std::move(slab));
    }
    if(ggml_tallocr_alloc(&slabs.back()->allocator,bank->tensors[phase])!=GGML_STATUS_SUCCESS||!mark(bank->tensors[phase]))throw std::runtime_error("Q3 device native tensor allocation/tag");
   }
   if(q3_prefill_active){size_t bytes=0;for(const auto&slab:slabs)bytes+=slab->capacity;q3_prefill_peak_slab_bytes=std::max(q3_prefill_peak_slab_bytes,uint64_t(bytes));}
   entry=std::move(bank);
  }
  auto&bank=*entry;std::array<bool,512>needed{};for(auto id:active){if(id>=512||needed[id])throw std::runtime_error("Invalid/duplicate Q3 active expert");needed[id]=true;}
  auto slots=bank.slots;auto ids=bank.ids;auto used=bank.used;uint64_t tick=++q3_device_tick;
  std::vector<std::pair<uint32_t,unsigned>>missing;
  for(auto expert:active){
   if(slots[expert]>=0){used[slots[expert]]=tick;q3_device_hits++;continue;}
   unsigned slot=capacity;
   for(unsigned i=0;i<capacity;i++)if(ids[i]==512){slot=i;break;}
   if(slot==capacity)for(unsigned i=0;i<capacity;i++)if(!needed[ids[i]]&&(slot==capacity||used[i]<used[slot]))slot=i;
   if(slot==capacity)throw std::runtime_error("Q3 device cache has no evictable slot");
   if(ids[slot]<512)slots[ids[slot]]=-1;ids[slot]=expert;slots[expert]=slot;used[slot]=tick;missing.emplace_back(expert,slot);
  }
  if(!missing.empty()){
   PhaseTimer timer(phases,"q3_device_fill");
   for(unsigned phase=0;phase<2;phase++){
    std::string name="model.language_model.layers."+std::to_string(layer)+".mlp.experts."+(phase?"down_proj":"gate_up_proj");
    const auto&meta=manifest.at("tensors").at(name);if(meta.at("kind")!="q3"||meta.at("logical_shape").at(0)!=512)throw std::runtime_error("Q3 device source format");
    if(native&&q3_native_bulk&&MILLIE_VERIFY_ENV("MILLIE_Q3_DIRECT_NATIVE_READ")){
     const auto&entry=q3_native_index.at("tensors").at(name);size_t stride=entry.at("expert_stride");
     if(ggml_nbytes(bank.tensors[phase])/capacity!=stride)throw std::runtime_error("Direct native Q3 stride");
     std::vector<millie_vk::DiskWeights::Range>ranges;
     if(q3_read_ahead&&std::any_of(missing.begin(),missing.end(),[&](auto pair){return q3_read_ahead->contains(layer,pair.first);})){PhaseTimer wait_timer(phases,"q3_read_ahead_wait");q3_read_ahead->wait(layer);}
     for(auto pair:missing){auto*destination=(uint8_t*)bank.tensors[phase]->data+size_t(pair.second)*stride;
      if(q3_read_ahead&&q3_read_ahead->copy(layer,pair.first,phase,destination,stride))continue;
      ranges.push_back({entry.at("offset").get<uint64_t>()+size_t(pair.first)*stride,destination,stride});
     }
     {PhaseTimer read_timer(phases,"q3_device_read");PhaseTimer direct_timer(phases,"q3_direct_native_read");q3_native_bulk->read_many(ranges);}read_bytes+=missing.size()*stride;q3_device_weight_bytes+=missing.size()*stride;continue;
    }
    std::vector<uint8_t>encoded;
    if(native&&q3_native_bulk){
     const auto&entry=q3_native_index.at("tensors").at(name);size_t stride=entry.at("expert_stride");encoded.resize(missing.size()*stride);std::vector<millie_vk::DiskWeights::Range>ranges;
     for(size_t i=0;i<missing.size();i++)ranges.push_back({entry.at("offset").get<uint64_t>()+size_t(missing[i].first)*stride,encoded.data()+i*stride,stride});
     {PhaseTimer read_timer(phases,"q3_device_read");q3_native_bulk->read_many(ranges);}read_bytes+=encoded.size();q3_device_weight_bytes+=encoded.size();
    }else{
     size_t source_stride=meta.at("nbytes").get<size_t>()/512;std::vector<uint8_t>source(missing.size()*source_stride);std::vector<millie_vk::DiskWeights::Range>ranges;
     for(size_t i=0;i<missing.size();i++)ranges.push_back({meta.at("offset").get<uint64_t>()+size_t(missing[i].first)*source_stride,source.data()+i*source_stride,source_stride});
     {PhaseTimer read_timer(phases,"q3_device_read");read_experts(ranges);}read_bytes+=source.size();q3_device_weight_bytes+=source.size();
     {PhaseTimer convert_timer(phases,"q3_device_convert");encoded=native?q3_to_native_tiles(source.data(),source.size(),phase?2560:1280,phase?640:2560):q3_to_iq4_carrier(source.data(),source.size());}
    }
    auto upload_start=Clock::now();size_t stride=ggml_nbytes(bank.tensors[phase])/capacity;
    if(native){
     if(stride*missing.size()!=encoded.size())throw std::runtime_error("Native Q3 cached stride");
     for(size_t i=0;i<missing.size();i++)memcpy((uint8_t*)bank.tensors[phase]->data+size_t(missing[i].second)*stride,encoded.data()+i*stride,stride);phases["q3_device_stage_upload_copy"]+=seconds(upload_start);continue;
    }
    Context temporary(65536);auto*w=ggml_new_tensor_3d(temporary.ctx,GGML_TYPE_IQ4_NL,phase?640:2560,phase?2560:1280,missing.size());
    temporary.allocate(ops.backend);ggml_backend_buffer_set_usage(temporary.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if(ggml_nbytes(w)!=encoded.size())throw std::runtime_error("Q3 temporary carrier extent");ggml_backend_tensor_set(w,encoded.data(),0,encoded.size());
    if(stride*missing.size()!=encoded.size())throw std::runtime_error("Q3 device native stride");
    for(size_t i=0;i<missing.size();i++)memcpy((uint8_t*)bank.tensors[phase]->data+size_t(missing[i].second)*stride,(const uint8_t*)w->data+i*stride,stride);phases["q3_device_stage_upload_copy"]+=seconds(upload_start);
   }
   bank.slots=slots;bank.ids=ids;bank.used=used;q3_device_misses+=missing.size();
  }else bank.used=used;
  std::vector<int32_t>physical;physical.reserve(mapped.size());
  for(auto index:mapped){if(index<0||size_t(index)>=active.size()||bank.slots[active[index]]<0)throw std::runtime_error("Q3 physical slot mapping");physical.push_back(bank.slots[active[index]]);}
  if(prepared_ids){*prepared_ids=std::move(physical);return {};}
  if(native)return native_q3_routed(input,physical,bank.tensors[down],down,consume);
  return routed(input,physical,{},down?2560:1280,down?640:2560,capacity,down,{},{},consume,bank.tensors[down]);
 }

 static unsigned q3_maximum_wave_rows(){
  if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_LARGE_PREFILL"))return 4096;
  unsigned rows=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_MAX_ROWS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_MAX_ROWS")):8192;
  if(rows<8192||rows>16384)throw std::runtime_error("Q3 large prefill limit outside8192..16384");
  return rows;
 }
 Vec q3_device_routed_waves(unsigned layer,const std::vector<uint32_t>&active,const Vec&input,const std::vector<int32_t>&mapped,bool down,const std::function<void(const float*,size_t)>&consume={}){
  const size_t n=mapped.size()/10,in_width=down?6400:2560,out_width=down?25600:12800;
  if(!MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_TILES")||!n||n>q3_maximum_wave_rows()||mapped.size()!=n*10||active.empty()||active.size()>512||input.size()!=n*in_width)throw std::runtime_error("Native Q3 wave input extent");
  std::array<bool,512>unique{};for(auto id:active){if(id>=512||unique[id])throw std::runtime_error("Native Q3 wave active IDs");unique[id]=true;}
  for(auto id:mapped)if(id<0||size_t(id)>=active.size())throw std::runtime_error("Native Q3 wave mapping");
  PhaseTimer timer(phases,"q3_native_waves");Vec output(n*out_width);
  for(size_t first=0;first<n;){
   std::array<bool,512>needed{};size_t last=first,used=0;
   for(;last<n&&last<first+4;last++){
    auto trial=needed;size_t trial_used=used;
    for(size_t j=last*10;j<(last+1)*10;j++)if(!trial[mapped[j]]){trial[mapped[j]]=true;trial_used++;}
    if(trial_used>q3_device_capacity())break;
    needed=trial;used=trial_used;
   }
   if(last==first)throw std::runtime_error("Native Q3 wave cannot fit one token");
   std::vector<uint32_t>subset;std::array<int32_t,512>remap;remap.fill(-1);
   for(size_t j=0;j<active.size();j++)if(needed[j]){remap[j]=subset.size();subset.push_back(active[j]);}
   std::vector<int32_t>ids;for(size_t j=first*10;j<last*10;j++)ids.push_back(remap[mapped[j]]);
   Vec x(input.begin()+first*in_width,input.begin()+last*in_width);
   auto y=q3_device_routed(layer,subset,x,ids,down);
   if(y.size()!=(last-first)*out_width)throw std::runtime_error("Native Q3 wave output extent");
   std::copy(y.begin(),y.end(),output.begin()+first*out_width);first=last;
  }
  if(consume){consume(output.data(),output.size());return {};}return output;
 }
 Vec q3_device_fused_waves(unsigned layer,const std::vector<uint32_t>&active,const Vec&input,const std::vector<int32_t>&mapped){
  const size_t n=mapped.size()/10;
  if(!MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_TILES")||!n||n>q3_maximum_wave_rows()||mapped.size()!=n*10||active.empty()||active.size()>512||input.size()!=n*2560)throw std::runtime_error("Native Q3 fused wave extent");
  std::array<bool,512>unique{};for(auto id:active){if(id>=512||unique[id])throw std::runtime_error("Native Q3 fused wave active IDs");unique[id]=true;}for(auto id:mapped)if(id<0||size_t(id)>=active.size())throw std::runtime_error("Native Q3 fused wave mapping");
  struct PrefillScope{bool&flag;bool previous;~PrefillScope(){flag=previous;}}scope{q3_prefill_active,q3_prefill_active};
  q3_prefill_active=n>4&&q3_prefill_capacity;
  unsigned wave_rows=4;
  if(n>5&&MILLIE_VERIFY_ENV("MILLIE_Q3_FUSED_EXPERT_GRAPH"))if(const char*setting=MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_WAVE_ROWS")){
   wave_rows=std::stoul(setting);if(wave_rows!=4&&wave_rows!=8&&wave_rows!=16&&wave_rows!=32)throw std::runtime_error("Prefill wave rows must be4,8,16,or32");
   if(wave_rows>4&&(native_q3_a16||reference_moe))throw std::runtime_error("Wider prefill waves require native Q3 A8 mode");
  }
  PhaseTimer timer(phases,"q3_native_fused_waves");Vec output(n*25600);
  if(n>5&&q3_prefill_active&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_EAGER_WEIGHTS")){
   PhaseTimer preload(phases,"q3_prefill_eager_weights");
   std::array<bool,512>needed{};for(auto index:mapped)needed[index]=true;
   std::vector<uint32_t>subset;std::array<int32_t,512>remap;remap.fill(-1);
   for(size_t i=0;i<active.size();i++)if(needed[i]){remap[i]=subset.size();subset.push_back(active[i]);}
   if(subset.size()>q3_device_capacity())throw std::runtime_error("Eager prefill expert set exceeds bank capacity");
   std::vector<int32_t>seed(10),physical;for(size_t i=0;i<seed.size();i++)seed[i]=remap[mapped[i]];
   q3_device_routed(layer,subset,{},seed,false,{},&physical);
  }
  for(size_t first=0;first<n;){
   std::array<bool,512>needed{};size_t last=first,used=0;
   for(;last<n&&last<first+wave_rows;last++){auto trial=needed;size_t count=used;for(size_t j=last*10;j<(last+1)*10;j++)if(!trial[mapped[j]]){trial[mapped[j]]=true;count++;}if(count>q3_device_capacity())break;needed=trial;used=count;}
   if(last==first)throw std::runtime_error("Native Q3 fused wave cannot fit one token");
   std::vector<uint32_t>subset;std::array<int32_t,512>remap;remap.fill(-1);for(size_t j=0;j<active.size();j++)if(needed[j]){remap[j]=subset.size();subset.push_back(active[j]);}std::vector<int32_t>ids;for(size_t j=first*10;j<last*10;j++)ids.push_back(remap[mapped[j]]);
   if(MILLIE_VERIFY_ENV("MILLIE_Q3_FUSED_EXPERT_GRAPH")){
    Vec part(input.begin()+first*2560,input.begin()+last*2560);std::vector<int32_t>physical;q3_device_routed(layer,subset,part,ids,false,{},&physical);
    auto&bank=q3_prefill_active?q3_prefill_bank:q3_device_banks[layer];auto down=native_q3_fused(part,physical,bank->tensors[0],bank->tensors[1]);
    if(down.size()!=(last-first)*25600)throw std::runtime_error("Single-graph Q3 wave output extent");std::copy(down.begin(),down.end(),output.begin()+first*25600);first=last;continue;
   }
   auto up=q3_device_routed(layer,subset,Vec(input.begin()+first*2560,input.begin()+last*2560),ids,false);if(up.size()!=(last-first)*12800)throw std::runtime_error("Native Q3 fused up extent");Vec act((last-first)*6400);
   {PhaseTimer activation(phases,"moe_activation_cpu");pool.run((last-first)*10,[&](size_t slot){for(unsigned j=0;j<640;j++){float gate=hf(up[slot*1280+j]),value=hf(up[slot*1280+640+j]);act[slot*640+j]=(reference_moe&2)?reference_moe_silu_product(gate,value,sigmoid(gate)):hf(hf(gate*hf(sigmoid(gate)))*value);}});}
   auto down=q3_device_routed(layer,subset,act,ids,true);if(down.size()!=(last-first)*25600)throw std::runtime_error("Native Q3 fused down extent");std::copy(down.begin(),down.end(),output.begin()+first*25600);first=last;
  }return output;
 }
 Vec routed(const Vec&input,const std::vector<int32_t>&ids,const std::vector<uint8_t>&packed,uint32_t rows,uint32_t cols,uint32_t experts,bool down,const std::function<void(uint8_t*,size_t)>&fill={},const std::function<void()>&overlap={},const std::function<void(const float*,size_t)>&consume={},ggml_tensor*resident_bank=nullptr){PhaseTimer timer(phases,"routed_inclusive");
  if(resident_bank&&ids.size()==10&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CACHE_ROUTED_GRAPHS"))return cached_routed(input,ids,resident_bank,down,overlap,consume);
  bool codebook=MILLIE_VERIFY_ENV("MILLIE_Q3_IQ4_CARRIER")!=nullptr;
  uint32_t n=ids.size()/10;auto start=Clock::now();std::vector<uint8_t>converted;if(!expert_disk&&!resident_bank)converted=codebook?q3_to_iq4_carrier(packed.data(),packed.size()):q3_to_q8(packed.data(),packed.size());const auto&encoded=expert_disk?packed:converted;phases["q2_conversion"]+=seconds(start);auto upload_start=Clock::now();Context weights,context;
  ggml_tensor*w=nullptr;
  if(resident_bank){if((!native_tiled_experts&&!(codebook&&resident_bank->type==GGML_TYPE_IQ4_NL))||resident_bank->ne[0]!=cols||resident_bank->ne[1]!=rows||resident_bank->ne[2]!=experts)throw std::runtime_error("Persistent expert bank shape");w=resident_bank;}
  else if(native_tiled_experts){if(!fill||experts>512)throw std::runtime_error("Native tiled expert fill missing");w=expert_bank(down,experts);fill((uint8_t*)w->data,ggml_nbytes(w)/w->ne[2]);}
  else{w=ggml_new_tensor_3d(weights.ctx,codebook?GGML_TYPE_IQ4_NL:GGML_TYPE_Q8_0,cols,rows,experts);weights.allocate(ops.backend);ggml_backend_buffer_set_usage(weights.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);if(ggml_nbytes(w)!=encoded.size())throw std::runtime_error("Native routed Q2 weight shape");ggml_backend_tensor_set(w,encoded.data(),0,encoded.size());if(codebook){using Mark=bool(*)(ggml_tensor*);static void*library=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=library?reinterpret_cast<Mark>(dlsym(library,"ggml_backend_hexagon_millie_q3cb1358_mark_iq4")):nullptr;if(!mark||!mark(w))throw std::runtime_error("Explicit Q3 codebook backend marker unavailable");}}weight_seconds+=seconds(start);phases["q2_allocation_upload"]+=seconds(upload_start);
  auto*x=ggml_new_tensor_3d(context.ctx,GGML_TYPE_F32,cols,down?10:1,n),*indices=ggml_new_tensor_2d(context.ctx,GGML_TYPE_I32,10,n);auto*y=ggml_mul_mat_id(context.ctx,w,x,indices);ggml_set_output(y);if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),y))throw std::runtime_error("Native routed operation unsupported");auto*graph=ggml_new_graph_custom(context.ctx,32,false);ggml_build_forward_expand(graph,y);allocate_scratch(context);
  start=Clock::now();if(ggml_nbytes(x)!=input.size()*4)throw std::runtime_error("Native routed input size");ggml_backend_tensor_set(x,input.data(),0,input.size()*4);ggml_backend_tensor_set(indices,ids.data(),0,ids.size()*4);if(overlap)overlap();if(ggml_backend_graph_compute(ops.backend,graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Native routed execution failed");ggml_backend_synchronize(ops.backend);if(consume){if(y->type!=GGML_TYPE_F32||!ggml_is_contiguous(y)||!y->data||ggml_nbytes(y)!=size_t(n)*10*rows*4)throw std::runtime_error("Direct routed output layout unsupported");matrix_seconds+=seconds(start);linear_calls++;consume(static_cast<const float*>(y->data),size_t(n)*10*rows);return {};}
  auto download_start=Clock::now();Vec output(size_t(n)*10*rows);ggml_backend_tensor_get(y,output.data(),0,output.size()*4);phases["routed_output_download"]+=seconds(download_start);matrix_seconds+=seconds(start);linear_calls++;return output;
 }
 std::unique_ptr<DenseWeight>draft_head_prefix,draft_head_special;
 Vec draft_logits(const Vec&input){
  const char*setting=MILLIE_VERIFY_ENV("MILLIE_MTP_VOCAB_PREFIX");if(!setting)return last_logits(input);
  unsigned limit=std::stoul(setting);if(limit<1024||limit>248064||limit%32||input.size()!=2560||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_SLABS"))throw std::runtime_error("Draft vocabulary prefix extent");
  auto&full=dense_weight("lm_head.weight",true);
  if(std::string(ggml_type_name(full.tensor->type))!="millie_q4g16_a8")throw std::runtime_error("Draft prefix requires native tiled Q4 A8 head");
  if(!draft_head_prefix){auto w=std::make_unique<DenseWeight>();w->rows=w->padded=limit;w->cols=full.cols;w->tensor=ggml_new_tensor_2d(w->storage.ctx,full.tensor->type,w->cols,limit);
   if(ggml_backend_tensor_alloc(full.tensor->buffer,w->tensor,full.tensor->data)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Draft head prefix alias allocation");
   // The alias shares the immutable packed weight representation and flags.
   w->tensor->extra=full.tensor->extra;draft_head_prefix=std::move(w);
  }
  if(draft_head_prefix->rows!=limit)throw std::runtime_error("Draft vocabulary limit changed");
  auto prefix_logits=cached_linear(input,"mtp_head_prefix_"+std::to_string(limit),*draft_head_prefix,true);
  if(MILLIE_VERIFY_ENV("MILLIE_MTP_CHECK_PREFIX_HEAD")){auto reference=last_logits(input);if(!std::equal(prefix_logits.begin(),prefix_logits.end(),reference.begin()))throw std::runtime_error("Draft prefix logits differ from full head");}
  Vec output(248320,-INFINITY);std::copy(prefix_logits.begin(),prefix_logits.end(),output.begin());
  if(MILLIE_VERIFY_ENV("MILLIE_MTP_VOCAB_INCLUDE_SPECIAL")){
   constexpr unsigned first=248032,count=32;
   if(!draft_head_special){auto w=std::make_unique<DenseWeight>();w->rows=w->padded=count;w->cols=full.cols;w->tensor=ggml_new_tensor_2d(w->storage.ctx,full.tensor->type,w->cols,count);void*data=static_cast<char*>(full.tensor->data)+size_t(first)*full.tensor->nb[1];if(ggml_backend_tensor_alloc(full.tensor->buffer,w->tensor,data)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Special-token head alias allocation");w->tensor->extra=full.tensor->extra;draft_head_special=std::move(w);}
   auto special=cached_linear(input,"mtp_head_special",*draft_head_special,true);
   if(MILLIE_VERIFY_ENV("MILLIE_MTP_CHECK_PREFIX_HEAD")){auto reference=last_logits(input);if(!std::equal(special.begin(),special.end(),reference.begin()+first))throw std::runtime_error("Special-token prefix head mismatch");}
   std::copy(special.begin(),special.end(),output.begin()+first);
  }
  return output;
 }
 Vec last_logits(const Vec&input){
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CACHE_LM_HEAD")){auto y=linear(input,"lm_head.weight");size_t n=input.size()/2560,rows=y.size()/n;if(rows<248320)throw std::runtime_error("Cached head width");if(rows==248320)return y;Vec out(n*248320);for(size_t t=0;t<n;t++)std::copy_n(y.data()+t*rows,248320,out.data()+t*248320);return out;}
  if(input.empty()||input.size()%2560)throw std::runtime_error("LM head input width");uint32_t n=input.size()/2560;const auto&meta=manifest.at("tensors").at("lm_head.weight");uint32_t rows=meta.at("logical_shape").at(0),cols=2560;Vec out(size_t(n)*248320);
  for(uint32_t first=0;first<rows;first+=4096){uint32_t count=std::min(4096u,rows-first);auto start=Clock::now();auto packed=read("lm_head.weight",size_t(first)*cols/512*290,size_t(count)*cols/512*290);std::vector<_Float16>values(size_t(count)*cols);pool.run((packed.size()/290+31)/32,[&](size_t group){for(size_t packet=group*32;packet<std::min(packed.size()/290,(group+1)*32);packet++)q4_packet_half(packed.data()+packet*290,values.data()+packet*512);});
   Context weights,context;auto*w=ggml_new_tensor_2d(weights.ctx,GGML_TYPE_F16,cols,count);weights.allocate(ops.backend);if(n>1)ggml_backend_buffer_set_usage(weights.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);ggml_backend_tensor_set(w,values.data(),0,values.size()*2);weight_seconds+=seconds(start);auto*x=ggml_new_tensor_2d(context.ctx,GGML_TYPE_F32,cols,n);auto*y=ggml_mul_mat(context.ctx,w,x);ggml_set_output(y);if(!ggml_backend_dev_supports_op(ggml_backend_get_device(ops.backend),y))throw std::runtime_error("LM head native operation unsupported");auto*graph=ggml_new_graph_custom(context.ctx,32,false);ggml_build_forward_expand(graph,y);allocate_scratch(context);start=Clock::now();ggml_backend_tensor_set(x,input.data(),0,input.size()*4);if(ggml_backend_graph_compute(ops.backend,graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Native LM head execution failed");ggml_backend_synchronize(ops.backend);Vec tile(size_t(n)*count);ggml_backend_tensor_get(y,tile.data(),0,tile.size()*4);for(uint32_t t=0;t<n;t++)for(uint32_t j=0;j<count&&first+j<248320;j++)out[size_t(t)*248320+first+j]=bf(tile[size_t(t)*count+j]);matrix_seconds+=seconds(start);linear_calls++;
  }return out;
 }
};
}
