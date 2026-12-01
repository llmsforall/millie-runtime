#include "AdmissionAffinity.hpp"
#include "SparseScoresReuse.hpp"
#pragma once
#include <sched.h>
#include <set>
#include "Runtime.hpp"
#include "MultimodalPositions.hpp"
#include "CausalInplaceRows.hpp"
#include "NativeHC.hpp"
#include "ResidentAttention.hpp"
#include "DiskKV.hpp"
#include "KVPrefetchUnion.hpp"
#include "KVResidency.hpp"
#include "SourceAlignedKV.hpp"
#include "SourceResidentBitmap.hpp"
#include "SourceScoreCopy.hpp"
#include "SparseScores.hpp"
#include "SparseScoresWide.hpp"
#include "SparseScoresBF16.hpp"
#include "SparseResidentScores.hpp"
#include "CompactResidentScores.hpp"
#include "SparseTop512.hpp"
#include "GPUSelector.hpp"
#include "NPUSelector.hpp"
#include "YarnFrequencies.hpp"
#include "../expert-sharding/ExpertGPUClient.hpp"
#include "../sequence-sharding/Exchange.hpp"
namespace millie_htp {
class Model {
public:
 MultimodalPositions multimodal_positions;
 std::map<uint32_t,Vec> image_embeddings;
 Vec input_embedding(uint32_t token,uint32_t at){auto it=image_embeddings.find(at);return it==image_embeddings.end()?runtime.row("model.language_model.embed_tokens.weight",token):it->second;}

 // Optional transport progress callback, invoked only on the forward thread.
 std::function<void()> progress_hook;
 std::function<void(unsigned,unsigned,unsigned,const Vec&,const Vec&)>agent_recurrence_sink;
 std::function<void(unsigned,unsigned,unsigned,const Vec&,const std::vector<uint8_t>&,const Vec&)> agent_canonical_sink;
 std::function<void(unsigned,unsigned,unsigned,const Vec&,const std::vector<uint8_t>&,const Vec&)> agent_mtp_canonical_sink;
 std::array<uint32_t,48> last_routed_expert_union{};
 size_t last_prefill_attention_capacity=0,last_prefill_attention_rows=0,last_prefill_attention_growths=0;
 std::array<size_t,48> full_prefetch_rows{},last_full_kv_prefetch_rows{};
 millie_shard::Exchange shard;
 Runtime runtime;ExpertGPUClient expert_gpu;std::string prefix="model.language_model.";uint32_t position=0,hot=100;float bias=1.5f;
 std::array<millie_vk::ExpertCache,48>caches;
 std::array<Vec,48>conv_state,recurrent_state,key_state,value_state;
 uint64_t verify_direct_bank_calls=0,verify_direct_bank_read_bytes=0;
 std::array<std::unique_ptr<DiskKV>,48>disk_kv;
 void adapt_prefill_kv_cache(size_t rows){
  const char*setting=MILLIE_VERIFY_ENV("MILLIE_KV_PREFILL_CACHE_MAX_ROWS");
  if(!setting||rows<=5||prefix=="mtp.")return;
  size_t base=MILLIE_VERIFY_ENV("MILLIE_DISK_KV_CACHE_ROWS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_DISK_KV_CACHE_ROWS")):4096;
  size_t maximum=std::stoul(setting);
  // A wide fresh block needs more physical slots; smaller/cached appends
  // retain their normal bound rather than inheriting the wide allocation.
  if(rows>8192)if(const char*wide=MILLIE_VERIFY_ENV("MILLIE_KV_PREFILL_WIDE_CACHE_MAX_ROWS"))maximum=std::max(maximum,size_t(std::stoul(wide)));
  if(maximum<base||maximum>65536)throw std::runtime_error("Adaptive KV cache capacity");
  size_t scale=MILLIE_VERIFY_ENV("MILLIE_KV_PREFILL_CACHE_SCALE")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_KV_PREFILL_CACHE_SCALE")):1;
  if(scale<1||scale>2)throw std::runtime_error("Adaptive KV cache scale must be1 or2");
  size_t desired=std::max(base,std::min(maximum,rows*scale));bool changed=false;
  for(unsigned l=3;l<48;l+=4)if(disk_kv[l]){
   if(kv_pending[l].valid())throw std::runtime_error("Cannot resize KV cache with pending prefetch");
   changed|=disk_kv[l]->physical_cache_capacity()!=desired;
  }
  if(!changed)return;
  PhaseTimer timer(runtime.phases,"kv_physical_cache_resize");
  for(unsigned l=3;l<48;l+=4)if(disk_kv[l])disk_kv[l]->resize_physical_cache(desired);
 }
 std::array<PackedIndexStore,48>packed_index_keys;std::array<bool,48>packed_index_active{};
 std::shared_ptr<GPUSelectorContext>gpu_selector;std::array<std::unique_ptr<GPUSelectorKeys>,48>gpu_index;
 J gpu_selector_stats()const{uint64_t calls=0,bytes=0,cpu=0,gpu=0;double key=0,score=0,kernel=0;for(unsigned l=0;l<48;l++){cpu+=packed_index_keys[l].capacity_bytes();if(gpu_index[l]){auto&g=*gpu_index[l];calls+=g.calls;bytes+=g.key_upload_bytes;key+=g.key_seconds;score+=g.score_seconds;kernel+=g.kernel_seconds;gpu+=g.capacity_bytes();}}return J{{"staging_capacity_bytes",staging_capacity()},{"raw_score_capacity_bytes",raw_score_capacity()},{"calls",calls},{"key_upload_bytes",bytes},{"key_seconds",key},{"score_seconds",score},{"kernel_seconds",kernel},{"cpu_key_capacity_bytes",cpu},{"gpu_key_capacity_bytes",gpu}};}
 uint64_t lookahead_bfdot_calls=0;
 Vec selector_scores(unsigned layer,const Vec&query,unsigned blocks,unsigned rows,Pool&pool,bool prefill=false){
  unsigned minimum=MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR_MIN_BLOCKS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR_MIN_BLOCKS")):8192;
  if(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR")&&packed_index_active[layer]&&(gpu_index[layer]||blocks>=minimum)){
   if(!gpu_selector)gpu_selector=std::make_shared<GPUSelectorContext>();if(!gpu_index[layer])gpu_index[layer]=std::make_unique<GPUSelectorKeys>(gpu_selector);auto result=gpu_index[layer]->scores(packed_index_keys[layer],query,blocks,rows);
   if(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR_CHECK")){Vec reference;for(unsigned first=0;first<rows;first+=5){unsigned n=std::min(5u,rows-first);Vec part(query.begin()+size_t(first)*512,query.begin()+size_t(first+n)*512);auto values=fused_sparse_scores(pool,packed_index_keys[layer].host_vector(),part,blocks,n);reference.insert(reference.end(),values.begin(),values.end());}if(result!=reference)throw std::runtime_error("GPU selector scores differ from CPU");}else if(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR_DROP_HOST")&&(!MILLIE_VERIFY_ENV("MILLIE_NPU_PREFILL_SELECTOR")||MILLIE_VERIFY_ENV("MILLIE_NPU_SELECTOR_MAP_KEYS")))packed_index_keys[layer].drop_prefix(4096*128);return result;
  }
  if(MILLIE_VERIFY_ENV("MILLIE_KV_BF16_DOT")&&packed_index_active[layer])return bfdot_sparse_scores(pool,packed_index_keys[layer].host_vector(),query,blocks,rows);
  if(MILLIE_VERIFY_ENV("MILLIE_KV_WIDE_SCORE_TILE"))return packed_index_active[layer]?wide_sparse_scores(pool,packed_index_keys[layer].host_vector(),query,blocks,rows):wide_sparse_scores(pool,index_keys[layer],query,blocks,rows);
  if(prefill&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_SCORE_REUSE"))return packed_index_active[layer]?reuse_sparse_scores(pool,packed_index_keys[layer].host_vector(),query,blocks,rows):reuse_sparse_scores(pool,index_keys[layer],query,blocks,rows);
  return packed_index_active[layer]?fused_sparse_scores(pool,packed_index_keys[layer].host_vector(),query,blocks,rows):fused_sparse_scores(pool,index_keys[layer],query,blocks,rows);
 }
 std::unique_ptr<NPUSelector>npu_selector,npu_fresh_selector;
 NPUSelector&fresh_score_selector(){
  if(const char*keys=MILLIE_VERIFY_ENV("MILLIE_NPU_FRESH_SELECTOR_KEYS")){if(!npu_fresh_selector)npu_fresh_selector=std::make_unique<NPUSelector>(runtime.ops.backend,std::stoul(keys));return *npu_fresh_selector;}
  if(!npu_selector)npu_selector=std::make_unique<NPUSelector>(runtime.ops.backend);return *npu_selector;
 }
 std::unique_ptr<Pool>kv_selector_pool;
 std::unique_ptr<millie_vk::PrefetchWorker>kv_worker;
 std::array<std::future<void>,48>kv_pending;
 std::array<double,48>kv_work_seconds{},kv_score_seconds{},kv_read_seconds{};
 std::array<uint64_t,48>kv_skipped_prefetch_rows{};std::array<std::vector<uint32_t>,48>kv_partial_missed_ids;
 std::array<std::vector<uint32_t>,48>kv_prefetched_ids,kv_early_ids;
 std::array<std::vector<_Float16>,48>kv_prefetched_data;std::vector<uint32_t>shared_prefetch_ids;std::vector<_Float16>shared_prefetch_data;
 auto&prefetch_ids(unsigned layer){return MILLIE_VERIFY_ENV("MILLIE_KV_SHARED_STAGING")?shared_prefetch_ids:kv_prefetched_ids[layer];}
 auto&prefetch_data(unsigned layer){return MILLIE_VERIFY_ENV("MILLIE_KV_SHARED_STAGING")?shared_prefetch_data:kv_prefetched_data[layer];}
 size_t staging_capacity()const{size_t total=shared_prefetch_data.capacity();for(auto&x:kv_prefetched_data)total+=x.capacity();return total*2;}

 std::array<Vec,48>kv_early_scores,kv_early_queries;
 std::array<bool,48>kv_early_ready{};
 std::array<KVLogicalCache,48>kv_logical;std::array<Vec,48>kv_early_raw;Vec shared_early_raw; std::array<std::vector<_Float16>,48>kv_half_raw;std::vector<_Float16>shared_half_raw;
 static unsigned maximum_prefill_rows(){
  if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_LARGE_PREFILL"))return 4096;
  unsigned rows=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_MAX_ROWS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_MAX_ROWS")):8192;
  if(rows<8192||rows>16384)throw std::runtime_error("Experimental prefill limit outside8192..16384");
  return rows;
 }
 static unsigned half_raw_min_rows(){unsigned n=MILLIE_VERIFY_ENV("MILLIE_KV_RAW_SCORE_FP16_MIN_ROWS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_KV_RAW_SCORE_FP16_MIN_ROWS")):128;if(n<128||n>8192)throw std::runtime_error("Half score minimum rows outside128..8192");return n;}
 static uint64_t half_raw_min_context(){return MILLIE_VERIFY_ENV("MILLIE_KV_RAW_SCORE_FP16_MIN_CONTEXT")?std::stoull(MILLIE_VERIFY_ENV("MILLIE_KV_RAW_SCORE_FP16_MIN_CONTEXT")):0;}
 bool half_raw_enabled(unsigned rows)const{return MILLIE_VERIFY_ENV("MILLIE_KV_RAW_SCORE_FP16")&&rows>=half_raw_min_rows()&&position>=half_raw_min_context();}
 std::vector<_Float16>&half_raw(unsigned layer){return MILLIE_VERIFY_ENV("MILLIE_KV_SHARED_SCORE_SCRATCH")?shared_half_raw:kv_half_raw[layer];}
 Vec&early_raw(unsigned layer){return MILLIE_VERIFY_ENV("MILLIE_KV_SHARED_SCORE_SCRATCH")?shared_early_raw:kv_early_raw[layer];}
 size_t raw_score_capacity()const{size_t total=shared_early_raw.capacity();for(auto&x:kv_early_raw)total+=x.capacity();size_t half=shared_half_raw.capacity();for(auto&x:kv_half_raw)half+=x.capacity();return total*4+half*2;}
 std::array<std::vector<uint32_t>,48>kv_raw_top;std::array<std::vector<double>,48>kv_raw_mean,kv_raw_m2;
 static float kv_bias(){return MILLIE_VERIFY_ENV("MILLIE_KV_RESIDENCY_BIAS")?std::stof(MILLIE_VERIFY_ENV("MILLIE_KV_RESIDENCY_BIAS")):0;}
 void trim_completed_kv_aux(unsigned layer){
  if(kv_pending[layer].valid()||kv_early_ready[layer])throw std::runtime_error("KV auxiliary scratch still in use");
  // These vectors describe only the completed attention call, not committed
  // KV/logical-cache state. Keeping a4K-sized copy for all12 attention layers
  // retains roughly384MiB after their consumers have finished.
  constexpr size_t max_elements=1024*1024/sizeof(uint32_t);
  if(kv_early_queries[layer].capacity()>max_elements)Vec().swap(kv_early_queries[layer]);
  if(kv_early_scores[layer].capacity()>max_elements)Vec().swap(kv_early_scores[layer]);
  if(kv_early_ids[layer].capacity()>max_elements)std::vector<uint32_t>().swap(kv_early_ids[layer]);
  if(kv_raw_top[layer].capacity()>max_elements)std::vector<uint32_t>().swap(kv_raw_top[layer]);
 }
 void trim_completed_kv_prefill_scratch(bool for_decode=false){
  for(unsigned layer=0;layer<48;layer++)finish_kv_prefetch(layer);
  for(unsigned layer=0;layer<48;layer++)if(full_prefetch_rows[layer]||kv_early_ready[layer]||!prefetch_ids(layer).empty()||!prefetch_data(layer).empty()||!early_raw(layer).empty()||!half_raw(layer).empty())throw std::runtime_error("KV prefill scratch still in use");
  for(unsigned layer=0;layer<48;layer++){
   trim_completed_kv_aux(layer);
   if(early_raw(layer).capacity()>16*1024*1024)Vec().swap(early_raw(layer));
   if(half_raw(layer).capacity()>32*1024*1024)std::vector<_Float16>().swap(half_raw(layer));
   if(prefetch_data(layer).capacity()>32*1024*1024)std::vector<_Float16>().swap(prefetch_data(layer));
  }
  ggml_backend_synchronize(runtime.ops.backend);shared_prefill_attention.reset();
  if(for_decode)if(const char*setting=MILLIE_VERIFY_ENV("MILLIE_KV_POST_PREFILL_CACHE_ROWS")){
   const size_t capacity=std::stoul(setting);
   if(capacity<4096||capacity>8192)throw std::runtime_error("Post-prefill physical KV limit must be4096..8192");
   PhaseTimer timer(runtime.phases,"kv_post_prefill_cache_trim");
   // All prefetch readers and borrowed attention views have finished above.
   // This changes physical reuse only; evicted rows remain in canonical Q8 KV.
   for(unsigned layer=3;layer<48;layer+=4)
    if(disk_kv[layer]&&disk_kv[layer]->physical_cache_capacity()>capacity)
     disk_kv[layer]->resize_physical_cache(capacity);
  }
 }
 void gather_kv(unsigned layer,const std::vector<uint32_t>&ids,std::vector<_Float16>&out){
  auto&early=prefetch_ids(layer);const auto&data=prefetch_data(layer);if(early.empty()){disk_kv[layer]->gather_half(ids,out);return;}
  const size_t full=full_prefetch_rows[layer];if(full&&data.size()!=full*1024)throw std::runtime_error("Full KV staging extent");
  out.resize(ids.size()*1024);std::vector<uint32_t>missing;std::vector<size_t>positions;size_t at=0,hits=0;
  for(size_t i=0;i<ids.size();i++){if(full){if(ids[i]<full){memcpy(out.data()+i*1024,data.data()+size_t(ids[i])*1024,2048);hits++;}else{missing.push_back(ids[i]);positions.push_back(i);}continue;}while(at<early.size()&&early[at]<ids[i])at++;if(at<early.size()&&early[at]==ids[i]){memcpy(out.data()+i*1024,data.data()+at*1024,2048);hits++;}else{missing.push_back(ids[i]);positions.push_back(i);}}
  if(!missing.empty()){std::vector<_Float16>late;disk_kv[layer]->gather_half(missing,late);for(size_t i=0;i<missing.size();i++)memcpy(out.data()+positions[i]*1024,late.data()+i*1024,2048);}
  runtime.phases["kv_prefetch_rows_used"]+=hits;runtime.phases["kv_prefetch_rows_late"]+=missing.size();
 }

 void gather_kv_views(unsigned layer,const std::vector<uint32_t>&ids,std::vector<_Float16>&missing_data,std::vector<const _Float16*>&views,bool allow_cache_borrow=false){
  auto&early=prefetch_ids(layer);const auto&data=prefetch_data(layer);views.resize(ids.size());std::vector<uint32_t>missing;std::vector<size_t>slots;size_t at=0,hits=0;
  const size_t full=full_prefetch_rows[layer];if(full&&data.size()!=full*1024)throw std::runtime_error("Full KV staging extent");
  for(size_t i=0;i<ids.size();i++){if(full){if(ids[i]<full){views[i]=data.data()+size_t(ids[i])*1024;hits++;}else{missing.push_back(ids[i]);slots.push_back(i);}continue;}while(at<early.size()&&early[at]<ids[i])at++;if(at<early.size()&&early[at]==ids[i]){views[i]=data.data()+at*1024;hits++;}else{missing.push_back(ids[i]);slots.push_back(i);}}
  if(!missing.empty()){
   std::vector<const _Float16*>cached;
   if(allow_cache_borrow&&MILLIE_VERIFY_ENV("MILLIE_KV_PARTIAL_BORROW_ROWS")){
    if(!kv_partial_missed_ids[layer].empty())throw std::runtime_error("Previous borrowed KV misses still live");disk_kv[layer]->gather_partial_views(missing,missing_data,cached,kv_partial_missed_ids[layer]);for(size_t j=0;j<slots.size();j++)views[slots[j]]=cached[j];runtime.phases["kv_partial_borrow_rows"]+=missing.size()-kv_partial_missed_ids[layer].size();runtime.phases["kv_partial_read_rows"]+=kv_partial_missed_ids[layer].size();
   }else if(allow_cache_borrow&&MILLIE_VERIFY_ENV("MILLIE_KV_BORROW_CACHED_ROWS")&&disk_kv[layer]->borrow_cached_rows(missing,cached)){
    for(size_t j=0;j<slots.size();j++)views[slots[j]]=cached[j];
    runtime.phases["kv_borrowed_cache_rows"]+=missing.size();
   }else{disk_kv[layer]->gather_half(missing,missing_data);for(size_t j=0;j<slots.size();j++)views[slots[j]]=missing_data.data()+j*1024;}
  }
  if(!early.empty()){runtime.phases["kv_prefetch_rows_used"]+=hits;runtime.phases["kv_prefetch_rows_late"]+=missing.size();}
 }
 void align_physical_kv_cache(unsigned layer){
  if(!disk_kv[layer]||kv_logical[layer].order.empty())return;PhaseTimer timer(runtime.phases,"kv_align_physical_cache");
  std::vector<uint32_t>ordered;for(auto block:kv_logical[layer].order)for(unsigned j=0;j<4;j++)ordered.push_back(block*4+j);size_t capacity=disk_kv[layer]->physical_cache_capacity();if(ordered.size()>capacity)ordered.erase(ordered.begin(),ordered.end()-capacity);if(ordered.empty())return;
  auto sorted=ordered;std::sort(sorted.begin(),sorted.end());std::vector<_Float16>missing;std::vector<const _Float16*>views;gather_kv_views(layer,sorted,missing,views);std::vector<const _Float16*>ordered_views;ordered_views.reserve(ordered.size());for(auto id:ordered)ordered_views.push_back(views[std::lower_bound(sorted.begin(),sorted.end(),id)-sorted.begin()]);disk_kv[layer]->replace_cache_views(ordered,ordered_views);
 }
 void finish_kv_prefetch(unsigned layer){
  if(!kv_pending[layer].valid())return;auto start=Clock::now();kv_pending[layer].get();runtime.phases["kv_prefetch_wait"]+=seconds(start);
  runtime.phases["kv_prefetch_work"]+=kv_work_seconds[layer];runtime.phases["kv_prefetch_score"]+=kv_score_seconds[layer];runtime.phases["kv_prefetch_read"]+=kv_read_seconds[layer];runtime.phases["kv_prefetch_cached_rows_skipped"]+=kv_skipped_prefetch_rows[layer];
 }
 void start_kv_prefetch(unsigned layer,const Vec&residual){
  if(MILLIE_VERIFY_ENV("MILLIE_Q3_SOURCE_KV")&&prefix!="mtp."){
   if(MILLIE_VERIFY_ENV("MILLIE_KV_PREFETCH_LEAD")&&std::stoul(MILLIE_VERIFY_ENV("MILLIE_KV_PREFETCH_LEAD"))!=1)throw std::runtime_error("Source KV lookahead must use previous-layer entry residual");
   if(!kv_bias()||position+residual.size()/10240<=4096)return;
  }
  if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_KV_PREFETCH")||!disk_kv[layer]||position<2048)return;
  if(kv_pending[layer].valid())throw std::runtime_error("KV prefetch already pending");
  if(MILLIE_VERIFY_ENV("MILLIE_KV_SHARED_STAGING")&&(shard.active()||!shared_prefetch_ids.empty()||!shared_prefetch_data.empty()))throw std::runtime_error("Shared KV staging still in use or sharded");prefetch_ids(layer).clear();prefetch_data(layer).clear();full_prefetch_rows[layer]=0;kv_early_ready[layer]=false;auto begin=Clock::now();unsigned rows=residual.size()/10240,blocks=position/4;auto p=prefix+"layers."+std::to_string(layer)+".";
  // A long request can switch from half-score blocks to a smaller FP32 tail.
  // Do not retain the inactive format's capacity while allocating the next one.
  if(MILLIE_VERIFY_ENV("MILLIE_KV_RAW_SCORE_FP16")){
   if(!early_raw(layer).empty()||!half_raw(layer).empty())throw std::runtime_error("KV score format switch while scratch is in use");
   if(half_raw_enabled(rows))Vec().swap(early_raw(layer));else std::vector<_Float16>().swap(half_raw(layer));
  }
  const unsigned full_min=MILLIE_VERIFY_ENV("MILLIE_KV_FULL_LAYER_PREFILL_MIN_ROWS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_KV_FULL_LAYER_PREFILL_MIN_ROWS")):4096;
  if(full_min<6)throw std::runtime_error("Full KV prefill minimum rows must be at least6");
  const bool full_kv=MILLIE_VERIFY_ENV("MILLIE_KV_FULL_LAYER_PREFILL")&&rows>=full_min;
  if(full_kv&&(!kv_bias()||shard.active()))throw std::runtime_error("Full KV prefill requires biased early selection without sharding");
  const unsigned old_rows=position;
  auto mixed=hc(residual,p+"attn_hyper_connection",false).first;auto projection=linear(mixed,p+"self_attn.indexer.index_qk_proj");Vec query(size_t(rows)*512);
  for(unsigned t=0;t<rows;t++)std::copy_n(projection.data()+size_t(t)*640,512,query.data()+size_t(t)*512);
  if(rows>=512&&!verification&&!shard.active()&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_EARLY_RELEASE")){Vec().swap(mixed);Vec().swap(projection);}
  query=runtime.norm(query,p+"self_attn.indexer.q_layernorm.weight",128);rope(query,4,128,position);
  if(!kv_worker){{AdmissionAffinity selector_pool_affinity(MILLIE_VERIFY_ENV("MILLIE_KV_SELECTOR_POOL_MASK"));kv_selector_pool=std::make_unique<Pool>(MILLIE_VERIFY_ENV("MILLIE_KV_SELECTOR_THREADS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_KV_SELECTOR_THREADS")):4);}kv_worker=std::make_unique<millie_vk::PrefetchWorker>();}
  runtime.phases["kv_prefetch_projection"]+=seconds(begin);
  if(kv_bias()&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_KV_REUSE_EARLY_SELECTION"))throw std::runtime_error("KV residency bias requires early query reuse");
  if(MILLIE_VERIFY_ENV("MILLIE_KV_SHARED_SCORE_SCRATCH")&&(!shared_early_raw.empty()||!shared_half_raw.empty()))throw std::runtime_error("Shared KV score scratch still in use");
  if(kv_bias()){if(kv_bias()<0)throw std::runtime_error("KV bias must be nonnegative");if(rows<=5){if(early_raw(layer).capacity()>16*1024*1024)Vec().swap(early_raw(layer));if(half_raw(layer).capacity()>32*1024*1024)std::vector<_Float16>().swap(half_raw(layer));}if(half_raw_enabled(rows)){half_raw(layer).reserve(size_t(rows)*((blocks+4095)/4096)*4096);half_raw(layer).resize(size_t(rows)*blocks);}else{early_raw(layer).reserve(size_t(rows)*((blocks+4095)/4096)*4096);early_raw(layer).resize(size_t(rows)*blocks);}kv_raw_top[layer].resize(size_t(rows)*512);kv_raw_mean[layer].resize(rows);kv_raw_m2[layer].resize(rows);}
  kv_early_queries[layer]=query;
  if(full_kv){std::vector<uint32_t>().swap(kv_early_ids[layer]);Vec().swap(kv_early_scores[layer]);}
  else{kv_early_ids[layer].resize(size_t(rows)*512);kv_early_scores[layer].resize(size_t(rows)*512);}
  bool adaptive_npu=MILLIE_VERIFY_ENV("MILLIE_NPU_PREFILL_SELECTOR")!=nullptr;
  unsigned npu_min_rows=MILLIE_VERIFY_ENV("MILLIE_NPU_SELECTOR_MIN_ROWS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_NPU_SELECTOR_MIN_ROWS")):256,npu_min_blocks=MILLIE_VERIFY_ENV("MILLIE_NPU_SELECTOR_MIN_BLOCKS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_NPU_SELECTOR_MIN_BLOCKS")):8192;
  bool use_npu_scores=MILLIE_VERIFY_ENV("MILLIE_NPU_SELECTOR")||(adaptive_npu&&rows>=npu_min_rows&&blocks>=npu_min_blocks);
  auto npu_scores=[&](const auto&keys){if(half_raw_enabled(rows))npu_selector->scores(keys,query,blocks,rows,runtime.pool,half_raw(layer));else npu_selector->scores(keys,query,blocks,rows,runtime.pool,early_raw(layer));};
  if(use_npu_scores){if(!kv_bias()||!packed_index_active[layer]||(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR")&&!adaptive_npu))throw std::runtime_error("NPU selector requires biased packed keys; dual backend requires adaptive prefill mode");PhaseTimer timer(runtime.phases,"npu_selector_synchronous");if(!npu_selector)npu_selector=std::make_unique<NPUSelector>(runtime.ops.backend);if(MILLIE_VERIFY_ENV("MILLIE_NPU_SELECTOR_MAP_KEYS")){if(!MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR"))throw std::runtime_error("Mapped NPU keys require GPU canonical storage");if(!gpu_selector)gpu_selector=std::make_shared<GPUSelectorContext>();if(!gpu_index[layer])gpu_index[layer]=std::make_unique<GPUSelectorKeys>(gpu_selector);{GPUSelectorMapped mapped(*gpu_index[layer],packed_index_keys[layer],blocks);npu_scores(mapped);mapped.close();}if(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR_DROP_HOST"))packed_index_keys[layer].drop_prefix(4096*128);}else npu_scores(packed_index_keys[layer]);}
  kv_pending[layer]=kv_worker->submit([this,layer,rows,blocks,use_npu_scores,full_kv,old_rows,query=std::move(query)]{
   struct CrossKVPin {
    cpu_set_t previous;bool changed=false;
    explicit CrossKVPin(unsigned rows){
     const char*value=MILLIE_VERIFY_ENV("MILLIE_CROSS_KV_WORKER_MASK");if(!value||rows>5)return;
     unsigned mask=std::stoul(value,nullptr,16);if(!mask||mask>255)throw std::runtime_error("KV worker mask extent");
     if(sched_getaffinity(0,sizeof(previous),&previous))throw std::runtime_error("KV worker affinity read failed");
     cpu_set_t target;CPU_ZERO(&target);for(unsigned i=0;i<8;i++)if(mask&(1u<<i))CPU_SET(i,&target);
     if(sched_setaffinity(0,sizeof(target),&target))throw std::runtime_error("KV worker affinity set failed");changed=true;
    }
    ~CrossKVPin(){if(changed&&sched_setaffinity(0,sizeof(previous),&previous))std::terminate();}
   } pin(rows);
   auto start=Clock::now();std::vector<uint32_t>selected;auto predicted_cache=kv_logical[layer];
   std::unique_ptr<KVPrefetchUnion>fetch_union;if(!full_kv&&rows>5&&MILLIE_VERIFY_ENV("MILLIE_KV_PREFETCH_UNION_BITSET"))fetch_union=std::make_unique<KVPrefetchUnion>(blocks);
   unsigned batch=5;if(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR")&&MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR_BATCH")&&packed_index_active[layer]&&(gpu_index[layer]||blocks>=(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR_MIN_BLOCKS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR_MIN_BLOCKS")):8192))){batch=std::stoul(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR_BATCH"));if(!batch||batch>16)throw std::runtime_error("GPU selector batch outside1..16");}
   if(use_npu_scores){
    batch=8;
    if(const char*setting=MILLIE_VERIFY_ENV("MILLIE_KV_NPU_TOP_BATCH")){
     batch=std::stoul(setting);
     if(batch!=8&&batch!=16&&batch!=32&&batch!=64)
      throw std::runtime_error("NPU score reduction batch must be8,16,32,or64");
    }
   }
   for(unsigned first=0;first<rows;first+=batch){unsigned n=std::min(batch,rows-first);Vec part(query.begin()+size_t(first)*512,query.begin()+size_t(first+n)*512);
    // NPU scoring has completed before this worker starts. Its canonical raw
    // score buffer stays alive until the worker is joined; float scores can be
    // read directly, and converted half scores need no identical write-back.
    const bool reuse_npu_raw=use_npu_scores&&MILLIE_VERIFY_ENV("MILLIE_KV_REUSE_NPU_RAW_SCORES");
    Vec scores;if(use_npu_scores){if(half_raw_enabled(rows))scores.assign(half_raw(layer).begin()+size_t(first)*blocks,half_raw(layer).begin()+size_t(first+n)*blocks);else if(!reuse_npu_raw)scores.assign(early_raw(layer).begin()+size_t(first)*blocks,early_raw(layer).begin()+size_t(first+n)*blocks);}else if(MILLIE_VERIFY_ENV("MILLIE_KV_LOOKAHEAD_BF16_DOT")&&rows<=5&&packed_index_active[layer]&&!packed_index_keys[layer].q8_enabled){scores=bfdot_sparse_scores(*kv_selector_pool,packed_index_keys[layer].host_vector(),part,blocks,n);++lookahead_bfdot_calls;}else scores=selector_scores(layer,part,blocks,n,*kv_selector_pool,rows>5);
    const float*score_data=reuse_npu_raw&&!half_raw_enabled(rows)?early_raw(layer).data()+size_t(first)*blocks:scores.data();
    std::vector<std::vector<uint32_t>>raw_orders(n);std::vector<std::pair<double,double>>moments(n);
    auto prepare=[&](size_t t){auto&order=raw_orders[t];const float*row=score_data+t*blocks;
     if(MILLIE_VERIFY_ENV("MILLIE_KV_FAST_TOP"))order=sparse_top512(row,blocks,!(kv_bias()&&((rows>=512&&MILLIE_VERIFY_ENV("MILLIE_KV_RAW_TOP_UNORDERED"))||MILLIE_VERIFY_ENV("MILLIE_KV_UNORDERED_PREFETCH_RANK"))));else{order.resize(blocks);std::iota(order.begin(),order.end(),0);std::partial_sort(order.begin(),order.begin()+512,order.end(),[&](uint32_t a,uint32_t b){return row[a]==row[b]?a<b:row[a]>row[b];});order.resize(512);}
     if(kv_bias()){unsigned at=first+t;if(!reuse_npu_raw){if(half_raw_enabled(rows))std::copy_n(row,blocks,half_raw(layer).data()+size_t(at)*blocks);else std::copy_n(row,blocks,early_raw(layer).data()+size_t(at)*blocks);}std::copy(order.begin(),order.end(),kv_raw_top[layer].begin()+size_t(at)*512);moments[t]=KVLogicalCache::moments(row,blocks);kv_raw_mean[layer][at]=moments[t].first;kv_raw_m2[layer][at]=moments[t].second;}
    };
    if(MILLIE_VERIFY_ENV("MILLIE_KV_PARALLEL_TOP"))kv_selector_pool->run(n,prepare,true);else for(unsigned t=0;t<n;t++)prepare(t);
    // Full-layer loading needs the same raw scores/top512/moments for actual
    // biased selection, but not a simulated cache or predicted fetch union.
    if(full_kv)continue;
    for(unsigned t=0;t<n;t++){
     auto&order=raw_orders[t];const float*row=score_data+size_t(t)*blocks;std::vector<std::pair<float,uint32_t>>chosen;
     if(kv_bias())chosen=predicted_cache.ranked(order,blocks,moments[t].second,kv_bias(),[&](unsigned id){return row[id];},!MILLIE_VERIFY_ENV("MILLIE_KV_UNORDERED_PREFETCH_RANK"));else for(auto id:order)chosen.emplace_back(row[id],id);
     std::vector<uint32_t>fetched;
     for(unsigned j=0;j<512;j++){auto id=chosen[j].second;kv_early_ids[layer][size_t(first+t)*512+j]=id;kv_early_scores[layer][size_t(first+t)*512+j]=chosen[j].first;fetched.push_back(id);if(fetch_union)fetch_union->add(id);else for(unsigned k=0;k<4;k++)selected.push_back(id*4+k);}
     if(kv_bias()){std::sort(fetched.begin(),fetched.end());predicted_cache.admit(fetched);}
    }
   }
   if(full_kv){selected.resize(old_rows);std::iota(selected.begin(),selected.end(),0);}
   else if(fetch_union)selected=fetch_union->rows();
   else{std::sort(selected.begin(),selected.end());selected.erase(std::unique(selected.begin(),selected.end()),selected.end());}
   kv_score_seconds[layer]=seconds(start);auto read=Clock::now();prefetch_ids(layer)=std::move(selected);
   auto&staging=prefetch_data(layer);
   if(full_kv&&staging.capacity()<size_t(old_rows)*1024)std::vector<_Float16>().swap(staging);
   kv_skipped_prefetch_rows[layer]=0;
   if(MILLIE_VERIFY_ENV("MILLIE_KV_PREFETCH_MISSES_ONLY")&&rows<=5&&!full_kv){std::vector<uint32_t>miss_ids;size_t before=prefetch_ids(layer).size();disk_kv[layer]->prefetch_uncached_half(prefetch_ids(layer),miss_ids,staging);kv_skipped_prefetch_rows[layer]=before-miss_ids.size();prefetch_ids(layer).swap(miss_ids);}
   else disk_kv[layer]->gather_half(prefetch_ids(layer),staging,full_kv?4096:0,!full_kv);
   if(full_kv){full_prefetch_rows[layer]=old_rows;last_full_kv_prefetch_rows[layer]=old_rows;}
   kv_early_ready[layer]=true;kv_read_seconds[layer]=seconds(read);kv_work_seconds[layer]=seconds(start);
  });
 }
 static uint16_t pack_index_value(float x){uint32_t bits;memcpy(&bits,&x,4);if(bits&65535)throw std::runtime_error("Index key is not exactly BF16");return bits>>16;}

 void enable_disk_kv(){
  const char*dir=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DISK_KV_DIR");if(!dir)return;
  if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_BOUNDED_KV"))throw std::runtime_error("Disk KV requires bounded attention");
  for(unsigned l=3;l<48;l+=4){if(disk_kv[l]){if(disk_kv[l]->size()!=position||!key_state[l].empty()||!value_state[l].empty())throw std::runtime_error("Preloaded disk KV state mismatch");continue;}auto store=std::make_unique<DiskKV>(dir);if(checkpoint_kv[l][0].size()==size_t(position)*544&&checkpoint_kv[l][1].size()==size_t(position)*544)store->append_checkpoint(checkpoint_kv[l][0],checkpoint_kv[l][1]);else store->append(key_state[l],value_state[l]);disk_kv[l]=std::move(store);Vec{}.swap(key_state[l]);Vec{}.swap(value_state[l]);
   if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PACKED_INDEX")){if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_SPARSE_SCORES"))throw std::runtime_error("Packed index requires fused selector");auto&packed=packed_index_keys[l];packed.reserve(index_keys[l].size());for(float x:index_keys[l])packed.push_back(pack_index_value(x));Vec{}.swap(index_keys[l]);packed_index_active[l]=true;}
  }
 }

 struct VerificationRecord {
  uint32_t position=0,tokens=0;size_t history_size=0;
  std::array<Vec,48>conv_sequence,index_initial,index_raw;
  std::array<Vec,48>replay_qk,replay_conv,replay_gb;
  std::array<size_t,48>index_size{};
  std::array<std::vector<KVLogicalCache>,48>kv_routes;
  std::array<std::vector<millie_vk::ExpertCache>,48>routes;
  Vec ple_sequence;
 };
 std::unique_ptr<VerificationRecord>verification;
 struct PreparedAdmission {uint32_t position=0;float bias=0;Vec prediction;millie_vk::ExpertCache initial;std::vector<millie_vk::ExpertCache> states;};
 std::array<std::unique_ptr<PreparedAdmission>,48> prepared_admission;
 uint64_t prepared_admission_hits=0,prepared_admission_fallbacks=0;
 uint64_t npu_attention_out_rotates=0;
 uint64_t conv_checkpoint_reserve_calls=0;

 void begin_verification(uint32_t tokens);
 void finish_verification(uint32_t accepted);
 std::unique_ptr<ResidentAttention>shared_prefill_attention,shared_decode_attention;
 std::array<std::unique_ptr<ResidentAttention>,48>resident_attention;
 std::shared_ptr<RecurrentArena>recurrent_arena;
 std::array<std::unique_ptr<Recurrent>,48>resident_recurrent;
 std::array<Vec,48>index_tail,index_keys;Vec ple_state;
 // Optional lossless checkpoint representation, captured before HF dequantization.
 std::array<std::array<std::vector<uint8_t>,2>,48>checkpoint_kv;
 void capture_kv(uint32_t layer,unsigned which,const Vec&x){
  auto packed=millie_shard::pack_kv(x);auto&old=checkpoint_kv[layer][which];size_t before=old.size()/2,added=packed.size()/2;
  if(before!=size_t(position)*272)throw std::runtime_error("Checkpoint KV prefix extent");
  std::vector<uint8_t>joined(old.size()+packed.size());for(unsigned h=0;h<2;h++){if(before)std::copy_n(old.data()+h*before,before,joined.data()+h*(before+added));std::copy_n(packed.data()+h*added,added,joined.data()+h*(before+added)+before);}old=std::move(joined);
 }
 std::array<std::map<uint32_t,std::array<std::vector<uint8_t>,2>>,48>resident_weights;
 std::vector<uint8_t>prefill_up_storage;std::array<int32_t,512>prefill_up_slots{};unsigned prefill_up_layer=48;uint8_t*prefill_up_direct_destination=nullptr;
 // Decode-only device residency. Slabs own storage; contexts own tensor metadata.
 std::vector<std::unique_ptr<DenseSlab>> resident_slabs;
 std::array<std::unique_ptr<Context>,48> resident_contexts;
 std::array<std::array<ggml_tensor*,2>,48> resident_tensors{};
 std::array<std::vector<uint32_t>,48> device_resident_ids;
 std::array<std::array<uint64_t,512>,48> stable_expert_last_use{};
 std::array<std::array<uint64_t,512>,48> stable_expert_actual_use{};
 std::array<uint64_t,48> stable_expert_clock{};
 std::array<std::atomic<uint64_t>,48> stable_expert_slot_fills{};
 std::array<int,48> bank_slack_override{};
 size_t minimum_bank_slots(unsigned layer)const{
  int slack=bank_slack_override.at(layer);
  if(slack<0)slack=MILLIE_VERIFY_ENV("MILLIE_EXPERT_BANK_SLACK")?std::clamp(std::atoi(MILLIE_VERIFY_ENV("MILLIE_EXPERT_BANK_SLACK")),0,40):16;
  return size_t(hot)+size_t(slack);
 }

 std::vector<uint32_t>history;std::string trace_directory;std::future<void>down_ready;double down_fill_seconds=0;uint32_t down_layer=0;std::vector<uint32_t>down_active;std::unique_ptr<millie_vk::PrefetchWorker>down_worker;bool prefetch_down=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_DOWN")!=nullptr,prefetch_residents=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_RESIDENTS")!=nullptr;std::future<void>resident_ready;uint32_t resident_layer=48,planned_layer=48;std::vector<uint32_t>resident_ids,planned_ids,planned_load_ids;double resident_load_seconds=0;bool planned_bank_upload=false,planned_prediction_only=false,resident_prediction_only=false;
 Model(const std::string&path,const std::string&manifest):runtime(path,manifest),expert_gpu(path,manifest){
 bank_slack_override.fill(-1);
 if(const char*setting=MILLIE_VERIFY_ENV("MILLIE_EXPERT_BANK_LAYER_SLACK")){
  J overrides=J::parse(setting);if(!overrides.is_object())throw std::runtime_error("Layer bank slack must be an object");
  for(const auto&item:overrides.items()){
   size_t parsed=0;unsigned long layer=std::stoul(item.key(),&parsed);
   if(parsed!=item.key().size()||layer>=48||item.key()!=std::to_string(layer)||!item.value().is_number_integer()||item.value()<0||item.value()>40)throw std::runtime_error("Layer bank slack outside layer0..47 / slack0..40");
   bank_slack_override[layer]=item.value().get<int>();
  }
 }
 if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_BF_SIGMOID_TABLE")){bf_sigmoid_table.resize(65536);for(uint32_t i=0;i<65536;i++){uint32_t bits=i<<16;float value;memcpy(&value,&bits,4);bf_sigmoid_table[i]=sigmoid(value);}bf_conv_activation_table.resize(65536);for(uint32_t i=0;i<65536;i++){uint32_t bits=i<<16;float value;memcpy(&value,&bits,4);bf_conv_activation_table[i]=bf(value*bf(bf_sigmoid_table[i]));}}for(uint32_t layer=0;layer<48;layer++)caches[layer].reset(runtime.manifest.at("seeds").at(layer).get<std::vector<uint32_t>>(),hot);if(prefetch_down||prefetch_residents||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_LAYER")){if(prefetch_residents&&!runtime.bulk)throw std::runtime_error("Resident prefetch requires bulk expert reads");if(!runtime.native_tiled_experts)throw std::runtime_error("Down prefetch requires native tiled experts");down_worker=std::make_unique<millie_vk::PrefetchWorker>();}}
 ~Model(){for(auto&pending:kv_pending)if(pending.valid())pending.wait();kv_worker.reset();kv_selector_pool.reset();ple_worker.reset();down_worker.reset();}
 // Weight lifetime is independent of causal routing-cache metadata.
 bool layer_streaming=false,unrestricted_prefill=false;bool early_expert_ids=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_EARLY_EXPERT_IDS")!=nullptr;
 uint32_t stream_layers=0,stream_up_layer=48;double stream_up_seconds=0;
 std::future<void>stream_up_ready;
 bool partition_weight_reads=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PARTITION_WEIGHT_READS")!=nullptr;std::array<std::array<uint32_t,512>,48>partition_layer_counts{},actual_partition_counts{};std::array<bool,48>partition_layer_valid{};
 std::array<uint32_t,512>next_gpu_counts{};bool next_gpu_counts_valid=false;
 Vec bf_sigmoid_table,bf_conv_activation_table;
 float bf_sigmoid(float value)const{
  if(bf_sigmoid_table.empty())return sigmoid(value);
  uint32_t bits;memcpy(&bits,&value,4);
  if(bits&0xffff)throw std::runtime_error("BF16 sigmoid received unrounded input");
  return bf_sigmoid_table[bits>>16];
 }
 void trace(const Vec&values,const std::string&name,uint32_t width){if(trace_directory.empty())return;std::ofstream file(trace_directory+"/"+std::to_string(position)+"-"+name+".f32",std::ios::binary);file.write((const char*)values.data(),std::min<size_t>(width,values.size())*4);if(!file)throw std::runtime_error("Native trace write failed");}
 Vec linear(const Vec&x,const std::string&name,bool rounded=true){return runtime.linear(x,name+".weight",rounded);}
 std::pair<Vec,Vec>hc(const Vec&x,const std::string&p,bool injection=true){PhaseTimer timer(runtime.phases,"hc_inclusive");
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NATIVE_HC")){
   // HC is row-independent. Tile it inside the layer so wider prefill can
   // retain a single expert-weight pass without exceeding custom-op limits.
   size_t tile=8192;if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_HC_TILE_ROWS"))tile=std::stoul(v);
   if(tile<512||tile>8192||tile%512)throw std::runtime_error("HC tile rows must be a multiple of512 in512..8192");
   if(x.empty()||x.size()%10240)throw std::runtime_error("Native HC input extent");
   size_t rows=x.size()/10240;
   const bool release_arena=rows>=8192&&!verification&&!shard.active()&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_RELEASE_HC_ARENA");
   if(rows<=tile){auto result=native_hc(runtime,x,p,injection);if(release_arena)runtime.release_hc_scratch();return result;}
   std::pair<Vec,Vec> result{Vec(rows*2560),injection?Vec(rows*4):Vec{}};
   for(size_t first=0;first<rows;first+=tile){
    size_t count=std::min(tile,rows-first);
    FloatRowsView part{x.data()+first*10240,count*10240};
    if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_HC_DIRECT_RESULT")&&count>=512){
     NativeHCOutputView destination{result.first.data()+first*2560,injection?result.second.data()+first*4:nullptr,count};
     native_hc(runtime,part,p,injection,{},nullptr,false,false,nullptr,nullptr,&destination);
    }else{
     auto block=native_hc(runtime,part,p,injection);
     std::copy(block.first.begin(),block.first.end(),result.first.begin()+first*2560);
     if(injection)std::copy(block.second.begin(),block.second.end(),result.second.begin()+first*4);
    }
   }
   if(release_arena)runtime.release_hc_scratch();
   return result;
  }
  size_t n=x.size()/10240;auto normalized=runtime.norm(x,p+".hc_norm.weight",2560);auto down=linear(normalized,p+".input_mix_weight_down");
  for(auto&v:down){v=bf(v/4);v=bf(v*bf(bf_sigmoid(v)));}auto mix=linear(down,p+".input_mix_weight_up");Vec out(n*2560),inject;
  runtime.pool.run(n,[&](size_t t){for(uint32_t j=0;j<2560;j++){float sum=0;for(uint32_t h=0;h<4;h++){size_t at=(t*4+h)*2560+j;sum+=bf(bf(bf_sigmoid(mix[at]))*normalized[at]);}out[t*2560+j]=bf(sum/4);}});
  if(injection){inject=linear(normalized,p+".block_inject_weight");for(auto&v:inject)v=bf(2*bf(bf_sigmoid(bf(v/4))));}
  return {std::move(out),std::move(inject)};
 }
 void add_residual(Vec&x,const Vec&update,const Vec&inject){size_t n=x.size()/10240;
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RESIDUAL_SPANS")){runtime.pool.run(n,[&](size_t t){for(unsigned h=0;h<4;h++){float factor=inject[t*4+h];float*dst=x.data()+t*10240+h*2560;const float*src=update.data()+t*2560;for(unsigned j=0;j<2560;j++)dst[j]=bf(dst[j]+bf(factor*src[j]));}});return;}
  runtime.pool.run(n,[&](size_t t){for(uint32_t j=0;j<10240;j++)x[t*10240+j]=bf(x[t*10240+j]+bf(inject[t*4+j/2560]*update[t*2560+j%2560]));});}
 Vec embedding(const std::vector<uint32_t>&tokens){Vec out(tokens.size()*10240);std::vector<std::pair<std::string,uint64_t>>requests;for(auto token:tokens)requests.emplace_back(prefix+"embed_tokens.weight",token);auto rows=runtime.rows(requests);for(size_t t=0;t<tokens.size();t++){auto image=image_embeddings.find(position+t);const auto&row=image==image_embeddings.end()?rows[t]:image->second;for(unsigned h=0;h<4;h++)std::copy(row.begin(),row.end(),out.begin()+t*10240+h*2560);}return out;}
 Vec delta(const Vec&x,uint32_t layer,std::vector<Vec>projected={}){PhaseTimer timer(runtime.phases,"delta_inclusive");
  std::string p=prefix+"layers."+std::to_string(layer)+".linear_attn";uint32_t n=x.size()/2560;
  const bool release_early=n>=512&&!verification&&!shard.active()&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_EARLY_RELEASE");
  Vec projection,z,a,b;
  if(!projected.empty()){if(projected.size()!=4)throw std::runtime_error("HC delta projection count");projection=std::move(projected[0]);z=std::move(projected[1]);a=std::move(projected[2]);b=std::move(projected[3]);}
  else if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_JOINT_DELTA_PROJECTIONS")){auto values=runtime.delta_projections(x,p);projection=std::move(values[0]);z=std::move(values[1]);a=std::move(values[2]);b=std::move(values[3]);}
  else{projection=linear(x,p+".in_proj_qkv");z=linear(x,p+".in_proj_z");a=linear(x,p+".in_proj_a");b=linear(x,p+".in_proj_b");}
  auto&w=runtime.weight(p+".conv1d.weight");auto&alog=runtime.weight(p+".A_log");auto&biases=runtime.weight(p+".dt_bias");auto&norm=runtime.weight(p+".norm.weight");
  auto&past=conv_state[layer];
  if(shard.sending()){Vec tail(projection.end()-3*10240,projection.end());shard.publish(layer,millie_shard::Exchange::Conv,tail);}
  if(past.empty())past.resize(3*10240);if(verification){auto&sequence=verification->conv_sequence[layer];if(n==4&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CONV_CHECKPOINT_RESERVE")){++conv_checkpoint_reserve_calls;sequence.clear();sequence.reserve(past.size()+projection.size());sequence.insert(sequence.end(),past.begin(),past.end());}else sequence=past;sequence.insert(sequence.end(),projection.begin(),projection.end());}
  const bool inplace=n>=512&&!verification&&!shard.active()&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_INPLACE_CONV");
  Vec next;if(inplace)next.assign(projection.end()-3*10240,projection.end());
  Vec conv=inplace?std::move(projection):Vec(size_t(n)*10240);Vec qk(size_t(n)*4096),gb(size_t(n)*96);
  auto prepare_row=[&](size_t t,const std::array<const float*,4>*saved_sources=nullptr){
   std::array<const float*,4> src;
   if(saved_sources)src=*saved_sources;
   else for(int tap=0;tap<4;tap++){int at=int(t)+tap-3;src[tap]=at<0?past.data()+size_t(at+3)*10240:projection.data()+size_t(at)*10240;}
#if defined(__aarch64__)
   if(verification&&n==4&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CONV_ACTIVATION_LUT")&&!bf_conv_activation_table.empty()){
    delta_conv_four_channels_lut(src.data(),w.data(),conv.data()+t*10240,10240,bf_conv_activation_table.data());
   }else if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DELTA_CONV_NEON")&&!bf_sigmoid_table.empty()){
    delta_conv_four_channels(src.data(),w.data(),conv.data()+t*10240,10240,bf_sigmoid_table.data());
   }else
#endif
   for(uint32_t j=0;j<10240;j++){float sum=0;for(int tap=0;tap<4;tap++){float value=src[tap][j];sum+=bf(value*w[j*4+tap]);}sum=bf(sum);conv[t*10240+j]=bf(sum*bf(bf_sigmoid(sum)));}
   for(uint32_t h=0;h<32;h++){float sum=0;for(uint32_t j=0;j<128;j++){float value=conv[t*10240+h*128+j];sum+=value*value;}float inv=1.f/std::sqrt(sum+1e-6f);if(h<16)inv/=std::sqrt(128.f);for(uint32_t j=0;j<128;j++)qk[t*4096+h*128+j]=conv[t*10240+h*128+j]*inv;}
   for(uint32_t h=0;h<48;h++){float value=a[t*48+h]+biases[h],sp=std::max(value,0.f)+std::log1p(std::exp(-std::abs(value)));gb[t*96+h]=std::exp(-std::exp(alog[h])*sp);gb[t*96+48+h]=bf_sigmoid(b[t*48+h]);}
  };
  if(inplace){
   PhaseTimer stage_timer(runtime.phases,"delta_prepare_cpu");
   causal_inplace_rows(conv,past,10240,128,runtime.pool,[&](size_t t,const auto&src){prepare_row(t,&src);});
  }else if(shard.receiving()&&MILLIE_VERIFY_ENV("MILLIE_SHARD_PREPARE_AHEAD")){
   {PhaseTimer stage_timer(runtime.phases,"delta_prepare_cpu");runtime.pool.run(n-3,[&](size_t row){prepare_row(row+3);});}
   shard.receive(layer,millie_shard::Exchange::Conv,past,3*10240);
   {PhaseTimer stage_timer(runtime.phases,"delta_prepare_cpu");for(size_t row=0;row<3;row++)prepare_row(row);}
  }else{
   if(shard.receiving())shard.receive(layer,millie_shard::Exchange::Conv,past,3*10240);
   PhaseTimer stage_timer(runtime.phases,"delta_prepare_cpu");runtime.pool.run(n,[&](size_t t){prepare_row(t);});
  }
  if(!inplace){next.resize(3*10240);for(int t=0;t<3;t++){int from=int(n)-3+t;const float*src=from<0?past.data()+size_t(from+3)*10240:projection.data()+size_t(from)*10240;std::copy_n(src,10240,next.data()+size_t(t)*10240);}}past=std::move(next);
  // Convolution and its committed tail now own all information from these
  // projections. Release them before allocating the recurrent output.
  if(release_early){Vec().swap(projection);Vec().swap(a);Vec().swap(b);}
  if(verification&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_REPLAY_SNAPSHOTS")&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_BATCH_REPLAY")){verification->replay_qk[layer]=qk;verification->replay_conv[layer]=conv;verification->replay_gb[layer]=gb;}
  const bool release_cpu_state=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RELEASE_CPU_RECURRENT")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_LAZY_RECURRENT_STATE")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RESIDENT_RECURRENT")&&n<=5&&!shard.active();
  auto&state=recurrent_state[layer];if(resident_recurrent[layer]&&(n>5||shard.active()||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RESIDENT_RECURRENT"))){if(state.empty())state.resize(48*128*128);resident_recurrent[layer]->sync_state(state.data());resident_recurrent[layer].reset();}if(shard.receiving())shard.receive(layer,millie_shard::Exchange::Recurrent,state,48*128*128);if(state.empty()&&!release_cpu_state)state.resize(48*128*128);Vec out(size_t(n)*6144);if(!runtime.ops.recurrent)runtime.ops.recurrent=std::make_unique<Recurrent>(runtime.ops.backend);/* Generic prefill chunks need only final state, never resident verification snapshots. */runtime.ops.recurrent->replay_only=true;uint32_t chunk=n;if(const char*v=MILLIE_VERIFY_ENV("MILLIE_NATIVE_HEXAGON_DELTA_CHUNK")){chunk=std::stoul(v);if(!chunk||chunk>4096)throw std::runtime_error("Native recurrent chunk outside 1..4096");}Vec post_projected;std::unique_ptr<RecurrentPost>post;
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_RECURRENT_GATE_PROJECTION")&&n<=5&&chunk>=n&&!shard.active()&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RESIDENT_RECURRENT")){
   if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DENSE_SLABS")||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_Q4_HVX")||bf_sigmoid_table.size()!=65536)throw std::runtime_error("Fused recurrent gate configuration");
   auto&weight=(n==1&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_Q4_OUTPUTS"))?runtime.compact_q4_weight(p+".out_proj.weight"):runtime.dense_weight(p+".out_proj.weight",true);if(weight.cols!=6144||weight.rows!=2560||weight.padded!=2560)throw std::runtime_error("Fused recurrent projection shape");
   post_projected.resize(size_t(n)*2560);post=std::make_unique<RecurrentPost>(RecurrentPost{z.data(),norm.data(),bf_sigmoid_table.data(),weight.tensor,post_projected.data()});
  }
  {PhaseTimer stage_timer(runtime.phases,"delta_native_recurrent");for(uint32_t first=0;first<n;first+=chunk){MillieHexagonDeltaRequest request{std::min(chunk,n-first),qk.data()+size_t(first)*4096,conv.data()+size_t(first)*10240,gb.data()+size_t(first)*96,state.data(),out.data()+size_t(first)*6144};if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RESIDENT_RECURRENT")&&n<=5&&!shard.sending()&&!shard.receiving()){
   if(!resident_recurrent[layer]){
    if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RECURRENT_ARENA")){if(!recurrent_arena)recurrent_arena=std::make_shared<RecurrentArena>(runtime.ops.backend,n);resident_recurrent[layer]=std::make_unique<Recurrent>(runtime.ops.backend,recurrent_arena,layer-layer/4);}
    else resident_recurrent[layer]=std::make_unique<Recurrent>(runtime.ops.backend);
   }
   auto&device=*resident_recurrent[layer];
   const bool cpu_needed=!device.resident_valid||device.n!=request.tokens||device.post_weight!=(post?post->weight:nullptr);
   if(state.empty()&&cpu_needed)state.resize(48*128*128);
   request.state=state.data();
   device.run(request,true,post.get());
   if(release_cpu_state){if(!device.resident_valid||!device.dirty)throw std::runtime_error("CPU recurrent release requires authoritative device state");Vec().swap(state);}

  }else{resident_recurrent[layer].reset();runtime.ops.recurrent->run(request);}}}
  if(agent_recurrence_sink&&prefix=="model.language_model.")agent_recurrence_sink(layer,position,n,qk,gb);
  if(release_early){Vec().swap(conv);Vec().swap(qk);Vec().swap(gb);}
  if(shard.sending())shard.publish(layer,millie_shard::Exchange::Recurrent,state);
  if(post)return post_projected;
  {PhaseTimer stage_timer(runtime.phases,"delta_output_gate_cpu");runtime.pool.run(size_t(n)*48,[&](size_t h){float sum=0;for(uint32_t j=0;j<128;j++){float v=bf(out[h*128+j]);sum+=v*v;}float inv=1.f/std::sqrt(sum/128+1e-6f);for(uint32_t j=0;j<128;j++){size_t at=h*128+j;out[at]=bf(bf(bf(out[at])*inv*norm[j])*bf_sigmoid(z[at]));}});}
  if(release_early)Vec().swap(z);
  return linear(out,p+".out_proj");
 }
 Vec first_attention(const std::vector<uint32_t>&tokens){auto x=embedding(tokens);trace(x,"embedding",10240);auto h=hc(x,prefix+"layers.0.attn_hyper_connection");trace(h.first,"attn_in_0",2560);auto y=delta(h.first,0);trace(y,"attn_out_0",2560);add_residual(x,y,h.second);h=hc(x,prefix+"layers.0.mlp_hyper_connection");trace(h.first,"moe_in_0",2560);return h.first;}
 std::string expert_name(uint32_t layer,bool down){return prefix+"layers."+std::to_string(layer)+".mlp.experts."+(down?"down_proj":"gate_up_proj");}
 size_t expert_stride(bool down){return runtime.expert_disk?(down?460800:921600):(down?628000:1256000);}
 void load_experts(uint32_t layer,const std::vector<uint32_t>&experts){
  std::vector<millie_vk::DiskWeights::Range>ranges;auto&resident=resident_weights[layer];
  for(auto expert:experts){if(resident.count(expert)||std::find(device_resident_ids[layer].begin(),device_resident_ids[layer].end(),expert)!=device_resident_ids[layer].end())continue;auto&weights=resident[expert];for(unsigned phase=0;phase<2;phase++){size_t stride=expert_stride(phase);weights[phase].resize(stride);const auto&index=runtime.expert_disk?runtime.expert_index:runtime.manifest;uint64_t offset=index.at("tensors").at(expert_name(layer,phase)).at("offset").get<uint64_t>()+size_t(expert)*stride;ranges.push_back({offset,weights[phase].data(),stride});runtime.read_bytes+=stride;}}
  if(!ranges.empty())runtime.read_experts(ranges);
 }
 void load_prefill_union(unsigned layer,const std::vector<uint32_t>&final_ids,const std::vector<uint32_t>&ids,uint8_t*direct_destination=nullptr){
  load_experts(layer,final_ids);if(prefill_up_layer!=48)throw std::runtime_error("Unconsumed prefill up weights");std::vector<uint32_t>missing;for(auto id:ids)if(!resident_weights[layer].count(id)&&std::find(device_resident_ids[layer].begin(),device_resident_ids[layer].end(),id)==device_resident_ids[layer].end())missing.push_back(id);
  size_t stride=expert_stride(false);prefill_up_direct_destination=direct_destination;if(!direct_destination)prefill_up_storage.resize(missing.size()*stride);prefill_up_slots.fill(-1);prefill_up_layer=layer;std::vector<millie_vk::DiskWeights::Range>ranges;uint64_t base=runtime.expert_index.at("tensors").at(expert_name(layer,false)).at("offset");
  for(size_t slot=0;slot<missing.size();slot++){auto id=missing[slot];prefill_up_slots[id]=slot;ranges.push_back({base+size_t(id)*stride,direct_destination?direct_destination+size_t(id)*stride:prefill_up_storage.data()+slot*stride,stride});runtime.read_bytes+=stride;}
  if(!ranges.empty())runtime.read_experts(ranges);
 }
 void preload_residents(){for(uint32_t layer=0;layer<48;layer++)load_experts(layer,std::vector<uint32_t>(caches[layer].physical.begin(),caches[layer].physical.end()));}
 std::vector<uint8_t>packed_bank(uint32_t layer,const std::vector<uint32_t>&active,bool down){size_t stride=expert_stride(down);std::vector<uint8_t>out(active.size()*stride);load_experts(layer,active);for(size_t slot=0;slot<active.size();slot++){if(partition_weight_reads){if(!partition_layer_valid[layer])throw std::runtime_error("Partition weight plan missing");if((down?actual_partition_counts[layer]:partition_layer_counts[layer])[active[slot]]<=expert_gpu.threshold)continue;}auto it=resident_weights[layer].find(active[slot]);if(it==resident_weights[layer].end())throw std::runtime_error("Expert bank load missing");memcpy(out.data()+slot*stride,it->second[down].data(),stride);}return out;}
 void plan_resident_prefetch(const Vec&prediction,uint32_t layer){
  if(runtime.q3_read_ahead_enabled()&&prefix=="model.language_model."&&layer<48&&!prediction.empty()&&prediction.size()<=4*512&&!layer_streaming&&!unrestricted_prefill&&!partition_weight_reads&&!shard.active()){
   if(prediction.size()%512)throw std::runtime_error("Q3 read-ahead prediction extent");
   auto predicted=caches[layer];for(size_t row=0;row<prediction.size()/512;row++)predicted.admit(prediction.data()+row*512,bias);
   runtime.q3_start_read_ahead(layer,std::vector<uint32_t>(predicted.physical.begin(),predicted.physical.end()));
  }
  planned_layer=48;planned_ids.clear();planned_load_ids.clear();planned_bank_upload=false;planned_prediction_only=false;
  if(layer_streaming||!prefetch_residents||prediction.empty())return;
  PhaseTimer timer(runtime.phases,"resident_prefetch_plan");
  if(layer>=48||prediction.size()%512)throw std::runtime_error("Invalid resident prediction");
  // Unrestricted routing retains its actual local top10. Prediction here
  // chooses read-ahead candidates only; it must not predict resident identity.
  if(unrestricted_prefill&&prediction.size()>2560&&prediction.size()<size_t(512)*512&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_UNRESTRICTED_PREFETCH")){
   std::array<unsigned,512>counts{};std::deque<uint32_t>all(512);std::iota(all.begin(),all.end(),0);
   for(size_t token=0;token<prediction.size()/512;token++)for(auto id:millie_vk::ExpertCache::top(prediction.data()+token*512,all))counts[id]++;
   unsigned limit=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_UNRESTRICTED_PREFETCH_EXPERTS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_UNRESTRICTED_PREFETCH_EXPERTS")):128;
   if(limit>256)throw std::runtime_error("Prefill prefetch extra outside0..256");
   for(unsigned id=0;id<512;id++)if(counts[id])planned_load_ids.push_back(id);
   std::sort(planned_load_ids.begin(),planned_load_ids.end(),[&](auto a,auto b){return counts[a]==counts[b]?a<b:counts[a]>counts[b];});
   if(planned_load_ids.size()>limit)planned_load_ids.resize(limit);
   planned_layer=layer;planned_prediction_only=true;return;
  }
  const bool stable=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_STABLE_EXPERT_SLOTS")!=nullptr;
  std::unique_ptr<PreparedAdmission> saved_admission;
  if(verification&&prediction.size()==4*512&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREPARED_ADMISSION")){
   saved_admission=std::make_unique<PreparedAdmission>();saved_admission->position=position;saved_admission->bias=bias;saved_admission->prediction=prediction;saved_admission->initial=caches[layer];saved_admission->states.reserve(4);
  }
  auto cache=caches[layer];std::array<bool,512>union_ids{};std::array<unsigned,512>prefill_counts{};
  const unsigned prefill_prefetch_min=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_PREFETCH_MIN_ROWS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_PREFETCH_MIN_ROWS")):6;
  const bool prefill_union=prediction.size()>2560&&prediction.size()/512>=prefill_prefetch_min&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_PREFILL_UNION");
  for(size_t token=0;token<prediction.size()/512;token++){
   cache.admit(prediction.data()+token*512,bias);if(saved_admission)saved_admission->states.push_back(cache);
   if(stable||prefill_union)for(auto expert:cache.physical){union_ids[expert]=true;if(prefill_union)prefill_counts[expert]++;}
  }
  prepared_admission[layer]=std::move(saved_admission);
  planned_layer=layer;planned_ids=std::move(cache.physical);
  // Allocate the next layer's empty bank on the main thread before planning
  // first-pass prefetch. The worker can then read the prepared file directly,
  // instead of canonical CPU staging followed by a copy and conversion.
  if(stable&&!resident_contexts[layer]&&verification&&prediction.size()==4*512&&runtime.expert_disk&&!shard.active()&&!partition_weight_reads&&
     MILLIE_VERIFY_ENV("MILLIE_HEXAGON_EARLY_EMPTY_EXPERT_BANK")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_DEVICE_BANK")&&
     MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_BATCH_BANK")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_DIRECT_BANK")&&
     MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BATCH4"))prepare_device_residents(layer,{},nullptr,true);

  planned_bank_upload=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_DEVICE_BANK")&&resident_contexts[layer]&&!shard.active()&&!partition_weight_reads&&((prediction.size()==512&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BATCH4"))||(prediction.size()<=2560&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BATCH4")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_BATCH_BANK")));
  planned_load_ids=planned_ids;
  if(prefill_union&&!planned_bank_upload){
   unsigned limit=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_PREFETCH_EXTRA")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_PREFETCH_EXTRA")):128;if(limit>256)throw std::runtime_error("Prefill prefetch extra outside0..256");
   for(auto expert:planned_ids)union_ids[expert]=false;std::vector<uint32_t>extra;for(uint32_t expert=0;expert<512;expert++)if(union_ids[expert])extra.push_back(expert);
   std::sort(extra.begin(),extra.end(),[&](auto a,auto b){return prefill_counts[a]==prefill_counts[b]?a<b:prefill_counts[a]>prefill_counts[b];});if(extra.size()>limit)extra.resize(limit);planned_load_ids.insert(planned_load_ids.end(),extra.begin(),extra.end());
  }
  if(stable&&planned_bank_upload){
   for(auto expert:planned_ids)union_ids[expert]=false;
   for(uint32_t expert=0;expert<512;expert++)if(union_ids[expert])planned_load_ids.push_back(expert);
   if(planned_load_ids.size()>size_t(hot)+40)throw std::runtime_error("Resident admission union exceeds bank capacity");
   if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DYNAMIC_BANKS")&&planned_load_ids.size()>std::max(minimum_bank_slots(layer),device_resident_ids[layer].size()))planned_load_ids=planned_ids;
  }
 }
 double fill_expert_bank(uint32_t layer,const std::vector<uint32_t>&active,bool down,uint8_t*destination,size_t stride,bool global_slots=false){
  auto started=Clock::now();if(stride!=expert_stride(down))throw std::runtime_error("Native expert stride mismatch");std::vector<std::pair<uint8_t*,const uint8_t*>>copies;std::vector<millie_vk::DiskWeights::Range>ranges;uint64_t base=runtime.expert_index.at("tensors").at(expert_name(layer,down)).at("offset");for(size_t slot=0;slot<active.size();slot++){if(partition_weight_reads){if(!partition_layer_valid[layer])throw std::runtime_error("Partition weight plan missing");if((down?actual_partition_counts[layer]:partition_layer_counts[layer])[active[slot]]<=expert_gpu.threshold)continue;}if(!down&&prefill_up_layer==layer&&prefill_up_slots[active[slot]]>=0){if(prefill_up_direct_destination){if(!global_slots||destination!=prefill_up_direct_destination)throw std::runtime_error("Predicted expert bank destination changed");continue;}size_t offset=size_t(prefill_up_slots[active[slot]])*stride;if(offset+stride>prefill_up_storage.size())throw std::runtime_error("Prefetched up extent");const auto*source=prefill_up_storage.data()+offset;if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PARALLEL_BANK_COPY"))copies.emplace_back(destination+(global_slots?size_t(active[slot]):slot)*stride,source);else memcpy(destination+(global_slots?size_t(active[slot]):slot)*stride,source,stride);continue;}auto it=resident_weights[layer].find(active[slot]);if(it!=resident_weights[layer].end()){if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PARALLEL_BANK_COPY"))copies.emplace_back(destination+(global_slots?size_t(active[slot]):slot)*stride,it->second[down].data());else memcpy(destination+(global_slots?size_t(active[slot]):slot)*stride,it->second[down].data(),stride);}else{auto found=device_resident_ids[layer].end();if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_BANK_COPY_DEVICE")&&!runtime.prepared_resident_bulk)found=std::find(device_resident_ids[layer].begin(),device_resident_ids[layer].end(),active[slot]);if(found!=device_resident_ids[layer].end()){if(!resident_tensors[layer][down])throw std::runtime_error("Missing device expert source");auto*source=static_cast<const uint8_t*>(resident_tensors[layer][down]->data)+size_t(found-device_resident_ids[layer].begin())*stride;if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PARALLEL_BANK_COPY"))copies.emplace_back(destination+(global_slots?size_t(active[slot]):slot)*stride,source);else memcpy(destination+(global_slots?size_t(active[slot]):slot)*stride,source,stride);}else{ranges.push_back({base+size_t(active[slot])*stride,destination+(global_slots?size_t(active[slot]):slot)*stride,stride});runtime.read_bytes+=stride;}}}if(!copies.empty()){static Pool copy_pool(4);static std::mutex copy_mutex;std::lock_guard<std::mutex>lock(copy_mutex);copy_pool.run(copies.size(),[&](size_t i){memcpy(copies[i].first,copies[i].second,stride);},true);}runtime.read_experts(ranges);return seconds(started);
 }
 void update_stable_expert_bank(uint32_t layer,const std::vector<uint32_t>&active,const std::vector<uint32_t>*predicted,size_t capacity,bool direct){
  std::array<bool,512>needed{};std::vector<uint32_t>required;
  auto require=[&](uint32_t expert){if(expert>=512)throw std::runtime_error("Stable expert ID extent");if(!needed[expert]){needed[expert]=true;required.push_back(expert);}};
  for(auto expert:predicted?*predicted:caches[layer].physical)require(expert);
  for(auto expert:active)require(expert);
  if(required.size()>capacity)throw std::runtime_error("Stable expert bank capacity exceeded");
  auto target=device_resident_ids[layer];std::array<int32_t,512>slots;slots.fill(-1);std::vector<bool>protected_slots(capacity,false);
  for(size_t slot=0;slot<capacity;slot++)if(target[slot]<512){
   auto expert=target[slot];if(slots[expert]>=0){target[slot]=512;continue;}
   slots[expert]=int32_t(slot);protected_slots[slot]=needed[expert];
  }
  const bool lru=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_STABLE_EXPERT_LRU")!=nullptr;
  const uint64_t tick=lru?++stable_expert_clock[layer]:0;
  if(lru)for(auto expert:required)stable_expert_last_use[layer][expert]=tick;
  const bool actual_lru=lru&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_EXPERT_ACTUAL_USE_LRU");
  std::vector<std::pair<uint32_t,size_t>>missing;size_t available=0;
  for(auto expert:required)if(slots[expert]<0){
   if(lru){
    available=capacity;
    for(size_t slot=0;slot<capacity;slot++)if(!protected_slots[slot]){
     if(target[slot]>=512){available=slot;break;}
     if(available==capacity)available=slot;
     else{auto candidate=target[slot],current=target[available];
      const auto candidate_actual=actual_lru?stable_expert_actual_use[layer][candidate]:0,current_actual=actual_lru?stable_expert_actual_use[layer][current]:0;
      if(candidate_actual<current_actual||(candidate_actual==current_actual&&stable_expert_last_use[layer][candidate]<stable_expert_last_use[layer][current]))available=slot;
     }
    }
   }else while(available<capacity&&protected_slots[available])++available;
   if(available==capacity)throw std::runtime_error("Stable bank has no evictable slot");
   if(target[available]<512)slots[target[available]]=-1;
   target[available]=expert;slots[expert]=int32_t(available);protected_slots[available]=true;missing.emplace_back(expert,available);
  }
  struct CrossBankCopy { uint8_t* dst;const uint8_t* src;size_t bytes; };
  std::vector<CrossBankCopy>copies;
  std::vector<std::pair<uint8_t*,unsigned>> compact_both_copies;
  const bool parallel_copy=MILLIE_VERIFY_ENV("MILLIE_CROSS_PARALLEL_STABLE_COPY")!=nullptr;
  std::vector<millie_vk::DiskWeights::Range>reads;
  for(auto item:missing){
   auto found=resident_weights[layer].find(item.first);
   if(found==resident_weights[layer].end()&&!direct)throw std::runtime_error("Stable expert upload missing weights");
   for(unsigned down=0;down<2;down++){
    size_t stride=expert_stride(down);auto*destination=static_cast<uint8_t*>(resident_tensors[layer][down]->data)+item.second*stride;
    if(found!=resident_weights[layer].end()){
     if(runtime.prepared_resident_bulk)compact_both_copies.emplace_back(destination,down);
     if(parallel_copy)copies.push_back({destination,found->second[down].data(),stride});
     else memcpy(destination,found->second[down].data(),stride);
    }
    else{uint64_t base=runtime.expert_index.at("tensors").at(expert_name(layer,down)).at("offset");reads.push_back({base+size_t(item.first)*stride,destination,stride});runtime.read_bytes+=stride;}
   }
  }
  if(!copies.empty()){
   if(copies.size()<8){for(const auto&c:copies)memcpy(c.dst,c.src,c.bytes);}
   else{
    static Pool copy_pool(4);static std::mutex copy_mutex;
    std::lock_guard<std::mutex>lock(copy_mutex);
    copy_pool.run(copies.size(),[&](size_t i){const auto&c=copies[i];memcpy(c.dst,c.src,c.bytes);},true);
   }
  }
  if(direct&&!predicted)verify_direct_bank_read_bytes+=(reads.size()/2)*(expert_stride(false)+expert_stride(true));
  for(auto item:compact_both_copies){if(item.second)millie_compact_down::prepare_inplace(item.first,expert_stride(true));else millie_compact::prepare_inplace(item.first,expert_stride(false));}
  runtime.prepared_resident_converted_blobs.fetch_add(compact_both_copies.size(),std::memory_order_relaxed);
  if(!reads.empty())runtime.read_resident_experts(reads);
  stable_expert_slot_fills[layer].fetch_add(missing.size(),std::memory_order_relaxed);
  device_resident_ids[layer]=std::move(target);resident_weights[layer].clear();
 }
 void prepare_device_residents(uint32_t layer,const std::vector<uint32_t>&active={},const std::vector<uint32_t>*predicted=nullptr,bool initialize_only=false){
  if(initialize_only&&(predicted||!active.empty()))throw std::runtime_error("Empty bank initialization cannot load active/predicted weights");
  std::unique_ptr<PhaseTimer> timer;if(!predicted)timer=std::make_unique<PhaseTimer>(runtime.phases,"persistent_expert_bank_update");
  const bool stable=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_STABLE_EXPERT_SLOTS")!=nullptr;
  if(stable&&(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BATCH4")||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_ROUTED_EXPERTS")||early_expert_ids||shard.active()||partition_weight_reads))throw std::runtime_error("Stable slots require ordinary resident batch banks");
  if(predicted&&(!resident_contexts[layer]||predicted->size()<hot||predicted->size()>(stable?size_t(hot)+40:size_t(hot))||!active.empty()))throw std::runtime_error("Prefetched bank requires an existing resident bank");
  const bool direct=runtime.expert_disk&&((predicted&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_DIRECT_BANK"))||(!predicted&&stable&&verification&&runtime.current_batch_tokens==4&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VERIFY_DIRECT_BANK")));
  size_t capacity=std::min(size_t(512),size_t(hot)+(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BATCH4")?40:0));
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DYNAMIC_BANKS")){
   if(!stable)throw std::runtime_error("Dynamic banks require stable slots");
   std::array<bool,512>need{};for(auto id:predicted?*predicted:caches[layer].physical)need[id]=true;for(auto id:active)need[id]=true;
   size_t required=std::count(need.begin(),need.end(),true);capacity=std::max(minimum_bank_slots(layer),device_resident_ids[layer].size());
   if(required>capacity){
    const size_t quantum=MILLIE_VERIFY_ENV("MILLIE_EXPERT_BANK_GROWTH_QUANTUM")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_EXPERT_BANK_GROWTH_QUANTUM")):8;
    if(quantum!=1&&quantum!=2&&quantum!=4&&quantum!=8)throw std::runtime_error("Expert bank growth quantum must be1,2,4,or8");
    capacity=std::min(size_t(512),(required+quantum-1)/quantum*quantum);
   }
   if(!resident_contexts[layer]||device_resident_ids[layer].size()!=capacity){
    if(predicted&&resident_contexts[layer])throw std::runtime_error("Background bank resize forbidden");
    auto old=std::move(resident_contexts[layer]);auto previous=resident_tensors[layer];auto ids=device_resident_ids[layer];
    if(old)runtime.clear_resident_graphs();
    auto ctx=std::make_unique<Context>(65536);
    for(unsigned down=0;down<2;down++)resident_tensors[layer][down]=ggml_new_tensor_3d(ctx->ctx,GGML_TYPE_Q2_0,down?640:2560,down?2560:1280,capacity);
    ctx->allocate(runtime.ops.backend);ggml_backend_buffer_set_usage(ctx->buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    using MarkNative=bool(*)(ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<MarkNative>(dlsym(lib,"ggml_backend_hexagon_millie_native_q2")):nullptr;
    for(unsigned down=0;down<2;down++){if(!mark||!mark(resident_tensors[layer][down]))throw std::runtime_error("Dynamic native Q2 bank");runtime.mark_compact_resident(resident_tensors[layer][down],down);if(old)memcpy(resident_tensors[layer][down]->data,previous[down]->data,ids.size()*expert_stride(down));}
    resident_contexts[layer]=std::move(ctx);ids.resize(capacity,512);device_resident_ids[layer]=std::move(ids);
    std::cerr<<"dynamic-bank "<<layer<<" capacity="<<capacity<<" required="<<required<<"\n";
   }
  }
  if(!resident_contexts[layer]){
   auto ctx=std::make_unique<Context>(65536);
   for(unsigned down=0;down<2;++down)resident_tensors[layer][down]=ggml_new_tensor_3d(ctx->ctx,GGML_TYPE_Q2_0,down?640:2560,down?2560:1280,capacity);
   auto type=ggml_backend_get_default_buffer_type(runtime.ops.backend);
   size_t needed=ggml_backend_alloc_ctx_tensors_from_buft_size(ctx->ctx,type);
   if(resident_slabs.empty()||resident_slabs.back()->allocator.offset+needed>resident_slabs.back()->capacity){
    auto slab=std::make_unique<DenseSlab>();size_t layers_per_slab=std::max(size_t(1),std::min(size_t(4),size_t(1024)*1024*1024/needed));slab->capacity=(needed*layers_per_slab+65535)/65536*65536;
    slab->buffer=ggml_backend_alloc_buffer(runtime.ops.backend,slab->capacity);if(!slab->buffer)throw std::runtime_error("Persistent expert slab allocation");ggml_backend_buffer_set_usage(slab->buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);slab->allocator=ggml_tallocr_new(slab->buffer);resident_slabs.push_back(std::move(slab));
   }
   for(unsigned down=0;down<2;++down){auto*w=resident_tensors[layer][down];if(ggml_tallocr_alloc(&resident_slabs.back()->allocator,w)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Persistent expert tensor allocation");using MarkNative=bool(*)(ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);static auto mark=lib?reinterpret_cast<MarkNative>(dlsym(lib,"ggml_backend_hexagon_millie_native_q2")):nullptr;if(!mark||!mark(w))throw std::runtime_error("Native Q2 bank factory unavailable");runtime.mark_compact_resident(w,down);}
   resident_contexts[layer]=std::move(ctx);device_resident_ids[layer].assign(capacity,512);
  }
  if(device_resident_ids[layer].size()!=capacity)throw std::runtime_error("Persistent expert capacity changed");
  if(initialize_only)return;
  if(stable){update_stable_expert_bank(layer,active,predicted,capacity,direct);return;}
  auto target=device_resident_ids[layer];const auto&desired=predicted?*predicted:caches[layer].physical;std::copy(desired.begin(),desired.end(),target.begin());
  size_t overflow=hot;for(auto expert:active)if(caches[layer].slot[expert]<0){if(overflow>=capacity)throw std::runtime_error("Persistent expert overflow capacity");target[overflow++]=expert;}
  // Stage relocations before overwriting any bank slot. An overflow expert can
  // be admitted into a regular slot or still occupy an old regular slot.
  for(size_t slot=0;slot<capacity;++slot){auto expert=target[slot];if(expert==512||device_resident_ids[layer][slot]==expert||resident_weights[layer].count(expert))continue;
   auto found=std::find(device_resident_ids[layer].begin(),device_resident_ids[layer].end(),expert);if(found==device_resident_ids[layer].end()){if(direct)continue;throw std::runtime_error("Persistent expert admission missing weights");}size_t source=found-device_resident_ids[layer].begin();auto&weights=resident_weights[layer][expert];
   for(unsigned down=0;down<2;++down){size_t stride=expert_stride(down);weights[down].resize(stride);memcpy(weights[down].data(),static_cast<const uint8_t*>(resident_tensors[layer][down]->data)+source*stride,stride);}
  }
  std::vector<millie_vk::DiskWeights::Range> reads;
  for(size_t slot=0;slot<capacity;++slot){
   auto expert=target[slot];if(expert==512||device_resident_ids[layer][slot]==expert)continue;
   auto it=resident_weights[layer].find(expert);if(it==resident_weights[layer].end()&&!direct)throw std::runtime_error("Persistent upload weights missing");
   for(unsigned down=0;down<2;++down){
    size_t stride=expert_stride(down);auto*destination=static_cast<uint8_t*>(resident_tensors[layer][down]->data)+slot*stride;
    if(it!=resident_weights[layer].end())memcpy(destination,it->second[down].data(),stride);
    else{uint64_t base=runtime.expert_index.at("tensors").at(expert_name(layer,down)).at("offset");reads.push_back({base+size_t(expert)*stride,destination,stride});runtime.read_bytes+=stride;}
   }
  }
  if(!reads.empty())runtime.read_experts(reads);
  device_resident_ids[layer]=std::move(target);
  // The mapped device banks replace these CPU copies, rather than duplicating
  // all resident weights in RAM. Future admissions load only missing experts.
  resident_weights[layer].clear();
 }
 Vec project_persistent_experts(uint32_t layer,const std::vector<uint32_t>&active,const Vec&input,const std::vector<int32_t>&mapped,bool down,const std::function<void(const float*,size_t)>&consume){
  const bool stable_slots=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_STABLE_EXPERT_SLOTS")!=nullptr;
  if(layer_streaming||partition_weight_reads||!runtime.native_tiled_experts)throw std::runtime_error("Persistent experts require unsharded resident decode");
  if(!down){load_experts(layer,caches[layer].physical);load_experts(layer,active);prepare_device_residents(layer,active);}
  std::vector<int32_t>physical(mapped.size());for(size_t i=0;i<mapped.size();++i){if(mapped[i]<0||size_t(mapped[i])>=active.size())throw std::runtime_error("Persistent expert index");physical[i]=stable_slots?-1:caches[layer].slot[active[mapped[i]]];if(physical[i]<0){auto&bank_ids=device_resident_ids[layer];auto found=std::find(bank_ids.begin()+(stable_slots?0:hot),bank_ids.end(),active[mapped[i]]);if(found!=bank_ids.end())physical[i]=found-bank_ids.begin();}if(physical[i]<0||device_resident_ids[layer][physical[i]]!=active[mapped[i]])throw std::runtime_error("Persistent expert routing mismatch");}
  std::function<void()>overlap;
  if(down&&prefetch_residents&&planned_layer<48){if(resident_ready.valid())throw std::runtime_error("Persistent resident prefetch not consumed");resident_layer=planned_layer;resident_ids=planned_ids;overlap=[this]{resident_ready=down_worker->submit([this,layer=resident_layer,ids=(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_STABLE_EXPERT_SLOTS")&&planned_bank_upload?planned_load_ids:resident_ids),upload=planned_bank_upload]{auto started=Clock::now();if(!(upload&&runtime.expert_disk&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_DIRECT_BANK")))load_experts(layer,ids);if(upload)prepare_device_residents(layer,{},&ids);resident_load_seconds=seconds(started);});};}
  return runtime.routed(input,physical,{},down?2560:1280,down?640:2560,resident_tensors[layer][down]->ne[2],down,{},overlap,consume,resident_tensors[layer][down]);
 }
 void project_fused_experts(uint32_t layer,const std::vector<uint32_t>&active,const Vec&input,const std::vector<int32_t>&mapped,const std::function<void(const float*,size_t)>&consume,const Vec*mixture=nullptr){
  const bool stable_slots=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_STABLE_EXPERT_SLOTS")!=nullptr;
  if(layer_streaming||partition_weight_reads||!runtime.native_tiled_experts||mapped.empty()||mapped.size()%10||mapped.size()>(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_FUSED_EXPERTS")?1280u:50u)||(mapped.size()!=10&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BATCH4")))throw std::runtime_error("Fused experts require resident decode up to four tokens");
  if(resident_ready.valid()){auto started=Clock::now();resident_ready.get();runtime.phases["resident_prefetch_wait"]+=seconds(started);runtime.phases["resident_prefetch_load"]+=resident_load_seconds;if(resident_layer!=layer||resident_ids!=caches[layer].physical)throw std::runtime_error("Prefetched residents differ from causal admission");}
  const bool direct_missing=stable_slots&&runtime.expert_disk&&verification&&mapped.size()==40&&runtime.current_batch_tokens==4&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VERIFY_DIRECT_BANK");
  if(direct_missing)++verify_direct_bank_calls;
  else{load_experts(layer,caches[layer].physical);load_experts(layer,active);}
  prepare_device_residents(layer,active);
  std::vector<int32_t>physical(mapped.size());for(size_t i=0;i<mapped.size();++i){if(mapped[i]<0||size_t(mapped[i])>=active.size())throw std::runtime_error("Persistent expert index");physical[i]=stable_slots?-1:caches[layer].slot[active[mapped[i]]];if(physical[i]<0){auto&bank_ids=device_resident_ids[layer];auto found=std::find(bank_ids.begin()+(stable_slots?0:hot),bank_ids.end(),active[mapped[i]]);if(found!=bank_ids.end())physical[i]=found-bank_ids.begin();}if(physical[i]<0||device_resident_ids[layer][physical[i]]!=active[mapped[i]])throw std::runtime_error("Persistent expert routing mismatch");}
  std::function<void()>overlap;
  if(prefetch_residents&&planned_layer<48){if(resident_ready.valid())throw std::runtime_error("Persistent resident prefetch not consumed");resident_layer=planned_layer;resident_ids=planned_ids;overlap=[this]{resident_ready=down_worker->submit([this,layer=resident_layer,ids=(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_STABLE_EXPERT_SLOTS")&&planned_bank_upload?planned_load_ids:resident_ids),upload=planned_bank_upload]{auto started=Clock::now();if(!(upload&&runtime.expert_disk&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_DIRECT_BANK")))load_experts(layer,ids);if(upload)prepare_device_residents(layer,{},&ids);resident_load_seconds=seconds(started);});};}
  PhaseTimer timer(runtime.phases,"routed_inclusive");if(mapped.size()>50){unsigned rows=mapped.size()/10;Vec all(size_t(rows)*10*2560);
   for(unsigned first=0;first<rows;first+=4){unsigned count=std::min(4u,rows-first);Vec part(input.begin()+size_t(first)*2560,input.begin()+size_t(first+count)*2560);std::vector<int32_t>ids(physical.begin()+size_t(first)*10,physical.begin()+size_t(first+count)*10);
    runtime.fused_routed(part,ids,resident_tensors[layer][0],resident_tensors[layer][1],first==0?overlap:std::function<void()>{},[&](const float*values,size_t size){if(size!=size_t(count)*10*2560)throw std::runtime_error("Short-prefill fused expert extent");std::copy_n(values,size,all.data()+size_t(first)*10*2560);});
   }consume(all.data(),all.size());
  }else runtime.fused_routed(input,physical,resident_tensors[layer][0],resident_tensors[layer][1],overlap,consume,mixture);
 }
 void prepare_hc_routed(uint32_t layer,const Vec&early,RoutedHC&result){
  if(early.size()!=512)throw std::runtime_error("HC routed admission extent");
  caches[layer].admit(early.data(),bias);
  if(resident_ready.valid()){auto started=Clock::now();resident_ready.get();runtime.phases["resident_prefetch_wait"]+=seconds(started);runtime.phases["resident_prefetch_load"]+=resident_load_seconds;if(resident_layer!=layer||resident_ids!=caches[layer].physical)throw std::runtime_error("HC routed prefetched admission mismatch");}
  load_experts(layer,caches[layer].physical);prepare_device_residents(layer);
  result.up=resident_tensors[layer][0];result.down=resident_tensors[layer][1];result.candidates.assign(caches[layer].physical.begin(),caches[layer].physical.end());
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_EARLY_ACTIVE_EXPERTS")){result.early=true;for(auto id:millie_vk::ExpertCache::top(early.data(),caches[layer].order))result.selected.push_back(caches[layer].slot[id]);}
  if(prefetch_residents&&planned_layer<48){resident_layer=planned_layer;resident_ids=planned_ids;resident_ready=down_worker->submit([this,layer=resident_layer,ids=resident_ids,upload=planned_bank_upload]{auto started=Clock::now();if(!(upload&&runtime.expert_disk&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_DIRECT_BANK")))load_experts(layer,ids);if(upload)prepare_device_residents(layer,{},&ids);resident_load_seconds=seconds(started);});}
 }
 bool q3_cpu_cache_released=false;
 Vec project_experts(uint32_t layer,const std::vector<uint32_t>&active,const Vec&input,const std::vector<int32_t>&mapped,bool down,const std::function<void(const float*,size_t)>&consume={}){
  if(!runtime.native_tiled_experts){
   if(mapped.size()>50&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_HMX"))return runtime.q3_prefill_matrix_routed(layer,active,input,mapped,down,consume);
   const bool device=MILLIE_VERIFY_ENV("MILLIE_Q3_DEVICE_CACHE")&&(mapped.size()<=40||MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_PREFILL"));
   if(device&&(active.size()>runtime.q3_device_capacity()||mapped.size()>40)&&(MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_WAVES")||MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_PREFILL")))return runtime.q3_device_routed_waves(layer,active,input,mapped,down,consume);
   if(device&&active.size()<=runtime.q3_device_capacity())return runtime.q3_device_routed(layer,active,input,mapped,down,consume);
   auto bank=packed_bank(layer,active,down);auto result=runtime.routed(input,mapped,bank,down?2560:1280,down?640:2560,active.size(),down,{},{},consume);
   if(device&&down)resident_weights[layer].clear();return result;
  }
  if(!down&&resident_ready.valid()){auto started=Clock::now();resident_ready.get();runtime.phases["resident_prefetch_wait"]+=seconds(started);runtime.phases["resident_prefetch_load"]+=resident_load_seconds;if(resident_layer!=layer||(!resident_prediction_only&&resident_ids!=caches[layer].physical))throw std::runtime_error("Prefetched residents differ from causal admission");resident_prediction_only=false;}
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BANKS")){
   if(mapped.size()==10||(mapped.size()<=50&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BATCH4")))return project_persistent_experts(layer,active,input,mapped,down,consume);
   // Larger chunks use temporary batch banks; persistent decode banks remain available.
   if(resident_contexts[layer]&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_MIXED_PREFILL_BANKS"))throw std::runtime_error("Persistent expert prototype only supports scalar decode after activation");
  }
  // Stable global expert slots let next-layer prediction fill the up bank
  // directly. Every actually selected slot is filled or checked as prefetched.
  const bool direct_prediction_slots=!down&&prefill_up_layer==layer&&prefill_up_direct_destination&&unrestricted_prefill&&!layer_streaming&&runtime.current_batch_tokens>=128&&runtime.current_batch_tokens<512&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_UNRESTRICTED_PREFETCH")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_UNRESTRICTED_PREFETCH_DIRECT");
  if(direct_prediction_slots&&(partition_weight_reads||MILLIE_VERIFY_ENV("MILLIE_EXPERT_EXTRA_CACHE")))throw std::runtime_error("Direct prediction bank incompatible with partition/cache prototype");
  bool ready=false;
  if(!down&&stream_up_ready.valid()){auto started=Clock::now();stream_up_ready.get();runtime.phases["layer_prefetch_wait"]+=seconds(started);if(!layer_streaming||stream_up_layer!=layer||active.size()!=512)throw std::runtime_error("Prefetched full layer mismatch");runtime.phases["native_expert_bank_fill"]+=stream_up_seconds;ready=true;}
  if(down&&down_ready.valid()){auto started=Clock::now();down_ready.get();runtime.phases["down_prefetch_wait"]+=seconds(started);if(down_layer!=layer||down_active!=active)throw std::runtime_error("Prefetched bank routing mismatch");runtime.phases["native_expert_bank_fill"]+=down_fill_seconds;ready=true;}
  if(!layer_streaming)load_experts(layer,std::vector<uint32_t>(caches[layer].physical.begin(),caches[layer].physical.end()));
  auto fill=[&](uint8_t*destination,size_t stride){if(!ready)runtime.phases["native_expert_bank_fill"]+=fill_expert_bank(layer,active,down,destination,stride,direct_prediction_slots);
   if(partition_weight_reads&&!down){auto started=Clock::now();std::vector<millie_vk::DiskWeights::Range>missing;uint64_t base=runtime.expert_index.at("tensors").at(expert_name(layer,false)).at("offset");for(size_t slot=0;slot<active.size();slot++){auto e=active[slot];if(actual_partition_counts[layer][e]>expert_gpu.threshold&&partition_layer_counts[layer][e]<=expert_gpu.threshold){missing.push_back({base+size_t(e)*stride,destination+slot*stride,stride});runtime.read_bytes+=stride;}}if(!missing.empty())runtime.read_experts(missing);runtime.phases["partition_weight_repair"]+=seconds(started);}
  };
  std::function<void()>overlap;if(!down&&prefetch_down){if(down_ready.valid())throw std::runtime_error("Previous expert prefetch not consumed");auto*w=runtime.expert_bank(true,active.size());down_layer=layer;down_active=active;auto*destination=(uint8_t*)w->data;size_t stride=ggml_nbytes(w)/w->ne[2];overlap=[&,destination,stride]{down_ready=down_worker->submit([this,layer,active,destination,stride]{down_fill_seconds=fill_expert_bank(layer,active,true,destination,stride);});};}
  const bool direct_prediction_requested=planned_prediction_only&&runtime.current_batch_tokens>=128&&runtime.current_batch_tokens<512&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_UNRESTRICTED_PREFETCH_DIRECT");
  const auto*available_up_bank=runtime.existing_expert_bank(false);
  const bool direct_prediction_fits=available_up_bank&&available_up_bank->ne[2]==512;
  if(down&&!layer_streaming&&prefetch_residents&&planned_layer<48&&(!direct_prediction_requested||direct_prediction_fits)){if(resident_ready.valid())throw std::runtime_error("Previous resident prefetch not consumed");resident_layer=planned_layer;resident_ids=planned_ids;resident_prediction_only=planned_prediction_only;uint8_t*prediction_destination=nullptr;
   if(direct_prediction_requested)prediction_destination=static_cast<uint8_t*>(runtime.existing_expert_bank(false)->data);
   overlap=[this,prediction_destination]{resident_ready=down_worker->submit([this,layer=resident_layer,ids=((planned_prediction_only||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_PREFILL_UNION"))&&runtime.current_batch_tokens>5?planned_load_ids:resident_ids),upload=planned_bank_upload,final_ids=resident_ids,prediction_destination,up_only=bool(planned_prediction_only||(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_PREFILL_UP_ONLY")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_PREFILL_UNION")&&runtime.current_batch_tokens>5))]{auto started=Clock::now();if(up_only&&!upload)load_prefill_union(layer,final_ids,ids,prediction_destination);else if(!(upload&&runtime.expert_disk&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_DIRECT_BANK")))load_experts(layer,ids);if(upload)prepare_device_residents(layer,{},&ids);resident_load_seconds=seconds(started);});};}
  if(down&&layer_streaming&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_LAYER")&&layer+1<stream_layers){
   if(stream_up_ready.valid())throw std::runtime_error("Previous layer prefetch not consumed");
   auto*w=runtime.expert_bank(false,active.size());auto*destination=(uint8_t*)w->data;size_t stride=ggml_nbytes(w)/w->ne[2];stream_up_layer=layer+1;
   overlap=[this,layer,active,destination,stride]{stream_up_ready=down_worker->submit([this,layer,active,destination,stride]{stream_up_seconds=fill_expert_bank(layer+1,active,false,destination,stride);});};
  }
  std::vector<int32_t>global_mapped;
  if(direct_prediction_slots){global_mapped.reserve(mapped.size());for(auto slot:mapped){if(slot<0||size_t(slot)>=active.size())throw std::runtime_error("Direct prediction expert index");global_mapped.push_back(active[slot]);}}
  return runtime.routed(input,direct_prediction_slots?global_mapped:mapped,{},down?2560:1280,down?640:2560,direct_prediction_slots?512:active.size(),down,fill,overlap,consume);
 }
 std::array<std::vector<uint32_t>,48>extra_cache_ids;
 void cache_extra_experts(unsigned layer,const std::vector<uint32_t>&active,const std::vector<uint32_t>&ids){
  const char*value=MILLIE_VERIFY_ENV("MILLIE_EXPERT_EXTRA_CACHE");if(!value||layer_streaming||shard.active()||partition_weight_reads||!runtime.native_tiled_experts)return;
  unsigned limit=std::stoul(value);if(limit>64)throw std::runtime_error("Extra expert read cache outside0..64");std::array<unsigned,512>counts{};for(auto id:ids)counts.at(id)++;
  std::vector<uint32_t>chosen;for(auto id:active)if(caches[layer].slot[id]<0)chosen.push_back(id);std::sort(chosen.begin(),chosen.end(),[&](auto a,auto b){return counts[a]==counts[b]?a<b:counts[a]>counts[b];});if(chosen.size()>limit)chosen.resize(limit);extra_cache_ids[layer]=chosen;
  auto&resident=resident_weights[layer];for(auto it=resident.begin();it!=resident.end();){if(caches[layer].slot[it->first]<0&&std::find(chosen.begin(),chosen.end(),it->first)==chosen.end())it=resident.erase(it);else ++it;}
  for(auto id:chosen){if(resident.count(id))continue;size_t slot=std::find(active.begin(),active.end(),id)-active.begin();auto&weights=resident[id];for(unsigned down=0;down<2;down++){auto*bank=runtime.existing_expert_bank(down);if(!bank||slot>=size_t(bank->ne[2]))throw std::runtime_error("Missing shared expert bank cache source");size_t stride=expert_stride(down);weights[down].resize(stride);memcpy(weights[down].data(),static_cast<const uint8_t*>(bank->data)+slot*stride,stride);}}
 }
 void retain_residents(uint32_t layer){auto&resident=resident_weights[layer];for(auto it=resident.begin();it!=resident.end();){if(caches[layer].slot[it->first]<0&&std::find(extra_cache_ids[layer].begin(),extra_cache_ids[layer].end(),it->first)==extra_cache_ids[layer].end())it=resident.erase(it);else ++it;}load_experts(layer,std::vector<uint32_t>(caches[layer].physical.begin(),caches[layer].physical.end()));}
 Vec paired_admission_hc(const Vec&residual,uint32_t layer,std::pair<Vec,Vec>&current,std::vector<Vec>&projections){
  PhaseTimer timer(runtime.phases,"paired_admission_hc_inclusive");
  auto here=prefix+"layers."+std::to_string(layer)+".",next=prefix+"layers."+std::to_string(layer+1)+".";
  CachedHCGraph *a=nullptr,*b=nullptr;std::vector<Vec>prediction_values,unused;
  native_hc(runtime,residual,next+"mlp_hyper_connection",false,{next+"mlp.gate.weight"},&unused,false,false,nullptr,&a);
  native_hc(runtime,residual,here+"mlp_hyper_connection",true,{here+"mlp.gate.weight",here+"mlp.shared_expert.gate_proj.weight",here+"mlp.shared_expert.up_proj.weight",here+"mlp.shared_expert_gate.weight"},&unused,true,false,nullptr,&b);
  compute_hc_pair(runtime,here+"#rows="+std::to_string(residual.size()/10240),a,b);
  auto prediction=read_deferred_hc(runtime,a,prediction_values);current=read_deferred_hc(runtime,b,projections);
  auto hidden=runtime.adapter(prediction.first,next+"mlp.skip_router_lora_A.weight");auto correction=runtime.adapter(hidden,next+"mlp.skip_router_lora_B.weight");auto logits=std::move(prediction_values.at(0));
  for(size_t i=0;i<logits.size();i++)logits[i]+=correction[i];return logits;
 }
 Vec admission(const Vec&residual,uint32_t layer){PhaseTimer timer(runtime.phases,"admission_inclusive");auto base=prefix+"layers."+std::to_string(layer)+".";Vec x,logits;if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_ADMISSION")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NATIVE_HC")&&residual.size()/10240<=5){PhaseTimer hc_timer(runtime.phases,"hc_inclusive");std::vector<Vec>values;bool adapters=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_ADMISSION_ADAPTERS")!=nullptr;auto result=native_hc(runtime,residual,base+"mlp_hyper_connection",false,{base+"mlp.gate.weight"},&values,false,adapters);x=std::move(result.first);logits=std::move(values[0]);if(adapters)return logits;}else{x=hc(residual,base+"mlp_hyper_connection",false).first;logits=linear(x,base+"mlp.gate");}auto hidden=runtime.adapter(x,base+"mlp.skip_router_lora_A.weight");auto correction=runtime.adapter(hidden,base+"mlp.skip_router_lora_B.weight");for(size_t j=0;j<logits.size();j++)logits[j]+=correction[j];return logits;}
 Vec moe(const Vec&x,uint32_t layer,const Vec&early={},const Vec&router_override={},const Vec&shared_override={},const Vec&shared_gate_override={},const RoutedHC*routed_override=nullptr){PhaseTimer timer(runtime.phases,"moe_inclusive");
  auto p=prefix+"layers."+std::to_string(layer)+".mlp";uint32_t n=x.size()/2560;if(!router_override.empty()&&router_override.size()!=size_t(n)*512)throw std::runtime_error("Fused router extent");auto logits=router_override.empty()?linear(x,p+".gate"):router_override;auto route_started=Clock::now();std::vector<uint32_t>ids(size_t(n)*10);Vec mixture(ids.size());std::array<size_t,10>routed_order{};std::iota(routed_order.begin(),routed_order.end(),0);std::array<bool,512>needed{};
  std::deque<uint32_t>all_experts(512);std::iota(all_experts.begin(),all_experts.end(),0);uint64_t prediction_overlap=0;bool compare_early=early_expert_ids&&!early.empty()&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_EARLY_EXPERT_IDS_DIAGNOSTIC");
  if(early_expert_ids&&!early.empty()&&early.size()!=size_t(n)*512)throw std::runtime_error("Early expert IDs require a prediction for every token");
  PreparedAdmission* prepared=nullptr;
  if(verification&&n==4&&!routed_override&&!early_expert_ids&&!unrestricted_prefill&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREPARED_ADMISSION")){
   auto*saved=prepared_admission[layer].get();const auto&current=caches[layer];
   if(saved&&saved->position==position&&saved->bias==bias&&saved->states.size()==n&&saved->prediction.size()==early.size()&&!early.empty()&&memcmp(saved->prediction.data(),early.data(),early.size()*sizeof(float))==0&&saved->initial.misses==current.misses&&saved->initial.slot==current.slot&&saved->initial.physical==current.physical&&saved->initial.order==current.order){prepared=saved;++prepared_admission_hits;}else ++prepared_admission_fallbacks;
  }
  for(uint32_t t=0;t<n;t++){const float*local=logits.data()+size_t(t)*512;std::vector<uint32_t>chosen;
   if(routed_override){
    if(n!=1||routed_override->selected.size()!=10||!routed_override->values)throw std::runtime_error("HC routed override extent");
    millie_vk::ExpertCache::finite(local);
    if(routed_override->early){
     for(auto slot:routed_override->selected){if(slot<0||size_t(slot)>=routed_override->candidates.size())throw std::runtime_error("Early active slot extent");chosen.push_back(routed_override->candidates[slot]);}
     std::sort(routed_order.begin(),routed_order.end(),[&](auto a,auto b){return local[chosen[a]]==local[chosen[b]]?chosen[a]<chosen[b]:local[chosen[a]]>local[chosen[b]];});
     auto unsorted=chosen;for(size_t j=0;j<10;j++)chosen[j]=unsorted[routed_order[j]];
    }else{
     chosen=millie_vk::ExpertCache::top(local,caches[layer].order);
     for(size_t j=0;j<10;j++){int32_t slot=routed_override->selected[j];if(slot<0||size_t(slot)>=routed_override->candidates.size()||uint32_t(routed_override->candidates[slot])!=chosen[j])throw std::runtime_error("NPU resident top10 differs from CPU routing");}
    }
   }else if(early_expert_ids&&!early.empty()){millie_vk::ExpertCache::finite(local);millie_vk::ExpertCache::finite(early.data()+size_t(t)*512);chosen=millie_vk::ExpertCache::top(early.data()+size_t(t)*512,all_experts);std::sort(chosen.begin(),chosen.end(),[&](auto a,auto b){return local[a]==local[b]?a<b:local[a]>local[b];});if(compare_early){auto exact=millie_vk::ExpertCache::top(local,all_experts);for(auto id:chosen)prediction_overlap+=std::find(exact.begin(),exact.end(),id)!=exact.end();}}
   else if(prepared){millie_vk::ExpertCache::finite(local);caches[layer]=std::move(prepared->states[t]);chosen=millie_vk::ExpertCache::top(local,caches[layer].order);}
   else chosen=caches[layer].route(local,unrestricted_prefill?nullptr:early.empty()?local:early.data()+size_t(t)*512,bias);float top=local[chosen[0]],sum=0;for(auto id:chosen)sum+=std::exp(local[id]-top);for(uint32_t slot=0;slot<10;slot++){ids[size_t(t)*10+slot]=chosen[slot];needed[chosen[slot]]=true;float probability=std::exp(local[chosen[slot]]-top)/sum;mixture[size_t(t)*10+slot]=(runtime.reference_moe&1)?bf(probability):MILLIE_VERIFY_ENV("MILLIE_Q3_MIXTURE_FP32")?probability:bf(probability);}if(MILLIE_VERIFY_ENV("MILLIE_Q3_TRACE_ROUTES"))std::cerr<<"q3-route "<<J{{"position",position+t},{"layer",layer},{"chosen",chosen},{"logical",caches[layer].physical}}.dump()<<"\n";if(verification)verification->routes[layer].push_back(caches[layer]);}
  prepared_admission[layer].reset();
  last_routed_expert_union[layer]=std::count(needed.begin(),needed.end(),true);
  if(compare_early)std::cerr<<"early-expert-routing "<<J{{"layer",layer},{"tokens",n},{"matching_ids",prediction_overlap},{"total_ids",size_t(n)*10},{"mixing_weights","actual-layer router logits"}}.dump()<<"\n";
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_EXPERT_HISTOGRAM")){std::array<uint32_t,512>counts{};for(auto id:ids)counts[id]++;std::cerr<<"expert-histogram "<<J{{"layer",layer},{"tokens",n},{"counts",counts}}.dump()<<"\n";}
  const char*capture_prefix=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CAPTURE_EXPERT_BATCH");unsigned capture_layer=0;if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CAPTURE_EXPERT_LAYER"))capture_layer=std::stoul(v);
  auto capture_batch=[&](const char*suffix,const auto&values){if(!capture_prefix||layer!=capture_layer)return;std::ofstream f(std::string(capture_prefix)+suffix,std::ios::binary);f.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(values[0]));if(!f)throw std::runtime_error("Expert batch capture write failed");};
  capture_batch(".ids",ids);capture_batch(".mixture",mixture);
  std::vector<uint32_t>active;std::array<int32_t,512>map{};for(uint32_t expert=0;expert<512;expert++)if(layer_streaming||needed[expert]){map[expert]=active.size();active.push_back(expert);}std::vector<int32_t>mapped(ids.size());for(size_t j=0;j<ids.size();j++)mapped[j]=map[ids[j]];
  std::array<uint32_t,512>partition_counts{};std::vector<int32_t>gpu_slot(ids.size(),-1);size_t gpu_slots=0;
  if(expert_gpu.threshold){if(!unrestricted_prefill||!layer_streaming)throw std::runtime_error("GPU expert partition requires unrestricted layer-streamed prefill");for(auto id:ids)partition_counts[id]++;if(partition_weight_reads){actual_partition_counts[layer]=partition_counts;if(early_expert_ids&&partition_layer_valid[layer]&&partition_layer_counts[layer]!=partition_counts)throw std::runtime_error("Early partition plan differs from selected IDs");if(!partition_layer_valid[layer]){partition_layer_counts[layer]=partition_counts;partition_layer_valid[layer]=true;}}for(size_t j=0;j<ids.size();j++)if(partition_counts[ids[j]]<=expert_gpu.threshold){gpu_slot[j]=gpu_slots++;mapped[j]=-1;}}
  runtime.phases["moe_route_cpu"]+=seconds(route_started);Vec input=x;{PhaseTimer timer(runtime.phases,"moe_input_half_cpu");runtime.pointwise(input.size(),[&](size_t begin,size_t end){for(size_t j=begin;j<end;j++)input[j]=hf(input[j]);});}capture_batch(".up.x",input);std::future<const _Float16*>gpu_future;const _Float16*gpu_output=nullptr;
  if(gpu_slots)gpu_future=std::async(std::launch::async,[&]{return expert_gpu.execute(expert_gpu.instance,layer,n,input.data(),ids.data(),partition_counts.data(),expert_gpu.threshold,next_gpu_counts_valid?next_gpu_counts.data():nullptr);});
  bool fused_experts=(n==1||(n<=5&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BATCH4"))||(n<=128&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_FUSED_EXPERTS")))&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_ROUTED_EXPERTS")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BANKS")&&!layer_streaming&&!partition_weight_reads&&!gpu_slots&&!capture_prefix&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CAPTURE_MOE");
  bool q3_fused=!(n>5&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_HMX"))&&MILLIE_VERIFY_ENV("MILLIE_Q3_FUSED_WAVES")&&MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_TILES")&&MILLIE_VERIFY_ENV("MILLIE_Q3_DEVICE_CACHE")&&!runtime.native_tiled_experts&&n<=maximum_prefill_rows()&&!layer_streaming&&!partition_weight_reads&&!gpu_slots&&!routed_override&&!capture_prefix&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CAPTURE_MOE");
  if(q3_fused||(n>5&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MATRIX_HMX")))fused_experts=false;
  if(runtime.reference_moe&&(!q3_fused||gpu_slots||routed_override||shard.active()))throw std::runtime_error("Reference routed MoE requires isolated native Q3 fused waves without expert partition/override");
  Vec act((fused_experts||q3_fused)?0:size_t(n)*6400);
  bool direct=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_DIRECT_ROUTED_OUTPUT")!=nullptr;
  auto consume_up=[&](const float*up,size_t count){if(count!=size_t(n)*10*1280)throw std::runtime_error("MoE up extent");if(layer==0)if(const char*path=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CAPTURE_MOE")){std::ofstream capture(path,std::ios::binary);capture.write((const char*)up,count*4);if(!capture)throw std::runtime_error("MoE capture write failed");}PhaseTimer activation_timer(runtime.phases,"moe_activation_cpu");runtime.pool.run(size_t(n)*10,[&](size_t slot){if(mapped[slot]<0)return;for(uint32_t j=0;j<640;j++){float g=hf(up[slot*1280+j]),u=hf(up[slot*1280+640+j]);act[slot*640+j]=(runtime.reference_moe&2)?reference_moe_silu_product(g,u,sigmoid(g)):hf(hf(g*hf(sigmoid(g)))*u);}});};
  if(!fused_experts&&!q3_fused){if(direct)project_experts(layer,active,input,mapped,false,consume_up);else{auto up=project_experts(layer,active,input,mapped,false);consume_up(up.data(),up.size());}}
  if(prefill_up_layer==layer)prefill_up_layer=48;
  capture_batch(".down.x",act);
  // Products of FP16 expert outputs and bounded BF16 coefficients are exact in FP32;
  // the conservative coefficient floor also avoids subnormal accumulation differences.
  const bool npu_mix=!runtime.reference_moe&&n==4&&fused_experts&&!routed_override&&!expert_gpu.threshold&&!shard.active()&&!partition_weight_reads&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NPU_ROUTED_MIX")&&
   std::all_of(mixture.begin(),mixture.end(),[](float v){uint32_t bits;memcpy(&bits,&v,4);return !(bits&65535u)&&std::isfinite(v)&&v>=0&&v<=1&&(v==0||v>=0x1p-80f);});
  Vec routed(size_t(n)*2560);auto consume_down=[&](const float*down,size_t count){if(npu_mix){if(count!=size_t(n)*2560)throw std::runtime_error("Mixed MoE extent");PhaseTimer copy_timer(runtime.phases,"moe_mix_npu_readback");std::copy_n(down,count,routed.data());return;}if(count!=size_t(n)*10*2560)throw std::runtime_error("MoE down extent");if(gpu_future.valid()){auto wait=Clock::now();gpu_output=gpu_future.get();runtime.phases["gpu_expert_wait"]+=seconds(wait);if(!gpu_output)throw std::runtime_error("GPU expert output missing");}PhaseTimer mix_timer(runtime.phases,"moe_mix_cpu");
#if defined(__aarch64__)
if(!runtime.reference_moe&&n==4&&!routed_override&&!expert_gpu.threshold&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CPU_MIX_NEON")){
 runtime.pool.run(n,[&](size_t row){for(unsigned col=0;col<2560;col+=4){
  float32x4_t sum=vdupq_n_f32(0);
  for(unsigned slot=0;slot<10;++slot){auto values=vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(down+(row*10+slot)*2560+col)));sum=vfmaq_n_f32(sum,values,mixture[row*10+slot]);}
  auto bits=vreinterpretq_u32_f32(sum);bits=vaddq_u32(bits,vaddq_u32(vdupq_n_u32(32767),vandq_u32(vshrq_n_u32(bits,16),vdupq_n_u32(1))));bits=vandq_u32(bits,vdupq_n_u32(0xffff0000));vst1q_f32(routed.data()+row*2560+col,vreinterpretq_f32_u32(bits));
 }});
 if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VALIDATE_CPU_MIX_NEON"))for(size_t row=0;row<n;++row)for(size_t col=0;col<2560;++col){float sum=0;for(size_t slot=0;slot<10;++slot)sum+=hf(down[(row*10+slot)*2560+col])*mixture[row*10+slot];float expected=bf(sum);if(memcmp(&expected,routed.data()+row*2560+col,4))throw std::runtime_error("NEON mixture mismatch");}
 return;
}
#endif
if(runtime.reference_moe&1){runtime.pool.run(n,[&](size_t t){for(uint32_t j=0;j<2560;j++){float sum=0;for(uint32_t slot=0;slot<10;slot++)sum+=reference_moe_weighted_store(down[(t*10+slot)*2560+j],mixture[t*10+slot]);routed[t*2560+j]=reference_moe_sum_store(sum);}});return;}
 runtime.pool.run(n,[&](size_t t){for(uint32_t j=0;j<2560;j++){float sum=0;for(uint32_t slot=0;slot<10;slot++)sum+=(gpu_slot[t*10+slot]>=0?float(gpu_output[size_t(gpu_slot[t*10+slot])*2560+j]):hf(down[(t*10+(routed_override?routed_order[slot]:slot))*2560+j]))*mixture[t*10+slot];routed[t*2560+j]=bf(sum);}});};
  if(q3_fused){auto down=runtime.q3_device_fused_waves(layer,active,input,mapped);consume_down(down.data(),down.size());runtime.q3_finish_read_ahead(layer);}
  else if(routed_override)consume_down(routed_override->values,size_t(n)*10*2560);else if(fused_experts)project_fused_experts(layer,active,input,mapped,consume_down,npu_mix?&mixture:nullptr);else if(direct)project_experts(layer,active,act,mapped,true,consume_down);else{auto down=project_experts(layer,active,act,mapped,true);consume_down(down.data(),down.size());}
  if(n<=5&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_EXPERT_ACTUAL_USE_LRU")){const auto tick=++stable_expert_clock[layer];for(auto expert:active)stable_expert_actual_use[layer][expert]=tick;}
  capture_batch(".routed",routed);if(!fused_experts&&n>5)cache_extra_experts(layer,active,ids);
  if(layer_streaming||(!runtime.native_tiled_experts&&(n<=4||MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_PREFILL"))&&MILLIE_VERIFY_ENV("MILLIE_Q3_DEVICE_CACHE")))resident_weights[layer].clear();else{retain_residents(layer);if(n>5&&resident_contexts[layer]&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_REFRESH_BANKS_AFTER_PREFILL")){// Bound host weight retention to one layer while preserving decode banks.
prepare_device_residents(layer);}}Vec gate,up,shared_gate,shared;if(!shared_override.empty()){if(shared_override.size()!=size_t(n)*2560||shared_gate_override.size()!=n)throw std::runtime_error("Shared override extent");shared=shared_override;shared_gate=shared_gate_override;}else if(n<=5&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_SHARED_EXPERT")){auto ys=runtime.fused_shared_expert(x,p);shared=std::move(ys[0]);shared_gate=std::move(ys[1]);}else{if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_JOINT_SHARED_PROJECTIONS")){std::vector<std::string>names={p+".shared_expert.gate_proj.weight",p+".shared_expert.up_proj.weight"};if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_SPLIT_SHARED_GATE"))names.push_back(p+".shared_expert_gate.weight");auto ys=runtime.joint_linear(x,names);gate=std::move(ys[0]);up=std::move(ys[1]);if(ys.size()>2)shared_gate=std::move(ys[2]);}else{gate=linear(x,p+".shared_expert.gate_proj");up=linear(x,p+".shared_expert.up_proj");}{PhaseTimer timer(runtime.phases,"shared_activation_cpu");runtime.pointwise(gate.size(),[&](size_t begin,size_t end){for(size_t j=begin;j<end;j++)gate[j]=bf(bf(gate[j]*bf(bf_sigmoid(gate[j])))*up[j]);});}shared=linear(gate,p+".shared_expert.down_proj");if(shared_gate.empty())shared_gate=linear(x,p+".shared_expert_gate");}runtime.pool.run(n,[&](size_t t){float factor=bf(bf_sigmoid(shared_gate[t]));for(uint32_t j=0;j<2560;j++){size_t at=t*2560+j;routed[at]=bf(routed[at]+bf(shared[at]*factor));}});return routed;
 }
 void rotate(Vec&x,uint32_t width){PhaseTimer timer(runtime.phases,"attention_rotate_cpu");runtime.pool.run(x.size()/width,[&](size_t block){float*v=x.data()+block*width;for(uint32_t stride=1;stride<width;stride*=2)for(uint32_t base=0;base<width;base+=stride*2)for(uint32_t j=0;j<stride;j++){float a=v[base+j],b=v[base+stride+j];v[base+j]=a+b;v[base+stride+j]=a-b;}float inv=1.f/std::sqrt(float(width));for(uint32_t j=0;j<width;j++)v[j]*=inv;});}
 static float yarn_factor(){static const float factor=[](){float f=MILLIE_VERIFY_ENV("MILLIE_YARN_FACTOR")?std::stof(MILLIE_VERIFY_ENV("MILLIE_YARN_FACTOR")):1.f;if(f!=1&&f!=2&&f!=4)throw std::runtime_error("YaRN factor must be1,2,or4");return f;}();return factor;}
 void rope(Vec&x,uint32_t heads,uint32_t width,uint32_t start){PhaseTimer timer(runtime.phases,"attention_rope_cpu");uint32_t n=x.size()/(heads*width);const float factor=yarn_factor(),scale=factor==1?1.f:float(1.+.1*std::log(factor));
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_ROPE_REUSE_HEADS")){runtime.pool.run(n,[&](size_t t){float cs[32],sn[32];for(unsigned j=0;j<32;j++){float angle=float(multimodal_positions.coordinate(start+t,j))*(factor==1?std::exp(-float(j*2)/64*std::log(1e7f)):(factor==2?YarnFreq2[j]:YarnFreq4[j]));cs[j]=bf(std::cos(angle)*scale);sn[j]=bf(std::sin(angle)*scale);}for(unsigned h=0;h<heads;h++){float*v=x.data()+(t*heads+h)*width;for(unsigned j=0;j<32;j++){float a=v[j],b=v[j+32];v[j]=bf(bf(a*cs[j])-bf(b*sn[j]));v[j+32]=bf(bf(b*cs[j])+bf(a*sn[j]));}}});return;}
  runtime.pool.run(n,[&](size_t t){for(uint32_t h=0;h<heads;h++){float*v=x.data()+(t*heads+h)*width;for(uint32_t j=0;j<32;j++){float angle=float(multimodal_positions.coordinate(start+t,j))*(factor==1?std::exp(-float(j*2)/64*std::log(1e7f)):(factor==2?YarnFreq2[j]:YarnFreq4[j])),cs=bf(std::cos(angle)*scale),sn=bf(std::sin(angle)*scale),a=v[j],b=v[j+32];v[j]=bf(bf(a*cs)-bf(b*sn));v[j+32]=bf(bf(b*cs)+bf(a*sn));}}});}
 void quantize_cache(Vec&x){runtime.pool.run(x.size()/32,[&](size_t block){float*v=x.data()+block*32;if(runtime.reference_attention_bf16&2){reference_q8_block(v);return;}float maximum=0;for(uint32_t j=0;j<32;j++)maximum=std::max(maximum,std::abs(v[j]));float d=maximum/127,inv=d?1/d:0,rounded=hf(d);for(uint32_t j=0;j<32;j++)v[j]=hf(std::copysign(std::floor(std::abs(v[j]*inv)+.5f),v[j])*rounded);});}
 bool mtp_window()const{const char*value=MILLIE_VERIFY_ENV("MILLIE_MTP_ATTENTION_WINDOW");if(!value||prefix!="mtp.")return false;if(std::stoul(value)!=2048)throw std::runtime_error("MTP window prototype supports2048tokens");return true;}
 std::vector<uint32_t>biased_early_selection(unsigned n,unsigned layer,const Vec&keys,std::vector<std::vector<uint32_t>>*source_residents=nullptr){
  PhaseTimer selection_timer(runtime.phases,"biased_early_selection_inclusive");
  const unsigned initial_blocks=position/4;if((half_raw_enabled(n)?half_raw(layer).size():early_raw(layer).size())!=size_t(n)*initial_blocks)throw std::runtime_error("Biased early raw score extent");
  std::vector<uint32_t> ids(size_t(n)*2051);
  auto compute_new=[&](unsigned t,unsigned block){const float*q=kv_early_queries[layer].data()+size_t(t)*512;
   if(MILLIE_VERIFY_ENV("MILLIE_KV_BF16_DOT")&&packed_index_active[layer]){uint16_t key[128];for(unsigned j=0;j<128;j++)key[j]=packed_index_keys[layer][size_t(block)*128+j];return bfdot_single_score(q,key);}
   float score=0;for(unsigned h=0;h<4;h++){float a=0,b=0;for(unsigned j=0;j<64;j++){size_t off=size_t(block)*128+j;float low=packed_index_active[layer]?sparse_key(packed_index_keys[layer][off]):keys[off],high=packed_index_active[layer]?sparse_key(packed_index_keys[layer][off+64]):keys[off+64];a=std::fma(q[h*128+j],low,a);b=std::fma(q[h*128+64+j],high,b);}score+=std::max(a+b,0.f);}return score/std::sqrt(128.f);};
  if(source_residents){
   if(kv_bias()!=1.f||KVLogicalCache::configured_capacity()!=4096)throw std::runtime_error("Source KV requires bias1 and4096 resident blocks");
   source_residents->resize(n);
   const bool resident_bitmap=n>5&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_RESIDENT_BITMAP");
   const bool prefix_hint=MILLIE_VERIFY_ENV("MILLIE_Q3_SOURCE_TOP_HINT")&&!half_raw_enabled(n);
   if(prefix_hint&&kv_raw_top[layer].size()!=size_t(n)*512)throw std::runtime_error("Source KV cached prefix top extent");
   const bool gpu_source_fresh=n>=512&&prefix!="mtp."&&MILLIE_VERIFY_ENV("MILLIE_Q3_SOURCE_GPU_FRESH");
   const bool parallel_source_fresh=gpu_source_fresh||(n>5&&MILLIE_VERIFY_ENV("MILLIE_Q3_SOURCE_PARALLEL_FRESH"));
   std::vector<Vec>source_fresh;
   if(gpu_source_fresh){
    PhaseTimer timer(runtime.phases,"source_kv_fresh_gpu");
    if(!packed_index_active[layer]||MILLIE_VERIFY_ENV("MILLIE_INDEX_Q8")||MILLIE_VERIFY_ENV("MILLIE_INDEX_DOT8")||MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR"))throw std::runtime_error("Source fresh GPU requires canonical BF16 keys");
    const unsigned fresh=(position+n)/4-initial_blocks;source_fresh.resize(n);
    if(fresh){
     PackedIndexStore tail;for(size_t i=size_t(initial_blocks)*128;i<size_t(initial_blocks+fresh)*128;i++)tail.push_back(packed_index_keys[layer][i]);
     if(!gpu_selector)gpu_selector=std::make_shared<GPUSelectorContext>();GPUSelectorKeys tail_keys(gpu_selector);
     for(unsigned first=0;first<n;first+=128){unsigned count=std::min(128u,n-first);Vec part(kv_early_queries[layer].begin()+size_t(first)*512,kv_early_queries[layer].begin()+size_t(first+count)*512);
      uint32_t low=0;for(float value:part){uint32_t bits;memcpy(&bits,&value,4);low|=bits&0xffffu;}if(low)throw std::runtime_error("Source fresh GPU queries not BF16");
      auto scores=tail_keys.scores(tail,part,fresh,count);
      for(unsigned t=0;t<count;t++){unsigned at=position+first+t;if(at<4096)continue;unsigned historical=at/4,used=historical-initial_blocks;if(used>fresh)throw std::runtime_error("Source fresh GPU causal extent");
       auto&row=source_fresh[first+t];row.assign(scores.begin()+size_t(t)*fresh,scores.begin()+size_t(t)*fresh+used);
       if(first==0&&MILLIE_VERIFY_ENV("MILLIE_Q3_SOURCE_GPU_FRESH_CHECK"))for(unsigned j=0;j<used;j++){float reference=compute_new(first+t,initial_blocks+j);if(memcmp(&reference,&row[j],4))throw std::runtime_error("Source fresh GPU score differs from FMA");}
      }
     }
    }
   }else if(parallel_source_fresh){PhaseTimer timer(runtime.phases,"source_kv_fresh_parallel");source_fresh.resize(n);runtime.pool.run(n,[&](size_t t){
    unsigned at=position+t;if(at<4096)return;unsigned historical=at/4;if(historical<initial_blocks)throw std::runtime_error("Source fresh score extent");
    auto&row=source_fresh[t];row.resize(historical-initial_blocks);for(unsigned block=initial_blocks;block<historical;block++)row[block-initial_blocks]=compute_new(t,block);
   });}
   AdmissionAffinity admission_affinity(n>5?MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_ADMIT_CPU_MASK"):nullptr);
   for(unsigned t=0;t<n;t++){
    unsigned at=position+t;if(at<4096)continue;unsigned historical=at/4;Vec early(historical);
    {PhaseTimer timer(runtime.phases,"source_kv_score_copy");
     if(runtime.source_score_copy){const bool use_half=half_raw_enabled(n);const float*raw=use_half?nullptr:early_raw(layer).data();const _Float16*half=use_half?half_raw(layer).data():nullptr;copy_source_score_row(early.data(),raw,half,use_half,size_t(t)*initial_blocks,initial_blocks);}
     else for(unsigned block=0;block<initial_blocks;block++){size_t offset=size_t(t)*initial_blocks+block;early[block]=half_raw_enabled(n)?float(half_raw(layer)[offset]):early_raw(layer)[offset];}
    }
    if(parallel_source_fresh)std::copy(source_fresh[t].begin(),source_fresh[t].end(),early.begin()+initial_blocks);else for(unsigned block=initial_blocks;block<historical;block++)early[block]=compute_new(t,block);
    {PhaseTimer timer(runtime.phases,"source_kv_admit_policy");
     std::pair<double,double> reused_moments;const std::pair<double,double>*known_moments=nullptr;
     const bool merged=MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_MERGED_MOMENTS"),incremental=MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_INCREMENTAL_MOMENTS");
     if(merged&&incremental)throw std::runtime_error("Choose one source moments algorithm");
     if(n>5&&initial_blocks&&!half_raw_enabled(n)&&(merged||incremental)){
      reused_moments={kv_raw_mean[layer].at(t),kv_raw_m2[layer].at(t)};
      if(merged)reused_moments=source_merge_moments(reused_moments,initial_blocks,early.data()+initial_blocks,historical-initial_blocks);
      else{unsigned count=initial_blocks;for(unsigned block=initial_blocks;block<historical;block++){double delta=early[block]-reused_moments.first;reused_moments.first+=delta/(++count);reused_moments.second+=delta*(early[block]-reused_moments.first);}}
      known_moments=&reused_moments;
      runtime.phases[merged?"source_kv_merged_moment_rows":"source_kv_incremental_moment_rows"]++;
     }
     const bool single_rank=n>5&&prefix_hint&&MILLIE_VERIFY_ENV("MILLIE_Q3_SOURCE_ADMIT_FILTER")&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_SINGLE_ADMIT_RANK");
     if(single_rank)runtime.phases["source_kv_single_rank_rows"]++;
     source_kv_admit(kv_logical[layer],early,at,prefix_hint?kv_raw_top[layer].data()+size_t(t)*512:nullptr,initial_blocks,n>5&&MILLIE_VERIFY_ENV("MILLIE_Q3_SOURCE_ADMIT_FILTER"),n>5&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_ID_RADIX"),known_moments,single_rank);
    }(*source_residents)[t]=resident_bitmap?source_resident_bitmap(kv_logical[layer].order,at/4):kv_logical[layer].order;
    if(verification)verification->kv_routes[layer].at(t+1)=kv_logical[layer];
   }
   size_t snapshot_bytes=0;for(const auto&row:*source_residents)snapshot_bytes+=row.size()*sizeof(uint32_t);
   runtime.phases["source_resident_snapshot_peak_bytes"]=std::max(runtime.phases["source_resident_snapshot_peak_bytes"],double(snapshot_bytes));
   return {};
  }
  const unsigned fresh_blocks=(position+n)/4-initial_blocks;
  const bool npu_fresh=MILLIE_VERIFY_ENV("MILLIE_NPU_CACHED_FRESH_SCORES")&&n>=512&&fresh_blocks&&packed_index_active[layer]&&prefix!="mtp.";
  Vec npu_fresh_scores;
  if(npu_fresh){
   PhaseTimer timer(runtime.phases,"npu_cached_fresh_scores");
   // The newly appended key tail remains host-resident even when the old prefix
   // has moved to canonical GPU storage. Expose only that tail to the tiler.
   struct KeyWindow {const PackedIndexStore&store;size_t first,count;size_t size()const{return count;}uint16_t operator[](size_t i)const{return store[first+i];}};
   KeyWindow window{packed_index_keys[layer],size_t(initial_blocks)*128,size_t(fresh_blocks)*128};
   fresh_score_selector().scores(window,kv_early_queries[layer],fresh_blocks,n,runtime.pool,npu_fresh_scores);
   if(MILLIE_VERIFY_ENV("MILLIE_NPU_CACHED_FRESH_CHECK")){
    double error=0,norm=0;float maximum=0;unsigned samples=0;
    for(unsigned t:std::set<unsigned>{0,n/2,n-1})for(unsigned block=initial_blocks;block<(position+t+1)/4;block++){
     float reference=compute_new(t,block),actual=npu_fresh_scores[size_t(t)*fresh_blocks+block-initial_blocks];if(!std::isfinite(actual))throw std::runtime_error("Nonfinite NPU fresh-tail score");double delta=actual-reference;error+=delta*delta;norm+=double(reference)*reference;maximum=std::max(maximum,float(std::abs(delta)));samples++;
    }
    std::cerr<<"cached-fresh-selector-check "<<J{{"layer",layer},{"rows",n},{"sample_count",samples},{"max_abs_score_error",maximum},{"relative_l2",std::sqrt(error/std::max(norm,1e-30))}}.dump()<<"\n";
    if(norm>0&&std::sqrt(error/norm)>.01)throw std::runtime_error("NPU fresh-tail score check exceeds1%relativeL2");
   }
  }
  bool parallel_fresh=!npu_fresh&&MILLIE_VERIFY_ENV("MILLIE_KV_PARALLEL_FRESH_SCORES")!=nullptr;std::vector<Vec>prepared;
  const bool parallel_moments=parallel_fresh&&n>5&&MILLIE_VERIFY_ENV("MILLIE_KV_PARALLEL_FRESH_MOMENTS");
  std::vector<std::pair<double,double>>prepared_moments;if(parallel_moments)prepared_moments.resize(n);
  if(parallel_fresh){PhaseTimer timer(runtime.phases,"kv_fresh_scores_parallel");prepared.resize(n);runtime.pool.run(n,[&](size_t t){unsigned complete=(position+t+1)/4,historical=(position+t)/4;auto&row=prepared[t];row.resize(complete-initial_blocks);double mean=kv_raw_mean[layer][t],m2=kv_raw_m2[layer][t];unsigned moment_count=initial_blocks;
   for(unsigned block=initial_blocks;block<complete;block++){float value=compute_new(t,block);row[block-initial_blocks]=value;if(parallel_moments&&block<historical){double delta=value-mean;mean+=delta/(++moment_count);m2+=delta*(value-mean);}}
   if(parallel_moments)prepared_moments[t]={mean,m2};});}
  for(unsigned t=0;t<n;t++){
   unsigned at=position+t,count=at+1,historical=at/4,complete=count/4;
   if(count<=2048){for(unsigned j=0;j<count;j++)ids[size_t(t)*2051+j]=j;continue;}
   const float*q=kv_early_queries[layer].data()+size_t(t)*512;
   auto score_new=[&](unsigned block){return npu_fresh?npu_fresh_scores.at(size_t(t)*fresh_blocks+block-initial_blocks):parallel_fresh?prepared[t].at(block-initial_blocks):compute_new(t,block);};
   const bool use_half=half_raw_enabled(n);const auto*half_data=half_raw(layer).data();const auto*float_data=early_raw(layer).data();auto raw=[&](unsigned id)->float{size_t off=size_t(t)*initial_blocks+id;return use_half?float(half_data[off]):float_data[off];};std::vector<float>fresh_scores;std::vector<uint32_t>base(kv_raw_top[layer].begin()+size_t(t)*512,kv_raw_top[layer].begin()+size_t(t+1)*512);
   double mean=parallel_moments?prepared_moments[t].first:kv_raw_mean[layer][t],m2=parallel_moments?prepared_moments[t].second:kv_raw_m2[layer][t];unsigned moment_count=initial_blocks;
   for(unsigned block=initial_blocks;block<historical;block++){float value=score_new(block);fresh_scores.push_back(value);base.push_back(block);if(!parallel_moments){double delta=value-mean;mean+=delta/(++moment_count);m2+=delta*(value-mean);}}
   auto get=[&](unsigned id){return id<initial_blocks?raw(id):fresh_scores[id-initial_blocks];};auto ranked=kv_logical[layer].ranked(base,historical,m2,kv_bias(),get,!(n>5&&MILLIE_VERIFY_ENV("MILLIE_KV_UNORDERED_RANK")));std::vector<uint32_t>order;for(auto pair:ranked)order.push_back(pair.second);float worst_score=ranked.back().first;
   auto fetched=order;std::sort(fetched.begin(),fetched.end());kv_logical[layer].admit(fetched);if(verification)verification->kv_routes[layer].at(t+1)=kv_logical[layer];
   if(n>5&&MILLIE_VERIFY_ENV("MILLIE_KV_UNORDERED_RANK")){
    // admit() already consumed the sorted IDs. Reuse them rather than sorting
    // the same set twice; the newly completed block is greater than every old ID.
    const auto worst_id=order.back();order=std::move(fetched);
    if(complete>historical&&score_new(historical)>worst_score){order.erase(std::lower_bound(order.begin(),order.end(),worst_id));order.push_back(historical);}
   }else{
    if(complete>historical){float fresh=score_new(historical);if(fresh>worst_score)order.back()=historical;}
    std::sort(order.begin(),order.end());
   }
   for(unsigned j=0;j<512;j++)for(unsigned k=0;k<4;k++)ids[size_t(t)*2051+j*4+k]=order[j]*4+k;for(unsigned j=0;j<count%4;j++)ids[size_t(t)*2051+2048+j]=complete*4+j;
  }return ids;
 }
 std::vector<uint32_t>*mtp_reuse_blocks=nullptr;unsigned mtp_reuse_complete=0;
 std::vector<uint32_t>sparse(const Vec&projection,uint32_t layer,const std::string&p,bool append_only=false){uint32_t n=projection.size()/640,total=position+n;
  if(mtp_window()){
   if(total<=2048)return {};std::vector<uint32_t>ids(size_t(n)*2051);
   for(unsigned t=0;t<n;t++){unsigned count=position+t+1;if(count<=2048)continue;unsigned complete=count/4*4,first=complete-2048;for(unsigned j=0;j<2048+count%4;j++)ids[size_t(t)*2051+j]=first+j;}return ids;
  }
  auto&tail=index_tail[layer];auto&keys=index_keys[layer];if(tail.empty())tail.resize(4*128);if(verification){auto&raw=verification->index_raw[layer];raw.resize(size_t(n)*128);for(uint32_t t=0;t<n;t++)std::copy_n(projection.data()+size_t(t)*640+512,128,raw.data()+size_t(t)*128);}const auto&kw=runtime.weight(p+".indexer.k_layernorm.weight");
  for(uint32_t t=0;t<n;t++){uint32_t at=position+t;std::copy_n(projection.data()+size_t(t)*640+512,128,tail.data()+(at%4)*128);if(at%4==3){Vec key(128);float sum=0;for(uint32_t j=0;j<128;j++){float value=0;for(uint32_t tap=0;tap<4;tap++)value+=tail[tap*128+j];key[j]=bf(value*.25f);sum+=key[j]*key[j];}float inv=1/std::sqrt(sum/128+1e-6f);for(uint32_t j=0;j<128;j++)key[j]=bf(key[j]*inv*(kw[j]+1));rope(key,1,128,at-3);if(packed_index_active[layer]){for(float x:key)packed_index_keys[layer].push_back(pack_index_value(x));}else keys.insert(keys.end(),key.begin(),key.end());}}
  if(append_only||total<=2048)return {};
  if(prefix=="mtp."&&mtp_reuse_blocks&&!mtp_reuse_blocks->empty()){if(n!=1||mtp_reuse_blocks->size()!=512)throw std::runtime_error("MTP reused selection extent");auto&blocks=*mtp_reuse_blocks;unsigned complete=total/4,newest=complete-1;if(complete>mtp_reuse_complete&&!std::binary_search(blocks.begin(),blocks.end(),newest)){blocks.front()=newest;std::sort(blocks.begin(),blocks.end());}mtp_reuse_complete=complete;std::vector<uint32_t>ids(2051);for(unsigned j=0;j<512;j++){if(blocks[j]>=complete)throw std::runtime_error("MTP reused future block");for(unsigned k=0;k<4;k++)ids[j*4+k]=blocks[j]*4+k;}for(unsigned j=0;j<total%4;j++)ids[2048+j]=complete*4+j;runtime.phases["mtp_reused_selection"]+=1;return ids;}

  const bool source_mode=MILLIE_VERIFY_ENV("MILLIE_Q3_SOURCE_KV")&&prefix!="mtp.";const bool source_stream=source_mode&&kv_bias()!=0;
  std::vector<std::vector<uint32_t>>source_residents;
  if(source_stream&&total>4096){
   if(!kv_early_ready[layer]||!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_KV_REUSE_EARLY_SELECTION"))throw std::runtime_error("Source KV requires previous-entry lookahead scores");
   biased_early_selection(n,layer,keys,&source_residents);
   if(n>5&&!verification&&!shard.active()&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_RELEASE_EARLY_SCORES")){
    // Admission has consumed the lookahead scores. True-query selection below
    // uses its own scores and the causal residency snapshots, not these arrays.
    // finish_kv_prefetch() already joined this layer before index selection.
    if(kv_pending[layer].valid())throw std::runtime_error("Early-score release before lookahead join");
    if(MILLIE_VERIFY_ENV("MILLIE_KV_SHARED_SCORE_SCRATCH"))for(unsigned other=0;other<48;other++)if(other!=layer&&kv_pending[other].valid())throw std::runtime_error("Shared-score release with another pending writer");
    const size_t bytes=early_raw(layer).capacity()*sizeof(float)+half_raw(layer).capacity()*sizeof(_Float16);
    runtime.phases["source_early_score_released_bytes"]+=double(bytes);
    runtime.phases["source_early_score_peak_release_bytes"]=std::max(runtime.phases["source_early_score_peak_release_bytes"],double(bytes));
    {PhaseTimer timer(runtime.phases,"source_early_score_release");Vec{}.swap(early_raw(layer));std::vector<_Float16>{}.swap(half_raw(layer));}
    ++runtime.phases["source_early_score_release_calls"];
   }
  }
  if(!source_mode&&kv_early_ready[layer]&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_KV_REUSE_EARLY_SELECTION")){
   if(kv_bias())return biased_early_selection(n,layer,keys);
   if(kv_early_ids[layer].size()!=size_t(n)*512||kv_early_queries[layer].size()!=size_t(n)*512)throw std::runtime_error("Early KV selection extent");
   std::vector<uint32_t>ids(size_t(n)*2051);
   for(unsigned t=0;t<n;t++){
    unsigned count=position+t+1,old_blocks=position/4,blocks=count/4;if(count<=2048){for(unsigned j=0;j<count;j++)ids[size_t(t)*2051+j]=j;continue;}
    std::vector<std::pair<float,uint32_t>>candidates;for(unsigned j=0;j<512;j++)candidates.emplace_back(kv_early_scores[layer][size_t(t)*512+j],kv_early_ids[layer][size_t(t)*512+j]);
    const float*q=kv_early_queries[layer].data()+size_t(t)*512;
    for(unsigned block=old_blocks;block<blocks;block++){float score=0;for(unsigned h=0;h<4;h++){float a=0,b=0;for(unsigned j=0;j<64;j++){size_t off=size_t(block)*128+j;float low=packed_index_active[layer]?sparse_key(packed_index_keys[layer][off]):keys[off],high=packed_index_active[layer]?sparse_key(packed_index_keys[layer][off+64]):keys[off+64];a=std::fma(q[h*128+j],low,a);b=std::fma(q[h*128+64+j],high,b);}score+=std::max(a+b,0.f);}candidates.emplace_back(score/std::sqrt(128.f),block);}
    std::partial_sort(candidates.begin(),candidates.begin()+512,candidates.end(),[](auto a,auto b){return a.first==b.first?a.second<b.second:a.first>b.first;});std::vector<uint32_t>chosen;for(unsigned j=0;j<512;j++)chosen.push_back(candidates[j].second);std::sort(chosen.begin(),chosen.end());for(unsigned j=0;j<512;j++)for(unsigned k=0;k<4;k++)ids[size_t(t)*2051+j*4+k]=chosen[j]*4+k;for(unsigned j=0;j<count%4;j++)ids[size_t(t)*2051+2048+j]=blocks*4+j;
   }return ids;
  }
  Vec queries(size_t(n)*512);for(uint32_t t=0;t<n;t++)std::copy_n(projection.data()+size_t(t)*640,512,queries.data()+size_t(t)*512);queries=runtime.norm(queries,p+".indexer.q_layernorm.weight",128);rope(queries,4,128,position);std::vector<uint32_t>ids(size_t(n)*2051);Vec fused_scores;unsigned fused_begin=0,fused_rows=0;
  unsigned gpu_prefill_rows=0;
  if(MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_GPU_SCORES")&&n>5&&prefix!="mtp."&&packed_index_active[layer]&&total/4>=512){
   if(kv_bias()!=0||MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR")||MILLIE_VERIFY_ENV("MILLIE_INDEX_Q8")||MILLIE_VERIFY_ENV("MILLIE_INDEX_DOT8"))throw std::runtime_error("Prefill GPU candidate requires native bias0 and canonical BF16 keys");
   gpu_prefill_rows=MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_GPU_SCORE_ROWS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_GPU_SCORE_ROWS")):128;
   if(!gpu_prefill_rows||gpu_prefill_rows>128)throw std::runtime_error("Prefill GPU score rows must be1..128");
  }
  auto fill_scores=[&](unsigned begin){fused_begin=begin;fused_rows=std::min(gpu_prefill_rows?gpu_prefill_rows:5u,n-begin);Vec part(queries.begin()+size_t(begin)*512,queries.begin()+size_t(begin+fused_rows)*512);
  if(gpu_prefill_rows){
   uint32_t query_low_bits=0;for(float value:part){uint32_t bits;memcpy(&bits,&value,4);query_low_bits|=bits&0xffffu;}if(query_low_bits)throw std::runtime_error("Fast prefill GPU scoring requires canonical BF16 queries");
   PhaseTimer timer(runtime.phases,"gpu_prefill_selector");
   if(!gpu_selector)gpu_selector=std::make_shared<GPUSelectorContext>();if(!gpu_index[layer])gpu_index[layer]=std::make_unique<GPUSelectorKeys>(gpu_selector);
   fused_scores=gpu_index[layer]->scores(packed_index_keys[layer],part,total/4,fused_rows);runtime.phases["gpu_prefill_selector_calls"]++;runtime.phases["gpu_prefill_selector_rows"]+=fused_rows;
   if(begin==0&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_GPU_CHECK")){
    Vec reference;for(unsigned first=0;first<fused_rows;first+=5){unsigned count=std::min(5u,fused_rows-first);Vec q(part.begin()+size_t(first)*512,part.begin()+size_t(first+count)*512);auto v=fused_sparse_scores(runtime.pool,packed_index_keys[layer].host_vector(),q,total/4,count);reference.insert(reference.end(),v.begin(),v.end());}
    if(reference.size()!=fused_scores.size()||memcmp(reference.data(),fused_scores.data(),reference.size()*4))throw std::runtime_error("Prefill GPU first-query scores differ from canonical FMA");runtime.phases["gpu_prefill_exact_checks"]++;
   }
  }else if(MILLIE_VERIFY_ENV("MILLIE_KV_SCORE_RESIDENT_ONLY")&&source_stream&&position>=4096&&n<=5&&packed_index_active[layer]&&!MILLIE_VERIFY_ENV("MILLIE_KV_BF16_DOT")&&(!MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR")||MILLIE_VERIFY_ENV("MILLIE_KV_GPU_RESIDENT_SCORES"))){
   PhaseTimer timer(runtime.phases,"source_kv_resident_scores");const unsigned extent=total/4;std::vector<uint8_t>mark(extent);if(source_residents.size()!=n)throw std::runtime_error("Resident scorer missing causal sets");
   for(unsigned t=begin;t<begin+fused_rows;t++){unsigned historical=(position+t)/4,complete=(position+t+1)/4;for(auto id:source_residents[t]){if(id>=historical||id>=extent)throw std::runtime_error("Resident scorer nonhistorical candidate");mark[id]=1;}if(complete>historical)mark[historical]=1;}
   std::vector<uint32_t>selected;for(unsigned id=0;id<extent;id++)if(mark[id])selected.push_back(id);if(selected.size()<512)throw std::runtime_error("Resident scorer candidate count");
   Vec compact;
   if(MILLIE_VERIFY_ENV("MILLIE_GPU_SELECTOR")&&MILLIE_VERIFY_ENV("MILLIE_KV_GPU_RESIDENT_SCORES")){
    if(!gpu_selector)gpu_selector=std::make_shared<GPUSelectorContext>();
    if(!gpu_index[layer])gpu_index[layer]=std::make_unique<GPUSelectorKeys>(gpu_selector);
    auto& index=*gpu_index[layer];
    compact=index.scores(packed_index_keys[layer],part,extent,fused_rows,&selected);
    if(MILLIE_VERIFY_ENV("MILLIE_KV_GPU_RESIDENT_VERIFY")){
     const auto full=index.scores(packed_index_keys[layer],part,extent,fused_rows);
     for(unsigned t=0;t<fused_rows;t++)for(size_t i=0;i<selected.size();i++){
      float expected=full[size_t(t)*extent+selected[i]];
      float actual=compact[size_t(t)*selected.size()+i];
      if(memcmp(&expected,&actual,sizeof(float)))throw std::runtime_error("GPU resident score differs from full GPU score");
     }
     runtime.phases["source_kv_gpu_resident_verified_scores"]+=compact.size();
    }
    runtime.phases["source_kv_gpu_resident_direct_calls"]++;
   }else if(packed_index_keys[layer].base){
    if(!MILLIE_VERIFY_ENV("MILLIE_KV_GPU_RESIDENT_SCORES")||!gpu_index[layer])throw std::runtime_error("Resident scorer requires canonical GPU keys");
    GPUSelectorMapped mapped(*gpu_index[layer],packed_index_keys[layer],extent);
    compact=compact_resident_sparse_scores(runtime.pool,mapped,part,selected,fused_rows);mapped.close();
    runtime.phases["source_kv_gpu_resident_calls"]++;
   }else compact=resident_sparse_scores(runtime.pool,packed_index_keys[layer].host_vector(),part,selected,fused_rows);
   fused_scores.assign(size_t(fused_rows)*extent,0.f);for(unsigned t=0;t<fused_rows;t++)for(size_t i=0;i<selected.size();i++)fused_scores[size_t(t)*extent+selected[i]]=compact[size_t(t)*selected.size()+i];runtime.phases["source_kv_actual_scored_blocks"]+=selected.size()*fused_rows;runtime.phases["source_kv_actual_full_blocks"]+=extent*fused_rows;
  }else fused_scores=selector_scores(layer,part,total/4,fused_rows,runtime.pool,n>5);};
  // Fresh large blocks have no old-KV prefetch, so their true-query selector
  // otherwise falls through to five-row CPU batches. Keep the experimental
  // NPU path fresh-only: the needed score matrix is at most48MiB for8192 rows,
  // and there can be no dropped canonical host-key prefix at position zero.
  const bool fresh_npu=MILLIE_VERIFY_ENV("MILLIE_NPU_FRESH_SELECTOR")&&position==0&&n>=512&&prefix!="mtp.";
  if(fresh_npu){
   PhaseTimer timer(runtime.phases,"npu_fresh_selector");
   auto&selector=fresh_score_selector();
   // The first2048 tokens attend densely and need no sparse-selection scores.
   fused_begin=2048;fused_rows=n-fused_begin;
   Vec sparse_queries(queries.begin()+size_t(fused_begin)*512,queries.end());
   if(packed_index_active[layer])selector.scores(packed_index_keys[layer],sparse_queries,total/4,fused_rows,runtime.pool,fused_scores);
   else selector.scores(keys,sparse_queries,total/4,fused_rows,runtime.pool,fused_scores);
   if(MILLIE_VERIFY_ENV("MILLIE_NPU_FRESH_SELECTOR_CHECK")){
    // Up to three real causal rows give a cheap arithmetic/selection check.
    // Different accumulation order can alter logits; do not assert bit parity.
    J checks=J::array();
    for(unsigned t:std::set<unsigned>{2048u,n/2,n-1})if(t>=fused_begin&&t<n){
     unsigned complete=(t+1)/4;if(complete<512)continue;
     Vec one(queries.begin()+size_t(t)*512,queries.begin()+size_t(t+1)*512);
     Vec reference=packed_index_active[layer]?fused_sparse_scores(runtime.pool,packed_index_keys[layer].host_vector(),one,total/4,1):fused_sparse_scores(runtime.pool,keys,one,total/4,1);
     const float*actual=fused_scores.data()+size_t(t-fused_begin)*(total/4);float maximum=0;double sum=0;
     for(unsigned j=0;j<complete;j++){if(!std::isfinite(actual[j]))throw std::runtime_error("Nonfinite fresh NPU selector score");float error=std::abs(actual[j]-reference[j]);maximum=std::max(maximum,error);sum+=error;}
     auto expected_ids=sparse_top512(reference.data(),complete),actual_ids=sparse_top512(actual,complete);std::sort(expected_ids.begin(),expected_ids.end());unsigned overlap=0;for(auto id:actual_ids)overlap+=std::binary_search(expected_ids.begin(),expected_ids.end(),id);
     checks.push_back({{"row",t},{"causal_blocks",complete},{"top512_overlap",overlap},{"max_abs_score_error",maximum},{"mean_abs_score_error",sum/complete}});
    }
    std::cerr<<"fresh-selector-check "<<J{{"layer",layer},{"rows",n},{"checks",checks}}.dump()<<"\n";
   }
  }else if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_SPARSE_SCORES"))fill_scores(0);
  if(packed_index_active[layer]&&fused_scores.empty())throw std::runtime_error("Packed index requires fused selector");
  auto score_query=[&](size_t t){uint32_t count=position+t+1;if(count<=2048)return;uint32_t blocks=count/4;std::vector<float>scores(blocks);std::vector<uint32_t>order(blocks);std::iota(order.begin(),order.end(),0);
#if defined(__aarch64__)
   bool vector_scores=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_VECTOR_SPARSE_SCORES")!=nullptr;float32x4_t query_lanes[128];
   if(vector_scores)for(unsigned j=0;j<128;j++){float lanes[4];for(unsigned h=0;h<4;h++)lanes[h]=queries[t*512+h*128+j];query_lanes[j]=vld1q_f32(lanes);}
#endif
   uint32_t block_begin=0;if(!fused_scores.empty()){if(t>=fused_begin+fused_rows)fill_scores(t);std::copy_n(fused_scores.data()+size_t(t-fused_begin)*(total/4),blocks,scores.data());block_begin=blocks;}
#if defined(__aarch64__)
   if(block_begin==0&&vector_scores&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PARALLEL_SPARSE_SCORES")){
    runtime.pool.run((blocks+3)/4,[&](size_t group){
     unsigned first=group*4,number=std::min(4u,blocks-first);float32x4_t a[4],b[4];
     for(unsigned i=0;i<number;i++){a[i]=vdupq_n_f32(0);b[i]=vdupq_n_f32(0);}
     for(unsigned j=0;j<64;j++)for(unsigned i=0;i<number;i++){
      const float*key=keys.data()+size_t(first+i)*128;a[i]=vfmaq_n_f32(a[i],query_lanes[j],key[j]);b[i]=vfmaq_n_f32(b[i],query_lanes[64+j],key[64+j]);
     }
     for(unsigned i=0;i<number;i++){float heads[4],score=0;vst1q_f32(heads,vaddq_f32(a[i],b[i]));for(float head:heads)score+=std::max(head,0.f);scores[first+i]=score/std::sqrt(128.f);}
    });block_begin=blocks;
   }
#endif

#if defined(__aarch64__)
   if(vector_scores&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_SPARSE_BLOCK_GROUP4")){
    for(;block_begin+4<=blocks;block_begin+=4){float32x4_t a[4],b[4];for(unsigned i=0;i<4;i++){a[i]=vdupq_n_f32(0);b[i]=vdupq_n_f32(0);}
     for(unsigned j=0;j<64;j++){
#pragma unroll
      for(unsigned i=0;i<4;i++){const float*key=keys.data()+size_t(block_begin+i)*128;a[i]=vfmaq_n_f32(a[i],query_lanes[j],key[j]);b[i]=vfmaq_n_f32(b[i],query_lanes[64+j],key[64+j]);}
     }
     for(unsigned i=0;i<4;i++){float heads[4],score=0;vst1q_f32(heads,vaddq_f32(a[i],b[i]));for(float head:heads)score+=std::max(head,0.f);scores[block_begin+i]=score/std::sqrt(128.f);}
    }
   }
#endif
   for(uint32_t block=block_begin;block<blocks;block++){float score=0;
#if defined(__aarch64__)
    if(vector_scores){auto a=vdupq_n_f32(0),b=vdupq_n_f32(0);const float*key=keys.data()+size_t(block)*128;
     for(unsigned j=0;j<64;j++){a=vfmaq_n_f32(a,query_lanes[j],key[j]);b=vfmaq_n_f32(b,query_lanes[64+j],key[64+j]);}
     float heads[4];vst1q_f32(heads,vaddq_f32(a,b));for(float head:heads)score+=std::max(head,0.f);
    }else
#endif
    {for(uint32_t h=0;h<4;h++){float a=0,b=0;for(uint32_t j=0;j<64;j++){a=std::fma(queries[t*512+h*128+j],keys[size_t(block)*128+j],a);b=std::fma(queries[t*512+h*128+64+j],keys[size_t(block)*128+64+j],b);}score+=std::max(a+b,0.f);}}scores[block]=score/std::sqrt(128.f);}if(source_stream){
    if(count>4096&&source_residents.size()!=n)throw std::runtime_error("Source KV causal residency snapshots missing");
    static const std::vector<uint32_t>empty;std::vector<uint32_t>decoded;
    const bool resident_bitmap=n>5&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_RESIDENT_BITMAP");
    if(count>4096&&resident_bitmap)decoded=source_resident_bitmap_ids(source_residents[t],(position+t)/4);
    const auto&resident=count>4096?(resident_bitmap?decoded:source_residents[t]):empty;
    order=source_kv_active(resident,scores,position+t,n>5&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_ID_RADIX"));
   }else if(MILLIE_VERIFY_ENV("MILLIE_KV_FAST_TOP"))order=sparse_top512(scores.data(),blocks,!(n>=512&&MILLIE_VERIFY_ENV("MILLIE_KV_RAW_TOP_UNORDERED")));else{std::partial_sort(order.begin(),order.begin()+512,order.end(),[&](auto a,auto b){return scores[a]==scores[b]?a<b:scores[a]>scores[b];});order.resize(512);}if(!(source_mode&&n>5&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_ID_RADIX")))std::sort(order.begin(),order.end());for(uint32_t block=0;block<512;block++)for(uint32_t j=0;j<4;j++)ids[t*2051+block*4+j]=order[block]*4+j;for(uint32_t j=0;j<count%4;j++)ids[t*2051+2048+j]=count/4*4+j;};if(fresh_npu){PhaseTimer timer(runtime.phases,"npu_fresh_top512");runtime.pool.run(n,score_query,true);}else if(gpu_prefill_rows&&MILLIE_VERIFY_ENV("MILLIE_Q3_PREFILL_GPU_PARALLEL_TOP")){for(unsigned begin=0;begin<n;){if(begin>=fused_begin+fused_rows)fill_scores(begin);if(begin!=fused_begin)throw std::runtime_error("Prefill GPU selection batch boundary");unsigned count=fused_rows;{PhaseTimer timer(runtime.phases,"gpu_prefill_top512");runtime.pool.run(count,[&](size_t local){score_query(begin+local);},true);}begin+=count;}}else if(n<=5&&!fused_scores.empty()&&MILLIE_VERIFY_ENV("MILLIE_KV_PARALLEL_TOP"))runtime.pool.run(n,score_query,true);else if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PARALLEL_SPARSE_SCORES")||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_SPARSE_SCORES")){for(size_t t=0;t<n;t++)score_query(t);}else runtime.pool.run(n,score_query);if(prefix=="mtp."&&mtp_reuse_blocks){if(n!=1)throw std::runtime_error("MTP initial selection extent");mtp_reuse_complete=total/4;mtp_reuse_blocks->resize(512);for(unsigned j=0;j<512;j++)(*mtp_reuse_blocks)[j]=ids[j*4]/4;}return ids;
 }
 // Append MTP cache without computing queries, selection, attention or output projection.
 void append_attention_cache(const Vec&x,uint32_t layer){
  if(verification||shard.active())throw std::runtime_error("Cache-only attention requires standalone draft state");
  auto p=prefix+"layers."+std::to_string(layer)+".self_attn";
  uint32_t n=x.size()/2560,total=position+n;
  auto k=runtime.norm(linear(x,p+".k_proj"),p+".k_norm.weight",256),v=linear(x,p+".v_proj");
  const bool agent_capture=bool(agent_mtp_canonical_sink)&&prefix=="mtp.";Vec agent_keys;if(agent_capture){if(!disk_kv[layer]||mtp_window())throw std::runtime_error("Unsupported MTP canonical capture");agent_keys=k;}
  rope(k,2,256,position);rotate(k,256);rotate(v,64);finish_kv_prefetch(layer);
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CAPTURE_Q8_STATE")){capture_kv(layer,0,k);capture_kv(layer,1,v);}
  if(!disk_kv[layer]){quantize_cache(k);quantize_cache(v);}
  auto&ks=key_state[layer];auto&vs=value_state[layer];if(disk_kv[layer])disk_kv[layer]->append_raw(k,v);else{ks.insert(ks.end(),k.begin(),k.end());vs.insert(vs.end(),v.begin(),v.end());}
  if(disk_kv[layer]?disk_kv[layer]->size()!=total:(ks.size()!=size_t(total)*512||vs.size()!=ks.size()))throw std::runtime_error("Cache-only KV extent");
  if(!mtp_window()){auto projection=linear(x,p+".indexer.index_qk_proj");if(agent_capture){std::vector<uint8_t>encoded;disk_kv[layer]->read_encoded(position,n,encoded);Vec raw(size_t(n)*128);for(unsigned t=0;t<n;t++)std::copy_n(projection.data()+size_t(t)*640+512,128,raw.data()+size_t(t)*128);agent_mtp_canonical_sink(layer,position,n,agent_keys,encoded,raw);}sparse(projection,layer,p,true);}
 }
 Vec attention(const Vec&x,uint32_t layer,std::vector<Vec>projected={}){PhaseTimer timer(runtime.phases,"attention_inclusive");auto p=prefix+"layers."+std::to_string(layer)+".self_attn";uint32_t n=x.size()/2560,total=position+n;const bool release_early=n>=512&&!verification&&!shard.active()&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_EARLY_RELEASE");if(!projected.empty()&&projected.size()!=4)throw std::runtime_error("HC attention projection count");Vec q,gate,qg;const bool direct_split=n>=512&&projected.empty()&&!verification&&!shard.active()&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_SPLIT_QG")&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NPU_DENSE_ROUND");if(direct_split)q=runtime.linear(x,p+".q_proj.weight",true,256,&gate);else{qg=projected.empty()?linear(x,p+".q_proj"):std::move(projected[0]);q.resize(size_t(n)*6144);gate.resize(q.size());for(uint32_t t=0;t<n;t++)for(uint32_t h=0;h<24;h++){std::copy_n(qg.data()+(size_t(t)*24+h)*512,256,q.data()+(size_t(t)*24+h)*256);std::copy_n(qg.data()+(size_t(t)*24+h)*512+256,256,gate.data()+(size_t(t)*24+h)*256);}}if(release_early)Vec{}.swap(qg);if(release_early&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_INPLACE_QNORM"))runtime.norm(q,p+".q_norm.weight",256,true,q.data());else q=runtime.norm(q,p+".q_norm.weight",256);auto k=runtime.norm(projected.empty()?linear(x,p+".k_proj"):std::move(projected[1]),p+".k_norm.weight",256),v=projected.empty()?linear(x,p+".v_proj"):std::move(projected[2]);auto&agent_sink=prefix=="mtp."?agent_mtp_canonical_sink:agent_canonical_sink;const bool agent_capture=bool(agent_sink)&&(prefix=="model.language_model."||prefix=="mtp.");Vec agent_keys;if(agent_capture){if(shard.active()||!disk_kv[layer])throw std::runtime_error("Unsupported canonical capture mode");agent_keys=k;}rope(q,24,256,position);rope(k,2,256,position);rotate(q,256);if(runtime.reference_attention_bf16&1)copy_bf16_rounded(q.data(),q.data(),q.size());rotate(k,256);rotate(v,64);finish_kv_prefetch(layer);
  Vec projection=projected.empty()?Vec{}:std::move(projected[3]);if(projection.empty()&&shard.receiving()&&MILLIE_VERIFY_ENV("MILLIE_SHARD_PREPARE_AHEAD"))projection=linear(x,p+".indexer.index_qk_proj");
  if(shard.sending())for(unsigned which=0;which<2;which++){auto packed=millie_shard::pack_kv(which?v:k);shard.publish(layer,which?millie_shard::Exchange::Value:millie_shard::Exchange::Key,packed.data(),packed.size());}
  if(shard.receiving())for(unsigned which=0;which<2;which++){std::vector<uint8_t>packed(size_t(position)*544);shard.receive(layer,which?millie_shard::Exchange::Value:millie_shard::Exchange::Key,packed.data(),packed.size());(which?value_state[layer]:key_state[layer])=millie_shard::unpack_kv(packed);}
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CAPTURE_Q8_STATE")){capture_kv(layer,0,k);capture_kv(layer,1,v);}if(!disk_kv[layer]){quantize_cache(k);quantize_cache(v);}auto&ks=key_state[layer];auto&vs=value_state[layer];if(disk_kv[layer])disk_kv[layer]->append_raw(k,v);else{ks.insert(ks.end(),k.begin(),k.end());vs.insert(vs.end(),v.begin(),v.end());}if(disk_kv[layer]?disk_kv[layer]->size()!=total:ks.size()!=size_t(total)*512)throw std::runtime_error("Native KV state extent mismatch");if(release_early){Vec{}.swap(k);Vec{}.swap(v);}bool resident_kv=(n<=5||bool(disk_kv[layer]))&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RESIDENT_KV")&&!shard.receiving()&&!shard.sending();if(disk_kv[layer]&&!resident_kv)throw std::runtime_error("Disk KV currently requires width1..5 resident attention");Vec keys,values;if(!resident_kv){keys.resize(ks.size());values.resize(vs.size());runtime.pool.run(total,[&](size_t t){for(uint32_t h=0;h<2;h++)for(uint32_t j=0;j<256;j++){keys[(size_t(h)*total+t)*256+j]=ks[t*512+h*256+j];values[(size_t(h)*total+t)*256+j]=vs[t*512+h*256+j];}});}if(projection.empty())projection=mtp_window()?Vec(size_t(n)*640):linear(x,p+".indexer.index_qk_proj");if(shard.receiving()){shard.receive(layer,millie_shard::Exchange::IndexTail,index_tail[layer],512);shard.receive(layer,millie_shard::Exchange::IndexKeys,index_keys[layer],size_t(position/4)*128);}
  if(agent_capture){
   std::vector<uint8_t>encoded;disk_kv[layer]->read_encoded(position,n,encoded);
   Vec raw(size_t(n)*128);for(unsigned t=0;t<n;t++)std::copy_n(projection.data()+size_t(t)*640+512,128,raw.data()+size_t(t)*128);
   agent_sink(layer,position,n,agent_keys,encoded,raw);
  }
  auto ids=sparse(projection,layer,p);if(release_early)Vec{}.swap(projection);
  if(shard.sending()){shard.publish(layer,millie_shard::Exchange::IndexTail,index_tail[layer]);shard.publish(layer,millie_shard::Exchange::IndexKeys,index_keys[layer]);}const bool npu_out_rotate=resident_kv&&verification&&n==4&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_ATTENTION_OUT_HADAMARD");Vec out(q.size());if(resident_kv){unsigned group=5;ResidentAttention*active_attention=nullptr;const bool adaptive_attention_capacity=MILLIE_VERIFY_ENV("MILLIE_KV_PREFILL_ATTENTION_DYNAMIC_CAPACITY")&&n>5&&disk_kv[layer]&&MILLIE_VERIFY_ENV("MILLIE_KV_ATTENTION_BATCH");if(n>5&&disk_kv[layer]&&MILLIE_VERIFY_ENV("MILLIE_KV_ATTENTION_BATCH")){group=std::stoul(MILLIE_VERIFY_ENV("MILLIE_KV_ATTENTION_BATCH"));if(group!=5&&group!=8&&group!=16&&group!=32&&group!=64&&group!=128)throw std::runtime_error("Prefill attention batch5/8/16/32/64/128");if(MILLIE_VERIFY_ENV("MILLIE_KV_COMPACT_SHORT_PREFILL_ATTENTION")&&n<group){for(unsigned candidate:{8u,16u,32u,64u,128u})if(candidate>=n){group=std::min(group,candidate);break;}}if(shared_prefill_attention&&shared_prefill_attention->maximum_query_rows()!=group)shared_prefill_attention.reset();if(!adaptive_attention_capacity&&!shared_prefill_attention)shared_prefill_attention=std::make_unique<ResidentAttention>(runtime.ops.backend,group);active_attention=shared_prefill_attention.get();}else if(n<=5&&disk_kv[layer]&&prefix=="model.language_model."&&MILLIE_VERIFY_ENV("MILLIE_KV_SHARED_DECODE_ATTENTION")){if(!shared_decode_attention)shared_decode_attention=std::make_unique<ResidentAttention>(runtime.ops.backend,5,true);active_attention=shared_decode_attention.get();}else{if(!resident_attention[layer])resident_attention[layer]=std::make_unique<ResidentAttention>(runtime.ops.backend);active_attention=resident_attention[layer].get();}if(disk_kv[layer]){for(unsigned first=0;first<n;first+=group){unsigned count=std::min(group,n-first);Vec partq(q.begin()+size_t(first)*6144,q.begin()+size_t(first+count)*6144),partout;std::vector<uint32_t>partids;if(!ids.empty())partids.assign(ids.begin()+size_t(first)*2051,ids.begin()+size_t(first+count)*2051);auto rows=ResidentAttention::selected_union(partids,position+first,count);
     if(adaptive_attention_capacity){
      if(!shared_prefill_attention||shared_prefill_attention->maximum_key_rows()<rows.size()){
       // This is scratch only: every batch supplies its complete selected rows.
       // Release before growing to avoid holding two key/value arenas at once.
       shared_prefill_attention.reset();size_t capacity=rows.size()<=4096?4096:((rows.size()+8191)/8192)*8192;
       ++last_prefill_attention_growths;
       capacity=std::min(capacity,size_t((group*2051+63)/64)*64);
       shared_prefill_attention=std::make_unique<ResidentAttention>(runtime.ops.backend,group,true,capacity);
      }
      active_attention=shared_prefill_attention.get();
     }
     if(n>5){last_prefill_attention_capacity=std::max(last_prefill_attention_capacity,active_attention->maximum_key_rows());last_prefill_attention_rows=std::max(last_prefill_attention_rows,rows.size());}
     std::vector<_Float16>packed;std::vector<const _Float16*>views;bool direct=MILLIE_VERIFY_ENV("MILLIE_KV_DIRECT_STAGING");{PhaseTimer timer(runtime.phases,"disk_kv_gather");if(direct)gather_kv_views(layer,rows,packed,views,(n>5||(n<=4&&MILLIE_VERIFY_ENV("MILLIE_KV_PARTIAL_BORROW_ROWS"))||(n==4&&verification&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_B4_KV_BORROW")))&&n<=disk_kv[layer]->physical_cache_capacity());else gather_kv(layer,rows,packed);}active_attention->run_rows(runtime,partq,{},{},partids,position+first,count,partout,rows,direct?nullptr:&packed,direct?&views:nullptr,npu_out_rotate);if(!kv_partial_missed_ids[layer].empty()){disk_kv[layer]->commit_borrowed_misses(kv_partial_missed_ids[layer],packed);kv_partial_missed_ids[layer].clear();}std::copy(partout.begin(),partout.end(),out.begin()+size_t(first)*6144);}}else active_attention->run(runtime,q,ks,vs,ids,position,n,out,npu_out_rotate);}else{MillieHexagonAttentionRequest request{n,position,total,q.data(),keys.data(),values.data(),ids.empty()?nullptr:ids.data(),out.data()};runtime.ops.run(request);}if(release_early){Vec{}.swap(q);Vec{}.swap(keys);Vec{}.swap(values);std::vector<uint32_t>{}.swap(ids);}if(n>=16&&MILLIE_VERIFY_ENV("MILLIE_KV_ALIGN_PHYSICAL_CACHE"))align_physical_kv_cache(layer);prefetch_ids(layer).clear();prefetch_data(layer).clear();full_prefetch_rows[layer]=0;kv_early_ready[layer]=false;early_raw(layer).clear();half_raw(layer).clear();if(n>5)trim_completed_kv_aux(layer);if(npu_out_rotate)++npu_attention_out_rotates;else{if(runtime.reference_attention_bf16&4)copy_bf16_rounded(out.data(),out.data(),out.size());rotate(out,64);if(runtime.reference_attention_bf16&4)copy_bf16_rounded(out.data(),out.data(),out.size());}{PhaseTimer timer(runtime.phases,"attention_gate_cpu");runtime.pointwise(out.size(),[&](size_t begin,size_t end){for(size_t j=begin;j<end;j++)out[j]=(runtime.reference_attention_bf16&8)?reference_attention_gate_store(out[j],bf_sigmoid(gate[j])):bf(out[j]*bf(bf_sigmoid(gate[j])));});}if(release_early)Vec{}.swap(gate);return linear(out,p+".o_proj");}
 std::vector<uint64_t>integers(const std::string&suffix){for(auto&item:runtime.manifest.at("tensors").items())if(item.key().size()>=suffix.size()&&item.key().compare(item.key().size()-suffix.size(),suffix.size(),suffix)==0){auto bytes=runtime.read(item.key());std::vector<uint64_t>out(bytes.size()/8);memcpy(out.data(),bytes.data(),bytes.size());return out;}throw std::runtime_error("Missing PLE metadata: "+suffix);}
 struct PLEMetadata {
  std::vector<uint64_t> mult,sizes,offsets;
  std::vector<std::pair<uint64_t,std::string>> shards;
 };
 std::unique_ptr<PLEMetadata> ple_metadata;
 std::unique_ptr<millie_vk::PrefetchWorker> ple_worker;
 std::future<void> ple_ready;
 Vec prefetched_ple;
 double ple_read_seconds=0;
 std::vector<std::pair<std::string,uint64_t>> ple_requests(const std::vector<uint32_t>&tokens) {
  if(!ple_metadata) {
   auto metadata=std::make_unique<PLEMetadata>();
   metadata->mult=integers("layer_multipliers");
   metadata->sizes=integers("ngram_heads_vocab_sizes");
   metadata->offsets=integers("ngram_heads_offsets");
   for(auto&item:runtime.manifest.at("tensors").items())
    if(item.value().contains("ngram_global_row_start"))
     metadata->shards.emplace_back(item.value().at("ngram_global_row_start").get<uint64_t>(),item.key());
   std::sort(metadata->shards.begin(),metadata->shards.end());
   if(metadata->mult.size()<3||metadata->sizes.size()<16||metadata->offsets.size()<16||metadata->shards.empty())throw std::runtime_error("PLE metadata extent");
   ple_metadata=std::move(metadata);
  }
  const auto&mult=ple_metadata->mult;const auto&sizes=ple_metadata->sizes;const auto&offsets=ple_metadata->offsets;const auto&shards=ple_metadata->shards;
  uint32_t n=tokens.size();std::vector<std::pair<std::string,uint64_t>>row_requests;
  for(uint32_t t=0;t<n;t++){size_t at=history.size();history.push_back(tokens[t]);uint64_t ts[3]={tokens[t],248044,248044};for(unsigned j=1;j<=2;j++)if(at>=j&&std::find(history.begin()+at-j,history.end()-1,248044)==history.end()-1)ts[j]=history[at-j];for(unsigned order=2;order<=3;order++){uint64_t hash=ts[0]*mult[0];for(unsigned j=1;j<order;j++)hash^=ts[j]*mult[j];for(unsigned h=(order-2)*8;h<(order-1)*8;h++){uint64_t id=hash%sizes[h]+offsets[h];auto it=std::upper_bound(shards.begin(),shards.end(),std::make_pair(id,std::string(1,char(127))));if(it==shards.begin())throw std::runtime_error("PLE shard missing");--it;row_requests.emplace_back(it->second,id-it->first);}}}
  return row_requests;
 }
 void start_ple_prefetch(const std::vector<uint32_t>&tokens) {
  if(ple_ready.valid())throw std::runtime_error("Unconsumed PLE prefetch");
  auto requests=ple_requests(tokens);
  struct PackedRow {uint32_t first;bool ternary;uint64_t offset;std::vector<uint8_t>bytes;};
  std::vector<PackedRow> rows;rows.reserve(requests.size());
  for(auto&request:requests) {
   const auto&t=runtime.manifest.at("tensors").at(request.first);
   uint32_t width=t.at("logical_shape").at(1);
   if(width!=160||request.second>=t.at("logical_shape").at(0).get<uint64_t>())throw std::runtime_error("PLE prefetch row extent");
   uint64_t flat=request.second*width,sw=t.at("super_weights"),sb=t.at("super_bytes"),first=flat/sw,last=(flat+width+sw-1)/sw;
   rows.push_back({uint32_t(flat-first*sw),t.at("kind")=="ternary",t.at("offset").get<uint64_t>()+first*sb,std::vector<uint8_t>((last-first)*sb)});
   runtime.read_bytes+=rows.back().bytes.size();
  }
  if(rows.size()!=tokens.size()*16)throw std::runtime_error("PLE prefetch row count");
  prefetched_ple.resize(tokens.size()*2560);
  if(!ple_worker)ple_worker=std::make_unique<millie_vk::PrefetchWorker>();
  ple_ready=ple_worker->submit([this,rows=std::move(rows)]() mutable {
   auto started=Clock::now();std::vector<millie_vk::DiskWeights::Range> ranges;ranges.reserve(rows.size());
   for(auto&row:rows)ranges.push_back({row.offset,row.bytes.data(),row.bytes.size()});
   runtime.disk.read_many(ranges);
   // This worker owns its buffers and does not access the shared CPU pool or phase map.
   for(size_t i=0;i<rows.size();++i)for(uint32_t j=0;j<160;++j)
    prefetched_ple[i*160+j]=bf(unpack(rows[i].bytes.data(),rows[i].first+j,rows[i].ternary));
   ple_read_seconds=seconds(started);
  });
 }
 Vec ple(const Vec&x,const std::vector<uint32_t>&tokens){PhaseTimer timer(runtime.phases,"ple_inclusive");uint32_t n=tokens.size();Vec embedding;
  if(ple_ready.valid()) {
   auto started=Clock::now();ple_ready.get();runtime.phases["ple_prefetch_wait"]+=seconds(started);runtime.phases["ple_prefetch_load"]+=ple_read_seconds;
   embedding=std::move(prefetched_ple);if(embedding.size()!=size_t(n)*2560)throw std::runtime_error("Prefetched PLE extent");
  } else {
   auto rows=runtime.rows(ple_requests(tokens));embedding.resize(size_t(n)*2560);
   if(rows.size()!=size_t(n)*16)throw std::runtime_error("PLE row count");
   for(size_t j=0;j<rows.size();j++){if(rows[j].size()!=160)throw std::runtime_error("PLE embedding width");std::copy(rows[j].begin(),rows[j].end(),embedding.begin()+j*160);}
  }
  auto p=prefix+"layers.1.ple";auto key=runtime.norm(linear(embedding,p+".key_proj"),p+".norm_key.weight",2560),query=runtime.norm(x,p+".norm_query.weight",2560),value=linear(embedding,p+".value_proj");Vec gv(x.size());runtime.pool.run(size_t(n)*4,[&](size_t row){float sum=0;for(uint32_t j=0;j<2560;j++)sum+=bf(key[row*2560+j]*query[row*2560+j]);sum=bf(sum/std::sqrt(2560.f));float gate=bf(std::sqrt(std::max(std::abs(sum),1e-6f))*(sum>0?1.f:sum<0?-1.f:0.f));gate=bf(bf_sigmoid(gate));for(uint32_t j=0;j<2560;j++)gv[row*2560+j]=bf(gate*value[(row/4)*2560+j]);});auto cv=runtime.norm(gv,p+".norm_conv.weight",2560);if(shard.sending()){Vec tail(cv.end()-9*10240,cv.end());shard.publish(1,millie_shard::Exchange::Ple,tail);}
  if(shard.receiving())shard.receive(1,millie_shard::Exchange::Ple,ple_state,9*10240);
  if(ple_state.empty())ple_state.resize(9*10240);Vec sequence=ple_state;sequence.insert(sequence.end(),cv.begin(),cv.end());const auto&w=runtime.weight(p+".conv1d.weight");Vec out(x.size());runtime.pool.run(n,[&](size_t t){for(uint32_t j=0;j<10240;j++){float sum=0;for(uint32_t tap=0;tap<4;tap++)sum+=bf(sequence[(t+tap*3)*10240+j]*w[j*4+tap]);sum=bf(sum);size_t at=t*10240+j;out[at]=bf(bf(x[at]+gv[at])+bf(sum*bf(bf_sigmoid(sum))));}});ple_state.assign(sequence.end()-9*10240,sequence.end());if(verification)verification->ple_sequence=std::move(sequence);return out;
 }
 unsigned previous_run_tokens=0;
 void sync_recurrent_state(){for(unsigned layer=0;layer<48;layer++)if(resident_recurrent[layer]){if(recurrent_state[layer].empty())recurrent_state[layer].resize(48*128*128);resident_recurrent[layer]->sync_state(recurrent_state[layer].data());}}
 void reset(){if(runtime.q3_read_ahead)runtime.q3_read_ahead->clear();for(auto&saved:prepared_admission)saved.reset();previous_run_tokens=0;for(unsigned l=0;l<48;l++)finish_kv_prefetch(l);full_prefetch_rows.fill(0);last_full_kv_prefetch_rows.fill(0);if(ple_ready.valid())ple_ready.get();prefetched_ple.clear();if(resident_ready.valid())resident_ready.get();prefill_up_layer=48;std::vector<uint8_t>().swap(prefill_up_storage);verification.reset();if(!resident_slabs.empty()){if(resident_ready.valid())resident_ready.get();runtime.clear_resident_graphs();for(auto&ctx:resident_contexts)ctx.reset();resident_slabs.clear();for(auto&ids:device_resident_ids)ids.clear();}for(auto&attention:resident_attention)attention.reset();shared_prefill_attention.reset();shared_decode_attention.reset();for(auto&recurrent:resident_recurrent)recurrent.reset();recurrent_arena.reset();for(auto&uses:stable_expert_actual_use)uses.fill(0);position=0;history.clear();ple_state.clear();for(uint32_t layer=0;layer<48;layer++){extra_cache_ids[layer].clear();gpu_index[layer].reset();kv_partial_missed_ids[layer].clear();kv_logical[layer].order.clear();prefetch_ids(layer).clear();prefetch_data(layer).clear();kv_early_ready[layer]=false;early_raw(layer).clear();half_raw(layer).clear();disk_kv[layer].reset();packed_index_keys[layer].clear();packed_index_active[layer]=false;checkpoint_kv[layer][0].clear();checkpoint_kv[layer][1].clear();conv_state[layer].clear();recurrent_state[layer].clear();key_state[layer].clear();value_state[layer].clear();index_tail[layer].clear();index_keys[layer].clear();caches[layer].reset(runtime.manifest.at("seeds").at(layer).get<std::vector<uint32_t>>(),hot);if(!resident_weights[layer].empty())retain_residents(layer);}}
 Vec run(const std::vector<uint32_t>&tokens,uint32_t layers=48,bool hidden_only=false){
  if(!layers||layers>48)throw std::runtime_error("Model layer extent");runtime.q3_matrix_pipeline_last_layer=layers-1;
  if(MILLIE_VERIFY_ENV("MILLIE_Q3_DEVICE_CACHE")){
   if(tokens.size()>4&&!MILLIE_VERIFY_ENV("MILLIE_Q3_NATIVE_PREFILL")){runtime.q3_device_clear();q3_cpu_cache_released=false;}
   else if(!q3_cpu_cache_released){for(auto&weights:resident_weights)weights.clear();q3_cpu_cache_released=true;}
  }
  if(verification&&(tokens.size()!=verification->tokens||position!=verification->position||layers!=48))throw std::runtime_error("Verification run extent changed");
  if(tokens.size()<=5&&previous_run_tokens>5&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RELEASE_BATCH_SCRATCH_ON_SMALL")){if(resident_ready.valid())resident_ready.get();if(down_ready.valid())down_ready.get();runtime.release_mtp_prefix_buffers();shared_prefill_attention.reset();}
  previous_run_tokens=tokens.size();last_full_kv_prefetch_rows.fill(0);
  if(tokens.size()==5&&recurrent_arena&&recurrent_arena->slot_bytes==16*1024*1024&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_COMPACT_B4_RECURRENT_ARENA")){
   ggml_backend_synchronize(runtime.ops.backend);sync_recurrent_state();for(auto&state:resident_recurrent)state.reset();recurrent_arena.reset();
  }
  if(tokens.size()>5&&recurrent_arena&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RELEASE_RECURRENT_ARENA_FOR_PREFILL")){PhaseTimer timer(runtime.phases,"release_recurrent_arena_for_prefill");ggml_backend_synchronize(runtime.ops.backend);sync_recurrent_state();for(auto&state:resident_recurrent)state.reset();recurrent_arena.reset();}
  if(tokens.size()<=5&&prefill_up_layer==48)std::vector<uint8_t>().swap(prefill_up_storage);
  runtime.begin_batch(tokens.size());
  if(stream_up_ready.valid())stream_up_ready.get();
  if(tokens.size()>5&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RELEASE_BANKS_FOR_PREFILL")&&tokens.size()>=(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RELEASE_BANKS_MIN_ROWS")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RELEASE_BANKS_MIN_ROWS")):6)&&std::any_of(resident_contexts.begin(),resident_contexts.end(),[](const auto&p){return bool(p);})){PhaseTimer timer(runtime.phases,"release_decode_banks_for_prefill");if(resident_ready.valid())resident_ready.get();if(down_ready.valid())down_ready.get();ggml_backend_synchronize(runtime.ops.backend);unsigned keep=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_KEEP_DECODE_LAYERS_FOR_PREFILL")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_KEEP_DECODE_LAYERS_FOR_PREFILL")):0;
   if(keep>48||(keep&&!resident_slabs.empty()))throw std::runtime_error("Partial decode-bank retention requires separate dynamic banks and0..48layers");
   runtime.clear_resident_graphs();
   for(unsigned layer=keep;layer<48;layer++){resident_contexts[layer].reset();device_resident_ids[layer].clear();resident_tensors[layer]={};}
   if(!keep)resident_slabs.clear();
   planned_layer=48;planned_ids.clear();planned_load_ids.clear();planned_bank_upload=false;}
  adapt_prefill_kv_cache(tokens.size());
  stream_layers=layers;
  layer_streaming=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_LAYER_STREAMING")&&tokens.size()>1;
  unrestricted_prefill=(layer_streaming||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_UNRESTRICTED_SPARSE_PREFILL"))&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_UNRESTRICTED_PREFILL");
  partition_layer_valid.fill(false);if(partition_weight_reads&&(!unrestricted_prefill||!expert_gpu.threshold))throw std::runtime_error("Partitioned weight reads require unrestricted prefill and GPU expert split");
  if(early_expert_ids&&(!unrestricted_prefill||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PARTITION_PREDICTION_SAMPLES")))throw std::runtime_error("Early expert IDs require unrestricted prefill and full-token prediction");
  if(layer_streaming){
   if(!runtime.native_tiled_experts)throw std::runtime_error("Layer streaming requires native tiled experts");
   if(resident_ready.valid())resident_ready.get();
   if(down_ready.valid())down_ready.get();
   for(auto&weights:resident_weights)weights.clear();
   planned_layer=48;planned_ids.clear();
  }
  if(tokens.empty()||tokens.size()>maximum_prefill_rows()||position+tokens.size()>(disk_kv[3]?uint32_t(262144*yarn_factor()):8192u)||layers>48||!layers)throw std::runtime_error("Native model research extent unsupported");last_prefill_attention_capacity=last_prefill_attention_rows=last_prefill_attention_growths=0;auto x=embedding(tokens);trace(x,"embedding",10240);Vec early;
  if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFETCH_PLE")&&tokens.size()<=5&&layers>1&&!shard.active())start_ple_prefetch(tokens);
  for(uint32_t layer=0;layer<layers;layer++){if(progress_hook)progress_hook();auto start=Clock::now();unsigned kv_lead=MILLIE_VERIFY_ENV("MILLIE_KV_PREFETCH_LEAD")?std::stoul(MILLIE_VERIFY_ENV("MILLIE_KV_PREFETCH_LEAD")):1;if(kv_lead<1||kv_lead>4)throw std::runtime_error("KV prefetch lead must be 1..4");if(kv_lead==4&&layer==0&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_KV_EARLY_START")&&layers>3)start_kv_prefetch(3,x);if(kv_lead<4&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_KV_EARLY_START")&&layer+kv_lead<layers&&(layer+kv_lead)%4==3)start_kv_prefetch(layer+kv_lead,x);if(layer==1){x=ple(x,tokens);trace(x,"ple",10240);}auto p=prefix+"layers."+std::to_string(layer)+".";std::pair<Vec,Vec>h;std::vector<Vec>delta_values,attention_values;if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_ATTENTION_PROJECTIONS")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NATIVE_HC")&&tokens.size()<=5&&layer%4==3){PhaseTimer hc_timer(runtime.phases,"hc_inclusive");auto a=p+"self_attn";h=native_hc(runtime,x,p+"attn_hyper_connection",true,{a+".q_proj.weight",a+".k_proj.weight",a+".v_proj.weight",a+".indexer.index_qk_proj.weight"},&attention_values);}else if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_DELTA_PROJECTIONS")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NATIVE_HC")&&(tokens.size()<=5||MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_FUSED_DELTA"))&&layer%4!=3){PhaseTimer hc_timer(runtime.phases,"hc_inclusive");auto d=p+"linear_attn";h=native_hc(runtime,x,p+"attn_hyper_connection",true,{d+".in_proj_qkv.weight",d+".in_proj_z.weight",d+".in_proj_a.weight",d+".in_proj_b.weight"},&delta_values);}else h=hc(x,p+"attn_hyper_connection");trace(h.first,"attn_in_"+std::to_string(layer),2560);auto out=layer%4==3?attention(h.first,layer,std::move(attention_values)):delta(h.first,layer,std::move(delta_values));trace(out,"attn_out_"+std::to_string(layer),2560);add_residual(x,out,h.second);
   if(tokens.size()>=512&&!verification&&!shard.active()&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PREFILL_EARLY_RELEASE")){Vec().swap(out);Vec().swap(h.first);Vec().swap(h.second);}
   if(kv_lead==4&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_KV_EARLY_START")&&layer%4==3&&layer+4<layers)start_kv_prefetch(layer+4,x);
   if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_KV_EARLY_START")&&layer+1<layers&&(layer+1)%4==3)start_kv_prefetch(layer+1,x);
   bool partition_diagnostic=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PARTITION_PREDICTION_DIAGNOSTIC")!=nullptr;bool partition_prediction=partition_weight_reads||partition_diagnostic||(expert_gpu.threshold&&MILLIE_VERIFY_ENV("MILLIE_EXPERT_GPU_PREFETCH_PREDICTED"));next_gpu_counts_valid=false;
   auto prediction_start=Clock::now();size_t prediction_rows=tokens.size();Vec prediction_input;
   if(partition_prediction&&layer+1<layers)if(const char*v=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PARTITION_PREDICTION_SAMPLES")){size_t requested=std::stoul(v);if(!requested||!unrestricted_prefill)throw std::runtime_error("Prediction sampling requires unrestricted prefill and positive sample count");prediction_rows=std::min(requested,tokens.size());if(prediction_rows<tokens.size()){prediction_input.resize(prediction_rows*10240);for(size_t j=0;j<prediction_rows;j++){size_t at=((2*j+1)*tokens.size())/(2*prediction_rows);std::copy_n(x.data()+at*10240,10240,prediction_input.data()+j*10240);}}}
   std::vector<Vec>router_values;
   bool paired_hc=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PAIR_ADMISSION_HC")&&tokens.size()<=5&&layer+1<layers&&!shard.active()&&!partition_prediction&&!early_expert_ids&&!unrestricted_prefill&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_ROUTED_EXPERTS")&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_ADMISSION_ADAPTERS")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_ADMISSION")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NATIVE_HC")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_MOE_ROUTER")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_SHARED_EXPERT")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_UNPAD")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CACHE_HC_GRAPHS");
   const bool prediction_only_prefetch=unrestricted_prefill&&!layer_streaming&&tokens.size()>5&&tokens.size()<512&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_UNRESTRICTED_PREFETCH");
   auto prediction_only_started=Clock::now();
   auto next=paired_hc?paired_admission_hc(x,layer,h,router_values):((!unrestricted_prefill||partition_prediction||early_expert_ids||prediction_only_prefetch)&&layer+1<layers?admission(prediction_input.empty()?x:prediction_input,layer+1):Vec{});
   if(prediction_only_prefetch)runtime.phases["prefill_expert_prediction"]+=seconds(prediction_only_started);
   if(partition_prediction&&!next.empty()){std::array<uint32_t,512>counts{};std::deque<uint32_t>all(512);std::iota(all.begin(),all.end(),0);for(size_t t=0;t<prediction_rows;t++)for(auto id:millie_vk::ExpertCache::top(next.data()+t*512,all))counts[id]++;std::array<double,512>scaled{};for(size_t j=0;j<512;j++)scaled[j]=double(counts[j])*tokens.size()/prediction_rows;for(size_t j=0;j<512;j++)next_gpu_counts[j]=uint32_t(std::ceil(scaled[j]));next_gpu_counts_valid=true;if(partition_weight_reads){partition_layer_counts[layer+1]=next_gpu_counts;partition_layer_valid[layer+1]=true;}double elapsed=seconds(prediction_start);runtime.phases["partition_prediction_diagnostic"]+=elapsed;if(partition_diagnostic)std::cerr<<"expert-prediction "<<J{{"layer",layer+1},{"tokens",tokens.size()},{"seconds",elapsed},{"sampled_tokens",prediction_rows},{"counts",scaled}}.dump()<<"\n";}
   plan_resident_prefetch(next,layer+1);RoutedHC routed_hc;bool use_routed_hc=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_ROUTED_EXPERTS")&&tokens.size()==1&&!early.empty()&&!early_expert_ids&&!unrestricted_prefill&&!layer_streaming&&!partition_weight_reads&&!expert_gpu.threshold&&!shard.active()&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_ROUTED_EXPERTS")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_PERSISTENT_EXPERT_BANKS")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_SHARED_EXPERT")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_MOE_ROUTER")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NATIVE_HC")&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CAPTURE_EXPERT_BATCH")&&!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_CAPTURE_MOE");if(use_routed_hc)prepare_hc_routed(layer,early,routed_hc);if(!paired_hc){if(MILLIE_VERIFY_ENV("MILLIE_HEXAGON_FUSED_MOE_ROUTER")&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_NATIVE_HC")&&tokens.size()<=5){PhaseTimer hc_timer(runtime.phases,"hc_inclusive");bool shared=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_HC_SHARED_EXPERT");std::vector<std::string>names={p+"mlp.gate.weight"};if(shared){names.push_back(p+"mlp.shared_expert.gate_proj.weight");names.push_back(p+"mlp.shared_expert.up_proj.weight");names.push_back(p+"mlp.shared_expert_gate.weight");}h=native_hc(runtime,x,p+"mlp_hyper_connection",true,names,&router_values,shared,false,use_routed_hc?&routed_hc:nullptr);}else h=hc(x,p+"mlp_hyper_connection");}trace(h.first,"moe_in_"+std::to_string(layer),2560);out=moe(h.first,layer,early,router_values.empty()?Vec{}:router_values[0],router_values.size()==3?router_values[1]:Vec{},router_values.size()==3?router_values[2]:Vec{},use_routed_hc?&routed_hc:nullptr);trace(out,"moe_out_"+std::to_string(layer),2560);add_residual(x,out,h.second);trace(x,"residual_"+std::to_string(layer),10240);early=std::move(next);
   if(const char*plan=MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RESIDENT_PLAN_PREFIX")){std::string path=std::string(plan)+".layer-"+std::to_string(layer)+".json";std::ofstream out(path+".tmp");out<<J{{"model_sha256",runtime.manifest.at("model_sha256")},{"layer",layer},{"position",position+tokens.size()},{"hot",hot},{"physical",caches[layer].physical}}.dump();out.close();if(!out||std::rename((path+".tmp").c_str(),path.c_str()))throw std::runtime_error("Resident plan publication failed");}
   if(!MILLIE_VERIFY_ENV("MILLIE_HEXAGON_QUIET_LAYERS"))std::cerr<<"native-model-layer layer="<<layer<<" tokens="<<tokens.size()<<" seconds="<<seconds(start)<<"\n";
  }
  position+=tokens.size();if(layers<48||hidden_only)return x;if(tokens.size()>1&&MILLIE_VERIFY_ENV("MILLIE_HEXAGON_RELEASE_PREFILL_SCRATCH"))runtime.release_prefill_scratch();Vec last(x.end()-10240,x.end());auto hidden=hc(last,prefix+"hyper_connection_mixer",false).first;return runtime.last_logits(hidden);
 }
};
}

#include "Verification.hpp"
