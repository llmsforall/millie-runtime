#pragma once
#include "Graph.hpp"
#include "Greedy.hpp"
#include "AsyncTransfers.hpp"
#include "PrefetchWorker.hpp"
#include <memory>
#include "HostRows.hpp"
#include "ExpertCache.hpp"
#include "OffloadSettings.hpp"
#include "Attention.hpp"
#include "Residency.hpp"
#include "GGUFMetadata.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <iostream>
#include <numeric>
#include <filesystem>
#include "../../../examples/gguf-hash/deps/sha256/sha256.h"
namespace millie_vk {
using J=nlohmann::json;
using VerificationBuffers=std::vector<std::vector<std::map<std::string,Buffer>>>;
struct ExpertLayout {
 uint32_t up,down,encoding;
 uint32_t stride(bool down_projection)const{return down_projection?down:up;}
};
inline ExpertLayout expert_layout(const std::string& kind){
 if(kind=="ternary")return {641600,320800,0};
 if(kind=="q3")return {1256000,628000,2};
 throw std::runtime_error("Unsupported expert format: "+kind);
}
struct Weight {Buffer buffer;std::vector<uint32_t> shape;std::string kind;bool bf16=false;};
class Model {
 friend class Batch;
 friend class MTP;friend class MTPSequence;
 ExpertLayout target_experts{};
 bool mtp_dense_ready=false,mtp_fused_checkpoints=false,mtp_sequence_checkpoints=false;
 std::map<std::string,Buffer> mtp_dense_weights;uint64_t mtp_dense_cache_bytes=0;
 std::map<std::string,std::pair<Buffer,Buffer>> mtp_hc_weights;
 friend class SessionAdapter;
 friend class PromptCheckpoint;
 OffloadSettings offload;
 bool host_kv_staging=offload.host_kv&&!getenv("MILLIE_VULKAN_HOST_KV_DIRECT");
 struct HostExpert {std::vector<uint8_t> bytes;Buffer pinned{};void*mapping=nullptr;const uint8_t*data()const{return mapping?(const uint8_t*)mapping:bytes.data();}size_t size()const{return mapping?pinned.size:bytes.size();}};
 std::map<std::string,HostExpert> host_experts;std::vector<ExpertCache> expert_caches{48};
 // The backing tier stores weights only. ExpertCache still controls admission.
 struct ExpertBacking {
  std::array<Buffer,2> buffers{};
  std::array<int,512> slots{};
  std::array<uint32_t,512> scores{};
  std::vector<uint32_t> experts;
  void reset(){
   slots.fill(-1);scores.fill(0);
   std::fill(experts.begin(),experts.end(),UINT32_MAX);
  }
 };
 std::array<ExpertBacking,48> expert_backing;
 uint64_t expert_backing_read_bytes=0,host_expert_backing_bytes=0,host_hot_bytes=0;
 std::vector<std::vector<ExpertCache>> verified_experts;std::vector<std::vector<uint32_t>> gpu_cache_ids{48};
 Buffer offload_selected,stream_up,stream_down,stream_up_next,stream_down_next;uint64_t expert_transfer_bytes=0,host_kv_bytes=0,host_draft_expert_bytes=0;
 bool host_embeddings=(getenv("MILLIE_VULKAN_HOST_EMBEDDINGS")&&std::string(getenv("MILLIE_VULKAN_HOST_EMBEDDINGS"))!="0")||getenv("MILLIE_VULKAN_GPU_BUDGET_MIB");
 std::unique_ptr<DiskWeights> disk,embedding_disk;HostRows host_rows;Buffer host_row_packet,host_row_entries,host_row_output;uint64_t host_row_transfer_bytes=0;
 Graph g;std::unique_ptr<AsyncTransfers> transfers;std::unique_ptr<PrefetchWorker> prefetch_worker;std::array<std::future<void>,48> prefetch_tasks;double prefetch_route_seconds=0,prefetch_wait_seconds=0;Buffer admission_readback{},cache_map{};void*admission_mapping=nullptr;std::array<VkSemaphore,48> cache_ready{};J manifest;std::ifstream file;std::map<std::string,Weight> weights;
 std::map<uint32_t,std::string> specialized_kernels;
 std::map<std::pair<uint32_t,uint32_t>,std::string> expert_kernels;
 std::vector<std::map<std::string,Buffer>> state;
 std::vector<uint64_t> multipliers,vocab_sizes,offsets;
 std::vector<std::pair<uint64_t,std::string>> shards;
 Buffer residents,zero_id;uint32_t context,position=0,layers=48,logit_width=248077;std::vector<uint32_t> history;
 const std::string shader_directory;
 const std::string prefix="model.language_model.";
public:
 J placement_configuration() const {
  return {{"backend","vulkan"},{"device",g.properties.deviceName},{"yarn_factor",yarn_factor()},
          {"expert_backing",disk ? "disk" : offload.budget ? "ram" : "gpu"},
          {"kv_backing",offload.host_kv ? "host" : "gpu"},
          {"gpu_budget_mib",offload.budget/(1024*1024)}};
 }
 static uint32_t yarn_factor() {
  const char* value=std::getenv("MILLIE_YARN_FACTOR");
  if(!value || std::string(value)=="1")return 1;
  if(std::string(value)=="2")return 2;
  if(std::string(value)=="4")return 4;
  throw std::invalid_argument("YaRN factor must be 1, 2 or 4");
 }
 static uint32_t context_limit() { return std::min(1000000u,262144u*yarn_factor()); }
 Model(uint32_t device,const std::string&model,const std::string&assets,const std::string&shaders,uint32_t context_):g(device),file(model,std::ios::binary),context(context_),shader_directory(shaders){
  if(offload.budget){if(!offload.reference)g.device_limit_bytes=offload.budget-256ull*1024*1024;g.scratch_mib=256;}
  if(context==0 || context>context_limit())throw std::runtime_error("Context exceeds the selected YaRN rotary range");std::ifstream f(assets+"/manifest.json");manifest=J::parse(f);if(!file||std::filesystem::file_size(model)!=manifest.at("file_bytes"))throw std::runtime_error("Model size mismatch");
  size_t header_bytes=manifest.at("data_offset").get<size_t>();if(header_bytes>128*1024*1024)throw std::runtime_error("Invalid GGUF header size");std::vector<unsigned char> header(header_bytes);if(!file.read((char*)header.data(),header_bytes))throw std::runtime_error("Cannot read GGUF header");unsigned char digest[32];sha256_hash(digest,header.data(),header.size());std::string hash;const char*hex="0123456789abcdef";for(auto b:digest){hash+=hex[b>>4];hash+=hex[b&15];}if(hash!=manifest.at("header_sha256").get<std::string>())throw std::runtime_error("GGUF header does not match tensor manifest");if(uint64_t(context)>uint64_t(GGUFMetadata(header).context_limit())*yarn_factor())throw std::runtime_error("Requested context exceeds the GGUF model limit at this YaRN factor");
  if(offload.shared_expert_bank&&!async_offload())throw std::runtime_error("A shared expert bank requires asynchronous offload");
  if(offload.expert_backing_slots&&!async_offload())throw std::runtime_error("Expert backing requires asynchronous offload");
  if(offload.disk_cache){if(!async_offload())throw std::runtime_error("Disk storage requires a separate transfer queue and enabled asynchronous offload");disk=std::make_unique<DiskWeights>(model,offload.disk_cache-offload.disk_embedding_cache,offload.disk_block);
   if(offload.disk_embedding_cache)embedding_disk=std::make_unique<DiskWeights>(model,offload.disk_embedding_cache,16*1024);
   host_rows.disk=embedding_disk?embedding_disk.get():disk.get();}
  for(auto name:{"packed_mv","ops","route_cached_batch","route_hot_batch","offload_route","admission_mv","host_rows","attention_prepare","route","route_prepare","row","delta_prepare","delta_conv_norm","delta","hadamard","q8_pack","attend","merge","ple","qsa","qsa_prepare","qsa_ids","rms","residual_norm","batch_residual_norm","q4_wide","q4_mv","raw_mv","raw_bf16_mv","raw_bf16_block","batch_ops","batch_delta","batch_delta_prepare","batch_delta_direct","batch_ple","qsa_top","batch_attend","batch_merge","batch_qsa_keys","batch_qsa_scores","hc_down","hc_up","row_gather"}){
   const std::string kernel=name;
   const bool rotary=kernel=="ops" || kernel=="batch_ops" || kernel=="attention_prepare"
                  || kernel=="qsa_prepare" || kernel=="batch_qsa_keys";
   g.kernel(kernel,shaders+"/"+kernel+".spv",rotary?std::vector<uint32_t>{yarn_factor()}:std::vector<uint32_t>{});
  }
  if(host_kv_staging)g.kernel("gather_kv",shaders+"/gather_kv.spv");
  if(g.dense_wide)g.kernel("bf16_matrix_wide",shaders+"/bf16_matrix_wide.spv");
  if(g.matrix_cm2)for(auto name:{"matrix_cm2","matrix_g16","matrix_split","q4_groups","batch_qsa_matrix","batch_qsa_reduce","raw_matrix","raw_bf16_matrix","q4_bf16","bf16_input","bf16_matrix"})g.kernel(name,shaders+"/"+name+".spv");
  if(g.attention_cm2)for(auto name:{"attention_scores","attention_softmax","attention_values","attention_sum","attention_scores_half","attention_values_half","q8_half"})g.kernel(name,shaders+"/"+name+".spv");
  if(g.expert_wide)g.kernel("expert_wide",shaders+"/expert_wide.spv");
  if(g.expert_compact)g.kernel("expert_compact",shaders+"/expert_compact.spv");
  if(g.expert_cm2)for(auto name:{"expert_matrix","expert_vector","expert_groups","expert_plan","expert_tensor","expert_tensor_plan","expert_tensor_unpack","expert_tensor_gather"})g.kernel(name,shaders+"/"+name+".spv");
  if(g.properties.limits.maxComputeWorkGroupInvocations>=320&&g.properties.limits.maxComputeWorkGroupSize[0]>=320)for(auto name:{"expert_gate_act","expert_down_mix"})g.kernel(name,shaders+"/"+name+".spv");
  std::vector<uint32_t> resident_ids(512);std::iota(resident_ids.begin(),resident_ids.end(),0);residents=g.allocate(512*4);g.upload(residents,resident_ids.data(),512*4);zero_id=g.allocate(4);uint32_t zero=0;g.upload(zero_id,&zero,4);
  size_t loaded=0;for(auto&[name,d]:manifest.at("tensors").items()){
   if(name.rfind("model.visual.",0)==0||(name.find("skip_router_lora_")!=std::string::npos&&!offload.early))continue;
   bool disk_tensor=disk&&(d.contains("ngram_global_row_start")||name==prefix+"embed_tokens.weight"||name.find(".mlp.experts.")!=std::string::npos);
   auto bytes=disk_tensor?std::vector<uint8_t>{}:read(name);if(d.at("ggml_type")=="I64"){std::vector<uint64_t> v(bytes.size()/8);memcpy(v.data(),bytes.data(),bytes.size());if(name.find("layer_multipliers")!=std::string::npos)multipliers=v;else if(name.find("ngram_heads_vocab_sizes")!=std::string::npos)vocab_sizes=v;else if(name.find("ngram_heads_offsets")!=std::string::npos)offsets=v;continue;}
   if(host_embeddings&&(d.contains("ngram_global_row_start")||name==prefix+"embed_tokens.weight")){
    auto sh=d.at("logical_shape").get<std::vector<uint32_t>>();if(sh.size()!=2)throw std::runtime_error("Invalid embedding table dimensions: "+name);
    host_rows.tables.emplace(name,HostRows::Table{std::move(bytes),sh[0],sh[1],d.at("super_weights"),d.at("super_bytes"),embedding_encoding(d.at("kind")),d.at("offset").get<uint64_t>(),d.at("nbytes").get<uint64_t>()});
    if(d.contains("ngram_global_row_start"))shards.push_back({d.at("ngram_global_row_start"),name});continue;
   }
   Weight w;w.shape=d.at("logical_shape").get<std::vector<uint32_t>>();w.kind=d.at("kind");w.bf16=d.at("ggml_type")=="BF16";
   if(offload.budget&&name.find(".mlp.experts.")!=std::string::npos){
    HostExpert host;if(disk){}else if(async_offload()){host.pinned=g.allocate(bytes.size(),g.readback_flags());check(vkMapMemory(g.device,host.pinned.memory,0,host.pinned.size,0,&host.mapping),"map expert RAM");memcpy(host.mapping,bytes.data(),bytes.size());}else host.bytes=bytes;host_experts.emplace(name,std::move(host));if(!offload.reference){weights.emplace(name,w);continue;}
   }
   if(w.kind=="raw"&&w.bf16&&w.shape.size()==2)w.kind="raw_bf16";
   if(w.kind=="raw"&&d.at("ggml_type")=="BF16"){std::vector<float> raw(bytes.size()/2);for(size_t i=0;i<raw.size();i++){uint32_t bits=(uint32_t(bytes[2*i])|uint32_t(bytes[2*i+1])<<8)<<16;memcpy(&raw[i],&bits,4);}w.buffer=g.allocate(raw.size()*4);g.upload(w.buffer,raw.data(),raw.size()*4);}else{bytes.resize((bytes.size()+7)/4*4,0);w.buffer=g.allocate(bytes.size());g.upload(w.buffer,bytes.data(),bytes.size());}
   weights.emplace(name,w);if(d.contains("ngram_global_row_start"))shards.push_back({d.at("ngram_global_row_start"),name});if(++loaded%100==0)std::cerr<<"weights "<<loaded<<"\n";
  }std::sort(shards.begin(),shards.end());
  target_experts=expert_layout(weights.at(expert_name(0,false)).kind);
  for(uint32_t i=0;i<layers;i++){
   auto p=prefix+"layers."+std::to_string(i)+".";
   for(bool down:{false,true}){
    auto name=expert_name(i,down);
    auto& w=weights.at(name);
    if(expert_layout(w.kind).encoding!=target_experts.encoding||
       w.shape!=(down?std::vector<uint32_t>{512,2560,640}:std::vector<uint32_t>{512,1280,2560})||
       manifest.at("tensors").at(name).at("nbytes")!=uint64_t(512)*target_experts.stride(down))
     throw std::runtime_error("Invalid expert tensor layout: "+name);
   }
   for(auto component:{"attn_hyper_connection","mlp_hyper_connection"}){auto h=p+component;combine(h+".combined_projection",{h+".input_mix_weight_down",h+".block_inject_weight"},32);}
   combine(p+"mlp.shared_projection",{p+"mlp.shared_expert.gate_proj",p+"mlp.shared_expert.up_proj"});
   combine(p+"mlp.routing_projection",{p+"mlp.gate",p+"mlp.shared_expert_gate"});
   if(i%4!=3)combine(p+"linear_attn.combined_projection",{p+"linear_attn.in_proj_qkv",p+"linear_attn.in_proj_z",p+"linear_attn.in_proj_a",p+"linear_attn.in_proj_b"},64);
  }
  // The short reduction dimensions use independent groups for matrix loads.
  // This changes only GPU storage; GGUF data and decoded weights stay identical.
  if(g.matrix_cm2)for(auto&[name,w]:weights)if(w.kind=="q4"&&w.shape.size()==2&&w.shape[1]%512!=0&&w.shape[1]%16==0){size_t groups=size_t(w.shape[0])*w.shape[1]/16;auto converted=g.allocate((groups*10+7)/4*4);g.begin();g.dispatch("q4_groups",{w.buffer,w.buffer,w.buffer,converted},{uint32_t(groups)},(groups+127)/128);g.finish();g.release_temporaries();g.release(w.buffer);w.buffer=converted;w.kind="q4g16";}
  // Specialization values come from the loaded tensor shapes, not a model catalog.
  if(!getenv("MILLIE_VULKAN_DISABLE_SHAPE_SPECIALIZATION")){
   for(const auto&[name,w]:weights){
    if(w.kind!="q4"||w.shape.size()!=2||(w.shape[0]<=352&&w.shape[1]>=2560))continue;
    auto cols=w.shape[1];if(specialized_kernels.count(cols))continue;
    auto pipeline_name="q4_mv_"+std::to_string(cols);g.kernel(pipeline_name,shaders+"/q4_mv.spv",{cols});
    specialized_kernels.emplace(cols,pipeline_name);
   }
  }
  if(g.expert_cm2&&!getenv("MILLIE_VULKAN_DISABLE_EXPERT_SHAPE_SPECIALIZATION")){
   for(const auto&[name,w]:weights){
    if(name.find(".mlp.experts.")==std::string::npos||w.shape.size()!=3)continue;
    auto shape=std::make_pair(w.shape[1],w.shape[2]);if(expert_kernels.count(shape))continue;
    auto pipeline_name="expert_tensor_"+std::to_string(shape.first)+"_"+std::to_string(shape.second);
    g.kernel(pipeline_name,shaders+"/expert_tensor.spv",{shape.first,shape.second});expert_kernels.emplace(shape,pipeline_name);
   }
  }
  if(g.delta_cm2){g.kernel("batch_delta_chunk_prepare",shaders+"/batch_delta_chunk_prepare.spv");g.kernel("batch_delta_chunk_recurrent",shaders+"/batch_delta_chunk_recurrent.spv");}
  state.resize(layers);
  for(uint32_t i=0;i<layers;i++){if(i%4!=3){persistent(i,"conv",3*10240*4);persistent(i,"recurrent",48*128*128*4);}else{persistent(i,"k",2ull*context*272);persistent(i,"v",2ull*context*272);persistent(i,"index_tail",4*128*4);persistent(i,"index_keys",((context+3)/4)*128*2);}}
  persistent(1,"ple",9*10240*4);
  if(offload.budget)initialize_offload();
  if(host_embeddings){host_row_packet=g.allocate(128*1024);host_row_entries=g.allocate(17*5*4);host_row_output=g.floats(5120);}
 }
 std::array<RBALayer,12> rba_layers;
 uint32_t rba_capacity=0,rba_allocated=0,rba_floor=0;
 float rba_bias=0;
 bool rba_physical=false;
 double rba_policy_seconds=0,rba_wait_seconds=0;uint64_t rba_score_read_bytes=0;
 uint64_t rba_queries=0,rba_loads=0,rba_resident_tokens=0,rba_direct_tokens=0;
 Buffer rba_readback{},rba_plan{};
 void* rba_read_ptr=nullptr;void* rba_plan_ptr=nullptr;
 bool use_rba(uint32_t layer)const{return layer<48&&rba_floor&&position>=rba_floor&&position>=4096;}
 void configure_rba(uint32_t capacity,float bias,bool physical,uint32_t start){
  rba_floor=0;rba_policy_seconds=rba_wait_seconds=0;rba_score_read_bytes=0;rba_queries=rba_loads=rba_resident_tokens=rba_direct_tokens=0;
  if(!capacity)return;
  if(!async_offload()||!host_kv_staging||capacity<512||capacity>65536||!std::isfinite(bias)||bias<0||bias>8)
   throw std::runtime_error("RBA requires asynchronous expert streaming, host K/V and a valid residency profile");
  // A block enters residency only after it is wholly historical. No valid
  // decode position can admit more than this many blocks in the window.
  if(context<=4096)return;
  capacity=std::min(capacity,(context-1)/4);
  if(rba_allocated && capacity>rba_allocated)throw std::runtime_error("Requested residency exceeds the allocated bank");
  if(!rba_allocated){
   if(size_t(capacity)*4352>g.properties.limits.maxStorageBufferRange)
    throw std::invalid_argument("Attention residency bank exceeds the Vulkan device buffer range");
   for(auto name:{"rba_admit","rba_gather","rba_reduce","rba_scores"})
    g.kernel(name,shader_directory+"/"+name+".spv");
   uint32_t count=((context+3)/4+1023)/1024*1024;
   rba_readback=g.allocate(size_t(2)*5*count*4,g.readback_flags(),0,false,true);
   rba_plan=g.allocate(size_t(5)*(2*capacity+2051)*4,g.readback_flags(),0,false,true);
   check(vkMapMemory(g.device,rba_readback.memory,0,rba_readback.size,0,&rba_read_ptr),"map RBA scores");
   check(vkMapMemory(g.device,rba_plan.memory,0,rba_plan.size,0,&rba_plan_ptr),"map RBA transfers");
   rba_allocated=capacity;
   for(auto& l:rba_layers)l.early=g.allocate(5*640*4);
  }
  rba_capacity=capacity;
  for(auto& l:rba_layers){
   if(physical&&!l.bank.buffer)l.bank=g.allocate(size_t(rba_allocated)*4352);
   l.reset(capacity);
  }
  rba_bias=bias;rba_physical=physical;rba_floor=std::max(4096u,start);
 }
 AttentionPayload rba_payload(uint32_t layer,Buffer actual,Buffer keys,Buffer values,uint32_t start,uint32_t rows){
  if(rows>5)throw std::runtime_error("RBA verification width exceeds five");
  auto& state_layer=rba_layers[layer/4];
  uint32_t pitch=std::min(2051u,start+rows),blocks=(start+rows)/4,count=(blocks+1023)/1024*1024;
  const size_t words=size_t(rows)*2*pitch*68;
  auto k_out=g.floats(words),v_out=g.floats(words);
  const size_t bytes=size_t(rows)*2*blocks*sizeof(float);
  auto index=state[layer].at("index_keys");
  auto qnorm=weight(prefix+"layers."+std::to_string(layer)+".self_attn.indexer.q_layernorm");
  auto mark=g.checkpoint();
  auto rotated=g.floats(size_t(2)*rows*512);
  for(uint32_t pass=0;pass<2;pass++){
   auto projection=pass?actual:state_layer.early;
   auto nested=g.checkpoint();
   auto q=g.floats(rows*512),norm=g.floats(rows*512);
   auto dst=rotated;dst.offset+=size_t(pass)*rows*512*4;dst.size=size_t(rows)*512*4;
   g.dispatch("batch_ops",{projection,projection,projection,q},{0,512,512,0,0,640,start},4,rows);
   g.dispatch("rms",{q,qnorm,q,norm},{rows*4,128,uint32_t(qnorm.size/4),1},rows*4);
   g.dispatch("batch_ops",{norm,norm,norm,dst},{14,512,128,0,0,0,start},4,rows);
   g.rewind(nested);
  }
  auto scores=g.floats(size_t(2)*rows*blocks);
  if(g.matrix_cm2&&!getenv("MILLIE_VULKAN_DISABLE_QSA_MATRIX")){
   auto dots=g.floats(size_t(2)*rows*4*blocks);
   g.dispatch("batch_qsa_matrix",{rotated,rotated,index,dots},{2*rows,blocks},(rows*8+31)/32,(blocks+63)/64);
   g.dispatch("rba_reduce",{dots,scores},{blocks,rows},(blocks+127)/128,rows*2);
  }else g.dispatch("rba_scores",{rotated,index,scores},{blocks,rows},(blocks+127)/128,rows*2);
  g.copy_host(scores,rba_readback,bytes);g.rewind(mark);
  auto begin=std::chrono::steady_clock::now();
  g.wait_async(g.flush_async());auto ready=std::chrono::steady_clock::now();
  rba_wait_seconds+=std::chrono::duration<double>(ready-begin).count();rba_score_read_bytes+=bytes;
  auto* score=static_cast<const float*>(rba_read_ptr);
  auto* plan=static_cast<uint32_t*>(rba_plan_ptr);
  uint32_t used=0;
  for(uint32_t r=0;r<rows;r++){
   const uint32_t pos=start+r,old=pos/4;
   auto selected=state_layer.select(score+size_t(r)*blocks,score+(size_t(r)+rows)*blocks,pos,rba_capacity,rba_bias);
   auto placements=rba_physical?state_layer.placements():std::vector<uint32_t>{};
   const uint32_t fills=placements.size()/2,first=used;
   std::copy(placements.begin(),placements.end(),plan+used);used+=placements.size();rba_loads+=fills;
   for(auto b:selected)for(uint32_t t=0;t<4;t++){
    if(rba_physical && b<old){plan[used++]=state_layer.slots.at(b)*4+t;rba_resident_tokens++;}
    else{plan[used++]=0x80000000u|(b*4+t);rba_direct_tokens++;}
   }
   const uint32_t complete=(pos+1)/4;
   for(uint32_t t=complete*4;t<=pos;t++){plan[used++]=0x80000000u|t;rba_direct_tokens++;}
   auto bank=rba_physical?state_layer.bank:zero_id;
   if(fills)g.dispatch("rba_admit",{keys,values,rba_plan,bank},{context,first,fills},fills);
   g.dispatch("rba_gather",{keys,values,rba_plan,bank,k_out,v_out},{context,first+2*fills,2048+(pos+1)%4,r,pitch},(pitch+3)/4,2);
   rba_queries++;
  }
  // Plans are shared across layers. Their GPU readers must finish before the
  // next layer rewrites the mapping; the score fence above establishes this.
  rba_policy_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-ready).count();
  return {k_out,v_out,pitch};
 }
 std::string expert_name(uint32_t layer,bool down)const{return prefix+"layers."+std::to_string(layer)+".mlp.experts."+(down?"down_proj":"gate_up_proj");}
 struct DiskCopy {Buffer destination;std::string name;uint32_t expert;};
 void disk_uploads(const std::vector<DiskCopy>&requests,std::vector<std::vector<uint8_t>>&owned,std::vector<Compute::Upload>&uploads){
  std::vector<DiskWeights::Range>ranges;owned.reserve(requests.size());
  for(auto&r:requests){const auto& d=manifest.at("tensors").at(r.name);size_t stride=r.destination.size;uint64_t relative=uint64_t(r.expert)*stride;if(relative>d.at("nbytes").get<uint64_t>()||stride>d.at("nbytes").get<uint64_t>()-relative)throw std::runtime_error("Disk expert out of bounds");owned.emplace_back(stride);ranges.push_back({d.at("offset").get<uint64_t>()+relative,owned.back().data(),stride});uploads.push_back({r.destination,owned.back().data(),stride});}
  disk->read_many(ranges);
 }
 // Fill the fenced transfer slot directly from the disk cache. This avoids
 // allocating and copying another complete layer of CPU expert payloads.
 std::function<void(void*)> disk_stage(const std::vector<DiskCopy>&requests,std::vector<Compute::Upload>&uploads){
  struct Slice {uint64_t source;size_t at,size;};std::vector<Slice>slices;size_t at=0;for(auto&u:uploads)at+=u.size;
  for(auto&r:requests){const auto&d=manifest.at("tensors").at(r.name);size_t stride=r.destination.size;uint64_t relative=uint64_t(r.expert)*stride,total=d.at("nbytes");if(relative>total||stride>total-relative)throw std::runtime_error("Disk expert out of bounds");slices.push_back({d.at("offset").get<uint64_t>()+relative,at,stride});uploads.push_back({r.destination,nullptr,stride});at+=stride;}
  return [this,slices=std::move(slices)](void*target){std::vector<DiskWeights::Range>ranges;for(auto&s:slices)ranges.push_back({s.source,(uint8_t*)target+s.at,s.size});disk->read_many(ranges);};
 }
 VkSemaphore disk_transfer(const std::vector<DiskCopy>&requests,const std::vector<Compute::Upload>&metadata,uint32_t layer,const std::vector<AsyncTransfers::Copy>&copies={},const std::vector<AsyncTransfers::Copy>&after={},VkFence reuse=VK_NULL_HANDLE){
  if(requests.empty()){
   if(reuse)wait_admission(reuse);
   return transfers->upload(metadata,layer,copies,after);
  }
  VkSemaphore ready{};size_t first=0;
  while(first<requests.size()){
   size_t end=first,bytes=0;while(end<requests.size()&&(end==first||bytes+requests[end].destination.size<=offload.disk_transfer))bytes+=requests[end++].destination.size;
   bool last=end==requests.size();std::vector<DiskCopy>chunk(requests.begin()+first,requests.begin()+end);auto items=last?metadata:std::vector<Compute::Upload>{};auto fill=disk_stage(chunk,items);
   if(first==0&&reuse){
    // The host staging slot is independent of the device bank. The bank's
    // previous reader only needs to finish before the upload is submitted.
    fill=[this,reuse,stage=std::move(fill)](void*target){
     stage(target);
     wait_admission(reuse);
    };
   }
   // Only the final chunk signals readiness. Earlier chunks finish in transfer
   // queue order; their staging slots can be reused after their own fences.
   ready=transfers->upload(items,layer,first==0?copies:std::vector<AsyncTransfers::Copy>{},last?after:std::vector<AsyncTransfers::Copy>{},fill,last);first=end;
  }
  return ready;
 }
 void sync_experts(uint32_t layer){
  if(offload.reference)return;auto&c=expert_caches.at(layer);auto&old=gpu_cache_ids.at(layer);std::vector<Compute::Upload>copies;std::vector<DiskCopy>requests;std::vector<std::vector<uint8_t>>owned;
  for(uint32_t slot=0;slot<c.physical.size();slot++)if(old[slot]!=c.physical[slot])for(bool down:{false,true}){
   auto name=expert_name(layer,down);size_t stride=target_experts.stride(down);auto b=weights.at(name).buffer;b.offset+=slot*stride;b.size=stride;
   if(disk)requests.push_back({b,name,c.physical[slot]});else copies.push_back({b,host_experts.at(name).data()+size_t(c.physical[slot])*stride,stride});expert_transfer_bytes+=stride;
  }
  if(disk)disk_uploads(requests,owned,copies);g.upload_many(copies);old=c.physical;
 }
 void initialize_offload(){
  g.begin();g.finish();g.release_temporaries();
  if(manifest.at("routing").at("type")!="skip_lora_admission_local_selection")throw std::runtime_error("Unsupported admission contract");
  const auto alignment=g.properties.limits.minStorageBufferOffsetAlignment;
  const auto bank_padding=offload.shared_expert_bank?alignment+8:4;
  if(offload.hot&&!offload.reference){
   // The caller chose an exact policy. Enforce the byte cap as its actual
   // bank, draft and batch allocations are made.
   if(offload.hot>512u-offload.expert_backing_slots)
    throw std::runtime_error("Requested hot experts and backing slots exceed the expert count");
  }else{
   // Estimate headroom when choosing the cache size or running the
   // resident-reference diagnostic, which has no physical allocation cap.
   const uint64_t bank=512ull*(target_experts.up+target_experts.down)+2*bank_padding;
   const uint64_t reserve=bank*(async_offload()&&!offload.shared_expert_bank?2:1)+512ull*1024*1024;
   uint64_t base=g.device_allocated_bytes;if(offload.reference)for(auto&[name,_]:host_experts)base-=weights.at(name).buffer.allocation_bytes;
   const uint64_t limit=offload.budget-256ull*1024*1024;
   if(base>=limit||reserve>limit-base)throw std::runtime_error("GPU budget cannot fit non-expert weights, context, scratch and prefill buffers");
   const uint64_t capacity=(limit-base-reserve)/(48ull*(target_experts.up+target_experts.down)+8192);
   const uint64_t gpu_backing_slots=offload.host_expert_backing?0:offload.expert_backing_slots;
   if(capacity<gpu_backing_slots+10)
    throw std::runtime_error("GPU budget cannot fit the expert backing cache and at least ten hot experts per layer");
   const auto hot_capacity=std::min<uint64_t>(capacity-gpu_backing_slots,512u-offload.expert_backing_slots);
   if(offload.hot>hot_capacity)
    throw std::runtime_error("Requested hot experts and backing slots exceed the GPU budget");
   if(!offload.hot)offload.hot=uint32_t(hot_capacity);
  }
  if(!offload.reference&&offload.hot<512){stream_up=g.allocate(512ull*target_experts.up+bank_padding);stream_down=g.allocate(512ull*target_experts.down+bank_padding);if(async_offload()&&!offload.shared_expert_bank){stream_up_next=g.allocate(512ull*target_experts.up+4);stream_down_next=g.allocate(512ull*target_experts.down+4);}}
  offload_selected=g.allocate(20*4);
  const auto host_hot_layers=OffloadSettings::number("MILLIE_VULKAN_HOST_HOT_LAYERS",0);
  if(host_hot_layers>layers || (host_hot_layers && !async_offload()))
   throw std::runtime_error("Host hot layers require asynchronous expert streaming and a valid layer count");
  for(uint32_t i=0;i<48;i++){
   expert_caches[i].reset(manifest.at("seeds").at(i).get<std::vector<uint32_t>>(),offload.hot);gpu_cache_ids[i].assign(offload.hot,UINT32_MAX);
   const bool host_hot=(i+1)*host_hot_layers/layers != i*host_hot_layers/layers;
   if(!offload.reference)for(bool down:{false,true}){
    auto bytes=uint64_t(offload.hot)*target_experts.stride(down)+4;
    auto& buffer=weights.at(expert_name(i,down)).buffer;
    if(host_hot){
     buffer=g.allocate(bytes,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0,false,true);
     host_hot_bytes+=buffer.allocation_bytes;
    }else buffer=g.allocate(bytes);
   }
   if(offload.expert_backing_slots){
    auto& backing=expert_backing[i];backing.experts.resize(offload.expert_backing_slots);backing.reset();
    for(bool down:{false,true}){
     const auto bytes=size_t(offload.expert_backing_slots)*target_experts.stride(down);
     if(offload.host_expert_backing){
      backing.buffers[down]=g.allocate(bytes,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0,false,true);
      host_expert_backing_bytes+=backing.buffers[down].allocation_bytes;
     }else backing.buffers[down]=g.allocate(bytes);
    }
   }
   sync_experts(i);
  }
  if(async_offload()){transfers=std::make_unique<AsyncTransfers>(g);prefetch_worker=std::make_unique<PrefetchWorker>();admission_readback=g.allocate(48*512*4,g.readback_flags());check(vkMapMemory(g.device,admission_readback.memory,0,admission_readback.size,0,&admission_mapping),"map admission");cache_map=g.allocate(48*512*4);}
  std::cerr<<"offload-config "<<J{{"budget_mib",offload.budget/(1024*1024)},{"hot_experts",offload.hot},{"shared_expert_bank",offload.shared_expert_bank},{"routing",offload.early?"early":"unrestricted"},{"bias",offload.bias},{"reference",offload.reference},{"gpu_allocated_bytes",g.device_allocated_bytes},{"host_kv_bytes",host_kv_bytes},{"promoted_hot_bytes",promoted_bytes},{"host_hot_bytes",host_hot_bytes},{"host_draft_expert_bytes",host_draft_expert_bytes},{"mtp_dense_cache_bytes",mtp_dense_cache_bytes},{"host_embedding_bytes",host_rows.resident_bytes()}}<<"\n";
 }
 // During MTP decode only hot+10*drafts slots are needed per alternating layer.
 // Keep the rest of the prefill bank live as a fast tier for host-backed hot weights.
 struct PromotedHot {uint32_t layer;bool down;Buffer host,device;};
 std::vector<PromotedHot> promoted_hot;
 uint32_t split_slots=256;
 uint64_t promoted_bytes=0;
 void copy_promoted(bool to_device){
  if(promoted_hot.empty())return;
  g.submit([&](VkCommandBuffer cmd){
   VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
   barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
   barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
   vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
   for(const auto& p:promoted_hot){
    const auto src=to_device?p.host:p.device,dst=to_device?p.device:p.host;
    VkBufferCopy region{src.offset,dst.offset,src.size};
    vkCmdCopyBuffer(cmd,src.buffer,dst.buffer,1,&region);
   }
   barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
   barrier.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
   vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,1,&barrier,0,nullptr,0,nullptr);
  });
 }
 void start_decode_pool(uint32_t drafts){
  if(!host_hot_bytes || !offload.shared_expert_bank || !OffloadSettings::number("MILLIE_VULKAN_DECODE_HOT_POOL",1))return;
  if(!promoted_hot.empty())throw std::logic_error("Decode pool already active");
  const uint32_t needed=offload.hot+10*drafts;
  if(needed>256)return;
  const auto alignment=g.properties.limits.minStorageBufferOffsetAlignment;
  auto aligned=[&](uint64_t n){return (n+alignment-1)/alignment*alignment;};
  std::array<uint64_t,2> next{};
  for(bool down:{false,true})next[down]=2*aligned(uint64_t(needed)*target_experts.stride(down)+4);
  for(uint32_t i=0;i<layers;i++){
   if(weights.at(expert_name(i,false)).buffer.device_local)continue;
   bool fits=true;
   for(bool down:{false,true}){
    const auto bank=down?stream_down:stream_up,hot=weights.at(expert_name(i,down)).buffer;
    if(next[down]>bank.size || hot.size>bank.size-next[down])fits=false;
   }
   if(!fits)break;
   for(bool down:{false,true}){
    const auto hot=weights.at(expert_name(i,down)).buffer;
    auto view=down?stream_down:stream_up;
    view.offset+=next[down];view.size=hot.size;
    next[down]+=aligned(hot.size);
    promoted_hot.push_back({i,down,hot,view});
    promoted_bytes+=hot.size;
   }
  }
  if(promoted_hot.empty())return;
  copy_promoted(true);
  for(const auto& p:promoted_hot)weights.at(expert_name(p.layer,p.down)).buffer=p.device;
  split_slots=needed;
 }
 // A canceled request may leave device views newer than the host copies.
 // The next request resets every invalidated slot from the immutable weights.
 void discard_decode_pool() noexcept{
  for(const auto& p:promoted_hot){
   weights.at(expert_name(p.layer,p.down)).buffer=p.host;
   auto& ids=gpu_cache_ids[p.layer];
   std::fill(ids.begin(),ids.end(),UINT32_MAX);
  }
  promoted_hot.clear();promoted_bytes=0;split_slots=256;
 }
 void finish_decode_pool(){
  if(promoted_hot.empty())return;
  copy_promoted(false);
  for(const auto& p:promoted_hot)weights.at(expert_name(p.layer,p.down)).buffer=p.host;
  promoted_hot.clear();promoted_bytes=0;split_slots=256;
 }
 void drain_prefetch(){for(auto&f:prefetch_tasks)if(f.valid())f.wait();}
 void acquire_prefetch(uint32_t layer){if(prefetch_tasks[layer].valid())prefetch_tasks[layer].get();}
 void wait_admission(VkFence fence){auto start=std::chrono::steady_clock::now();if(fence)check(vkWaitForFences(g.device,1,&fence,VK_TRUE,UINT64_MAX),"admission fence");prefetch_wait_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}
 ~Model(){drain_prefetch();vkDeviceWaitIdle(g.device);if(rba_read_ptr)vkUnmapMemory(g.device,rba_readback.memory);if(rba_plan_ptr)vkUnmapMemory(g.device,rba_plan.memory);if(admission_mapping)vkUnmapMemory(g.device,admission_readback.memory);for(auto&[_,host]:host_experts)if(host.mapping)vkUnmapMemory(g.device,host.pinned.memory);}
 bool async_offload()const{return offload.budget&&offload.early&&!offload.reference&&g.queue!=g.transfer_queue&&!getenv("MILLIE_VULKAN_DISABLE_ASYNC_OFFLOAD");}
 void reset_experts(){if(!offload.budget)return;for(uint32_t i=0;i<48;i++){expert_caches[i].reset(manifest.at("seeds").at(i).get<std::vector<uint32_t>>(),offload.hot);sync_experts(i);}expert_transfer_bytes=host_row_transfer_bytes=expert_backing_read_bytes=0;
  if(offload.expert_backing_slots)for(auto& backing:expert_backing)backing.reset();}
 Buffer admission(Buffer residual,uint32_t layer){auto p=prefix+"layers."+std::to_string(layer)+".mlp";auto early=hc(residual,prefix+"layers."+std::to_string(layer)+".mlp_hyper_connection",false).first;auto base=linear(early,p+".routing_projection");const auto&a=weights.at(p+".skip_router_lora_A.weight"),&b=weights.at(p+".skip_router_lora_B.weight");auto hidden=g.floats(a.shape[0]),out=g.floats(512);g.dispatch("admission_mv",{a.buffer,early,early,hidden},{a.shape[0],a.shape[1],0},a.shape[0]);g.dispatch("admission_mv",{b.buffer,hidden,base,out},{512,b.shape[1],513},512);return out;}
 VkFence submit_admission(Buffer prediction,uint32_t layer){auto dst=admission_readback;dst.offset=layer*512*4;dst.size=512*4;g.copy_host(prediction,dst,512*4);return g.flush_async();}
 Buffer backing_expert(uint32_t layer,uint32_t expert,bool down){
  if(!offload.expert_backing_slots)return {};
  auto& backing=expert_backing[layer];
  const int slot=backing.slots[expert];
  if(slot<0)return {};
  auto source=backing.buffers[down];
  source.size=target_experts.stride(down);
  source.offset=size_t(slot)*source.size;
  expert_backing_read_bytes+=source.size;
  return source;
 }
 void refresh_expert_backing(uint32_t layer,const std::array<uint32_t,512>& usage,uint32_t count,
                             std::vector<AsyncTransfers::Copy>& copies,const std::array<Buffer,2>& banks,
                             const std::array<uint32_t,512>& slots){
  auto& backing=expert_backing[layer];
  const auto& hot=expert_caches[layer];
  std::vector<uint32_t> candidates;
  candidates.reserve(512);
  for(uint32_t e=0;e<512;e++){
   backing.scores[e]=backing.scores[e]/2+usage[e]*1024/count;
   if(hot.slot[e]<0&&(usage[e]||backing.slots[e]>=0))candidates.push_back(e);
  }
  const auto keep=std::min(candidates.size(),backing.experts.size());
  std::partial_sort(candidates.begin(),candidates.begin()+keep,candidates.end(),[&](auto a,auto b){
   return backing.scores[a]==backing.scores[b]?a<b:backing.scores[a]>backing.scores[b];
  });
  candidates.resize(keep);
  std::array<bool,512> selected{};
  for(auto e:candidates)selected[e]=true;
  for(auto& e:backing.experts)if(e<512&&!selected[e]){
   backing.slots[e]=-1;
   e=UINT32_MAX;
  }
  auto free_slot=backing.experts.begin();
  for(auto e:candidates)if(backing.slots[e]<0){
   free_slot=std::find(free_slot,backing.experts.end(),UINT32_MAX);
   const size_t slot=free_slot-backing.experts.begin();
   if(free_slot==backing.experts.end())throw std::logic_error("Expert backing slot accounting failed");
   *free_slot++=e;backing.slots[e]=int(slot);
   for(bool down:{false,true}){
    const auto stride=target_experts.stride(down);
    auto src=banks[down],dst=backing.buffers[down];
    src.offset+=size_t(slots[e])*stride;dst.offset=slot*stride;src.size=dst.size=stride;
    copies.push_back({src,dst,stride});
   }
  }
 }
 void prefetch_admission(uint32_t layer,VkFence fence){
  wait_admission(fence);auto route_start=std::chrono::steady_clock::now();auto&c=expert_caches[layer];std::array<float,512> admission;memcpy(admission.data(),(const float*)admission_mapping+layer*512,sizeof(admission));c.admit(admission.data(),offload.bias);
  std::vector<Compute::Upload> copies;std::vector<AsyncTransfers::Copy> direct;std::vector<DiskCopy>requests;auto&old=gpu_cache_ids[layer];
  for(uint32_t slot=0;slot<c.physical.size();slot++)if(old[slot]!=c.physical[slot])for(bool down:{false,true}){auto name=expert_name(layer,down);size_t stride=target_experts.stride(down);auto b=weights.at(name).buffer;b.offset+=slot*stride;b.size=stride;auto cached=backing_expert(layer,c.physical[slot],down);if(cached.buffer)direct.push_back({cached,b,stride});else{if(disk)requests.push_back({b,name,c.physical[slot]});else{auto&host=host_experts.at(name);auto src=host.pinned;src.offset=size_t(c.physical[slot])*stride;src.size=stride;direct.push_back({src,b,stride});}expert_transfer_bytes+=stride;}}
  auto map=cache_map;map.offset=layer*512*4;map.size=c.physical.size()*4;copies.push_back({map,c.physical.data(),map.size});prefetch_route_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-route_start).count();cache_ready[layer]=disk?disk_transfer(requests,copies,layer,direct):transfers->upload(copies,layer,direct);old=c.physical;
 }
 void route_offloaded(Buffer local,Buffer early,uint32_t layer,uint32_t count,Buffer selected,Buffer ids,Buffer mixture,bool batch,bool record_experts=false){
  g.pause();std::vector<float>logits(size_t(count)*513),admitted;g.download(local,logits.data(),logits.size()*4);if(early.buffer){admitted.resize(size_t(count)*512);g.download(early,admitted.data(),admitted.size()*4);}
  auto&cache=expert_caches.at(layer);std::vector<uint32_t>pairs;pairs.reserve(size_t(count)*20);std::array<bool,512>needed{};
  for(uint32_t t=0;t<count;t++){
   auto chosen=cache.route(logits.data()+t*513,offload.early?(early.buffer?admitted.data()+t*512:logits.data()+t*513):nullptr,offload.bias);
   for(auto e:chosen){needed[e]=true;pairs.push_back(e);pairs.push_back(batch||offload.reference?e:uint32_t(cache.slot[e]));}
   if(record_experts)verified_experts.at(t).at(layer)=cache;
  }
  // Prefill uses a separate layer bank. Keep the physical decode cache stable
  // across chunks and synchronize its final causal contents when decode resumes.
  if(!batch)sync_experts(layer);
  if(batch&&!offload.reference&&offload.hot<512){
   std::array<int,512>cached;cached.fill(-1);for(uint32_t slot=0;slot<gpu_cache_ids[layer].size();slot++)if(gpu_cache_ids[layer][slot]<512)cached[gpu_cache_ids[layer][slot]]=slot;
   struct Copy {Buffer source,destination;size_t bytes;};std::vector<Copy>device_copies;std::vector<Compute::Upload>uploads;
   for(uint32_t e=0;e<512;e++)if(needed[e])for(bool down:{false,true}){
    size_t stride=target_experts.stride(down);auto dst=down?stream_down:stream_up;dst.offset=size_t(e)*stride;dst.size=stride;
    if(cached[e]>=0){auto src=weights.at(expert_name(layer,down)).buffer;src.offset+=size_t(cached[e])*stride;src.size=stride;device_copies.push_back({src,dst,stride});}
    else{uploads.push_back({dst,host_experts.at(expert_name(layer,down)).data()+size_t(e)*stride,stride});expert_transfer_bytes+=stride;}
   }
   g.upload_many(uploads);
   if(!device_copies.empty())g.submit([&](auto command){VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&b,0,nullptr,0,nullptr);for(auto&copy:device_copies){VkBufferCopy region{copy.source.offset,copy.destination.offset,copy.bytes};vkCmdCopyBuffer(command,copy.source.buffer,copy.destination.buffer,1,&region);}b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,nullptr,0,nullptr);});
  }
  g.upload(selected,pairs.data(),pairs.size()*4);g.resume();g.dispatch("offload_route",{local,selected,ids,mixture},{513},count);
 }
 bool stage_host_kv(uint32_t i)const{return i<layers&&host_kv_staging;}
 bool host_routing()const{return offload.budget&&(offload.hot<512||offload.early);}
 Buffer expert_buffer(uint32_t layer,bool down,bool batch=false){return offload.budget&&offload.hot<512&&batch&&!offload.reference?(async_offload()&&!offload.shared_expert_bank&&layer%2?(down?stream_down_next:stream_up_next):(down?stream_down:stream_up)):weights.at(expert_name(layer,down)).buffer;}
 J memory_stats(){uint64_t host=host_rows.resident_bytes(),misses=0;for(auto&[_,b]:host_experts)host+=b.size();for(auto&c:expert_caches)misses+=c.misses;J result={{"attention_bank_blocks_per_layer",rba_allocated},{"attention_bank_payload_bytes",uint64_t(rba_allocated)*4352*12},{"rba_policy_seconds",rba_policy_seconds},{"rba_wait_seconds",rba_wait_seconds},{"rba_score_read_bytes",rba_score_read_bytes},{"rba_queries",rba_queries},{"rba_block_loads",rba_loads},{"rba_resident_rows",rba_resident_tokens},{"rba_host_rows",rba_direct_tokens},{"gpu_allocated_bytes",g.device_allocated_bytes},{"host_kv_bytes",host_kv_bytes},{"promoted_hot_bytes",promoted_bytes},{"host_hot_bytes",host_hot_bytes},{"host_draft_expert_bytes",host_draft_expert_bytes},{"mtp_dense_cache_bytes",mtp_dense_cache_bytes},{"gpu_peak_bytes",g.device_peak_bytes},{"scratch_peak_bytes",g.scratch_high_water()},{"host_weight_bytes",host},{"expert_transfer_bytes",expert_transfer_bytes},{"embedding_transfer_bytes",host_row_transfer_bytes},{"prefetch_route_seconds",prefetch_route_seconds},{"prefetch_wait_seconds",prefetch_wait_seconds},{"async_record_seconds",g.async_record_seconds},{"async_submit_seconds",g.async_submit_seconds},{"async_wait_seconds",g.async_wait_seconds},{"command_recordings",g.command_recordings},{"command_replays",g.command_replays},{"transfer_pack_seconds",transfers?transfers->pack_seconds:0},{"transfer_submit_seconds",transfers?transfers->submit_seconds:0},{"transfer_wait_seconds",transfers?transfers->wait_seconds:0},{"cache_misses",misses},{"expert_backing_slots",offload.expert_backing_slots},{"host_expert_backing_bytes",host_expert_backing_bytes},{"expert_backing_read_bytes",expert_backing_read_bytes},{"hot_experts",offload.hot},{"shared_expert_bank",offload.shared_expert_bank},{"routing",offload.early?"early":"unrestricted"}};if(disk){auto d=disk->stats();
  if(embedding_disk){
   const auto embedding=embedding_disk->stats();
   result["embedding_disk_read_bytes"]=embedding.read_bytes;
   result["disk_embedding_cache_limit_bytes"]=embedding.capacity;
   d.resident+=embedding.resident;d.peak+=embedding.peak;d.capacity+=embedding.capacity;
   d.hits+=embedding.hits;d.misses+=embedding.misses;
   d.read_bytes+=embedding.read_bytes;d.read_seconds+=embedding.read_seconds;
  }
  result["disk_cache_bytes"]=d.resident;result["disk_cache_peak_bytes"]=d.peak;result["disk_cache_limit_bytes"]=d.capacity;result["disk_page_hits"]=d.hits;result["disk_page_misses"]=d.misses;result["disk_read_bytes"]=d.read_bytes;result["disk_read_seconds"]=d.read_seconds;result["disk_direct_io"]=true;result["disk_block_bytes"]=offload.disk_block;result["disk_transfer_chunk_bytes"]=offload.disk_transfer;result["host_weight_bytes"]=host+d.resident;}return result;}
 std::vector<HostRows::Request> host_row_requests(const std::vector<uint32_t>&tokens){
  std::vector<HostRows::Request> requests;requests.reserve(tokens.size()*17);
  for(uint32_t index=0;index<tokens.size();index++){
   history.push_back(tokens[index]);requests.push_back({prefix+"embed_tokens.weight",tokens[index],index*2560});
   uint64_t t[3]={tokens[index],248044,248044};for(int j=1;j<=2;j++){int at=int(history.size())-1-j;if(at>=0&&std::find(history.begin()+at,history.end()-1,248044)==history.end()-1)t[j]=history[at];}
   uint32_t head=0;for(int order:{2,3}){uint64_t hash=t[0]*multipliers[0];for(int j=1;j<order;j++)hash^=t[j]*multipliers[j];for(int h=(order-2)*8;h<(order-1)*8;h++){
    uint64_t id=hash%vocab_sizes[h]+offsets[h];auto it=std::upper_bound(shards.begin(),shards.end(),std::make_pair(id,std::string(1,char(127))));if(it==shards.begin())throw std::runtime_error("PLE shard missing");--it;
    requests.push_back({it->second,uint32_t(id-it->first),uint32_t(tokens.size()*2560+index*2560+head++*160)});
   }}
  }return requests;
 }
 void upload_host_rows(const HostRows::Packet&p,Buffer packet,Buffer entries){g.upload(packet,p.bytes.data(),p.bytes.size());g.upload(entries,p.entries.data(),p.entries.size()*4);host_row_transfer_bytes+=p.bytes.size()+p.entries.size()*4;}
 void decode_host_rows(Buffer packet,Buffer entries,Buffer output,uint32_t count){g.dispatch("host_rows",{packet,entries,entries,output},{count},std::min(count,65535u),(count+65534)/65535);}
 void combine(const std::string&name,const std::vector<std::string>&parts,uint32_t alignment=1){auto first=weights.at(parts.front()+".weight");uint32_t columns=first.shape[1],rows=0;std::vector<Weight> inputs;std::vector<size_t> offsets,sizes;size_t bytes=0;bool all_bf16=true;
  for(auto&part:parts){auto w=weights.at(part+".weight");if(w.kind!=first.kind||w.shape[1]!=columns||w.shape.size()!=2)throw std::runtime_error("Incompatible projection group");size_t size=(w.kind=="raw"||w.kind=="raw_bf16")?size_t(w.shape[0])*columns*(w.kind=="raw_bf16"?2:4):size_t(w.shape[0])*columns/512*290;uint32_t padded=(w.shape[0]+alignment-1)/alignment*alignment;all_bf16=all_bf16&&w.bf16;inputs.push_back(w);offsets.push_back(bytes);sizes.push_back(size);rows+=padded;bytes+=(w.kind=="raw"||w.kind=="raw_bf16")?size_t(padded)*columns*(w.kind=="raw_bf16"?2:4):size_t(padded)*columns/512*290;}
  auto joined=g.allocate(bytes+4);g.submit([&](auto c){vkCmdFillBuffer(c,joined.buffer,0,joined.size,0);VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;vkCmdPipelineBarrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);for(size_t i=0;i<inputs.size();i++){VkBufferCopy region{inputs[i].buffer.offset,offsets[i],sizes[i]};vkCmdCopyBuffer(c,inputs[i].buffer.buffer,joined.buffer,1,&region);}barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;vkCmdPipelineBarrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);});
  for(size_t i=0;i<parts.size();i++){g.release(inputs[i].buffer);weights.erase(parts[i]+".weight");}weights.emplace(name+".weight",Weight{joined,{rows,columns},first.kind,all_bf16});
 }
 Buffer slice(Buffer b,uint32_t offset,uint32_t count){b.offset+=size_t(offset)*4;b.size=size_t(count)*4;return b;}
 std::vector<uint8_t> read(const std::string&name){auto d=manifest.at("tensors").at(name);std::vector<uint8_t>b(d.at("nbytes").get<size_t>());file.seekg(d.at("offset").get<uint64_t>());file.read((char*)b.data(),b.size());if(!file)throw std::runtime_error("Tensor read failed: "+name);return b;}
 void persistent(uint32_t i,const std::string&name,size_t n){
  const bool host=offload.host_kv&&i<layers&&(name=="k"||name=="v");
  auto b=host?g.allocate(n,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0,false,true):g.allocate(n);
  if(host)host_kv_bytes+=b.allocation_bytes;
  g.zero(b);state[i][name]=b;
 }
 Buffer weight(const std::string&name){return weights.at(name+".weight").buffer;}
 Buffer op(uint32_t code,uint32_t n,uint32_t k,uint32_t m,Buffer a,Buffer b={},Buffer c={},uint32_t offset=0,uint32_t flag=0,uint32_t pos=0){auto out=g.floats(n);if(!b.buffer)b=a;if(!c.buffer)c=a;g.dispatch("ops",{a,b,c,out},{code,n,k,m,offset,0,pos,flag},(n+127)/128);return out;}
 Buffer norm(Buffer x,uint32_t n,uint32_t group,const std::string&name,bool shift=true){auto out=g.floats(n);const auto& w=weights.at(name+".weight");uint32_t wn=w.buffer.size/4;uint32_t parts=group>=1024&&n/group<=48&&!getenv("MILLIE_VULKAN_DISABLE_SPLIT_RMS")?8u:1u;g.dispatch("rms",{x,w.buffer,x,out},{n/group,group,wn,uint32_t(shift)},n/group,parts);return out;}
 std::string decode_kernel(uint32_t cols)const{
  auto it=specialized_kernels.find(cols);return it==specialized_kernels.end()?"q4_mv":it->second;
 }
 std::string expert_kernel(uint32_t rows,uint32_t cols)const{
  auto it=expert_kernels.find({rows,cols});return it==expert_kernels.end()?"expert_tensor":it->second;
 }
 Buffer linear(Buffer x,const std::string&name){
  const auto& w=weights.at(name+".weight");uint32_t rows=w.shape[0],cols=w.shape[1];auto out=g.floats(rows);
  if(w.kind=="raw"||w.kind=="raw_bf16"){
   bool packed=w.kind=="raw_bf16"&&cols%512==0&&!getenv("MILLIE_VULKAN_DISABLE_RAW_BLOCK_LOADS");
   g.dispatch(packed?"raw_bf16_block":w.kind=="raw_bf16"?"raw_bf16_mv":"raw_mv",{w.buffer,x,x,out},{rows,cols},rows);
  }
  else{
   bool wide=w.kind=="q4"&&rows<=352&&cols>=2560;
   auto kernel=wide?std::string("q4_wide"):w.kind=="q4"?decode_kernel(cols):std::string("packed_mv");
   g.dispatch(kernel,{w.buffer,x,zero_id,out},{rows,cols,0,0,w.kind=="q4g16"?4u:3u,1},wide?rows:(rows+3)/4);
  }
  return out;
 }
 Buffer row(const std::string&name,uint32_t index){const auto& w=weights.at(name);auto out=g.floats(w.shape.back());g.dispatch("row",{w.buffer,w.buffer,w.buffer,out},{w.shape.back(),index,embedding_encoding(w.kind),0},(w.shape.back()+127)/128);return out;}
 std::pair<Buffer,Buffer> hc_reference(Buffer x,const std::string&p,bool inject=true){auto normalized=norm(x,10240,2560,p+".hc_norm");auto projected=linear(normalized,p+(inject?".combined_projection":".input_mix_weight_down"));auto mix=op(2,320,0,0,projected);mix=op(3,10240,0,0,linear(mix,p+".input_mix_weight_up"));auto out=op(12,2560,0,4,mix,normalized);Buffer injection{};if(inject)injection=op(13,4,0,0,projected,{},{},320);return {out,injection};}
 std::pair<Buffer,Buffer> hc(Buffer x,const std::string&p,bool inject=true,Buffer normalized={}){if(getenv("MILLIE_VULKAN_DISABLE_FUSED_HC"))return hc_reference(x,p,inject);if(!normalized.buffer)normalized=norm(x,10240,2560,p+".hc_norm");const auto& down=weights.at(p+((inject||weights.count(p+".combined_projection.weight"))?".combined_projection.weight":".input_mix_weight_down.weight"));auto projected=g.floats(down.shape[0]);g.dispatch("hc_down",{down.buffer,normalized,zero_id,projected},{down.shape[0],down.shape[1],0,0,3,1},down.shape[0]);const auto& up=weights.at(p+".input_mix_weight_up.weight");auto out=g.floats(2560);g.dispatch("hc_up",{up.buffer,projected,normalized,out},{2560,320,up.kind=="q4g16"?4u:3u},2560);return {out,inject?slice(projected,320,4):Buffer{}};}
 // Write the residual and its next normalization together, keeping all BF16
 // boundaries and the original 256-lane RMS reduction order.
 std::pair<Buffer,Buffer> residual_normalized(Buffer x,Buffer injection,Buffer update,const std::string&next){
  if(getenv("MILLIE_VULKAN_DISABLE_FUSED_RESIDUAL_NORM")||getenv("MILLIE_VULKAN_DISABLE_FUSED_HC"))return {op(4,10240,2560,0,x,injection,update),{}};
  auto residual=g.floats(10240),normalized=g.floats(10240);const auto& w=weights.at(next+".hc_norm.weight");
  uint32_t parts=getenv("MILLIE_VULKAN_DISABLE_SPLIT_RMS")?1u:8u;
  g.dispatch("residual_norm",{x,w.buffer,injection,update,residual,normalized},{4,2560,uint32_t(w.buffer.size/4),1},4,parts);
  return {residual,normalized};
 }
 void restore_expert_cache(uint32_t layer,const ExpertCache& checkpoint){
  auto& cache=expert_caches.at(layer);
  const auto misses=cache.misses;
  cache=checkpoint;
  cache.misses=misses;
  // Keep the device slot map as-is. The next route refreshes changed slots.
 }
 Buffer moe(Buffer x,uint32_t layer,Buffer early={}){auto p=prefix+"layers."+std::to_string(layer)+".mlp";auto routing=linear(x,p+".routing_projection");auto logits=slice(routing,0,512);auto ids=g.floats(10),mixture=g.floats(10);Buffer input;
  if(g.is_async()){
   if(layer==0){auto fence=submit_admission(routing,0);prefetch_tasks[0]=prefetch_worker->submit([this,fence]{prefetch_admission(0,fence);});}acquire_prefetch(layer);
   g.depend_async(cache_ready[layer]);cache_ready[layer]={};auto map=cache_map;map.offset=layer*512*4;map.size=offload.hot*4;
   g.dispatch("route",{routing,map,ids,mixture},{offload.hot,10,513},1);input=op(15,2560,0,0,x);
  }
  else if(layer<layers&&host_routing()){route_offloaded(routing,early,layer,1,offload_selected,ids,mixture,false);input=op(15,2560,0,0,x);}
  else if(getenv("MILLIE_VULKAN_DISABLE_FUSED_ROUTE_PREPARE")){g.dispatch("route",{logits,residents,ids,mixture},{512,10},1);input=op(15,2560,0,0,x);}
  else{input=g.floats(2560);g.dispatch("route_prepare",{logits,residents,ids,mixture,x,input},{512,10,0,2560},21);}
  const auto format=layer<layers?target_experts:expert_layout(weights.at(p+".experts.gate_up_proj").kind);
  Buffer routed;if(g.properties.limits.maxComputeWorkGroupInvocations>=320&&g.properties.limits.maxComputeWorkGroupSize[0]>=320&&!getenv("MILLIE_VULKAN_DISABLE_FUSED_EXPERTS")){auto act=g.floats(6400);g.dispatch("expert_gate_act",{weights.at(p+".experts.gate_up_proj").buffer,input,ids,act},{1280,2560,format.up,0,format.encoding,10},320,10);routed=g.floats(2560);g.dispatch("expert_down_mix",{weights.at(p+".experts.down_proj").buffer,act,ids,routed,mixture},{2560,640,format.down,1,format.encoding,10},2560);}else{auto up=g.floats(10*1280);g.dispatch("packed_mv",{weights.at(p+".experts.gate_up_proj").buffer,input,ids,up},{1280,2560,format.up,0,format.encoding,10},320,10);auto act=op(6,10*640,640,0,up),down=g.floats(10*2560);g.dispatch("packed_mv",{weights.at(p+".experts.down_proj").buffer,act,ids,down},{2560,640,format.down,1,format.encoding,10},640,10);routed=op(7,2560,0,10,down,mixture);}auto shared_projection=linear(x,p+".shared_projection"),shared_activation=op(18,640,0,0,shared_projection),shared=linear(shared_activation,p+".shared_expert.down_proj");
  if(getenv("MILLIE_VULKAN_TRACE"))for(auto&entry:std::vector<std::pair<Buffer,std::string>>{{routing,"routing"},{mixture,"mixture"},{routed,"routed"},{shared_projection,"shared_projection"},{shared_activation,"shared_activation"},{shared,"shared"}})trace(entry.first,entry.second+"_"+std::to_string(layer));
  return op(9,2560,0,0,routed,shared,slice(routing,512,1));}
 Buffer delta_attention(Buffer x,uint32_t i){
  auto p=prefix+"layers."+std::to_string(i)+".linear_attn";
  auto combined=linear(x,p+".combined_projection");
  auto qkv=slice(combined,0,10240),z=slice(combined,10240,6144);
  auto conv=g.floats(10240),normalized=g.floats(4096),gb=g.floats(96);
  if(getenv("MILLIE_VULKAN_DISABLE_FUSED_CONV_NORM")){
   g.dispatch("delta_prepare",{qkv,weight(p+".conv1d"),state[i].at("conv"),conv},{0,10240},80);
   g.dispatch("delta_prepare",{conv,conv,conv,normalized},{1},8);
   auto a=slice(combined,16384,48),b=slice(combined,16448,48);
   g.dispatch("delta_prepare",{a,b,b,gb,weights.at(p+".A_log").buffer,weights.at(p+".dt_bias").buffer},{2},1);
  }else{
   g.dispatch("delta_conv_norm",{combined,weight(p+".conv1d"),state[i].at("conv"),conv,normalized,gb,weights.at(p+".A_log").buffer,weights.at(p+".dt_bias").buffer},{1},57);
  }
  auto out=g.floats(6144);
  g.dispatch("delta",{normalized,conv,gb,out,state[i].at("recurrent")},{},32,48);
  auto y=g.floats(6144);g.dispatch("delta_prepare",{out,weight(p+".norm"),z,y},{3},12);
  return linear(y,p+".out_proj");
 }
 Buffer rotate(Buffer x,uint32_t n,uint32_t group){auto out=g.floats(n);g.dispatch("hadamard",{x,x,x,out},{group},n/group);return out;}
 // Stable scratch capacities let adjacent decode positions reuse bindings and commands.
 // Kernels still consume only completed blocks and the active unpooled tail.
 Buffer qsa(Buffer projection,uint32_t i,const std::string&p){uint32_t blocks=(position+1)/4;if(getenv("MILLIE_VULKAN_DISABLE_FUSED_QSA_PREPARE")){g.dispatch("qsa",{projection,state[i].at("index_tail"),projection,projection},{0,position},1);auto pool_mark=g.checkpoint();if(position%4==3){auto pooled=g.floats(128);g.dispatch("qsa",{projection,state[i].at("index_tail"),projection,pooled},{1},1);auto key=op(14,128,128,0,norm(pooled,128,128,p+".k_layernorm"),{}, {},0,0,position-3);g.dispatch("qsa",{key,key,key,state[i].at("index_keys")},{4,blocks-1},1);}g.rewind(pool_mark);}else g.dispatch("qsa_prepare",{projection,state[i].at("index_tail"),weight(p+".k_layernorm"),state[i].at("index_keys")},{position},1);
  if(position<2048||use_rba(i))return {};auto q=slice(projection,0,512);q=op(14,512,128,0,norm(q,512,128,p+".q_layernorm"),{},{},0,0,position);uint32_t count=(blocks+1023)/1024*1024;auto scores=g.floats(count*2);if(g.matrix_cm2&&!getenv("MILLIE_VULKAN_DISABLE_QSA_MATRIX")){auto mark=g.checkpoint();auto dots=g.floats(size_t((context+3)/4)*4);g.dispatch("batch_qsa_matrix",{q,q,state[i].at("index_keys"),dots},{1,blocks},1,(blocks+63)/64);g.dispatch("batch_qsa_reduce",{dots,dots,dots,scores},{position,count,blocks},(count+127)/128);g.rewind(mark);}else g.dispatch("qsa",{q,q,state[i].at("index_keys"),scores},{2,position,blocks,count},(count+127)/128);uint32_t groups=(count+1023)/1024;auto top=g.floats(groups*512*2);g.dispatch("qsa_top",{scores,scores,scores,top},{0,count,groups},groups);while(groups>1){auto next=g.floats(((groups+1)/2)*512*2);g.dispatch("qsa_top",{top,top,top,next},{1,0,groups},(groups+1)/2);top=next;groups=(groups+1)/2;}scores=top;auto ids=g.floats(2051);g.dispatch("qsa_ids",{scores,scores,scores,ids},{position+1},1);return ids;
 }
 Buffer full_attention(Buffer x,uint32_t i,bool cache_only=false){auto p=prefix+"layers."+std::to_string(i)+".self_attn";auto qg=linear(x,p+".q_proj"),kp=linear(x,p+".k_proj"),v=linear(x,p+".v_proj");Buffer q,k,gate;
  if(getenv("MILLIE_VULKAN_DISABLE_ATTENTION_PREPARE")){q=op(16,6144,256,0,qg);gate=op(16,6144,256,0,qg,{},{},256);q=rotate(op(14,6144,256,0,norm(q,6144,256,p+".q_norm"),{},{},0,0,position),6144,256);k=rotate(op(14,512,256,0,norm(kp,512,256,p+".k_norm"),{},{},0,0,position),512,256);}
  else{q=g.floats(6144);gate=g.floats(6144);k=g.floats(512);auto qw=weight(p+".q_norm"),kw=weight(p+".k_norm");g.dispatch("attention_prepare",{qg,qw,qg,q,gate},{position,1,uint32_t(qw.size/4)},24);g.dispatch("attention_prepare",{kp,kw,kp,k,k},{position,0,uint32_t(kw.size/4)},2);}
  v=rotate(v,512,64);g.dispatch("q8_pack",{k,k,k,state[i].at("k")},{context,position},2);g.dispatch("q8_pack",{v,v,v,state[i].at("v")},{context,position},2);auto projection=linear(x,p+".indexer.index_qk_proj");auto chosen=qsa(projection,i,p+".indexer");if(cache_only)return {};
  auto out=g.floats(6144);auto ids=chosen.buffer?chosen:zero_id;
  AttentionPayload payload{state[i].at("k"),state[i].at("v"),context};
  const bool gathered=stage_host_kv(i);
  if(use_rba(i))payload=rba_payload(i,projection,payload.k,payload.v,position,1);else if(gathered)payload=gather_attention_payload(g,payload.k,payload.v,ids,position+1,context,1);
  if(g.attention_cm2&&position>=511)matrix_attention(g,q,payload.k,payload.v,ids,out,position+1,payload.pitch,1,false,gathered);
  else{
   uint32_t selected=(chosen.buffer||use_rba(i))?2048+(position+1)%4:position+1,parts=(selected+63)/64;
   auto partial=g.floats(24*parts*257);
   g.dispatch("attend",{q,payload.k,payload.v,partial,ids},{position+1,payload.pitch,selected,parts,chosen.buffer?1u:0u,gathered?1u:0u},(parts+3)/4,24);
   g.dispatch("merge",{partial,partial,partial,out},{parts},2,24);
  }
  return linear(op(17,6144,0,0,rotate(out,6144,64),gate),p+".o_proj");
 }
 void prepare_draft_embeddings(const uint32_t* tokens,uint32_t count,Buffer packet,Buffer entries){
  std::vector<HostRows::Request> requests;requests.reserve(count);
  for(uint32_t i=0;i<count;i++)requests.push_back({prefix+"embed_tokens.weight",tokens[i],i*2560});
  upload_host_rows(host_rows.gather(requests),packet,entries);
 }
 Buffer ple(Buffer x){auto p=prefix+"layers.1.ple";uint64_t t[3]={history.back(),248044,248044};for(int j=1;j<=2;j++){int idx=int(history.size())-1-j;if(idx>=0&&std::find(history.begin()+idx,history.end()-1,248044)==history.end()-1)t[j]=history[idx];}auto emb=host_embeddings?slice(host_row_output,2560,2560):g.floats(2560);uint32_t head=0;if(!host_embeddings)for(int order:{2,3}){uint64_t z=t[0]*multipliers[0];for(int j=1;j<order;j++)z^=t[j]*multipliers[j];for(int h=(order-2)*8;h<(order-1)*8;h++){uint64_t id=z%vocab_sizes[h]+offsets[h];auto it=std::upper_bound(shards.begin(),shards.end(),std::make_pair(id,std::string(1,char(127))));if(it==shards.begin())throw std::runtime_error("PLE shard missing");--it;const auto& w=weights.at(it->second);g.dispatch("row",{w.buffer,w.buffer,w.buffer,emb},{160,uint32_t(id-it->first),embedding_encoding(w.kind),head++*160},2);}}
  auto key=norm(linear(emb,p+".key_proj"),10240,2560,p+".norm_key"),query=norm(x,10240,2560,p+".norm_query"),value=linear(emb,p+".value_proj"),gv=g.floats(10240);g.dispatch("ple",{key,query,value,gv},{0},1);auto cv=norm(gv,10240,2560,p+".norm_conv"),out=g.floats(10240);g.dispatch("ple",{x,gv,cv,out,state[1].at("ple"),weight(p+".conv1d")},{1,10240},80);return out;
 }
 void use_release_logits(bool enabled){
  if(enabled&&weights.at("lm_head.weight").shape.at(0)!=248320)
   throw std::runtime_error("Release sampling requires 248320 output logits");
  logit_width=enabled?248320:248077;
 }
 void profile(bool enabled){g.enable_profile(enabled);}
 void storage_case(bool cold){for(auto* cache:{disk.get(),embedding_disk.get()})if(cache){
  if(cold)cache->clear();
  cache->reset_stats();
 }}
 void reset(){reset_experts();g.submit([&](auto c){for(auto&layer:state)for(auto&[name,b]:layer)vkCmdFillBuffer(c,b.buffer,b.offset,b.size,0);VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;vkCmdPipelineBarrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);});position=0;history.clear();traces.clear();}
 std::vector<float> step(uint32_t token,std::vector<float>* hidden=nullptr,uint32_t* selection=nullptr){
  if(selection&&!mtp_dense_ready)throw std::runtime_error("Greedy selection requires initialized kernels");
  if(position>=context)throw std::runtime_error("Context exhausted");
  if(host_embeddings){auto packet=host_rows.gather(host_row_requests({token}));upload_host_rows(packet,host_row_packet,host_row_entries);}else history.push_back(token);
  if(async_offload()){transfers->begin();g.begin_async();}else g.begin();if(host_embeddings)decode_host_rows(host_row_packet,host_row_entries,host_row_output,17);
  auto x=op(0,10240,2560,0,host_embeddings?slice(host_row_output,0,2560):row(prefix+"embed_tokens.weight",token));Buffer normalized{},early{};trace(x,"embedding");
  for(uint32_t i=0;i<layers;i++){
   if(i%4==2&&use_rba(i+1)){
    auto mark=g.checkpoint();auto p=prefix+"layers."+std::to_string(i+1)+".";
    auto mixed=hc(x,p+"attn_hyper_connection",false).first;
    auto forecast=linear(mixed,p+"self_attn.indexer.index_qk_proj");
    g.copy(forecast,rba_layers[i/4].early,640*4);g.rewind(mark);
   }
   if(i==1){x=ple(x);normalized={};trace(x,"ple");}
   auto p=prefix+"layers."+std::to_string(i)+".";
   auto h=hc(x,p+"attn_hyper_connection",true,normalized);trace(h.first,"attn_in_"+std::to_string(i));
   auto attention=i%4==3?full_attention(h.first,i):delta_attention(h.first,i);trace(attention,"attn_out_"+std::to_string(i));
   auto residual=residual_normalized(x,h.second,attention,p+"mlp_hyper_connection");x=residual.first;
   Buffer next_early=offload.early&&i+1<layers?admission(x,i+1):Buffer{};
   VkFence next_admission=async_offload()&&next_early.buffer?submit_admission(next_early,i+1):VK_NULL_HANDLE;
   if(next_admission)prefetch_tasks[i+1]=prefetch_worker->submit([this,i,next_admission]{prefetch_admission(i+1,next_admission);});
   h=hc(x,p+"mlp_hyper_connection",true,residual.second);trace(h.first,"moe_in_"+std::to_string(i));
   auto y=moe(h.first,i,early);early=next_early;trace(y,"moe_out_"+std::to_string(i));
   // PLE modifies the next layer's input before normalization.
   if(i==0){x=op(4,10240,2560,0,x,h.second,y);normalized={};}
   else{
    auto next=i+1<layers?prefix+"layers."+std::to_string(i+1)+".attn_hyper_connection":prefix+"hyper_connection_mixer";
    residual=residual_normalized(x,h.second,y,next);x=residual.first;normalized=residual.second;
   }
   trace(x,"residual_"+std::to_string(i));
   if(next_admission)g.flush_async();
  }
  auto y=hc(x,prefix+"hyper_connection_mixer",false,normalized).first;auto logits=linear(y,"lm_head");std::vector<float> result;
  if(selection){
   auto chosen=greedy_tokens(g,logits,248077,weights.at("lm_head.weight").shape[0],1);auto packed=g.floats(4+(hidden?10240:0));std::vector<uint32_t>host(4+(hidden?10240:0));
   g.copy(chosen,packed,16);if(hidden)g.copy(x,packed,10240*4,0,16);g.finish_readback(packed,host.data(),host.size()*4);*selection=greedy_id(host.data(),248077);
   if(hidden){hidden->resize(10240);memcpy(hidden->data(),host.data()+4,10240*4);}
  }else{result.resize(logit_width);
  if(getenv("MILLIE_VULKAN_DISABLE_FUSED_READBACK")){g.finish();auto start=std::chrono::steady_clock::now();g.download(logits,result.data(),result.size()*4);g.readback_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}
  else g.finish_readback(logits,result.data(),result.size()*4);
  if(getenv("MILLIE_VULKAN_TIMING"))std::cerr<<"step-time position="<<position<<" record="<<g.record_seconds<<" execute="<<g.execute_seconds<<" readback="<<g.readback_seconds<<"\n";
  if(hidden){hidden->resize(10240);g.download(x,hidden->data(),10240*4);}
  }
  if(transfers)transfers->retire();save_traces();g.release_temporaries();position++;return result;
 }

 std::vector<std::pair<std::string,Buffer>> traces;
 void trace(Buffer b,const std::string&label){if(getenv("MILLIE_VULKAN_TRACE")){const char*at=getenv("MILLIE_VULKAN_TRACE_POSITION");if(!at||position==std::stoul(at))traces.push_back({label,b});}}
 void save_traces(){const char*dir=getenv("MILLIE_VULKAN_TRACE");if(!dir)return;std::filesystem::create_directories(dir);for(auto&[label,b]:traces){std::vector<char> data(b.size);g.download(b,data.data(),data.size());std::ofstream f(std::string(dir)+"/"+std::to_string(position)+"-"+label+".f32",std::ios::binary);f.write(data.data(),data.size());}traces.clear();}
};
}
