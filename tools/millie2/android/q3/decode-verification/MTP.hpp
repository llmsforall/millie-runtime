#pragma once
#include "../native-hexagon/Model.hpp"
#include "MTPAttentionState.hpp"
namespace millie_htp {
class MTP {
 Model&m;Runtime&r;std::array<std::unique_ptr<Context>,2> banks;std::array<ggml_tensor*,2> tensors{};
 struct ExpertBacking {int fd=-1;size_t bytes=0;~ExpertBacking(){if(fd>=0)::close(fd);}};
 std::array<ExpertBacking,2> expert_backing;
 // Declared after banks/backing so its destructor joins before those resources are released.
 std::future<double> expert_restore_pending;double expert_restore_allocation=0;

public:
 std::vector<uint32_t>draft_selected_blocks;void begin_round(){draft_selected_blocks.clear();}
 std::unique_ptr<GPUSelectorKeys>gpu_index;
 struct State {Vec keys,values,tail,index;};State state;std::unique_ptr<ResidentAttention> attention;std::unique_ptr<DiskKV>disk;PackedIndexStore packed_index;bool packed_active=false;KVLogicalCache logical_cache;
 MTP(Model&model,const std::string&dir):m(model),r(m.runtime){
  std::ifstream meta(dir+"/manifest.json"),file(dir+"/weights.bin",std::ios::binary);J manifest;meta>>manifest;
  for(auto&[original,d]:manifest.items()){
   std::string name=original;if(name.rfind("mtp.layers.0.",0)==0)name="mtp.layers.47."+name.substr(13);
   auto bytes=std::vector<uint8_t>(d.at("nbytes").get<size_t>());file.seekg(d.at("offset").get<size_t>());file.read((char*)bytes.data(),bytes.size());if(!file)throw std::runtime_error("MTP asset read");
   r.manifest["tensors"][name]=d;r.external_weights.emplace(name,std::move(bytes));
  }
  for(unsigned down=0;down<2;down++){
   auto name=std::string("mtp.layers.47.mlp.experts.")+(down?"down_proj":"gate_up_proj");auto &packed=r.external_weights.at(name);auto q=ternary_to_q2(packed.data(),packed.size(),4);
   banks[down]=std::make_unique<Context>();auto&c=*banks[down];auto*w=ggml_new_tensor_3d(c.ctx,GGML_TYPE_Q2_0,down?640:2560,down?2560:1280,512);c.allocate(r.ops.backend);ggml_backend_buffer_set_usage(c.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
   if(ggml_nbytes(w)!=q.size())throw std::runtime_error("MTP Q2 size");ggml_backend_tensor_set(w,q.data(),0,q.size());tensors[down]=w;r.external_weights.erase(name);
  }
 }
 // Cache construction uses only the MTP attention projections. Its immutable expert banks
 // may be parked on anonymous native-format backing files while target prefill runs.
 void park_experts(){
  wait_expert_restore();
  if(!tensors[0]&&!tensors[1])return;
  if(!tensors[0]||!tensors[1])throw std::runtime_error("Partial MTP expert bank state");
  auto started=Clock::now();ggml_backend_synchronize(r.ops.backend);
  for(unsigned down=0;down<2;down++){
   auto&back=expert_backing[down];if(back.fd>=0)continue;
   const char*directory=getenv("MILLIE_HEXAGON_DISK_KV_DIR");if(!directory)throw std::runtime_error("MTP expert parking requires a backing directory");
   std::string pattern=std::string(directory)+"/millie-mtp-native-XXXXXX";std::vector<char>path(pattern.begin(),pattern.end());path.push_back(0);
   back.fd=mkstemp(path.data());if(back.fd<0)throw std::runtime_error("MTP backing create");
   if(unlink(path.data()))throw std::runtime_error("MTP backing unlink");
   back.bytes=ggml_nbytes(tensors[down]);std::vector<uint8_t>buffer(std::min(back.bytes,size_t(16*1024*1024)));
   for(size_t offset=0;offset<back.bytes;){size_t size=std::min(buffer.size(),back.bytes-offset);memcpy(buffer.data(),static_cast<const uint8_t*>(tensors[down]->data)+offset,size);
    size_t written=0;while(written<size){auto n=::pwrite(back.fd,buffer.data()+written,size-written,offset+written);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("MTP backing write");written+=size_t(n);}offset+=size;
   }
   if(fdatasync(back.fd))throw std::runtime_error("MTP backing sync");
   posix_fadvise(back.fd,0,back.bytes,POSIX_FADV_DONTNEED);
  }
  // Cached routed graphs hold weight-tensor pointers; erase only graphs belonging to these banks.
  r.forget_routed_weights(tensors[0],tensors[1]);
  tensors={};for(auto&bank:banks)bank.reset();r.phases["mtp_expert_park"]+=seconds(started);
 }
 void wait_expert_restore(){
  if(!expert_restore_pending.valid())return;
  auto started=Clock::now();double work=expert_restore_pending.get();
  r.phases["mtp_expert_restore_wait"]+=seconds(started);
  r.phases["mtp_expert_restore"]+=expert_restore_allocation+work;expert_restore_allocation=0;
 }
 void begin_expert_restore(){
  if(expert_restore_pending.valid())return;
  if(tensors[0]&&tensors[1])return;
  if(tensors[0]||tensors[1])throw std::runtime_error("Partial MTP expert bank restore");
  auto started=Clock::now();std::array<uint8_t*,2>destinations{};std::array<int,2>fds{};std::array<size_t,2>sizes{};
  for(unsigned down=0;down<2;down++){
   auto&back=expert_backing[down];if(back.fd<0||!back.bytes)throw std::runtime_error("Missing MTP expert backing");
   banks[down]=std::make_unique<Context>();auto&c=*banks[down];auto*w=ggml_new_tensor_3d(c.ctx,GGML_TYPE_Q2_0,down?640:2560,down?2560:1280,512);
   c.allocate(r.ops.backend);ggml_backend_buffer_set_usage(c.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
   if(ggml_nbytes(w)!=back.bytes||!w->data)throw std::runtime_error("MTP native backing extent");
   using MarkNative=bool(*)(ggml_tensor*);static void*lib=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_LOCAL);
   static auto mark=lib?reinterpret_cast<MarkNative>(dlsym(lib,"ggml_backend_hexagon_millie_native_q2")):nullptr;
   if(!mark||!mark(w))throw std::runtime_error("Restored native MTP Q2 bank");
   tensors[down]=w;destinations[down]=static_cast<uint8_t*>(w->data);fds[down]=back.fd;sizes[down]=back.bytes;
  }
  expert_restore_allocation=seconds(started);
  // No backend calls or shared stats on the worker. Cache-only MTP steps do not use these banks.
  // restore_experts() joins before the first expert graph can read the uploaded native bytes.
  expert_restore_pending=std::async(std::launch::async,[destinations,fds,sizes](){auto started=Clock::now();
   for(unsigned down=0;down<2;down++){
    for(size_t offset=0;offset<sizes[down];){size_t size=std::min(size_t(16*1024*1024),sizes[down]-offset),read=0;
     while(read<size){auto n=::pread(fds[down],destinations[down]+offset+read,size-read,offset+read);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("MTP backing read");read+=size_t(n);}offset+=size;
    }
    posix_fadvise(fds[down],0,sizes[down],POSIX_FADV_DONTNEED);
   }
   return seconds(started);
  });
 }
 void restore_experts(){begin_expert_restore();wait_expert_restore();}
 struct Checkpoint {size_t keys=0,values=0,index=0;Vec tail;size_t disk_rows=0;std::vector<uint32_t>logical_order;};
 Checkpoint checkpoint()const{return {state.keys.size(),state.values.size(),(packed_active?packed_index.size():state.index.size()),state.tail,disk?disk->size():0,logical_cache.order};}
 void restore(const Checkpoint&s){
  if(s.keys>state.keys.size()||s.values>state.values.size()||s.index>(packed_active?packed_index.size():state.index.size()))throw std::runtime_error("MTP checkpoint extends history");
  state.keys.resize(s.keys);state.values.resize(s.values);if(packed_active)packed_index.resize(s.index);else state.index.resize(s.index);state.tail=s.tail;logical_cache.order=s.logical_order;
  if(disk)disk->truncate(s.disk_rows);if(gpu_index)gpu_index->truncate(s.index/128);
  if(attention)attention->discard_after(disk?disk->size():state.keys.size()/512);
 }

 // Used only by tree canonical activation; all main-network fields restored on failure.
 template<class F>void with_attention_state(uint32_t position,F action){
  with_mtp_attention_state(m,*this,position,action);
 }
 void enable_disk_kv(){const char*dir=getenv("MILLIE_HEXAGON_DISK_KV_DIR");if(!dir)return;if(disk)throw std::runtime_error("MTP disk already enabled");disk=std::make_unique<DiskKV>(dir);disk->append(state.keys,state.values);Vec{}.swap(state.keys);Vec{}.swap(state.values);if(getenv("MILLIE_HEXAGON_PACKED_INDEX")){for(float x:state.index)packed_index.push_back(Model::pack_index_value(x));Vec{}.swap(state.index);packed_active=true;}}
 Vec moe(const Vec&x){
  restore_experts();
  const std::string p="mtp.layers.47.mlp";auto logits=m.linear(x,p+".gate");std::deque<uint32_t>all(512);std::iota(all.begin(),all.end(),0);auto chosen=millie_vk::ExpertCache::top(logits.data(),all);std::vector<int32_t>ids(chosen.begin(),chosen.end());Vec mix(10);float sum=0;for(auto id:chosen)sum+=std::exp(logits[id]-logits[chosen[0]]);for(unsigned j=0;j<10;j++)mix[j]=bf(std::exp(logits[chosen[j]]-logits[chosen[0]])/sum);
  Vec in=x;for(auto&v:in)v=hf(v);Vec out(2560);
  r.fused_routed(in,ids,tensors[0],tensors[1],{},[&](const float*y,size_t n){if(n!=25600)throw std::runtime_error("MTP expert output");for(unsigned j=0;j<2560;j++){float v=0;for(unsigned k=0;k<10;k++)v+=hf(y[k*2560+j])*mix[k];out[j]=bf(v);}});
  auto shared=r.fused_shared_expert(x,p);float gate=bf(sigmoid(shared[1][0]));for(unsigned j=0;j<2560;j++)out[j]=bf(out[j]+bf(shared[0][j]*gate));return out;
 }
 void append_batch(const std::vector<uint32_t>&tokens,const Vec&hidden,uint32_t pos){
  const size_t n=tokens.size();if(!n||hidden.size()!=n*10240)throw std::runtime_error("MTP batch hidden extent");
  Vec embedding;
  {
   PhaseTimer embedding_timer(r.phases,"mtp_batch_embedding");
   const std::string embedding_name="model.language_model.embed_tokens.weight";
   if(getenv("MILLIE_Q3_MTP_BATCH_EMBEDDINGS")&&!r.external_weights.count(embedding_name)){
    embedding.resize(n*2560);
    std::vector<std::pair<std::string,uint64_t>>requests;std::vector<size_t>destinations;requests.reserve(n);destinations.reserve(n);
    for(size_t t=0;t<n;t++){
     auto image=m.image_embeddings.find(pos+t+1);
     if(image!=m.image_embeddings.end()){
      if(image->second.size()!=2560)throw std::runtime_error("MTP image embedding extent");
      std::copy(image->second.begin(),image->second.end(),embedding.begin()+t*2560);
     }else{requests.emplace_back(embedding_name,tokens[t]);destinations.push_back(t);}
    }
    if(!requests.empty()){
     auto gathered=r.rows(requests);if(gathered.size()!=destinations.size())throw std::runtime_error("MTP gathered embedding count");
     for(size_t i=0;i<gathered.size();i++){
      if(gathered[i].size()!=2560)throw std::runtime_error("MTP gathered embedding extent");
      std::copy(gathered[i].begin(),gathered[i].end(),embedding.begin()+destinations[i]*2560);
     }
    }
    r.phases["mtp_batched_embedding_calls"]++;r.phases["mtp_batched_embedding_rows"]+=double(requests.size());
   }else{
    embedding.reserve(n*2560);for(size_t t=0;t<tokens.size();t++){auto row=m.input_embedding(tokens[t],pos+t+1);embedding.insert(embedding.end(),row.begin(),row.end());}
   }
  }
  auto e=m.linear(r.norm(embedding,"mtp.pre_fc_norm_embedding.weight",2560),"mtp.fc_embedding");auto h=m.linear(r.norm(hidden,"mtp.pre_fc_norm_hidden.weight",10240),"mtp.fc_hidden");Vec x(n*10240);
  for(size_t t=0;t<n;t++)for(unsigned j=0;j<10240;j++)x[t*10240+j]=bf(h[t*10240+j]+e[t*2560+j%2560]);
  auto a=m.hc(x,"mtp.layers.47.attn_hyper_connection");auto oldprefix=m.prefix;auto oldpos=m.position;m.prefix="mtp.";m.position=pos;swap_state();
  try{m.append_attention_cache(a.first,47);}catch(...){swap_state();m.prefix=oldprefix;m.position=oldpos;throw;}
  swap_state();m.prefix=oldprefix;m.position=oldpos;
 }
 std::pair<Vec,Vec>step(uint32_t token,const Vec&hidden,uint32_t pos,bool scores=true){
  auto phase_start=Clock::now();if(hidden.size()!=10240)throw std::runtime_error("MTP hidden extent");auto embedding=m.input_embedding(token,pos+1);auto e=m.linear(r.norm(embedding,"mtp.pre_fc_norm_embedding.weight",2560),"mtp.fc_embedding");auto h=m.linear(r.norm(hidden,"mtp.pre_fc_norm_hidden.weight",10240),"mtp.fc_hidden");Vec x(10240);for(unsigned j=0;j<10240;j++)x[j]=bf(h[j]+e[j%2560]);
  r.phases["mtp_input_fc"]+=seconds(phase_start);phase_start=Clock::now();std::vector<Vec>attention_values;auto a=(scores&&getenv("MILLIE_MTP_FUSED_ATTN"))?native_hc(r,x,"mtp.layers.47.attn_hyper_connection",true,{"mtp.layers.47.self_attn.q_proj.weight","mtp.layers.47.self_attn.k_proj.weight","mtp.layers.47.self_attn.v_proj.weight","mtp.layers.47.self_attn.indexer.index_qk_proj.weight"},&attention_values):m.hc(x,"mtp.layers.47.attn_hyper_connection");auto oldprefix=m.prefix;auto oldpos=m.position;m.prefix="mtp.";m.position=pos;swap_state();auto*old_selection=m.mtp_reuse_blocks;m.mtp_reuse_blocks=(scores&&getenv("MILLIE_MTP_REUSE_SELECTION"))?&draft_selected_blocks:nullptr;
  Vec y;try{if(!scores&&getenv("MILLIE_MTP_CACHE_APPEND_ONLY"))m.append_attention_cache(a.first,47);else y=m.attention(a.first,47,std::move(attention_values));}catch(...){m.mtp_reuse_blocks=old_selection;swap_state();m.prefix=oldprefix;m.position=oldpos;throw;}m.mtp_reuse_blocks=old_selection;swap_state();m.prefix=oldprefix;m.position=oldpos;
  r.phases["mtp_attention_cache"]+=seconds(phase_start);phase_start=Clock::now();if(!scores)return {{},{}}; // Only attention cache survives verified-context extension.
  m.add_residual(x,y,a.second);auto b=m.hc(x,"mtp.layers.47.mlp_hyper_connection");auto z=moe(b.first);m.add_residual(x,z,b.second);r.phases["mtp_mlp"]+=seconds(phase_start);phase_start=Clock::now();Vec logits;if(scores)logits=r.draft_logits(m.hc(x,"mtp.hyper_connection_mixer",false).first);r.phases["mtp_head"]+=seconds(phase_start);return {std::move(logits),std::move(x)};
 }
private:
 void swap_state(){swap_mtp_attention_state(m,*this);}
};
}
