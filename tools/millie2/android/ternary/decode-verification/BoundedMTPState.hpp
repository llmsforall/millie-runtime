#pragma once
#include "MTP.hpp"
#include "../../MTPIdentity.hpp"
#include "state-handoff/StateIO.hpp"
#include <sstream>
#include <random>

namespace millie_htp::bounded_state {
inline void check_mtp_identity(const J& header){
 const char*current=getenv("MILLIE_MTP_ASSET_MANIFEST_SHA256");
 if(!millie_benchmark::compatible_mtp_checkpoint(header.value("mtp_asset_manifest_sha256",std::string{}),current?current:""))throw std::invalid_argument("Checkpoint belongs to a different MTP head; rebuild its draft KV cache");
}
inline J identity(Model& m){
 return J{{"model_sha256",m.runtime.manifest.at("model_sha256")},{"hot",m.hot},{"bias",m.bias},
  {"yarn",Model::yarn_factor()},{"kv_bias",Model::kv_bias()},{"kv_blocks",KVLogicalCache::configured_capacity()},
  {"index_q8",getenv("MILLIE_INDEX_Q8")!=nullptr},{"index_dot8",getenv("MILLIE_INDEX_DOT8")!=nullptr},
  {"early_experts",getenv("MILLIE_HEXAGON_EARLY_EXPERT_IDS")!=nullptr},
  {"mtp_window",getenv("MILLIE_MTP_ATTENTION_WINDOW")?std::stoul(getenv("MILLIE_MTP_ATTENTION_WINDOW")):0},
  {"mtp_reuse",getenv("MILLIE_MTP_REUSE_SELECTION")!=nullptr}};
}
inline void write_floats(const std::string&dir,unsigned layer,const std::string&name,const Vec&v,size_t count){
 if(v.size()!=count)throw std::runtime_error("Bounded state float extent: "+name);
 millie_state::write(millie_state::path(dir,layer,name),v.data(),v.size()*4);
}
inline void read_floats(const std::string&dir,unsigned layer,const std::string&name,Vec&v,size_t count){
 auto bytes=millie_state::read(millie_state::path(dir,layer,name),count*4);v.resize(count);if(count)memcpy(v.data(),bytes.data(),bytes.size());
}
inline std::ifstream open_exact(const std::string&file,size_t bytes){
 std::ifstream f(file,std::ios::binary|std::ios::ate);
 if(!f||f.tellg()!=std::streamoff(bytes))throw std::runtime_error("Bounded state file extent: "+file);
 f.seekg(0);return f;
}
inline J save_attention(const std::string&dir,unsigned layer,DiskKV&disk,PackedIndexStore&keys,GPUSelectorKeys*gpu,const Vec&tail){
 const size_t rows=disk.size(),blocks=rows/4,stride=keys.q8_enabled?132:256;
 if(keys.size()!=blocks*128)throw std::runtime_error("Bounded state selector extent");
 std::ofstream kv(millie_state::path(dir,layer,"kv"),std::ios::binary);std::vector<uint8_t>buffer;
 for(size_t first=0;first<rows;first+=4096){disk.read_encoded(first,std::min(size_t(4096),rows-first),buffer);kv.write((char*)buffer.data(),buffer.size());}
 kv.close();if(!kv)throw std::runtime_error("Bounded state KV write");
 std::ofstream index(millie_state::path(dir,layer,"index"),std::ios::binary);
 std::unique_ptr<GPUSelectorMapped>mapped;if(gpu)mapped=std::make_unique<GPUSelectorMapped>(*gpu,keys,blocks);
 if(mapped&&mapped->encoded_q8()!=keys.q8_enabled)throw std::runtime_error("Bounded state GPU encoding mismatch");
 if(!mapped&&keys.base)throw std::runtime_error("Bounded state missing canonical selector prefix");
 for(size_t first=0;first<blocks;first+=4096){size_t count=std::min(size_t(4096),blocks-first);buffer.resize(count*stride);
  if(mapped)mapped->copy_encoded_rows(first,count,buffer.data());
  else if(keys.q8_enabled){for(size_t j=0;j<count;j++)memcpy(buffer.data()+j*132,keys.q8_row(first+j),132);}
  else memcpy(buffer.data(),keys.values.data()+first*128,count*256);
  index.write((char*)buffer.data(),buffer.size());
 }
 index.close();if(!index)throw std::runtime_error("Bounded state selector write");
 write_floats(dir,layer,"tail",tail,512);
 return J{{"rows",rows},{"index_q8",keys.q8_enabled}};
}
inline void load_attention(Model&m,const std::string&dir,unsigned layer,const J&meta,std::unique_ptr<DiskKV>&disk,PackedIndexStore&keys,std::unique_ptr<GPUSelectorKeys>&gpu,Vec&tail){
 const char*backing=getenv("MILLIE_HEXAGON_DISK_KV_DIR");
 if(!backing||!getenv("MILLIE_HEXAGON_PACKED_INDEX")||disk||!keys.empty())throw std::runtime_error("Bounded state load requires empty disk/packed KV");
 size_t rows=meta.at("rows"),blocks=rows/4;bool q8=meta.at("index_q8");
 if(rows>size_t(262144*Model::yarn_factor())||q8!=keys.q8_enabled)throw std::runtime_error("Bounded state attention format");
 disk=std::make_unique<DiskKV>(backing);std::vector<uint8_t>buffer;
 if(getenv("MILLIE_MTP_ATTACH_PREFIX_KV"))disk->attach_encoded_file(millie_state::path(dir,layer,"kv"),rows);
 else{auto kv=open_exact(millie_state::path(dir,layer,"kv"),rows*1088);
  for(size_t first=0;first<rows;first+=4096){buffer.resize(std::min(size_t(4096),rows-first)*1088);kv.read((char*)buffer.data(),buffer.size());if(!kv)throw std::runtime_error("Bounded state KV read");disk->append_encoded(buffer);}disk->sync_and_drop();
 }
 size_t stride=q8?132:256;auto index=open_exact(millie_state::path(dir,layer,"index"),blocks*stride);
 bool use_gpu=getenv("MILLIE_GPU_SELECTOR")&&blocks>=(getenv("MILLIE_GPU_SELECTOR_MIN_BLOCKS")?std::stoul(getenv("MILLIE_GPU_SELECTOR_MIN_BLOCKS")):8192);
 if(use_gpu){if(!m.gpu_selector)m.gpu_selector=std::make_shared<GPUSelectorContext>();gpu=std::make_unique<GPUSelectorKeys>(m.gpu_selector);}
 for(size_t first=0;first<blocks;first+=4096){size_t count=std::min(size_t(4096),blocks-first);buffer.resize(count*stride);index.read((char*)buffer.data(),buffer.size());if(!index)throw std::runtime_error("Bounded state index read");keys.append_encoded_rows(buffer.data(),count,q8);
  if(use_gpu){std::lock_guard<std::mutex>lock(m.gpu_selector->mutex);gpu->sync(keys,first+count);if(getenv("MILLIE_GPU_SELECTOR_DROP_HOST")&&!getenv("MILLIE_GPU_SELECTOR_CHECK"))keys.drop_prefix(4096*128);}
 }
 read_floats(dir,layer,"tail",tail,512);
}
inline void save(Model&m,MTP&draft,const Vec&hidden,uint32_t pending,const std::mt19937&rng,const std::string&dir,const J*multimodal=nullptr){
 millie_state::little_endian();
 if(m.verification||m.shard.active()||!m.position||m.history.size()!=m.position||!draft.disk||draft.disk->size()+1!=m.position||!draft.packed_active)throw std::runtime_error("Bounded state requires a committed target/MTP boundary");
 for(unsigned l=0;l<48;l++)m.finish_kv_prefetch(l);
 if(m.down_ready.valid())m.down_ready.get();if(m.resident_ready.valid())m.resident_ready.get();if(m.ple_ready.valid())m.ple_ready.get();m.sync_recurrent_state();
 millie_state::create(dir);std::ostringstream random;random<<rng;
 J header{{"format",multimodal?"millie-mtp-q8-v3":"millie-mtp-q8-v2"},{"identity",identity(m)},{"position",m.position},{"history",m.history},{"pending",pending},{"rng",random.str()},{"layers",J::array()},{"experts",J::array()},{"kv_order",J::array()}};
 for(unsigned l=0;l<48;l++){
  if(l%4==3){if(!m.disk_kv[l]||m.disk_kv[l]->size()!=m.position||!m.packed_index_active[l])throw std::runtime_error("Bounded state target KV extent");header["layers"].push_back(save_attention(dir,l,*m.disk_kv[l],m.packed_index_keys[l],m.gpu_index[l].get(),m.index_tail[l]));}
  else{write_floats(dir,l,"conv",m.conv_state[l],3*10240);write_floats(dir,l,"recurrent",m.recurrent_state[l],48*128*128);header["layers"].push_back(J::object());}
  auto&c=m.caches[l];header["experts"].push_back(J{{"physical",c.physical},{"order",c.order},{"misses",c.misses}});header["kv_order"].push_back(m.kv_logical[l].order);
 }
 write_floats(dir,1,"ple",m.ple_state,9*10240);write_floats(dir,48,"hidden",hidden,10240);
 if(const char*head=getenv("MILLIE_MTP_ASSET_MANIFEST_SHA256"))header["mtp_asset_manifest_sha256"]=head;
 header["mtp"]=save_attention(dir,48,*draft.disk,draft.packed_index,draft.gpu_index.get(),draft.state.tail);header["mtp_kv_order"]=draft.logical_cache.order;
 if(multimodal)header["multimodal"]=*multimodal;
 millie_state::commit(dir,header);
}
inline void load(Model&m,MTP&draft,Vec&hidden,uint32_t&pending,std::mt19937&rng,const std::string&dir){
 millie_state::little_endian();auto h=millie_state::header(dir);check_mtp_identity(h);
 if(m.position||m.verification||m.shard.active()||(h.at("format")!="millie-mtp-q8-v2"&&h.at("format")!="millie-mtp-q8-v3")||h.at("identity")!=identity(m))throw std::runtime_error("Bounded state identity mismatch");
 unsigned pos=h.at("position");if(!pos||pos>uint32_t(262144*Model::yarn_factor())||h.at("layers").size()!=48||h.at("experts").size()!=48||h.at("kv_order").size()!=48)throw std::runtime_error("Bounded state metadata extent");
 auto head_order=h.value("mtp_kv_order",std::vector<uint32_t>{});auto head_sorted=head_order;std::sort(head_sorted.begin(),head_sorted.end());if(head_order.size()>KVLogicalCache::configured_capacity()||(!head_sorted.empty()&&head_sorted.back()>=(pos-1)/4)||std::adjacent_find(head_sorted.begin(),head_sorted.end())!=head_sorted.end())throw std::runtime_error("Bounded MTP KV logical order");
 for(unsigned l=0;l<48;l++){
  if(l%4==3){if(h.at("layers").at(l).at("rows")!=pos)throw std::runtime_error("Bounded state target position mismatch");load_attention(m,dir,l,h.at("layers").at(l),m.disk_kv[l],m.packed_index_keys[l],m.gpu_index[l],m.index_tail[l]);m.packed_index_active[l]=true;}
  else{read_floats(dir,l,"conv",m.conv_state[l],3*10240);read_floats(dir,l,"recurrent",m.recurrent_state[l],48*128*128);}
  auto c=h.at("experts").at(l);auto physical=c.at("physical").get<std::vector<uint32_t>>(),order=c.at("order").get<std::vector<uint32_t>>();auto a=physical,b=order;std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());
  if(a!=b||a.size()!=m.hot||a.empty()||a.back()>=512||std::adjacent_find(a.begin(),a.end())!=a.end())throw std::runtime_error("Bounded state expert order mismatch");m.caches[l].reset(physical,m.hot);m.caches[l].order.assign(order.begin(),order.end());m.caches[l].misses=c.at("misses");
  auto logical=h.at("kv_order").at(l).get<std::vector<uint32_t>>();auto sorted=logical;std::sort(sorted.begin(),sorted.end());if(sorted.size()>KVLogicalCache::configured_capacity()||(!sorted.empty()&&sorted.back()>=pos/4)||std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end())throw std::runtime_error("Bounded state KV logical order");m.kv_logical[l].order=std::move(logical);
 }
 read_floats(dir,1,"ple",m.ple_state,9*10240);read_floats(dir,48,"hidden",hidden,10240);
 if(h.at("mtp").at("rows").get<size_t>()+1!=pos)throw std::runtime_error("Bounded state MTP position mismatch");load_attention(m,dir,48,h.at("mtp"),draft.disk,draft.packed_index,draft.gpu_index,draft.state.tail);draft.packed_active=true;draft.logical_cache.order=std::move(head_order);
 m.history=h.at("history").get<std::vector<uint32_t>>();if(m.history.size()!=pos)throw std::runtime_error("Bounded state history extent");for(auto token:m.history)if(token>=248077)throw std::runtime_error("Bounded state history token");
 pending=h.at("pending");if(pending>=248077)throw std::runtime_error("Bounded state pending token");std::istringstream random(h.at("rng").get<std::string>());random>>rng;if(!random)throw std::runtime_error("Bounded state RNG read");m.position=pos;
}
}
