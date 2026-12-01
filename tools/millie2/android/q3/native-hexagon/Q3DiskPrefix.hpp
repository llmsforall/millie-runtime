#pragma once
#include "../decode-verification/BoundedMTPState.hpp"
#include <dirent.h>
namespace millie_htp::q3_disk_prefix {
inline J identity(Model&m){return J{{"reference_moe",m.runtime.reference_moe},{"reference_attention_bf16",m.runtime.reference_attention_bf16},{"model_sha256",m.runtime.manifest.at("model_sha256")},{"hot",m.hot},{"bias",m.bias},{"yarn",Model::yarn_factor()},{"kv_bias",Model::kv_bias()},{"kv_blocks",KVLogicalCache::configured_capacity()},{"index_q8",getenv("MILLIE_INDEX_Q8")!=nullptr},{"index_dot8",getenv("MILLIE_INDEX_DOT8")!=nullptr},{"source_kv",getenv("MILLIE_Q3_SOURCE_KV")!=nullptr},{"mixture_fp32",getenv("MILLIE_Q3_MIXTURE_FP32")!=nullptr},{"native_q3_a16",m.runtime.native_q3_a16},{"dense_native_a16",getenv("MILLIE_HEXAGON_NATIVE_Q4")!=nullptr&&getenv("MILLIE_HEXAGON_Q4_A8")==nullptr}};}
inline uint64_t checksum(const Vec&hidden){uint64_t hash=1469598103934665603ull;const auto*p=reinterpret_cast<const uint8_t*>(hidden.data());for(size_t i=0;i<hidden.size()*4;i++){hash^=p[i];hash*=1099511628211ull;}return hash;}
inline void sync_files(const std::string&dir){
 DIR*directory=opendir(dir.c_str());if(!directory)throw std::runtime_error("Disk prefix open directory");
 try{while(auto*entry=readdir(directory)){if(entry->d_name[0]=='.')continue;std::string path=dir+"/"+entry->d_name;int fd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);if(fd<0)throw std::runtime_error("Disk prefix sync file open");int result=fsync(fd);close(fd);if(result)throw std::runtime_error("Disk prefix file sync");}}catch(...){closedir(directory);throw;}closedir(directory);
 int fd=open(dir.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);if(fd<0)throw std::runtime_error("Disk prefix sync directory open");int result=fsync(fd);close(fd);if(result)throw std::runtime_error("Disk prefix directory sync");
}
inline void save(Model&m,const Vec&hidden,const std::string&dir,const std::string&profile){
 if(!m.position||hidden.size()!=10240||m.verification||m.shard.active())throw std::runtime_error("Disk prefix save extent");
 m.sync_recurrent_state();millie_state::little_endian();millie_state::create(dir);
 J h={{"format","millie-q3-disk-prefix-v1"},{"identity",identity(m)},{"attention_profile",profile},{"position",m.position},{"history",m.history},{"hidden_fnv64",std::to_string(checksum(hidden))},{"layers",J::array()},{"expert_caches",J::array()},{"kv_orders",J::array()}};
 for(unsigned l=0;l<48;l++){
  J meta=J::object();
  if(l%4==3){if(!m.disk_kv[l]||m.disk_kv[l]->size()!=m.position||!m.packed_index_active[l])throw std::runtime_error("Disk prefix target cache extent");meta=bounded_state::save_attention(dir,l,*m.disk_kv[l],m.packed_index_keys[l],m.gpu_index[l].get(),m.index_tail[l]);}
  else{bounded_state::write_floats(dir,l,"conv",m.conv_state[l],3*10240);bounded_state::write_floats(dir,l,"recurrent",m.recurrent_state[l],48*128*128);}
  if(l==1)bounded_state::write_floats(dir,l,"ple",m.ple_state,9*10240);h["layers"].push_back(meta);const auto&cache=m.caches[l];h["expert_caches"].push_back({{"physical",cache.physical},{"order",cache.order},{"misses",cache.misses}});h["kv_orders"].push_back(m.kv_logical[l].order);
 }
 millie_state::write(dir+"/last-hidden.f32",hidden.data(),hidden.size()*4);sync_files(dir);millie_state::commit(dir,h);sync_files(dir);
}
inline bool load(Model&m,Vec&hidden,const std::string&dir,const std::string&profile){
 auto h=millie_state::header(dir);unsigned position=h.at("position");auto saved=h.at("identity"),current=identity(m);std::string original=h.at("attention_profile");bool empty_orders=true;for(const auto&order:h.at("kv_orders"))empty_orders=empty_orders&&order.empty();
 if(!saved.contains("reference_moe"))saved["reference_moe"]=0;
 if(!saved.contains("reference_attention_bf16"))saved["reference_attention_bf16"]=0;
 if(!saved.contains("dense_native_a16"))saved["dense_native_a16"]=false;
 if(!saved.contains("native_q3_a16"))saved["native_q3_a16"]=false;
 bool native_bridge=original!="streamed_prefill"&&profile!="streamed_prefill"&&empty_orders;
 bool warmup_bridge=getenv("MILLIE_Q3_ALLOW_WARMUP_BRIDGE")&&position<=4096&&empty_orders&&saved.at("source_kv")==true&&current.at("source_kv")==true;
 if(warmup_bridge)saved["kv_bias"]=current.at("kv_bias");
 if(m.position||h.at("format")!="millie-q3-disk-prefix-v1"||saved!=current||(original!=profile&&!native_bridge&&!warmup_bridge))throw std::runtime_error("Disk prefix identity mismatch");
if(!position||position>uint32_t(262144*Model::yarn_factor()))throw std::runtime_error("Disk prefix position extent");
 for(unsigned l=0;l<48;l++){
  if(l%4==3){if(h.at("layers").at(l).at("rows")!=position)throw std::runtime_error("Disk prefix layer position");bounded_state::load_attention(m,dir,l,h.at("layers").at(l),m.disk_kv[l],m.packed_index_keys[l],m.gpu_index[l],m.index_tail[l]);m.packed_index_active[l]=true;}
  else{bounded_state::read_floats(dir,l,"conv",m.conv_state[l],3*10240);bounded_state::read_floats(dir,l,"recurrent",m.recurrent_state[l],48*128*128);}
  if(l==1)bounded_state::read_floats(dir,l,"ple",m.ple_state,9*10240);
  const auto&c=h.at("expert_caches").at(l);auto physical=c.at("physical").get<std::vector<uint32_t>>(),order=c.at("order").get<std::vector<uint32_t>>();auto a=physical,b=order;std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());if(a!=b||a.size()!=m.hot||std::adjacent_find(a.begin(),a.end())!=a.end()||a.back()>=512)throw std::runtime_error("Disk prefix expert cache identity");m.caches[l].reset(physical,m.hot);m.caches[l].order.assign(order.begin(),order.end());m.caches[l].misses=c.at("misses");
  auto resident=h.at("kv_orders").at(l).get<std::vector<uint32_t>>(),sorted=resident;std::sort(sorted.begin(),sorted.end());if(resident.size()>KVLogicalCache::configured_capacity()||std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end()||(!sorted.empty()&&sorted.back()>=position/4))throw std::runtime_error("Disk prefix logical KV order");m.kv_logical[l].order=std::move(resident);
 }
 auto bytes=millie_state::read(dir+"/last-hidden.f32",10240*4);hidden.resize(10240);memcpy(hidden.data(),bytes.data(),bytes.size());if(std::to_string(checksum(hidden))!=h.at("hidden_fnv64"))throw std::runtime_error("Disk prefix hidden checksum");m.history=h.at("history").get<std::vector<uint32_t>>();if(m.history.size()!=position)throw std::runtime_error("Disk prefix history extent");m.position=position;return original!=profile;
}
}
