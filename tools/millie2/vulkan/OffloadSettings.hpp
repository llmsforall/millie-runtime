#pragma once
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace millie_vk {
struct OffloadSettings {
 uint64_t budget=0,disk_cache=0,disk_embedding_cache=0,disk_block=256*1024,disk_transfer=32*1024*1024;uint32_t hot=0,expert_backing_slots=0;bool early=false,reference=false,host_kv=false,shared_expert_bank=false,host_draft_experts=false,host_expert_backing=false;float bias=0;
 static uint64_t number(const char*name,uint64_t fallback){const char*v=getenv(name);if(!v)return fallback;std::string s(v);if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error(std::string("Invalid ")+name);size_t used=0;auto n=std::stoull(s,&used);if(used!=s.size())throw std::runtime_error(std::string("Invalid ")+name);return n;}
 OffloadSettings(){
  auto kv=number("MILLIE_VULKAN_HOST_KV",0);
  if(kv>1)throw std::runtime_error("MILLIE_VULKAN_HOST_KV must be 0 or 1");
  host_kv=kv==1;
  auto mib=number("MILLIE_VULKAN_GPU_BUDGET_MIB",0);if(getenv("MILLIE_VULKAN_GPU_BUDGET_MIB")&&(mib<512||mib>1048576))throw std::runtime_error("GPU budget must be 512..1048576 MiB");budget=mib*1024*1024;
  auto count=number("MILLIE_VULKAN_HOT_EXPERTS",0);if(getenv("MILLIE_VULKAN_HOT_EXPERTS")&&(count<10||count>512))throw std::runtime_error("Hot experts must be 10..512");hot=uint32_t(count);
  if(const char*v=getenv("MILLIE_VULKAN_ROUTING")){std::string mode(v);if(mode!="early"&&mode!="unrestricted")throw std::runtime_error("Routing must be early or unrestricted");early=mode=="early";}
  if(const char*v=getenv("MILLIE_VULKAN_ADMISSION_BIAS")){std::string s(v);size_t used=0;bias=std::stof(s,&used);if(used!=s.size()||!std::isfinite(bias)||bias<0)throw std::runtime_error("Invalid admission bias");}else if(early)throw std::runtime_error("Early routing requires an explicit admission bias");
  auto disk_mib=number("MILLIE_VULKAN_DISK_CACHE_MIB",0);if(getenv("MILLIE_VULKAN_DISK_CACHE_MIB")&&(disk_mib<64||disk_mib>65536))throw std::runtime_error("Disk cache must be 64..65536 MiB");disk_cache=disk_mib*1024*1024;
  const auto embedding_mib=number("MILLIE_VULKAN_DISK_EMBEDDING_CACHE_MIB",0);
  if(embedding_mib&&(embedding_mib<16||disk_mib<64||embedding_mib>disk_mib-64))
   throw std::runtime_error("The embedding cache needs at least 16 MiB and must leave 64 MiB for experts");
  disk_embedding_cache=embedding_mib*1024*1024;
  auto block_kib=number("MILLIE_VULKAN_DISK_BLOCK_KIB",256);if(block_kib!=16&&block_kib!=64&&block_kib!=256&&block_kib!=1024)throw std::runtime_error("Disk block must be 16, 64, 256 or 1024 KiB");disk_block=block_kib*1024;if(getenv("MILLIE_VULKAN_DISK_BLOCK_KIB")&&!disk_cache)throw std::runtime_error("Disk block size requires disk storage");
  auto transfer_mib=number("MILLIE_VULKAN_DISK_TRANSFER_MIB",32);if(transfer_mib<4||transfer_mib>512)throw std::runtime_error("Disk transfer chunk must be 4..512 MiB");disk_transfer=transfer_mib*1024*1024;if(getenv("MILLIE_VULKAN_DISK_TRANSFER_MIB")&&!disk_cache)throw std::runtime_error("Disk transfer chunk requires disk storage");
  reference=number("MILLIE_VULKAN_OFFLOAD_REFERENCE",0)!=0;
  if(!budget&&(hot||early||reference||getenv("MILLIE_VULKAN_ADMISSION_BIAS")))throw std::runtime_error("Expert offloading requires a GPU budget");
  if(disk_cache&&(!budget||!early||reference))throw std::runtime_error("Disk storage requires budgeted asynchronous early routing");
  auto backing=number("MILLIE_VULKAN_EXPERT_BACKING_SLOTS",0);
  if(backing>502||(backing&&(!budget||!early||reference)))
   throw std::runtime_error("Expert backing slots require budgeted early routing and must fit beside the hot experts");
  expert_backing_slots=uint32_t(backing);
  auto host_backing=number("MILLIE_VULKAN_HOST_EXPERT_BACKING",0);
  if(host_backing>1||(host_backing&&!backing))
   throw std::runtime_error("Host expert backing requires a positive backing slot count");
  host_expert_backing=host_backing==1;
  auto shared=number("MILLIE_VULKAN_SHARED_EXPERT_BANK",0);
  if(shared>1||(shared&&(!budget||!early||reference)))
   throw std::runtime_error("A shared expert bank requires budgeted early routing");
  shared_expert_bank=shared==1;
  auto host_draft=number("MILLIE_VULKAN_HOST_DRAFT_EXPERTS",0);
  if(host_draft>1)throw std::runtime_error("MILLIE_VULKAN_HOST_DRAFT_EXPERTS must be 0 or 1");
  host_draft_experts=host_draft==1;
  if(!early&&bias!=0)throw std::runtime_error("Admission bias requires early routing");
 }
};
}
