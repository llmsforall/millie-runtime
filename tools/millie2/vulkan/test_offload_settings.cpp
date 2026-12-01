#include "OffloadSettings.hpp"
#include <iostream>
#include <functional>
using namespace millie_vk;
int main(){try{
 auto clear=[](){for(auto n:{"MILLIE_VULKAN_GPU_BUDGET_MIB","MILLIE_VULKAN_HOT_EXPERTS","MILLIE_VULKAN_ROUTING","MILLIE_VULKAN_ADMISSION_BIAS","MILLIE_VULKAN_OFFLOAD_REFERENCE","MILLIE_VULKAN_DISK_CACHE_MIB","MILLIE_VULKAN_DISK_BLOCK_KIB","MILLIE_VULKAN_DISK_TRANSFER_MIB","MILLIE_VULKAN_HOST_KV","MILLIE_VULKAN_EXPERT_BACKING_SLOTS","MILLIE_VULKAN_SHARED_EXPERT_BANK","MILLIE_VULKAN_HOST_DRAFT_EXPERTS","MILLIE_VULKAN_DISK_EMBEDDING_CACHE_MIB","MILLIE_VULKAN_HOST_EXPERT_BACKING"})unsetenv(n);};
 auto bad=[&](const std::function<void()>&setup){clear();setup();bool rejected=false;try{OffloadSettings s;}catch(const std::exception&){rejected=true;}if(!rejected)throw std::runtime_error("Invalid offload settings accepted");};
 clear();{OffloadSettings s;if(s.budget||s.early||s.reference||s.host_kv)throw std::runtime_error("Unexpected offload default");}
 bad([&]{setenv("MILLIE_VULKAN_HOST_KV","2",1);});
 bad([&]{setenv("MILLIE_VULKAN_EXPERT_BACKING_SLOTS","64",1);});
 bad([&]{setenv("MILLIE_VULKAN_EXPERT_BACKING_SLOTS","503",1);});
 bad([&]{setenv("MILLIE_VULKAN_SHARED_EXPERT_BANK","1",1);});
 bad([&]{setenv("MILLIE_VULKAN_HOST_DRAFT_EXPERTS","2",1);});
 bad([&]{setenv("MILLIE_VULKAN_DISK_EMBEDDING_CACHE_MIB","128",1);});
 bad([&]{setenv("MILLIE_VULKAN_HOST_EXPERT_BACKING","1",1);});
 clear();setenv("MILLIE_VULKAN_HOST_KV","1",1);
 {OffloadSettings s;if(!s.host_kv||s.budget)throw std::runtime_error("Host K/V should work without expert offload");}
 for(auto value:{"0","-1","8192x","nan","1048577","184467440737095516160"})bad([&]{setenv("MILLIE_VULKAN_GPU_BUDGET_MIB",value,1);});
 for(auto value:{"0","9","513","99999999999"})bad([&]{setenv("MILLIE_VULKAN_GPU_BUDGET_MIB","8192",1);setenv("MILLIE_VULKAN_HOT_EXPERTS",value,1);});
 bad([&]{setenv("MILLIE_VULKAN_GPU_BUDGET_MIB","8192",1);setenv("MILLIE_VULKAN_ROUTING","early",1);});
 for(auto value:{"nan","inf","-1","1junk"})bad([&]{setenv("MILLIE_VULKAN_GPU_BUDGET_MIB","8192",1);setenv("MILLIE_VULKAN_ROUTING","early",1);setenv("MILLIE_VULKAN_ADMISSION_BIAS",value,1);});
 bad([&]{setenv("MILLIE_VULKAN_HOT_EXPERTS","48",1);});bad([&]{setenv("MILLIE_VULKAN_GPU_BUDGET_MIB","8192",1);setenv("MILLIE_VULKAN_ADMISSION_BIAS","1",1);});
 for(auto value:{"0","-1","63","65537","bad"})bad([&]{setenv("MILLIE_VULKAN_DISK_CACHE_MIB",value,1);});
 bad([&]{setenv("MILLIE_VULKAN_DISK_CACHE_MIB","1024",1);});
 bad([&]{setenv("MILLIE_VULKAN_DISK_BLOCK_KIB","64",1);});
 clear();setenv("MILLIE_VULKAN_GPU_BUDGET_MIB","8192",1);setenv("MILLIE_VULKAN_HOT_EXPERTS","48",1);setenv("MILLIE_VULKAN_ROUTING","early",1);setenv("MILLIE_VULKAN_ADMISSION_BIAS","1.5",1);OffloadSettings s;if(s.hot!=48||!s.early||s.bias!=1.5f||s.budget!=8192ull*1024*1024)throw std::runtime_error("Valid configuration changed");setenv("MILLIE_VULKAN_DISK_CACHE_MIB","4096",1);setenv("MILLIE_VULKAN_DISK_BLOCK_KIB","64",1);OffloadSettings d;if(d.disk_cache!=4096ull*1024*1024||d.disk_block!=65536)throw std::runtime_error("Valid disk settings changed");clear();std::cout<<"Offload configuration validation passed\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
