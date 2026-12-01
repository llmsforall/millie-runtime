#pragma once
#include <dlfcn.h>
#include <future>
#include <stdexcept>
struct ExpertGPUClient {
 void*library=nullptr,*instance=nullptr;unsigned threshold=0;
 using Run=const _Float16*(*)(void*,unsigned,unsigned,const float*,const uint32_t*,const uint32_t*,unsigned,const uint32_t*);
 uint64_t(*bytes)(void*)=nullptr;Run execute=nullptr;void(*destroy)(void*)=nullptr;
 ExpertGPUClient(const std::string&model,const std::string&manifest){const char*v=getenv("MILLIE_HEXAGON_GPU_EXPERT_THRESHOLD");if(!v)return;threshold=std::stoul(v);if(!threshold||threshold>8192)throw std::runtime_error("GPU expert threshold outside1..8192");const char*path=getenv("MILLIE_HEXAGON_GPU_EXPERT_LIBRARY");if(!path)throw std::runtime_error("GPU expert library required");library=dlopen(path,RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());auto create=(void*(*)(const char*,const char*))dlsym(library,"millie_expert_gpu_create");execute=(Run)dlsym(library,"millie_expert_gpu_run");destroy=(void(*)(void*))dlsym(library,"millie_expert_gpu_destroy");bytes=(uint64_t(*)(void*))dlsym(library,"millie_expert_gpu_read_bytes");if(!create||!execute||!destroy||!bytes)throw std::runtime_error("GPU expert ABI missing");instance=create(model.c_str(),manifest.c_str());}
 ~ExpertGPUClient(){if(instance)destroy(instance);if(library)dlclose(library);}
};
