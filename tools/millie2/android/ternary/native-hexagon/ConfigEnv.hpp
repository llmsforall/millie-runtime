#pragma once
#include <atomic>
#include <cstdlib>
#include <string>
namespace millie_htp {
inline std::atomic<uint64_t> config_active_epoch{0},config_next_epoch{1};
struct ConfigEnvSnapshot {uint64_t epoch=0;bool present=false;std::string value;};
struct ConfigEnvScope {
 explicit ConfigEnvScope(bool enabled){config_active_epoch.store(enabled?config_next_epoch.fetch_add(1,std::memory_order_relaxed):0,std::memory_order_relaxed);}
 void finish(){config_active_epoch.store(0,std::memory_order_relaxed);}
 ~ConfigEnvScope(){finish();}
};
}
// A fresh snapshot per call site and worker for each target verification pass.
// Outside that pass, use libc directly. Preserve missing versus empty values.
#define MILLIE_VERIFY_ENV(name) ([]()->const char* { \
 const uint64_t epoch=millie_htp::config_active_epoch.load(std::memory_order_relaxed); \
 if(!epoch)return ::getenv(name); \
 thread_local millie_htp::ConfigEnvSnapshot cached; \
 if(cached.epoch!=epoch){const char*value=::getenv(name);cached.present=value!=nullptr;cached.value=value?value:"";cached.epoch=epoch;} \
 return cached.present?cached.value.c_str():nullptr; \
}())
