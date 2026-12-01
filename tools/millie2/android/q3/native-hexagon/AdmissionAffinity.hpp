#pragma once
#include <sched.h>
#include <string>
#include <stdexcept>
#include <exception>
namespace millie_htp {
class AdmissionAffinity {
 cpu_set_t original{};bool active=false;
public:
 explicit AdmissionAffinity(const char*value){
  if(!value)return;size_t used=0;unsigned long mask=std::stoul(value,&used,16);if(used!=std::string(value).size()||!mask||mask>255)throw std::runtime_error("Admission CPU mask extent");
  if(sched_getaffinity(0,sizeof(original),&original))throw std::runtime_error("Admission affinity read failed");cpu_set_t requested;CPU_ZERO(&requested);
  for(unsigned cpu=0;cpu<8;cpu++)if(mask&(1u<<cpu)){if(!CPU_ISSET(cpu,&original))throw std::runtime_error("Admission CPU outside initial allowed set");CPU_SET(cpu,&requested);}
  if(sched_setaffinity(0,sizeof(requested),&requested))throw std::runtime_error("Admission affinity set failed");active=true;
 }
 AdmissionAffinity(const AdmissionAffinity&)=delete;
 ~AdmissionAffinity(){if(active&&sched_setaffinity(0,sizeof(original),&original))std::terminate();}
};
}
