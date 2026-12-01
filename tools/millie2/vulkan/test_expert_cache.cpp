#include "ExpertCache.hpp"
#include <iostream>
#include <set>
using namespace millie_vk;
int main(){try{
 std::vector<uint32_t>seed(512);std::iota(seed.begin(),seed.end(),0);std::array<float,512>a{},l{};
 for(uint32_t hot:{10u,48u,128u,512u})for(float bias:{0.f,1.f,1.5f}){
  ExpertCache cache;cache.reset(seed,hot);std::deque<uint32_t>reference(seed.begin(),seed.begin()+hot);
  for(uint32_t t=0;t<100;t++){
   for(uint32_t e=0;e<512;e++){a[e]=t%7?float(int((e*173+t*37)%521)-260)*.03125f:0.f;l[e]=float(int((e*97+t*53)%523)-261)*.0625f;}
   // Independent set/order formulation of the Mac prefill admission contract.
   std::set<uint32_t>resident(reference.begin(),reference.end());int cold=-1;for(uint32_t e=0;e<512;e++)if(!resident.count(e)&&(cold<0||a[e]>a[cold]))cold=e;
   auto score=[&](uint32_t e){return double(a[e])+((resident.count(e)||int(e)==cold)?double(bias):0.);};std::vector<uint32_t>ids(seed);
   std::sort(ids.begin(),ids.end(),[&](auto u,auto v){if(score(u)!=score(v))return score(u)>score(v);if(resident.count(u)!=resident.count(v))return resident.count(u)>resident.count(v);return u<v;});ids.resize(10);
   std::set<uint32_t>chosen(ids.begin(),ids.end());std::vector<uint32_t>incoming;for(auto e:ids)if(!resident.count(e))incoming.push_back(e);
   for(auto it=reference.rbegin();reference.size()+incoming.size()>hot;){if(chosen.count(*it)){++it;continue;}it=std::make_reverse_iterator(reference.erase(std::next(it).base()));}
   for(auto e:incoming)reference.push_back(e);std::sort(ids.begin(),ids.end(),[&](auto u,auto v){return a[u]==a[v]?u<v:a[u]>a[v];});for(auto it=ids.rbegin();it!=ids.rend();++it){reference.erase(std::find(reference.begin(),reference.end(),*it));reference.push_front(*it);}
   auto selected=cache.route(l.data(),a.data(),bias);if(cache.order!=reference)throw std::runtime_error("Admission order differs");auto expected=ExpertCache::top(l.data(),reference);if(selected!=expected)throw std::runtime_error("Local route differs");
   std::set<uint32_t>physical(cache.physical.begin(),cache.physical.end());if(physical.size()!=hot||physical!=std::set<uint32_t>(reference.begin(),reference.end()))throw std::runtime_error("Cache slot coverage differs");for(auto e:physical)if(cache.physical.at(cache.slot[e])!=e)throw std::runtime_error("Cache slot identity differs");
  }
  cache.reset(seed,hot);for(uint32_t t=0;t<100;t++){for(uint32_t e=0;e<512;e++)l[e]=float((e*97+t*31)%523);auto selected=cache.route(l.data(),nullptr,0);std::deque<uint32_t>all(seed.begin(),seed.end());if(selected!=ExpertCache::top(l.data(),all))throw std::runtime_error("Unrestricted route differs");for(auto e:selected)if(cache.slot[e]<0)throw std::runtime_error("Selected expert missing");}
 }
 bool rejected=false;ExpertCache cache;cache.reset(seed,48);l[3]=NAN;try{cache.route(l.data(),nullptr,0);}catch(const std::runtime_error&){rejected=true;}if(!rejected)throw std::runtime_error("Nonfinite router accepted");
 std::cout<<"Causal admission, cold exemption, ties, eviction, slot reuse, unrestricted routing, and reset passed\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
