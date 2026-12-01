#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace millie_vk {
// Cache order is causal. Admission chooses what enters the cache; local routing
// subsequently chooses experts from that cache using the current layer logits.
class ExpertCache {
public:
 std::deque<uint32_t> order;
 std::array<int,512> slot{};
 std::vector<uint32_t> physical;
 uint64_t misses=0;
 void reset(const std::vector<uint32_t>&seed,uint32_t capacity){
  if(capacity<10||capacity>512||seed.size()<capacity)throw std::runtime_error("Invalid expert cache capacity");
  order.clear();slot.fill(-1);physical.resize(capacity);misses=0;
  for(uint32_t j=0;j<capacity;j++){auto e=seed[j];if(e>=512||slot[e]!=-1)throw std::runtime_error("Invalid expert cache seed");order.push_back(e);slot[e]=j;physical[j]=e;}
  if(capacity==512)for(uint32_t e=0;e<512;e++){slot[e]=e;physical[e]=e;}
 }
 static void finite(const float*values){for(unsigned i=0;i<512;i++)if(!std::isfinite(values[i]))throw std::runtime_error("Nonfinite expert routing logits");}
 static std::vector<uint32_t> top(const float*values,const std::deque<uint32_t>&candidates){
  std::vector<uint32_t>ids(candidates.begin(),candidates.end());if(ids.size()<10)throw std::runtime_error("Too few local experts");
  std::partial_sort(ids.begin(),ids.begin()+10,ids.end(),[&](auto a,auto b){return values[a]==values[b]?a<b:values[a]>values[b];});ids.resize(10);return ids;
 }
 template<class Selection>
 void retain(const Selection& chosen){
  std::array<bool,512>selected{};for(auto e:chosen)selected[e]=true;
  for(auto e:chosen)if(slot[e]<0){auto victim=std::find_if(order.rbegin(),order.rend(),[&](auto v){return !selected[v];});if(victim==order.rend())throw std::runtime_error("No evictable expert slot");auto old=*victim;int index=slot[old];order.erase(std::next(victim).base());slot[old]=-1;slot[e]=index;physical[index]=e;order.push_back(e);misses++;}
  for(auto it=chosen.rbegin();it!=chosen.rend();++it){auto p=std::find(order.begin(),order.end(),*it);order.erase(p);order.push_front(*it);}
 }
 std::vector<uint32_t> route(const float*local,const float*admission,float bias){
  finite(local);
  if(!admission){std::deque<uint32_t>all(512);std::iota(all.begin(),all.end(),0);auto ids=top(local,all);retain(ids);return ids;}
  admit(admission,bias);return top(local,order);
 }
 void admit(const float*admission,float bias){
  if(!std::isfinite(bias)||bias<0)throw std::runtime_error("Invalid admission bias");
  int best_cold=-1,other_cold=-1;
  for(int e=0;e<512;e++){
   const float value=admission[e];
   if(!std::isfinite(value))throw std::runtime_error("Nonfinite expert routing logits");
   if(slot[e]>=0)continue;
   if(best_cold<0||value>admission[best_cold]){
    other_cold=best_cold;
    best_cold=e;
   }else if(other_cold<0||value>admission[other_cold]){
    other_cold=e;
   }
  }
  auto score=[&](uint32_t e){
   return double(admission[e])+((slot[e]>=0||int(e)==best_cold)?double(bias):0.);
  };
  auto precedes=[&](uint32_t a,uint32_t b){
   const auto left=score(a),right=score(b);
   if(left!=right)return left>right;
   if((slot[a]>=0)!=(slot[b]>=0))return slot[a]>=0;
   return a<b;
  };
  std::array<uint32_t,512> candidates;
  auto end=std::copy(physical.begin(),physical.end(),candidates.begin());
  if(best_cold>=0)*end++=uint32_t(best_cold);
  // Only the best cold expert receives the bonus. If the next cold expert
  // loses to the tenth candidate, all other cold experts lose as well.
  std::partial_sort(candidates.begin(),candidates.begin()+10,end,precedes);
  if(other_cold>=0&&precedes(uint32_t(other_cold),candidates[9])){
   double cutoff=score(candidates[9]);
   for(uint32_t e=0;e<512;e++){
    if(slot[e]>=0||int(e)==best_cold||double(admission[e])<cutoff||
       !precedes(e,candidates[9]))continue;
    size_t pos=9;
    while(pos&&precedes(e,candidates[pos-1])){
     candidates[pos]=candidates[pos-1];
     pos--;
    }
    candidates[pos]=e;
    cutoff=score(candidates[9]);
   }
  }
  std::array<uint32_t,10> chosen;
  std::copy_n(candidates.begin(),chosen.size(),chosen.begin());
  std::sort(chosen.begin(),chosen.end(),[&](auto a,auto b){
   return admission[a]==admission[b]?a<b:admission[a]>admission[b];
  });
  retain(chosen);
 }
};
}
