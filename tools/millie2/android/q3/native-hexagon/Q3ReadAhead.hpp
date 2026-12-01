#pragma once
#include "BulkWeights.hpp"
#include <array>
#include <chrono>
#include <memory>
namespace millie_htp {
class Q3ReadAhead {
 struct Entry {
  std::array<int,512> index;
  std::array<size_t,2> stride;
  std::array<std::vector<uint8_t>,2> data;
  std::future<void> ready;
  double seconds=0;
  size_t bytes=0;
  bool direct=false;
  std::array<bool,512> consumed{};
  Entry(){index.fill(-1);}
 };
 millie_vk::PrefetchWorker worker;
 std::array<std::unique_ptr<Entry>,48> entries;
 std::vector<std::unique_ptr<Entry>>free_entries;
 size_t staged=0;
public:
 uint64_t read_bytes=0,used_bytes=0,peak_bytes=0,direct_bytes=0;
 double read_seconds=0;
 ~Q3ReadAhead(){clear();}
 void start(unsigned layer,const std::vector<uint32_t>&ids,const std::array<uint64_t,2>&offset,const std::array<size_t,2>&stride,BulkWeights&disk,const std::array<std::vector<uint8_t*>,2>*targets=nullptr){
  if(layer>=48||entries[layer]||ids.size()>32)throw std::runtime_error("Q3 read-ahead pending layer");
  if(ids.empty())return;
  std::unique_ptr<Entry>entry;
  if(free_entries.empty())entry=std::make_unique<Entry>();else{entry=std::move(free_entries.back());free_entries.pop_back();}
  entry->index.fill(-1);entry->seconds=0;entry->bytes=0;entry->stride=stride;entry->direct=targets!=nullptr;entry->consumed.fill(false);
  std::vector<millie_vk::DiskWeights::Range>ranges;
  for(size_t i=0;i<ids.size();i++){
   if(ids[i]>=512||entry->index[ids[i]]>=0)throw std::runtime_error("Q3 read-ahead expert ID");
   entry->index[ids[i]]=i;
  }
  for(unsigned phase=0;phase<2;phase++){
   size_t bytes=ids.size()*stride[phase];if(targets){if((*targets)[phase].size()!=ids.size())throw std::runtime_error("Q3 direct read-ahead destination extent");}else if(entry->data[phase].size()<bytes)entry->data[phase].resize(bytes);entry->bytes+=bytes;
   for(size_t i=0;i<ids.size();i++)ranges.push_back({offset[phase]+ids[i]*stride[phase],targets?(*targets)[phase][i]:entry->data[phase].data()+i*stride[phase],stride[phase]});
  }
  auto*job=entry.get();
  job->ready=worker.submit([job,&disk,ranges=std::move(ranges)]{
   auto began=std::chrono::steady_clock::now();disk.read_many(ranges);
   job->seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
  });
  read_bytes+=entry->bytes;if(targets)direct_bytes+=entry->bytes;staged+=entry->bytes;peak_bytes=std::max<uint64_t>(peak_bytes,staged);entries[layer]=std::move(entry);
 }
 bool direct(unsigned layer)const{return entries.at(layer)&&entries[layer]->direct;}
 void use_direct(unsigned layer,const std::vector<uint32_t>&ids){auto&entry=entries.at(layer);if(!entry||!entry->direct)return;if(entry->ready.valid())throw std::runtime_error("Q3 direct bank used before completion");for(auto id:ids)if(entry->index.at(id)>=0&&!entry->consumed[id]){entry->consumed[id]=true;used_bytes+=entry->stride[0]+entry->stride[1];}}
 bool contains(unsigned layer,uint32_t expert)const{return entries.at(layer)&&!entries[layer]->direct&&entries[layer]->index.at(expert)>=0;}
 void wait(unsigned layer){auto&entry=entries.at(layer);if(entry&&entry->ready.valid()){entry->ready.get();read_seconds+=entry->seconds;}}
 bool copy(unsigned layer,uint32_t expert,unsigned phase,void*destination,size_t bytes){
  auto&entry=entries.at(layer);if(!entry||entry->direct||entry->index.at(expert)<0)return false;
  if(entry->ready.valid()||phase>1||bytes!=entry->stride[phase])throw std::runtime_error("Q3 read-ahead copy state/extent");
  memcpy(destination,entry->data[phase].data()+size_t(entry->index[expert])*bytes,bytes);used_bytes+=bytes;return true;
 }
 void finish(unsigned layer){auto&entry=entries.at(layer);if(entry){wait(layer);staged-=entry->bytes;free_entries.push_back(std::move(entry));}}
 void clear()noexcept{for(auto&entry:entries){if(entry&&entry->ready.valid())entry->ready.wait();entry.reset();}free_entries.clear();staged=0;}
};
}
