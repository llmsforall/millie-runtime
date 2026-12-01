#pragma once
#include "NativeModel.hpp"
namespace nm {
// Immutable completed pages are shared by checkpoints. Only the final partial
// page is rebuilt on append; no CPU/GPU writes into arrays owned by a snapshot.
inline constexpr int KVPage=131072,KVPages=MaxContext/KVPage;
inline bool pagedKV(){return !getenv("SWE_PAGED_KV")||atoi(getenv("SWE_PAGED_KV"));}
inline std::string kvPageName(const char* name,int page){return std::string(name)+std::to_string(page);}
inline void pageKV(std::map<std::string,A>& st){
 if(!st.count("k"))return;
 int total=st.at("k").shape(1);
 for(int p=0;p*KVPage<total;p++)for(auto name:{"k","v"})st.insert_or_assign(kvPageName(name,p),mx::contiguous(cut(st.at(name),p*KVPage,std::min((p+1)*KVPage,total),1)));
 st.erase("k");st.erase("v");
}
inline A flatKV(const std::map<std::string,A>&st,const char* name,int total){
 if(st.count(name))return st.at(name);
 V pages;for(int p=0;p*KVPage<total;p++)pages.push_back(st.at(kvPageName(name,p)));
 return pages.size()==1?pages[0]:mx::concatenate(pages,1);
}
inline void appendKV(std::map<std::string,A>&st,const A&keys,const A&values,int position){
 int n=keys.shape(1);if(position+n>MaxContext)throw std::runtime_error("KV context overflow");
 if(!pagedKV()){
  auto k=position?mx::concatenate({flatKV(st,"k",position),keys},1):keys;
  auto v=position?mx::concatenate({flatKV(st,"v",position),values},1):values;
  if(st.count("k0"))for(int p=0;p<KVPages;p++){st.erase(kvPageName("k",p));st.erase(kvPageName("v",p));}
  st.insert_or_assign("k",k);st.insert_or_assign("v",v);return;
 }
 pageKV(st);
 for(int done=0;done<n;){
  int at=position+done,page=at/KVPage,offset=at%KVPage,count=std::min(n-done,KVPage-offset);
  for(auto name:{"k","v"}){
   auto key=kvPageName(name,page);auto rows=mx::contiguous(cut(std::string(name)=="k"?keys:values,done,done+count,1));
   if(offset){if(st.at(key).shape(1)!=offset)throw std::runtime_error("KV page append position mismatch");rows=mx::concatenate({st.at(key),rows},1);}
   st.insert_or_assign(key,rows);
  }
  done+=count;
 }
}
inline V kvPageInputs(const std::map<std::string,A>&st,int total){
 V inputs;A empty=mx::zeros({2,1,272},mx::uint8);
 for(auto name:{"k","v"})for(int p=0;p<KVPages;p++)inputs.push_back(p*KVPage<total?st.at(kvPageName(name,p)):empty);
 return inputs;
}
inline int kvSharedHeads(){return getenv("SWE_KV_HEADS")?atoi(getenv("SWE_KV_HEADS")):2;}
inline A indexedKVAttention(KernelBank&kb,const A&q,std::map<std::string,A>&st,int total,int position,const std::optional<A>&selection,bool batch){
 int n=batch?q.shape(0):1;bool sparse=bool(selection);int selected=batch?(sparse?2051:total):(sparse?selection->size():total);int parts=(selected+63)/64;
 V inputs{fp(q)};bool pages=pagedKV();
 if(pages){pageKV(st);auto kv=kvPageInputs(st,total);inputs.insert(inputs.end(),kv.begin(),kv.end());}
 else {inputs.push_back(st.at("k"));inputs.push_back(st.at("v"));}
 inputs.push_back(A({total,position,selected},mx::int32));inputs.push_back(selection?*selection:A({0},mx::int32));
 int heads=batch?(getenv("SWE_KV_BATCH_HEADS")?atoi(getenv("SWE_KV_BATCH_HEADS")):1):kvSharedHeads();if(heads!=1&&heads!=2&&heads!=3&&heads!=4&&heads!=6)throw std::runtime_error("Unsupported shared KV head count");
 auto partial=kb.call(pages?"swe_q8_paged_attend":"swe_q8_indexed_attend",inputs,{{n,24,parts,256},{n,24,parts}},{mx::float32,mx::float32},{parts*32,24/heads,n},{32,1,1},{{"HEADS",heads},{"PARTS",parts},{"BATCH",batch},{"SPARSE",sparse}});
 partial.push_back(A({parts},mx::int32));
 auto y=kb.call("swe_q8_batch_merge",partial,{{n,24,256}},{mx::float32},{256,24,n},{32,1,1})[0];
 return batch?y:mx::reshape(y,{24,256});
}
}
