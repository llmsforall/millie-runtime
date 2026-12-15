#pragma once
#include "Streaming.hpp"
#include "FixedKVProfile.hpp"
#include <sys/clonefile.h>
// App-owned disk state. Snapshots clone immutable backing files; restoring a
// branch never overwrites KV still referenced by a different chat checkpoint.
struct FixedKVSnapshot {
 std::string directory;
 std::vector<std::vector<int>> logical=std::vector<std::vector<int>>(48);
 bool temporary=true;
 ~FixedKVSnapshot(){if(temporary&&!directory.empty()){std::error_code e;std::filesystem::remove_all(directory,e);}}
};
struct FixedKV {
 nm::Model& model;std::string root,working;
 std::unique_ptr<KVStreaming> stream;
 std::vector<std::vector<int>> logical=std::vector<std::vector<int>>(48);
 nm::J selectionTrace=nm::J::array();
 bool disk=false;
 std::function<void()> prepareBatch,finishBatch;
 int attachFloor=16384;
 FixedKV(nm::Model&m,std::string path,FixedKVProfile profile={}):model(m),root(std::move(path)),working(root+"/working"),attachFloor(std::min(profile.residentTokens,16384)){
  profile.validate();
  std::filesystem::create_directories(working);
  setenv("KV_CACHE_BLOCKS",std::to_string(profile.blocks()).c_str(),1);setenv("KV_RESIDENCY_BIAS",std::to_string(profile.bias).c_str(),1);
  const char*options[][2]={{"KV_WORKERS","4"},{"KV_GAP","3"},{"KV_PAGED_INDEX","1"},{"KV_FUSED_SCORE","1"},{"KV_BIT_BIAS","1"},{"KV_TOP_TILE","4096"},{"Q3_KV_PIN_RESIDENTS","1"}};
  for(auto&o:options)setenv(o[0],o[1],1);
 }
 static void copy(const std::string&a,const std::string&b){std::filesystem::remove(b);if(clonefile(a.c_str(),b.c_str(),0))throw std::runtime_error("Fixed Q8 snapshots require APFS cloning; refusing a full KV copy");}
 void flattenIndexLayer(int l,bool forceBF16=false){auto&st=model.states[l];if(!st.count("index_page0"))return;
  if(st.at("index_page0").dtype()==nm::mx::uint8&&nm::indexQ8Enabled()&&!forceBF16)return;
  nm::V pages;for(int p=0;st.count(KVStreaming::indexName(p));p++)pages.push_back(nm::unpackIndexQ8(model.kb,st.at(KVStreaming::indexName(p))));auto keys=pages.size()==1?pages[0]:nm::mx::concatenate(pages,0);nm::mx::eval(keys);for(int p=0;p<8;p++)st.erase(KVStreaming::indexName(p));st.insert_or_assign("index_keys",keys);
 }
 void flattenIndex(){for(int l=3;l<48;l+=4)flattenIndexLayer(l);}
 void packLayerIndex(int l){if(!nm::indexQ8Enabled())return;auto&st=model.states[l];if(!st.count("index_keys"))return;auto keys=st.at("index_keys");nm::V pages;for(int p=0;p*32768<keys.shape(0);p++){auto packed=nm::packIndexQ8(model.kb,nm::mx::contiguous(nm::cut(keys,p*32768,std::min((p+1)*32768,keys.shape(0)))));pages.push_back(packed);st.insert_or_assign(KVStreaming::indexName(p),packed);}nm::mx::eval(pages);st.erase("index_keys");}
 void detach(){if(!stream)return;stream->selector.drain();stream->readers.drain();nm::mx::synchronize();stream->flushRows();for(int l=3;l<48;l+=4){logical[l].assign(stream->logicalLRU[l].begin(),stream->logicalLRU[l].end());auto&t=stream->tail[l];if(!t.empty())KVStreaming::writeAll(stream->files.at(l),t.data(),t.size(),size_t(stream->tailBase[l])*KVStreaming::Row);}stream.reset();flattenIndex();}
 void abandon(){if(stream){stream->selector.drain();stream->readers.drain();nm::mx::synchronize();stream->pendingRows.clear();stream.reset();}model.batchKVEnter={};model.batchKVExit={};}
 void attach(){if(stream||(!disk&&model.pos<attachFloor))return;flattenIndex();if(disk)setenv("KV_PREBUILT","1",1);else unsetenv("KV_PREBUILT");stream=std::make_unique<KVStreaming>(model,3,working);disk=true;unsetenv("KV_PREBUILT");for(int l=3;l<48;l+=4)for(int id:logical[l]){stream->logicalLRU[l].push_back(id);stream->logical[l][id]=std::prev(stream->logicalLRU[l].end());}}
 nm::A step(int token){attach();auto out=model.step(token);if(stream)stream->flushRows();return out;}
 void loadLayer(int l,int pos){
  flattenIndexLayer(l,true);
  if(!disk||!pos)return;
  int fd=open((working+"/layer-"+std::to_string(l)+".kv").c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("Missing conversation KV");fcntl(fd,F_NOCACHE,1);
  // Read interleaved disk rows directly into final K/V pages. Avoid a full
  // CPU prefix copy, a second GPU row copy, and a transposed full-prefix copy.
  std::vector<uint8_t> tile(512*1088);auto&st=model.states[l];
  try{for(int page=0;page*nm::KVPage<pos;page++){
   int begin=page*nm::KVPage,n=std::min(nm::KVPage,pos-begin);size_t bytes=size_t(2)*n*272;
   auto kb=nm::mx::allocator::malloc(bytes),vb=nm::mx::allocator::malloc(bytes);
   nm::A keys(kb,{2,n,272},nm::mx::uint8),values(vb,{2,n,272},nm::mx::uint8);
   auto*kd=static_cast<uint8_t*>(kb.raw_ptr());auto*vd=static_cast<uint8_t*>(vb.raw_ptr());
   for(int at=0;at<n;at+=512){int count=std::min(512,n-at);size_t size=size_t(count)*1088,done=0;
    while(done<size){auto got=pread(fd,tile.data()+done,size-done,size_t(begin+at)*1088+done);if(got<0&&errno==EINTR)continue;if(got<=0)throw std::runtime_error("Incomplete conversation KV");done+=got;}
    for(int t=0;t<count;t++)for(int head=0;head<2;head++){
     size_t offset=(size_t(head)*n+at+t)*272;memcpy(kd+offset,tile.data()+size_t(t)*1088+head*272,272);memcpy(vd+offset,tile.data()+size_t(t)*1088+(head+2)*272,272);
    }
   }
   st.insert_or_assign(nm::kvPageName("k",page),keys);st.insert_or_assign(nm::kvPageName("v",page),values);
   if(getenv("MILLIE_KV_PAGE_CHECK"))for(int t:{0,n/2,n-1}){
    uint8_t original[1088];if(pread(fd,original,sizeof(original),size_t(begin+t)*1088)!=sizeof(original))throw std::runtime_error("KV page validation read failed");
    auto kr=nm::mx::contiguous(nm::cut(keys,t,t+1,1)),vr=nm::mx::contiguous(nm::cut(values,t,t+1,1));nm::mx::eval({kr,vr});
    if(memcmp(kr.data<uint8_t>(),original,544)||memcmp(vr.data<uint8_t>(),original+544,544))throw std::runtime_error("KV page layout validation failed");
   }
  }}catch(...){close(fd);throw;}close(fd);

 }
 nm::A kvRange(const std::map<std::string,nm::A>&st,const char*name,int begin,int end){
  if(st.count(name))return nm::cut(st.at(name),begin,end,1);
  nm::V parts;for(int page=begin/nm::KVPage;page*nm::KVPage<end;page++)parts.push_back(nm::cut(st.at(nm::kvPageName(name,page)),std::max(begin-page*nm::KVPage,0),std::min(end-page*nm::KVPage,nm::KVPage),1));
  return parts.size()==1?parts[0]:nm::mx::concatenate(parts,1);
 }
 void storeLayer(int l,int total,int start=0){
  auto&st=model.states[l];int fd=open((working+"/layer-"+std::to_string(l)+".kv").c_str(),O_CREAT|O_RDWR,0600);if(fd<0)throw std::runtime_error("Cannot create conversation KV");fcntl(fd,F_NOCACHE,1);
  try{for(int at=start;at<total;at+=512){int n=std::min(512,total-at);auto rows=nm::mx::contiguous(nm::mx::transpose(nm::mx::concatenate({kvRange(st,"k",at,at+n),kvRange(st,"v",at,at+n)},0),{1,0,2}));nm::mx::eval(rows);KVStreaming::writeAll(fd,rows.data<uint8_t>(),rows.nbytes(),size_t(at)*1088);}}catch(...){close(fd);throw;}close(fd);
  for(auto it=st.begin();it!=st.end();)if(it->first[0]=='k'||it->first[0]=='v')it=st.erase(it);else ++it;
 }
 nm::A longPrefill(const std::vector<int>&ids){
  detach();if(prepareBatch)prepareBatch();int start=model.pos,total=start+int(ids.size());
  bool tensor=getenv("MILLIE_LONG_TENSOR");if(tensor){setenv("SWE_PREFILL_TENSOR","1",1);unsetenv("SWE_EXPERT_SIMD_BANK");setenv("SWE_EXPERT_FULLBANK","1",1);}
  setenv("LAYER_SERIAL_LOAD","1",1);setenv("LAYER_DEFER_CACHE","1",1);int moeChunk=getenv("MILLIE_LONG_MOE_CHUNK")?atoi(getenv("MILLIE_LONG_MOE_CHUNK")):2048;if(moeChunk!=2048&&moeChunk!=4096)throw std::runtime_error("Invalid long-prefill MoE chunk");setenv("LAYER_MOE_CHUNK",std::to_string(moeChunk).c_str(),1);setenv("LAYER_ADMISSION_FILE",(working+"/admission.tmp").c_str(),1);
  model.batchKVEnter=[&](int l){loadLayer(l,start);};model.layerPrefillComplete=[&](int l){if(l%4==3){storeLayer(l,total,start);packLayerIndex(l);}};
  auto clear=[&]{if(finishBatch)finishBatch();if(tensor){setenv("SWE_PREFILL_TENSOR","0",1);setenv("SWE_EXPERT_SIMD_BANK","1",1);unsetenv("SWE_EXPERT_FULLBANK");}model.batchKVEnter={};model.layerPrefillComplete={};unsetenv("LAYER_ADMISSION_FILE");std::filesystem::remove(working+"/admission.tmp");};
  try{auto logits=model.prefillLayerMajor(ids,512);clear();disk=true;attach();return logits;}catch(...){clear();throw;}
 }
 nm::A prefill(const std::vector<int>&ids){
  // Keep activation storage bounded in the real app, whose UI also needs
  // memory. Each window still completes all chunks of each layer before loading
  // the next layer. Prefix KV is admitted one sparse layer at a time.
  int window=nm::indexQ8Enabled()?16384:32768;if(const char* test=getenv("MILLIE_PRO_TEST_WINDOW"))window=std::clamp(atoi(test),4096,32768);
  if(ids.size()>size_t(window)){nm::A result(0.f);for(size_t at=0;at<ids.size();at+=window)result=longPrefill(std::vector<int>(ids.begin()+at,ids.begin()+std::min(ids.size(),at+window)));return result;}
  if(ids.size()>=8192)return longPrefill(ids);
  nm::A logits(0.f);
  // A batch reloads the on-disk history one layer at a time. For a short
  // follow-up on a long prefix, keep using the streamed attention cache.
  if (ids.size() < 32 || (disk && model.pos >= 65536 && ids.size() <= 64)) {
   for (int token : ids) logits = step(token);
   return logits;
  }
  detach();if(prepareBatch)prepareBatch();
  try{
   for(size_t start=0;start<ids.size();start+=64){int n=std::min(size_t(64),ids.size()-start),pos=model.pos;
    if(disk){model.batchKVEnter=[&,pos](int l){loadLayer(l,pos);};
     model.batchKVExit=[&,pos,n](int l){auto&st=model.states[l];auto rows=nm::mx::contiguous(nm::mx::transpose(nm::mx::concatenate({kvRange(st,"k",pos,pos+n),kvRange(st,"v",pos,pos+n)},0),{1,0,2}));nm::mx::eval(rows);int fd=open((working+"/layer-"+std::to_string(l)+".kv").c_str(),O_RDWR);if(fd<0)throw std::runtime_error("Missing writable KV");try{KVStreaming::writeAll(fd,rows.data<uint8_t>(),rows.nbytes(),size_t(pos)*1088);}catch(...){close(fd);throw;}close(fd);for(auto it=st.begin();it!=st.end();)if(it->first[0]=='k'||it->first[0]=='v')it=st.erase(it);else ++it;packLayerIndex(l);};
    }
    // For a final singleton, restore decode streaming rather than invoking the
    // batch hooks (step does not use them).
    if(n==1){if(finishBatch)finishBatch();model.batchKVEnter={};model.batchKVExit={};logits=step(ids[start]);detach();}
    else {if(prepareBatch)prepareBatch();logits=model.prefillChunk(std::vector<int>(ids.begin()+start,ids.begin()+start+n),true);if(finishBatch)finishBatch();}
    model.batchKVEnter={};model.batchKVExit={};
    if(!disk&&model.pos>=attachFloor){attach();detach();}
   }
  }catch(...){if(finishBatch)finishBatch();model.batchKVEnter={};model.batchKVExit={};throw;}
  attach();return logits;
 }
 std::shared_ptr<FixedKVSnapshot> snapshot(){detach();if(!disk)return {};auto s=std::make_shared<FixedKVSnapshot>();s->logical=logical;s->directory=root+"/snapshot-"+std::string(NSUUID.UUID.UUIDString.UTF8String);std::filesystem::create_directories(s->directory);for(int l=3;l<48;l+=4){auto name="/layer-"+std::to_string(l)+".kv";copy(working+name,s->directory+name);}attach();return s;}
 void restore(const std::shared_ptr<FixedKVSnapshot>&s){abandon();disk=bool(s);logical.assign(48,{});if(s){logical=s->logical;for(int l=3;l<48;l+=4){auto name="/layer-"+std::to_string(l)+".kv";copy(s->directory+name,working+name);}}}
};
