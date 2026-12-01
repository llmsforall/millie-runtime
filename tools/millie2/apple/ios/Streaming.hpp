#pragma once
#include "ExactSelect.hpp"
#include "IndexQuant.hpp"
// Q3 validation: lookahead admits residents; actual query reselects active blocks.
#include "engine/NativeModel.hpp"
#include "engine/KVCache.hpp"
#include "engine/QSA.hpp"
#include <filesystem>
#include <memory>
#include <list>
using namespace nm;
struct KVRead {
 double hitCopy=0,plan=0;
 std::vector<int> blocks;std::vector<uint8_t> bytes;double seconds=0,selectionWait=0;uint64_t calls=0,physical=0,hits=0;
};
struct KVStreaming {
 bool pagedIndex=bool(getenv("KV_PAGED_INDEX"));
 int indexGroup=32;
 bool q8Index=indexQ8Enabled();
 bool unpackedQ8Index=getenv("Q3_INDEX_Q8_UNPACKED")&&atoi(getenv("Q3_INDEX_Q8_UNPACKED"));
 static std::string indexName(int page){return "index_page"+std::to_string(page);}
 void pageIndex(int l){auto&st=m.states[l];
  if(st.count("index_keys")){auto keys=st.at("index_keys");for(int page=0;page*32768<keys.shape(0);page++)st.insert_or_assign(indexName(page),mx::contiguous(cut(keys,page*32768,std::min((page+1)*32768,keys.shape(0)))));st.erase("index_keys");}
  V values;for(int page=0;st.count(indexName(page));page++){auto key=st.at(indexName(page));key=q8Index?packIndexQ8(m.kb,key):unpackIndexQ8(m.kb,key);st.insert_or_assign(indexName(page),key);values.push_back(key);}mx::eval(values);
 }
 A indexScores(int l,const A&q,int blocks=-1){if(blocks<0)blocks=m.pos/4;if(!pagedIndex)return m.kb.call("swe_qsa_batch_scores",{fp(q),m.states[l].at("index_keys")},{{1,4,blocks}},{mx::float32},{((blocks+7)/8)*32,1,1},{32,1,1})[0];V inputs{fp(q)};A empty=mx::zeros({1,q8Index?132:128},q8Index?mx::uint8:mx::bfloat16);for(int page=0;page<8;page++)inputs.push_back(page*32768<blocks?m.states[l].at(indexName(page)):empty);inputs.push_back(A({blocks},mx::int32));return m.kb.call(q8Index?"swe_qsa_paged_scores_q8":"swe_qsa_paged_scores",inputs,{{1,4,blocks}},{mx::float32},{((blocks+7)/8)*32,1,1},{32,1,1})[0];}
 void appendIndex(int l,const A&patched,const A&kw){auto&st=m.states[l];if(!pagedIndex){qsaAppendBatch(mx::reshape(patched,{1,640}),kw,st,m.pos,&m.ropePositions);return;}auto raw=mx::reshape(cut(patched,512,640),{1,128});if(st.count("index_tail"))raw=mx::concatenate({st.at("index_tail"),raw},0);if(raw.shape(0)==4){auto pooled=bf(mx::mean(fp(mx::reshape(raw,{1,4,128})),1));auto key=qsaRope(qsaNorm(pooled,kw),m.pos-3,&m.ropePositions);if(q8Index)key=packIndexQ8(m.kb,key);else if(unpackedQ8Index)key=unpackIndexQ8(m.kb,packIndexQ8(m.kb,key));int block=m.pos/4;auto name=indexName(block/32768);if(block%32768)key=mx::concatenate({st.at(name),key},0);st.insert_or_assign(name,key);st.erase("index_tail");}else st.insert_or_assign("index_tail",raw);}
 const std::map<int,int>* immutablePrefix=nullptr;
 size_t suffixOffset=0;
 std::map<int,std::vector<uint8_t>> repeatData;
 ssize_t readBacking(int l,uint8_t*out,size_t n,size_t offset){
  if(immutablePrefix){
   if(offset<suffixOffset)return pread(immutablePrefix->at(l),out,std::min(n,suffixOffset-offset),offset);
   return pread(files.at(l),out,n,offset-suffixOffset);
  }
  if(!repeatData.count(l)||offset>=1000000ull*Row)return pread(files.at(l),out,n,offset);auto&b=repeatData.at(l);size_t done=0,limit=std::min(n,size_t(1000000ull*Row-offset));while(done<limit){size_t at=(offset+done)%b.size(),count=std::min(limit-done,b.size()-at);memcpy(out+done,b.data()+at,count);done+=count;}if(done<n){auto got=pread(files.at(l),out+done,n-done,offset+done);if(got<0)return got;done+=got;}return done;}
 std::map<int,A> pendingRows;
 void flushRows(){auto start=std::chrono::steady_clock::now();for(auto&[l,row]:pendingRows){mx::eval(row);auto&recent=tail[l];recent.insert(recent.end(),row.data<uint8_t>(),row.data<uint8_t>()+Row);if(m.pos%4==0){writeAll(files.at(l),recent.data(),recent.size(),size_t(tailBase[l])*Row-suffixOffset);writeBytes+=recent.size();recent.clear();tailBase[l]=m.pos;}}pendingRows.clear();timings["deferred_row_flush"]+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}
 using Clock=std::chrono::steady_clock;
 std::map<std::string,double> timings;
 uint64_t candidateChecks=0,candidateQueries=0,candidateCountSum=0;double candidateScoreMax=0;
 static double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}

 std::function<void(int,const A&)> selectionObserver; // Read-only diagnostic; normally unset.
 std::function<void(int,const std::string&,const V&)> diagnosticObserver; // Bounded private same-input units; normally unset.
 double bias=getenv("KV_RESIDENCY_BIAS")?atof(getenv("KV_RESIDENCY_BIAS")):0;
 std::list<int> logicalLRU[48];std::map<int,std::list<int>::iterator> logical[48];
 bool pinResidents=bool(getenv("Q3_KV_PIN_RESIDENTS"));uint64_t pinnedEvictions=0,pinnedFallbackEvictions=0,pinnedActualMisses=0;
 void admit(int l,const A& ids){mx::eval(ids);std::vector<int> missing;for(int j=0;j<ids.size();j++){int b=ids.data<int>()[j];auto it=logical[l].find(b);if(it!=logical[l].end())logicalLRU[l].splice(logicalLRU[l].end(),logicalLRU[l],it->second);else missing.push_back(b);}for(int b:missing){logicalLRU[l].push_back(b);logical[l][b]=std::prev(logicalLRU[l].end());while(int(logical[l].size())>capacity){int victim=logicalLRU[l].front();logical[l].erase(victim);logicalLRU[l].pop_front();if(pinResidents){auto found=cache[l].find(victim);if(found!=cache[l].end()){lru[l].erase(found->second.at);cache[l].erase(found);pinnedEvictions++;}}}}}
 int capacity=getenv("KV_CACHE_BLOCKS")?atoi(getenv("KV_CACHE_BLOCKS")):0;
 struct Cached {std::vector<uint8_t>bytes;std::list<int>::iterator at;};
 std::map<int,Cached>cache[48];std::list<int>lru[48];uint64_t cacheHits=0,selectedBlocks=0;
 Model&m;int mode;std::string dir;int workers=getenv("KV_WORKERS")?atoi(getenv("KV_WORKERS")):4;int gap=getenv("KV_GAP")?atoi(getenv("KV_GAP")):0;Pool readers{workers},selector{1};std::map<int,int>files;
 std::map<int,A>early,oldIDs,oldScores,queries;std::map<int,std::future<KVRead>>pending;std::map<int,std::vector<uint8_t>>tail;
 std::vector<int>tailBase=std::vector<int>(48);uint64_t readBytes=0,readCalls=0,writeBytes=0;double readWork=0,exposed=0,selectWait=0;
 static constexpr int Row=1088,Block=4352;
 KVStreaming(Model&model,int mode_,std::string path,const std::map<int,int>* prefix=nullptr)
 :immutablePrefix(prefix),suffixOffset(prefix?size_t(model.pos/4*4)*Row:0),m(model),mode(mode_),dir(path){
  if(unpackedQ8Index&&(!pagedIndex||q8Index))throw std::runtime_error("Unpacked Q8 reference keys require paged BF16 storage");
  if(pinResidents&&(mode!=3||capacity<=0))throw std::runtime_error("Pinned KV residency requires asynchronous streaming with positive capacity");
  if(mode>=2)std::filesystem::create_directories(dir);
  for(int l=3;l<48;l+=4){auto p=P+"layers."+std::to_string(l)+".self_attn.indexer.index_qk_proj.weight";auto q=cut(m.w.get(p),0,512);mx::eval(q);m.w.loaded.emplace("kv_query."+std::to_string(l),q);
   if(mode>=2){int fd=open((dir+"/layer-"+std::to_string(l)+".kv").c_str(),O_CREAT|O_RDWR,0600);if(fd<0||fcntl(fd,F_NOCACHE,1)<0)throw std::runtime_error("KV file open failed");if(getenv("KV_GLOBAL_NOCACHE")&&fcntl(fd,F_GLOBAL_NOCACHE,1)<0)throw std::runtime_error("Global nocache failed");files[l]=fd;
    if(immutablePrefix||getenv("KV_PREBUILT")){int prefixFD=immutablePrefix?immutablePrefix->at(l):fd;struct stat file{};fstat(prefixFD,&file);if(file.st_size<size_t(m.pos)*Row)throw std::runtime_error("Truncated KV backing");if(m.states[l].count("k")||m.states[l].count("k0"))throw std::runtime_error("Prebuilt restore unexpectedly contains resident KV");int base=m.pos/4*4;tailBase[l]=base;tail[l].resize(size_t(m.pos-base)*Row);if(!tail[l].empty()&&pread(prefixFD,tail[l].data(),tail[l].size(),size_t(base)*Row)!=ssize_t(tail[l].size()))throw std::runtime_error("Tail read failed");continue;}
    auto k=flatKV(m.states[l],"k",m.pos),v=flatKV(m.states[l],"v",m.pos);auto rows=mx::contiguous(mx::transpose(mx::concatenate({k,v},0),{1,0,2}));mx::eval(rows);size_t size=rows.nbytes();if(ftruncate(fd,size))throw std::runtime_error("KV truncate");writeAll(fd,rows.data<uint8_t>(),size,0);
    int base=m.pos/4*4;tailBase[l]=base;tail[l]=std::vector<uint8_t>(rows.data<uint8_t>()+size_t(base)*Row,rows.data<uint8_t>()+size);auto&st=m.states[l];for(auto it=st.begin();it!=st.end();){if(it->first[0]=='k'||it->first[0]=='v')it=st.erase(it);else ++it;}
   }
  }
  if(pagedIndex)for(int l=3;l<48;l+=4)pageIndex(l);
  if(getenv("KV_REPEAT_RAM_CONTROL")){if(!getenv("SYNTHETIC_STRESS_CONTEXT")||atoi(getenv("SYNTHETIC_STRESS_CONTEXT"))!=1000000)throw std::runtime_error("RAM repeat control is only valid for the 1M synthetic fixture");for(int l=3;l<48;l+=4){auto&b=repeatData[l];b.resize(4096ull*Row);if(pread(files.at(l),b.data(),b.size(),0)!=ssize_t(b.size()))throw std::runtime_error("RAM control read");}}
  m.kvEarly=[this](int l,const A&x){begin(l,x);};m.kvAttention=[this](int l,const A&q,const A&k,const A&v,const A&p){return attend(l,q,k,v,p);};
 }
 ~KVStreaming(){m.kvEarly={};m.kvAttention={};selector.drain();readers.drain();for(auto[l,fd]:files)close(fd);}
 static void writeAll(int fd,const uint8_t*b,size_t n,size_t offset){while(n){auto r=pwrite(fd,b,n,offset);if(r<0&&errno==EINTR)continue;if(r<=0)throw std::runtime_error("KV write");b+=r;n-=r;offset+=r;}}
 KVRead fetch(int l,A ids,bool predicted=false){auto start=std::chrono::steady_clock::now();mx::eval(ids);KVRead r;r.selectionWait=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();r.blocks.assign(ids.data<int>(),ids.data<int>()+ids.size());
  // A lookahead warms the cache. Only the current query consumes packed rows.
  if (!predicted) {
   r.bytes.reserve((r.blocks.size()+1)*Block);
   r.bytes.resize(r.blocks.size()*Block);
  }
  auto prof=Clock::now();
  std::vector<int> missing;
  for (int j=0;j<int(r.blocks.size());j++) {
   auto it=cache[l].find(r.blocks[j]);
   if (capacity && it!=cache[l].end()) {
    if (!predicted) memcpy(r.bytes.data()+size_t(j)*Block,it->second.bytes.data(),Block);
    lru[l].splice(lru[l].end(),lru[l],it->second.at);
    r.hits++;
   } else {
    missing.push_back(j);
   }
  }
  if (predicted) r.bytes.resize(missing.size()*Block);
  auto destination=[&](int i) {
   return r.bytes.data()+size_t(predicted?i:missing[i])*Block;
  };
  if(pinResidents&&!predicted)pinnedActualMisses+=missing.size();
  r.hitCopy=elapsed(prof);prof=Clock::now();
  struct Run{int first,count;};std::vector<Run>runs;for(int j=0;j<int(missing.size());){int end=j+1;while(end<int(missing.size())&&r.blocks[missing[end]]-r.blocks[missing[end-1]]<=gap+1)end++;runs.push_back({j,end-j});j=end;}r.calls=runs.size();for(auto run:runs)r.physical+=size_t(r.blocks[missing[run.first+run.count-1]]-r.blocks[missing[run.first]]+1)*Block;
  r.plan=elapsed(prof);start=std::chrono::steady_clock::now();std::vector<std::future<void>>jobs;
  const int activeWorkers=std::min(workers,int(runs.size()));
  for(int worker=0;worker<activeWorkers;worker++) {
   jobs.push_back(readers.submit([&,worker] {
    for(int j=worker;j<int(runs.size());j+=activeWorkers) {
     auto run=runs[j];
     int firstBlock=r.blocks[missing[run.first]];
     size_t n=size_t(r.blocks[missing[run.first+run.count-1]]-firstBlock+1)*Block;
     size_t offset=size_t(firstBlock)*Block, done=0;
     std::vector<uint8_t> buffer;
     auto *out=destination(run.first);
     if (run.count>1) { buffer.resize(n); out=buffer.data(); }
     while(done<n) {
      auto got=readBacking(l,out+done,n-done,offset+done);
      if(got<0&&errno==EINTR)continue;
      if(got<=0)throw std::runtime_error("KV read");
      done+=got;
     }
     if(run.count>1) for(int i=run.first;i<run.first+run.count;i++) {
      int relativeBlock=r.blocks[missing[i]]-firstBlock;
      memcpy(destination(i),out+size_t(relativeBlock)*Block,Block);
     }
    }
   }));
  }
  for(auto&job:jobs)job.get();
  if(capacity) for(int i=0;i<int(missing.size());i++) {
   int block=r.blocks[missing[i]];
   lru[l].push_back(block);
   auto *bytes=destination(i);
   cache[l].emplace(block,Cached{std::vector<uint8_t>(bytes,bytes+Block),std::prev(lru[l].end())});
   while(int(cache[l].size())>capacity) {
    int victim=lru[l].front();lru[l].pop_front();cache[l].erase(victim);
    if(pinResidents)pinnedFallbackEvictions++;
   }
  }
  r.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();return r;
 }
 void begin(int l,const A&residual){auto prof=Clock::now();auto base=P+"layers."+std::to_string(l)+".";auto mixed=m.hc(residual,base+"attn_hyper_connection",false)[0];auto query=bf(mx::matmul(mixed,mx::transpose(m.w.get("kv_query."+std::to_string(l)))));early.insert_or_assign(l,query);
  auto p=base+"self_attn.indexer.";auto q=qsaRope(qsaNorm(mx::reshape(query,{4,128}),m.w.get(p+"q_layernorm.weight")),m.pos);queries.insert_or_assign(l,q);int blocks=m.pos/4;
  A scores(0);if(getenv("KV_FUSED_SCORE")&&pagedIndex){V inputs{fp(q)};A empty=mx::zeros({1,q8Index?132:128},q8Index?mx::uint8:mx::bfloat16);for(int page=0;page<8;page++)inputs.push_back(page*32768<blocks?m.states[l].at(indexName(page)):empty);inputs.push_back(A({blocks},mx::int32));scores=m.kb.call(q8Index?"swe_qsa_paged_fused_q8":"swe_qsa_paged_fused",inputs,{{blocks}},{mx::float32},{((blocks+indexGroup/4-1)/(indexGroup/4))*indexGroup,1,1},{indexGroup,1,1})[0];}else{auto products=mx::reshape(indexScores(l,q),{4,blocks});scores=mx::sum(mx::maximum(products,A(0.f)),0)/A(float(std::sqrt(128.)));}
  if(bias){auto centered=scores-mx::mean(scores);auto sigma=mx::sqrt(mx::mean(centered*centered));if(diagnosticObserver)diagnosticObserver(l,"selector_sigma",{sigma});if(getenv("KV_BIT_BIAS")){auto maskTick=Clock::now();std::vector<uint32_t>bits((blocks+31)/32,0);for(auto&entry:logical[l])if(entry.first<blocks)bits[entry.first/32]|=1u<<(entry.first%32);scores=m.kb.call("kv_bit_bias",{scores,A(bits.data(),{int(bits.size())},mx::uint32),sigma,A(float(bias))},{{blocks}},{mx::float32},{blocks,1,1},{256,1,1})[0];timings["build_bias_bitset_and_graph"]+=elapsed(maskTick);}else{std::vector<float>mask(blocks,0.f);for(auto&entry:logical[l])if(entry.first<blocks)mask[entry.first]=1.f;scores=scores+A(mask.data(),{blocks},mx::float32)*A(float(bias))*sigma;}}
  if(diagnosticObserver)diagnosticObserver(l,"selector_input",{queries.at(l),scores});
  auto ids=exactHierarchicalTop(scores,getenv("KV_TOP_TILE")?atoi(getenv("KV_TOP_TILE")):0);oldIDs.insert_or_assign(l,ids);oldScores.insert_or_assign(l,mx::take(scores,ids));
  mx::async_eval(ids);
  if(mode==3)pending[l]=selector.submit([this,l,ids]{if(pinResidents)admit(l,ids);return fetch(l,ids,true);});
  else if(mode==2)early.insert_or_assign(-l,ids);
  timings["early_submit"]+=elapsed(prof);
 }
 A attend(int l,const A&q,const A&k,const A&v,const A&projection){auto prof=Clock::now();auto&st=m.states[l];auto p=P+"layers."+std::to_string(l)+".self_attn.indexer.";auto patched=projection;
  if(mode==1)appendKV(st,k,v,m.pos);
  std::optional<A>selected;std::map<std::string,A>checkState;if(getenv("KV_CHECK_SELECTION"))checkState=st;
  if(diagnosticObserver)diagnosticObserver(l,"current_indexer_projection",{projection});
  appendIndex(l,patched,m.w.get(p+"k_layernorm.weight"));
  // Commit only predicted admission. Current-query selection never changes logical LRU.
  std::optional<KVRead> prefetched;
  if(mode==3){auto tick=Clock::now();prefetched=pending.at(l).get();exposed+=elapsed(tick);}
  if(capacity&&!pinResidents)admit(l,oldIDs.at(l));
  int completedBlocks=(m.pos+1)/4;
  auto actualQuery=qsaRope(qsaNorm(mx::reshape(cut(projection,0,512),{4,128}),m.w.get(p+"q_layernorm.weight")),m.pos);
  auto aggregate=[&](const A&v,int count){return mx::sum(mx::maximum(mx::reshape(v,{4,count}),A(0.f)),0)/A(float(std::sqrt(128.)));};
  auto fullScores=[&]{return aggregate(indexScores(l,actualQuery,completedBlocks),completedBlocks);};
  auto fullBlocks=[&](const A&values){std::vector<uint8_t>allowed(completedBlocks);for(auto&entry:logical[l])if(entry.first<completedBlocks)allowed[entry.first]=1;if((m.pos+1)%4==0)allowed.back()=1;auto scores=mx::where(A(allowed.data(),{completedBlocks},mx::uint8),values,A(-INFINITY));return mx::sort(mx::astype(cut(mx::argsort(-scores),0,512),mx::int32));};
  A blocks(0);
  const bool residentScorer = pagedIndex && q8Index && m.kb.fs.count("q3_qsa_candidate_scores_q8_paged");
  if(residentScorer || getenv("Q3_KV_CANDIDATE_ONLY")){
   if(!pagedIndex&&q8Index)throw std::runtime_error("Resident-only Q8 selection requires paged keys");
   auto eligibleTick=Clock::now();std::vector<int>eligible;for(auto&entry:logical[l])if(entry.first<completedBlocks)eligible.push_back(entry.first);
   if((m.pos+1)%4==0&&(eligible.empty()||eligible.back()!=completedBlocks-1))eligible.push_back(completedBlocks-1);
   if(eligible.size()<512)throw std::runtime_error("Insufficient resident selector candidates");
   int count=eligible.size();A candidates(eligible.data(),{count},mx::int32);timings["build_resident_candidate_vector"]+=elapsed(eligibleTick);
   auto products=[&](){if(!pagedIndex)return m.kb.call("q3_qsa_candidate_scores",{fp(actualQuery),st.at("index_keys"),candidates},{{1,4,count}},{mx::float32},{((count+7)/8)*32,1,1},{32,1,1})[0];
    V inputs{fp(actualQuery)};A empty=mx::zeros({1,q8Index?132:128},q8Index?mx::uint8:mx::bfloat16);for(int page=0;page<8;page++)inputs.push_back(page*32768<completedBlocks?st.at(indexName(page)):empty);inputs.push_back(candidates);
    return m.kb.call(q8Index?"q3_qsa_candidate_scores_q8_paged":"q3_qsa_candidate_scores_bf16_paged",inputs,{{1,4,count}},{mx::float32},{((count+7)/8)*32,1,1},{32,1,1})[0];}();auto scores=aggregate(products,count);
   auto rank=mx::astype(cut(mx::argsort(-scores),0,512),mx::int32);blocks=mx::sort(mx::take(candidates,rank));candidateQueries++;candidateCountSum+=count;
   if(getenv("Q3_KV_CHECK_CANDIDATE")&&((m.pos&15)<4||candidateChecks==0)){
    auto full=fullScores();float error=mx::max(mx::abs(mx::take(full,candidates)-scores)).item<float>();candidateScoreMax=std::max(candidateScoreMax,double(error));candidateChecks++;
    if(error!=0.f||!mx::all(blocks==fullBlocks(full)).item<bool>())throw std::runtime_error("Resident-only selector must be exact; maximum score error="+J(error).dump());
   }
  }else blocks=fullBlocks(fullScores());
  auto ids=mx::reshape(mx::reshape(blocks,{512,1})*A(4,mx::int32)+mx::arange(0,4,1,mx::int32),{-1});int complete=(m.pos+1)/4*4;if(complete<m.pos+1)ids=mx::concatenate({ids,mx::arange(complete,m.pos+1,1,mx::int32)});selected=ids;
  timings["selection_graph"]+=elapsed(prof);prof=Clock::now();

  timings["logical_admit"]+=elapsed(prof);prof=Clock::now();
  if(mode==1){auto out=indexedKVAttention(m.kb,q,st,m.pos+1,m.pos,selected,false);timings["attention_graph"]+=elapsed(prof);return out;}
  auto row=mx::contiguous(mx::reshape(mx::concatenate({k,v},0),{Row}));pendingRows.insert_or_assign(l,row);timings["row_pack_and_wait"]+=elapsed(prof);prof=Clock::now();auto&recent=tail[l];if(tailBase[l]+int(recent.size()/Row)!=m.pos)throw std::runtime_error("KV tail position");
  // Keep the newly completed block local until this attention has consumed it.
  timings["tail_copy"]+=elapsed(prof);auto tick=std::chrono::steady_clock::now();mx::eval(blocks);
  std::vector<int> historical;
  for(int j=0;j<blocks.size();++j)if(blocks.data<int>()[j]<m.pos/4)historical.push_back(blocks.data<int>()[j]);
  auto read=fetch(l,A(historical.data(),{int(historical.size())},mx::int32));
  exposed+=std::chrono::duration<double>(Clock::now()-tick).count();prof=Clock::now();
  if(prefetched){readBytes+=prefetched->physical;readCalls+=prefetched->calls;readWork+=prefetched->seconds;}
  timings["worker_hit_copy"]+=read.hitCopy;timings["worker_read_plan"]+=read.plan;prof=Clock::now();cacheHits+=read.hits;selectedBlocks+=read.blocks.size();readWork+=read.seconds;selectWait+=read.selectionWait;readBytes+=read.physical;readCalls+=read.calls;
  if((m.pos+1)%4){std::vector<int> cpuIDs;cpuIDs.reserve(read.blocks.size()*4+3);for(int block:read.blocks)for(int j=0;j<4;j++)cpuIDs.push_back(block*4+j);for(int t=(m.pos+1)/4*4;t<=m.pos;t++)cpuIDs.push_back(t);selected=A(cpuIDs.data(),{int(cpuIDs.size())},mx::int32);}else mx::eval(*selected);
  if(selectionObserver)selectionObserver(l,*selected);
  timings["final_selection_wait"]+=elapsed(prof);prof=Clock::now();
  // fetch packs historical blocks in selected-ID order. The newest block, if
  // selected, is last and consists of the packed tail followed by the new row.
  int n=selected->size();
  read.bytes.insert(read.bytes.end(),recent.begin(),recent.end());
  timings["selection_wait_and_staging_copy"]+=elapsed(prof);prof=Clock::now();
  // Append-only durable backing for later tokens; no fsync is required for an ephemeral inference cache.
  // Writes are deferred until the complete token graph has executed.
  timings["append_write"]+=elapsed(prof);prof=Clock::now();
  int stored=read.bytes.size()/Row+1;auto packed=mx::concatenate({A(read.bytes.data(),{stored-1,4,272},mx::uint8),mx::reshape(row,{1,4,272})},0);auto keys=mx::contiguous(mx::transpose(cut(packed,0,2,1),{1,0,2}));auto vals=mx::contiguous(mx::transpose(cut(packed,2,4,1),{1,0,2}));int parts=(n+63)/64,heads=kvSharedHeads();
  timings["upload_graph"]+=elapsed(prof);prof=Clock::now();
  auto physical=mx::arange(n,mx::int32),info=A({stored,m.pos,n},mx::int32);
  if(diagnosticObserver)diagnosticObserver(l,"attention_input",{fp(q),keys,vals,info,physical,*selected});
  auto partial=m.kb.call("swe_q8_indexed_attend",{fp(q),keys,vals,info,physical},{{1,24,parts,256},{1,24,parts}},{mx::float32,mx::float32},{parts*32,24/heads,1},{32,1,1},{{"HEADS",heads},{"PARTS",parts},{"BATCH",false},{"SPARSE",true}});partial.push_back(A({parts},mx::int32));auto out=mx::reshape(m.kb.call("swe_q8_batch_merge",partial,{{1,24,256}},{mx::float32},{256,24,1},{32,1,1})[0],{24,256});
  if(diagnosticObserver)diagnosticObserver(l,"attention_output",{partial[0],partial[1],out});
  timings["attention_graph"]+=elapsed(prof);return out;
 }
};
