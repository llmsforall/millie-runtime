#include "NativeModel.hpp"
#include "PrefillTrace.hpp"
#include <iostream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#ifndef MILLIE_MAPPED_RESIDENCY_FIX
#define MILLIE_MAPPED_RESIDENCY_FIX 0
#endif
namespace nm {
// Experimental benchmark entry point. Callers must discard the model on failure;
// partial layer-major state is not a valid token-boundary checkpoint.
A Model::prefillLayerMajor(const std::vector<int>&tokens,int chunk){
 if(tokens.empty()||chunk<1||chunk>2048||pos+tokens.size()>MaxContext)
  throw std::runtime_error("Invalid layer-major prefill size");
 using Clock=std::chrono::steady_clock;
 const int startPos=pos,total=int(tokens.size());
 const auto started=Clock::now();double loadingWork=0,exposedWait=0,layerWork=0,cacheSetup=0;
 const size_t stride=10240*2;
 const int moeChunk=getenv("LAYER_MOE_CHUNK")?atoi(getenv("LAYER_MOE_CHUNK")):chunk;
 if(moeChunk<chunk||moeChunk>8192)throw std::runtime_error("Invalid layer MoE chunk");
 const bool splitPass=moeChunk!=chunk;
 const bool unrestricted=getenv("MILLIE_LONG_UNRESTRICTED");const bool useSkip=skipping&&!unrestricted;
 const bool pipeline=getenv("LAYER_PIPELINE");
 const bool profile=getenv("LAYER_PROFILE");
 const bool deferred=getenv("LAYER_DEFER_CACHE");
 const char* admissionPath=useSkip?getenv("LAYER_ADMISSION_FILE"):nullptr;
 struct Scratch{int fd=-1;~Scratch(){if(fd>=0)close(fd);}} scratch;
 if(admissionPath){if(pipeline)throw std::runtime_error("Disk admission requires serial chunk execution");scratch.fd=open(admissionPath,O_CREAT|O_TRUNC|O_RDWR,0600);if(scratch.fd<0||fcntl(scratch.fd,F_NOCACHE,1)<0)throw std::runtime_error("Admission scratch open failed");}
 auto scratchIO=[&](void*data,size_t n,size_t offset,bool write){char*p=(char*)data;while(n){ssize_t got=write?pwrite(scratch.fd,p,n,offset):pread(scratch.fd,p,n,offset);if(got<0&&errno==EINTR)continue;if(got<=0)throw std::runtime_error("Admission scratch IO");p+=got;n-=got;offset+=got;}};
 std::map<std::string,double> stages;
 auto mark=Clock::now();
 auto timed=[&](const std::string&name,V values){if(!profile)return;mx::eval(values);mx::synchronize();auto now=Clock::now();stages[name]+=std::chrono::duration<double>(now-mark).count();mark=now;};
 struct Guard{Model&m;size_t limit;~Guard(){m.layerMajorActive=false;m.layerDenseWeights.clear();mx::set_cache_limit(limit);}} guard{*this,mx::set_cache_limit(16*1024*1024)};
 coordinator.drain();w.io.drain();
 V pending;for(auto&st:states)for(auto&[_,v]:st)pending.push_back(v);mx::eval(pending);
 for(auto&c:caches){c.gpuUp.reset();c.gpuDown.reset();c.gpuIDs.reset();c.data.clear();c.slots.clear();c.freeSlots.clear();}
 mx::clear_cache();
 // One overwriteable residual buffer. Admission scores are retained only to
 // preserve the trained routing trajectory in this controlled comparison.
 struct ResidualBuffer {uint8_t* p;size_t n;explicit ResidualBuffer(size_t size):n(size){p=(uint8_t*)mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);if(p==MAP_FAILED)throw std::bad_alloc();}uint8_t*data(){return p;}void release(){if(p){if(munmap(p,n))throw std::runtime_error("Residual unmap failed");p=nullptr;}}~ResidualBuffer(){if(p)munmap(p,n);}} residual(size_t(total)*stride);
 std::vector<float> admission(useSkip?size_t(admissionPath?std::max(chunk,moeChunk):total)*512:0),nextAdmission(useSkip&&splitPass&&!admissionPath?size_t(total)*512:0);
 size_t admissionBase=0,nextAdmissionBase=size_t(total)*512*sizeof(float);
 for(int at=0;at<total;at+=chunk){
  int n=std::min(chunk,total-at);V rows;std::map<int,A> unique;
  for(int t=0;t<n;t++){int token=tokens[at+t];if(!unique.count(token))unique.emplace(token,w.row(P+"embed_tokens.weight",token));rows.push_back(mx::tile(imageEmbeddings.count(startPos+at+t)?imageEmbeddings.at(startPos+at+t):unique.at(token),{4}));}
  auto x=mx::contiguous(mx::stack(rows));mx::eval(x);memcpy(residual.data()+size_t(at)*stride,x.data<void>(),size_t(n)*stride);
 }
 auto embeddingsDone=Clock::now();
 const bool filePrefetch=getenv("LAYER_FILE_PREFETCH");
 struct MappedBank{void*base=MAP_FAILED;size_t length=0,delta=0,size=0;uint8_t sink=0;
  MappedBank(int fd,uint64_t offset,size_t bytes):size(bytes){size_t page=size_t(getpagesize());uint64_t aligned=offset&~uint64_t(page-1);delta=size_t(offset-aligned);length=(delta+size+page-1)&~(page-1);base=mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,off_t(aligned));if(base==MAP_FAILED)throw std::runtime_error("Layer prefetch mmap failed");madvise(base,length,MADV_SEQUENTIAL);madvise(base,length,MADV_WILLNEED);auto data=static_cast<volatile const uint8_t*>(base);for(size_t at=0;at<length;at+=page)sink^=data[at];sink^=data[length-1];}
  ~MappedBank(){if(base!=MAP_FAILED)munmap(base,length);}
  A materialize(){if(getenv("LAYER_GPU_FILE_MAP")){if(!MILLIE_MAPPED_RESIDENCY_FIX)throw std::runtime_error("Mapped buffers require residency fix build");auto b=mx::allocator::make_buffer(base,length);if(!b.ptr())throw std::runtime_error("MLX rejected mapped expert buffer");void*address=base;size_t bytes=length;A a(b,{int(length)},mx::uint8,[address,bytes](mx::allocator::Buffer buffer){mx::allocator::release(buffer);munmap(address,bytes);});base=MAP_FAILED;return cut(a,int(delta),int(delta+size));}auto b=mx::allocator::malloc(size);if(!b.ptr())throw std::bad_alloc();A a(b,{int(size)},mx::uint8);memcpy(b.raw_ptr(),static_cast<const uint8_t*>(base)+delta,size);return a;}
 };
 struct LayerBank{std::optional<A>up,down;std::unique_ptr<MappedBank>mappedUp,mappedDown;double work=0;};
 auto load=[this,filePrefetch](int layer){return w.io.submit([this,layer,filePrefetch]{
  auto readStart=Clock::now();LayerBank b;
  if(filePrefetch){auto upName=expertName(layer,false),downName=expertName(layer,true);size_t upBytes=uint64_t(512)*expertUpBytes,downBytes=uint64_t(512)*expertDownBytes;
   if(upBytes>w.layouts.at(upName).at("nbytes").get<uint64_t>()||downBytes>w.layouts.at(downName).at("nbytes").get<uint64_t>())throw std::runtime_error("Mapped layer bounds");
   b.mappedUp=std::make_unique<MappedBank>(w.fd,w.layouts.at(upName).at("offset"),upBytes);b.mappedDown=std::make_unique<MappedBank>(w.fd,w.layouts.at(downName).at("offset"),downBytes);w.bytes+=upBytes+downBytes;
  }else{b.up=w.readPacked(expertName(layer,false),0,uint64_t(512)*expertUpBytes);b.down=w.readPacked(expertName(layer,true),0,uint64_t(512)*expertDownBytes);}
  b.work=std::chrono::duration<double>(Clock::now()-readStart).count();return b;
 });};
 bool overlap=!getenv("LAYER_SERIAL_LOAD");
 auto bank=load(0);layerMajorActive=true;
 std::cerr<<"PREFILL_POLICY "<<J{{"unrestricted",unrestricted},{"attention_chunk",chunk},{"moe_chunk",moeChunk},{"active_experts",10},{"candidate_experts",unrestricted?512:hot},{"early_admission",useSkip},{"decode_hot",hot},{"decode_bias",bias},{"decode_seed",unrestricted?"last_moe_chunk_mixture_mass":"causal_residency"}}.dump()<<std::endl;
 for(int i=0;i<48;i++){
  if(layerPrefillEnter)layerPrefillEnter(i);
  if(batchKVEnter&&i%4==3)batchKVEnter(i);
  layerDenseWeights.clear();if(aneLayer)aneLayer(i);
  auto began=Clock::now();auto pair=bank.get();double mappedCopy=0;if(filePrefetch){auto copyStart=Clock::now();pair.up=pair.mappedUp->materialize();pair.down=pair.mappedDown->materialize();pair.mappedUp.reset();pair.mappedDown.reset();mappedCopy=std::chrono::duration<double>(Clock::now()-copyStart).count();}auto loaded=Clock::now();
  loadingWork+=pair.work;exposedWait+=std::chrono::duration<double>(loaded-began).count();
  auto&c=caches[i];c.gpuUp=*pair.up;c.gpuDown=*pair.down;for(int e=0;e<512;e++)c.slots[e]=e;
  if(overlap&&i<47)bank=load(i+1);
  J phaseTimes=J::array();
  for(int phase=0;phase<(splitPass?2:1);phase++){
  auto phaseStart=Clock::now();
  struct Pending{int at,n;A x;std::optional<A> next;V done;};
  std::deque<Pending> pending;
  auto finish=[&]{auto&job=pending.front();mx::eval(job.done);
   memcpy(residual.data()+size_t(job.at)*stride,job.x.data<void>(),size_t(job.n)*stride);
   if(job.next){if(admissionPath)scratchIO(job.next->data<float>(),size_t(job.n)*512*4,(splitPass?nextAdmissionBase:0)+size_t(job.at)*512*4,true);else memcpy((splitPass?nextAdmission:admission).data()+size_t(job.at)*512,job.next->data<float>(),size_t(job.n)*512*sizeof(float));}
   pending.pop_front();};
  int block=(splitPass&&phase==1)?moeChunk:chunk;
  for(int at=0;at<total;at+=block){
   releaseCacheOnPressure();if(cancel&&cancel->load())throw std::runtime_error("Cancelled layer-major prefill");
   if(at%8192==0)std::cerr<<"LONG_PROGRESS "<<i<<" "<<at<<" "<<total<<std::endl;
   int n=std::min(block,total-at);pos=startPos+at;
   auto buffer=mx::allocator::malloc(size_t(n)*stride);if(!buffer.ptr())throw std::bad_alloc();
   memcpy(buffer.raw_ptr(),residual.data()+size_t(at)*stride,size_t(n)*stride);
   A x(buffer,{n,10240},mx::bfloat16);
   if(profile){mx::synchronize();mark=Clock::now();}
   auto p=P+"layers."+std::to_string(i)+".";V h;
   std::optional<A> early,next;
   if(!splitPass||phase==0){
   if(i==1)x=batchPle(x,std::vector<int>(tokens.begin()+at,tokens.begin()+at+n));
   timed("ple",{x});
   if(kvBatchEarly&&i%4==2)kvEarly(i+1,x);
   h=batchHC(x,p+"attn_hyper_connection");timed("attention_mixer",h);
   auto a=batchAttention(h[0],i);V av{a};for(auto&[_,v]:states[i])av.push_back(v);
   timed(i%4==3?"sparse_attention":"linear_attention",av);
   x=combineResidual(x,a,h[1]);
   if(useSkip&&i<47){auto dest=P+"layers."+std::to_string(i+1)+".";auto z=batchHC(x,dest+"mlp_hyper_connection",false)[0];
    next=fp(batchLinear(z,dest+"mlp.gate"))+mx::matmul(mx::matmul(fp(z),mx::transpose(w.get(dest+"mlp.skip_router_lora_A.weight"))),mx::transpose(w.get(dest+"mlp.skip_router_lora_B.weight")));}
   V nv{x};if(next)nv.push_back(*next);timed("early_routing",nv);
   }
   if(!splitPass||phase==1){
   if(useSkip&&i>0){if(admissionPath)scratchIO(admission.data(),size_t(n)*512*4,(splitPass?admissionBase:0)+size_t(at)*512*4,false);early=A(admission.data()+(admissionPath?0:size_t(at)*512),{n,512},mx::float32);}
   h=batchHC(x,p+"mlp_hyper_connection");if(!early)early=useSkip?batchLinear(h[0],p+"mlp.gate"):A(0.f);
   timed("expert_mixer",{h[0],h[1],*early});
   auto y=batchMoe(h[0],i,*early);timed("moe",{y});
   x=mx::contiguous(combineResidual(x,y,h[1]));
   }
   x=mx::contiguous(x);
   V done{x};if(next)done.push_back(*next);for(auto&[_,v]:states[i])done.push_back(v);
   mx::async_eval(done);pending.push_back(Pending{at,n,x,next,done});
   if(pending.size()>(pipeline?1:0))finish();
  }
  while(!pending.empty())finish();
  phaseTimes.push_back(std::chrono::duration<double>(Clock::now()-phaseStart).count());
  }
  if(useSkip&&splitPass){if(admissionPath)std::swap(admissionBase,nextAdmissionBase);else admission.swap(nextAdmission);}
  traceResidual(residual.data(),total,10240,i,startPos);if(filePrefetch)layerDenseWeights.clear();
  if(layerPrefillComplete)layerPrefillComplete(i);
  auto cacheStart=Clock::now();
  // Materialize the final decode cache now: these copies must not retain the
  // full layer allocation. Includes the cache transition in measured prefill.
  if(deferred){c.gpuUp.reset();c.gpuDown.reset();c.gpuIDs.reset();c.slots.clear();}
  else if(mappedExperts){buildMappedExpertCache(i,std::vector<int>(c.queue.begin(),c.queue.end()));}
  else {
  V ups,downs;std::vector<int>ids(c.queue.begin(),c.queue.end());c.slots.clear();
  for(int e:ids){c.slots[e]=int(ups.size());ups.push_back(cut(*c.gpuUp,e*expertUpBytes,(e+1)*expertUpBytes));downs.push_back(cut(*c.gpuDown,e*expertDownBytes,(e+1)*expertDownBytes));}
  auto up=mx::concatenate(ups),down=mx::concatenate(downs);mx::eval({up,down});c.gpuUp=up;c.gpuDown=down;c.gpuIDs=A(ids.data(),{hot},mx::int32);mx::eval(*c.gpuIDs);
  }
  cacheSetup+=std::chrono::duration<double>(Clock::now()-cacheStart).count();
  layerWork+=std::chrono::duration<double>(Clock::now()-loaded).count();
  std::cerr<<"LAYER_MAJOR "<<J{{"layer",i},{"tokens",total},{"file_prefetch",filePrefetch},{"mapped_copy_seconds",mappedCopy},{"load_wait",std::chrono::duration<double>(loaded-began).count()},{"load_work",pair.work},{"seconds",std::chrono::duration<double>(Clock::now()-began).count()},{"active_bytes",mx::get_active_memory()},{"phase_seconds",phaseTimes}}.dump()<<std::endl;
  if(!overlap&&i<47)bank=load(i+1);
 }
 if(anePrefillDone)anePrefillDone();
 pos=startPos+total;
 if(prefillNoDecodeCache)return A(0.f);
 if(const char*directory=getenv("MILLIE_PREFILL_AUDIT_DIR")){
  std::string file=std::string(directory)+"/window-"+std::to_string(startPos)+"-"+std::to_string(total)+".f32";std::ofstream audit(file,std::ios::binary);if(!audit)throw std::runtime_error("Cannot write prefill audit");J positions=J::array();
  for(int j=0;j<16;j++){int at=(int64_t(j+1)*total/16)-1;auto b=mx::allocator::malloc(stride);memcpy(b.raw_ptr(),residual.data()+size_t(at)*stride,stride);A r(b,{10240},mx::bfloat16);auto v=fp(cut(lin(hc(r,P+"hyper_connection_mixer",false)[0],"lm_head"),0,248320));mx::eval(v);audit.write((const char*)v.data<float>(),v.nbytes());positions.push_back(startPos+at);}
  if(!audit)throw std::runtime_error("Incomplete prefill audit");std::cerr<<"PREFILL_LOGIT_AUDIT "<<J{{"file",file},{"positions",positions},{"width",248320}}.dump()<<std::endl;
 }
 auto buffer=mx::allocator::malloc(stride);memcpy(buffer.raw_ptr(),residual.data()+size_t(total-1)*stride,stride);
 if(deferred&&getenv("Q3_PREFILL_RELEASE_EARLY")){residual.release();std::vector<float>().swap(admission);std::vector<float>().swap(nextAdmission);}
 A last(buffer,{10240},mx::bfloat16);auto mixed=hc(last,P+"hyper_connection_mixer",false)[0];
 auto logits=fp(cut(lin(mixed,"lm_head"),0,248320));mx::eval(logits);
 if(deferred){
  residual.release();std::vector<float>().swap(admission);std::vector<float>().swap(nextAdmission);mx::synchronize();mx::clear_cache();
  if(layerPrefillReady)layerPrefillReady(logits);
  auto begin=Clock::now();
  for(int i=0;i<48;i++){
   releaseCacheOnPressure();if(cancel&&cancel->load())throw std::runtime_error("Cancelled rebuilding decode cache");auto&c=caches[i];
   std::vector<int>ids(c.queue.begin(),c.queue.end());if(mappedExperts){buildMappedExpertCache(i,ids);continue;}PrefillReads reads;for(int e:ids)reads.emplace(e,w.io.submit([this,i,e]{return PrefillExpertBuffers(readExpert(i,e));}));
   V ups,downs;for(int e:ids){auto bytes=reads.at(e).get();c.slots[e]=int(ups.size());ups.push_back(w.packed(bytes.first));downs.push_back(w.packed(bytes.second));}
   c.gpuUp=mx::concatenate(ups);c.gpuDown=mx::concatenate(downs);c.gpuIDs=A(ids.data(),{hot},mx::int32);mx::eval({*c.gpuUp,*c.gpuDown,*c.gpuIDs});
  }
  cacheSetup+=std::chrono::duration<double>(Clock::now()-begin).count();
 }
 if(profile)std::cerr<<"STAGE_TOTAL "<<J(stages).dump()<<std::endl;
 // Bounded aggregate diagnostics; no external log collector is needed.
 layerPrefillMetrics=J{{"embedding_and_setup_seconds",std::chrono::duration<double>(embeddingsDone-started).count()},{"expert_loading_work_seconds",loadingWork},{"exposed_load_wait_seconds",exposedWait},{"layer_compute_and_host_seconds",layerWork},{"decode_cache_setup_seconds",cacheSetup},{"total_seconds",std::chrono::duration<double>(Clock::now()-started).count()}};
 if(profile)layerPrefillMetrics["synchronized_stage_seconds"]=stages;
 std::cerr<<"LAYER_TOTAL "<<layerPrefillMetrics.dump()<<std::endl;
 return logits;
}
}
