#include "Graph.hpp"
#include "AsyncTransfers.hpp"
#include "PrefetchWorker.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);g.scratch_mib=64;g.kernel("ops",std::string(argv[1])+"/ops.spv");auto transfer_queue=g.transfer_queue;g.transfer_queue=g.queue;bool rejected=false;try{AsyncTransfers invalid(g);}catch(const std::runtime_error&){rejected=true;}g.transfer_queue=transfer_queue;if(!rejected)throw std::runtime_error("Single-queue async execution was not rejected");AsyncTransfers transfers(g);PrefetchWorker worker;
 auto input=g.floats(48*256),output=g.floats(48*256);std::vector<float>got(48*256);
 for(uint32_t frame=0;frame<8;frame++){
  transfers.begin();g.begin_async();
  for(uint32_t layer=0;layer<48;layer++){
   std::vector<float>data(256,float(frame*64+layer));auto in=input;in.offset=layer*1024;in.size=1024;auto out=output;out.offset=layer*1024;out.size=1024;
   VkSemaphore ready{};auto pending=worker.submit([&,in,layer,data]{if(layer%2){auto first=in;first.size=512;auto last=in;last.offset+=512;last.size=512;transfers.upload({{first,nullptr,512}},layer,{},{},[&](void*p){memcpy(p,data.data(),512);},false);ready=transfers.upload({{last,nullptr,512}},layer,{},{},[&](void*p){memcpy(p,data.data()+128,512);});}else ready=transfers.upload({{in,data.data(),1024}},layer);});pending.get();g.depend_async(ready);
   g.dispatch("ops",{in,in,in,out},{15,256},2);g.flush_async();
  }
  g.finish_readback(output,got.data(),got.size()*4);transfers.retire();g.release_temporaries();
  for(uint32_t layer=0;layer<48;layer++)for(uint32_t j=0;j<256;j++)if(got[layer*256+j]!=float(frame*64+layer))throw std::runtime_error("Async lifetime/visibility failure");
 }
 std::cout<<"Async staging reuse, semaphore visibility, immutable parameters and forward retirement passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
