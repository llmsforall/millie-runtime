#include "Graph.hpp"
#include "AsyncTransfers.hpp"
#include "PrefetchWorker.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);g.scratch_mib=64;g.kernel("ops",std::string(argv[1])+"/ops.spv");AsyncTransfers transfers(g);PrefetchWorker worker;
 auto host=g.allocate(48*1024,g.readback_flags()),device=g.floats(48*256),cache=g.floats(48*256),output=g.floats(48*256);void*mapping=nullptr;check(vkMapMemory(g.device,host.memory,0,host.size,0,&mapping),"test host map");std::vector<float>got(48*256);
 for(uint32_t frame=0;frame<12;frame++){
  for(uint32_t layer=0;layer<48;layer++)for(uint32_t j=0;j<256;j++)((float*)mapping)[layer*256+j]=frame*64+layer;
  transfers.begin();g.begin_async();
  for(uint32_t layer=0;layer<48;layer++){
   auto src=host,dst=device,hot=cache,out=output;src.offset=dst.offset=hot.offset=out.offset=layer*1024;src.size=dst.size=hot.size=out.size=1024;VkSemaphore ready{};
   auto task=worker.submit([&ready,&transfers,src,dst,hot,layer]{ready=transfers.upload({},layer,{{src,dst,1024}},{{dst,hot,1024}});});task.get();g.depend_async(ready);g.dispatch("ops",{hot,hot,hot,out},{15,256},2);g.flush_async();
  }
  g.finish_readback(output,got.data(),got.size()*4);transfers.retire();g.release_temporaries();for(uint32_t layer=0;layer<48;layer++)for(uint32_t j=0;j<256;j++)if(got[layer*256+j]!=float(frame*64+layer))throw std::runtime_error("Direct RAM copy changed values");
 }
 vkUnmapMemory(g.device,host.memory);std::cout<<"Direct host-buffer transfers, coordinator visibility and twelve forward passes passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
