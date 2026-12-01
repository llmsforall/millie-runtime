#include "Graph.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);g.kernel("ops",std::string(argv[1])+"/ops.spv");g.scratch_mib=64;
 auto before=g.device_allocated_bytes;auto bank=g.floats(1024);if(g.device_allocated_bytes<=before)throw std::runtime_error("Allocation not counted");auto allocated=g.device_allocated_bytes;
 g.device_limit_bytes=allocated+4096;auto refused=g.allocate(8192,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,0,true);if(refused.buffer)throw std::runtime_error("Optional allocation ignored cap");bool rejected=false;try{g.allocate(8192);}catch(const std::runtime_error&){rejected=true;}if(!rejected)throw std::runtime_error("Required allocation ignored cap");g.device_limit_bytes=0;
 std::vector<float>data(1024,2),got(1024);g.upload(bank,data.data(),4096);
 for(int run=0;run<3;run++){
  g.begin();auto held=g.floats(1024);g.dispatch("ops",{bank,bank,bank,held},{15,1024},8);g.pause();
  std::vector<float>part(256,float(run+3));Buffer slot=bank;slot.offset=256*4;slot.size=256*4;g.upload_many({{slot,part.data(),part.size()*4}});
  g.resume();auto later=g.floats(1024);g.dispatch("ops",{bank,bank,bank,later},{15,1024},8);g.finish();g.download(held,got.data(),4096);
  for(size_t i=0;i<got.size();i++)if(got[i]!=data[i])throw std::runtime_error("Paused scratch changed");g.download(later,got.data(),4096);for(size_t i=256;i<512;i++)data[i]=part[i-256];if(got!=data)throw std::runtime_error("Resumed graph missed upload");g.release_temporaries();
 }
 auto amount=bank.allocation_bytes;auto total=g.device_allocated_bytes;g.release(bank);if(g.device_allocated_bytes!=total-amount)throw std::runtime_error("Release not counted");
 std::cout<<"Allocation caps, coalesced slot uploads, pause/resume scratch lifetime and replay passed\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
