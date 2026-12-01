#include "Graph.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");
 Graph g(0);g.kernel("ops",std::string(argv[1])+"/ops.spv");
 auto input=g.floats(512),output=g.floats(512);
 std::vector<float>x(512),actual(256),debug(256);
 for(uint32_t frame=0;frame<12;frame++){
  for(size_t i=0;i<x.size();i++)x[i]=float(frame*1000+i);
  g.upload(input,x.data(),x.size()*4);
  auto view=output;view.offset=256;view.size=256*4;
  g.begin();g.dispatch("ops",{input,input,input,view},{0,256,256,0,frame%2*256},2);
  g.finish_readback(view,actual.data(),actual.size()*4);
  for(size_t i=0;i<actual.size();i++)if(actual[i]!=x[frame%2*256+i])throw std::runtime_error("Stale readback");
  g.download(view,debug.data(),debug.size()*4);
  if(actual!=debug)throw std::runtime_error("Readback differs from independent transfer");
 }
 if(!getenv("MILLIE_VULKAN_DISABLE_COMMAND_CACHE")&&g.command_replays<2)throw std::runtime_error("Readback command reuse missing");
 // Grow both independent staging buffers, then return to a small result.
 const size_t count=2*1024*1024;
 auto large=g.floats(count);std::vector<float>big(count),got(count);
 for(size_t i=0;i<count;i++)big[i]=float(i%65536);
 g.upload(large,big.data(),count*4);g.download(large,got.data(),count*4);
 g.begin();g.finish_readback(large,got.data(),count*4);
 if(got!=big)throw std::runtime_error("Grown readback mismatch");
 g.release(output);output=g.floats(512);g.zero(output);
 g.begin();
 bool rejected=false;try{g.finish_readback(output,actual.data(),output.size+4);}catch(const std::runtime_error&){rejected=true;}
 if(!rejected)throw std::runtime_error("Oversized readback accepted");
 g.finish_readback(output,actual.data(),actual.size()*4);
 for(float v:actual)if(v!=0)throw std::runtime_error("Replaced source retained");
 std::cout<<"Readback replay, offset, staging growth, independent transfers, and bounds passed\n";
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
