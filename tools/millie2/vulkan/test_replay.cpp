#include "Graph.hpp"
#include <iostream>
#include <numeric>
using namespace millie_vk;
int main(int argc,char**argv){try{if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);g.kernel("ops",std::string(argv[1])+"/ops.spv");auto a=g.floats(512),b=g.floats(512),out=g.floats(130*256);std::vector<float>x(512),y(512);std::iota(x.begin(),x.end(),0.f);std::iota(y.begin(),y.end(),1000.f);g.upload(a,x.data(),2048);g.upload(b,y.data(),2048);
 for(uint32_t frame=0;frame<10;frame++){uint32_t mode=frame%5;g.begin();for(uint32_t i=0;i<130;i++){auto output=out;output.offset=i*1024;output.size=1024;auto input=(mode>=2&&i==70)?b:a;uint32_t n=mode>=3?256:128;g.dispatch("ops",{input,input,input,output},{0,n,128,0,(frame%4)*128},mode>=3?2:1);}g.finish();std::vector<float>actual(130*256);g.download(out,actual.data(),actual.size()*4);for(uint32_t i=0;i<130;i++)for(uint32_t j=0;j<(mode>=3?256:128);j++){float want=float((frame%4)*128+j%128+(mode>=2&&i==70?1000:0));if(actual[i*256+j]!=want)throw std::runtime_error("Stale parameter, binding, or dispatch at frame "+std::to_string(frame));}}
 if(!getenv("MILLIE_VULKAN_DISABLE_COMMAND_CACHE")&&!getenv("MILLIE_VULKAN_DISABLE_DESCRIPTOR_CACHE")&&(g.command_replays<2||g.chunk_replays<2))throw std::runtime_error("Expected command reuse did not occur");
 g.release(a);a=g.floats(512);std::fill(x.begin(),x.end(),7);g.upload(a,x.data(),2048);g.begin();g.dispatch("ops",{a,a,a,out},{0,128,128,0,0},1);g.finish();std::vector<float>actual(128);g.download(out,actual.data(),512);for(auto v:actual)if(v!=7)throw std::runtime_error("Freed buffer retained in command cache");
 std::cout<<"Dynamic parameters, changed bindings/shapes, and buffer replacement passed; whole="<<g.command_replays<<" groups="<<g.chunk_replays<<"\n";return 0;
}catch(std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
