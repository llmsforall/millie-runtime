#include "Graph.hpp"
#include "ExpertCache.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);for(auto k:{"route","offload_route"})g.kernel(k,std::string(argv[1])+"/"+k+".spv");
 auto local=g.floats(513),resident=g.floats(512),selected=g.floats(20),ids=g.floats(10),mix=g.floats(10);std::vector<uint32_t>seed(512);for(unsigned j=0;j<512;j++)seed[j]=(j*47+13)%512;
 std::array<float,513>logits{};std::array<float,512>admission{};std::array<uint32_t,10>refids{},gotids{};std::array<float,10>refmix{},gotmix{};
 for(uint32_t capacity:{10u,48u,128u,512u})for(int mode:{0,1,2}){
  ExpertCache cache;cache.reset(seed,capacity);for(unsigned j=0;j<512;j++){logits[j]=mode==0?0.f:mode==1?float(int(j%37)-18)*.125f:sin(float(j)*.17f)*5;admission[j]=cos(float(j)*.13f);}
  auto chosen=cache.route(logits.data(),admission.data(),1.f);std::vector<uint32_t>pairs;for(auto e:chosen){pairs.push_back(e);pairs.push_back(cache.slot[e]);}
  g.upload(local,logits.data(),sizeof(logits));g.upload(resident,cache.physical.data(),cache.physical.size()*4);g.upload(selected,pairs.data(),pairs.size()*4);
  g.begin();g.dispatch("route",{local,resident,ids,mix},{capacity,10,513},1);g.finish();g.download(ids,refids.data(),40);g.download(mix,refmix.data(),40);g.release_temporaries();
  g.begin();g.dispatch("offload_route",{local,selected,ids,mix},{513},1);g.finish();g.download(ids,gotids.data(),40);g.download(mix,gotmix.data(),40);g.release_temporaries();
  if(refids!=gotids||memcmp(refmix.data(),gotmix.data(),40))throw std::runtime_error("Offloaded local routing differs");
 }
 std::cout<<"Offloaded IDs and BF16 mixture weights exactly match GPU local routing\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
