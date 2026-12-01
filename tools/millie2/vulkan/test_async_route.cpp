#include "Graph.hpp"
#include "ExpertCache.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);g.scratch_mib=64;for(auto k:{"route_cached_batch","offload_route"})g.kernel(k,std::string(argv[1])+"/"+k+".spv");
 constexpr uint32_t n=33;auto local=g.floats(n*513),residents=g.floats(n*512+512),selected=g.floats(n*20),ids=g.floats(n*10),mix=g.floats(n*10),reference=g.floats(n*10),refmix=g.floats(n*10);
 std::vector<uint32_t>seed(512);for(unsigned j=0;j<512;j++)seed[j]=(j*47+13)%512;
 for(uint32_t hot:{10u,48u,128u,512u})for(int mode:{0,1,2})for(bool remapped:{false,true}){
  ExpertCache cache;cache.reset(seed,hot);std::vector<float>logits(n*513);std::array<float,512>admission{};std::vector<uint32_t>maps,pairs;
  auto bank_slot=[&](uint32_t expert){return remapped?(expert*13+5)%512:expert;};
  for(uint32_t t=0;t<n;t++){for(unsigned j=0;j<512;j++){logits[t*513+j]=mode==0?0.f:mode==1?float(int((j+t)%37)-18)*.125f:sin(float(j+t)*.17f)*5;admission[j]=cos(float(j+t)*.13f);}auto chosen=cache.route(logits.data()+t*513,admission.data(),1.f);maps.insert(maps.end(),cache.physical.begin(),cache.physical.end());for(auto e:chosen){pairs.push_back(e);pairs.push_back(bank_slot(e));}}
  if(remapped)for(uint32_t e=0;e<512;e++)maps.push_back(bank_slot(e));
  g.upload(local,logits.data(),logits.size()*4);g.upload(residents,maps.data(),maps.size()*4);g.upload(selected,pairs.data(),pairs.size()*4);g.begin_async();g.dispatch("route_cached_batch",{local,residents,ids,mix},{hot,10,513,remapped?n*hot:0u},n);g.flush_async();g.dispatch("offload_route",{local,selected,reference,refmix},{513},n);g.finish();
  std::vector<uint32_t>a(n*10),b(n*10);g.download(ids,a.data(),a.size()*4);g.download(reference,b.data(),b.size()*4);if(a!=b)throw std::runtime_error("Causal batch route IDs differ");g.download(mix,a.data(),a.size()*4);g.download(refmix,b.data(),b.size()*4);if(a!=b)throw std::runtime_error("Causal batch mixtures differ");g.release_temporaries();
 }
 std::cout<<"Asynchronous batched resident routing matches CPU causal selection and GPU mixture exactly\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
