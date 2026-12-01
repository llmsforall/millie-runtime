#include "Graph.hpp"
#include <cmath>
#include <iostream>
#include <numeric>
#include <limits>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);g.kernel("route",std::string(argv[1])+"/route.spv");g.kernel("ops",std::string(argv[1])+"/ops.spv");g.kernel("candidate",std::string(argv[1])+"/route_prepare.spv");
 auto logits=g.floats(512),residents=g.floats(512),ids=g.floats(10),prob=g.floats(10),x=g.floats(2560),out=g.floats(2560);
 std::vector<float> l(512),input(2560),refprob(10),actprob(10),refinput(2560),actinput(2560);std::vector<uint32_t> resident(512),refids(10),actids(10);
 for(uint32_t count:{10,128,512})for(uint32_t mode:{0,1,2}){
  for(size_t i=0;i<resident.size();i++){resident[i]=(i*47+13)%512;l[i]=mode==0?0.f:mode==1?float(int(i%37)-18)*.125f:std::sin(float(i)*.17f)*5;}
  for(size_t i=0;i<input.size();i++)input[i]=std::sin(float(i)*.13f)*(i%3==0?1e-7f:.9f);
  g.upload(logits,l.data(),l.size()*4);g.upload(residents,resident.data(),resident.size()*4);g.upload(x,input.data(),input.size()*4);
  for(uint32_t fused=0;fused<2;fused++){
   g.begin();for(unsigned rep=0;rep<200;rep++)if(fused)g.dispatch("candidate",{logits,residents,ids,prob,x,out},{count,10,0,2560},21);else{g.dispatch("route",{logits,residents,ids,prob},{count,10},1);g.dispatch("ops",{x,x,x,out},{15,2560},20);}g.finish();g.download(ids,fused?actids.data():refids.data(),40);g.download(prob,fused?actprob.data():refprob.data(),40);g.download(out,fused?actinput.data():refinput.data(),out.size);g.release_temporaries();std::cout<<"count="<<count<<" mode="<<mode<<" fused="<<fused<<" ms="<<g.execute_seconds*5<<std::endl;
  }
  if(refids!=actids||memcmp(refprob.data(),actprob.data(),40)||memcmp(refinput.data(),actinput.data(),out.size))throw std::runtime_error("Routing or input mismatch");
  for(float v:actprob)if(!std::isfinite(v))throw std::runtime_error("Nonfinite probability");for(float v:actinput)if(!std::isfinite(v))throw std::runtime_error("Nonfinite input");
 }
 std::cout<<"Exact routing IDs, probabilities, and half input in all cases\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
