#include "Graph.hpp"
#include "PackedReference.hpp"
#include <iostream>
#include <cmath>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc<2||argc>3)throw std::runtime_error("SHADERS [DEVICE]");Graph g(argc==3?std::stoul(argv[2]):0);
 for(auto name:{"qsa","rms","ops"})g.kernel(name,std::string(argv[1])+"/"+name+".spv");
 g.kernel("prepare",std::string(argv[1])+"/qsa_prepare.spv");
 auto input=g.floats(640),weight=g.floats(128),tail=g.floats(512),keys=g.allocate(16384*128*sizeof(uint16_t));
 std::vector<float> x(640),w(128),initial(512),ref_tail(512),got_tail(512);
 std::vector<uint16_t> ref_keys(16384*128),got_keys(ref_keys.size());
 for(unsigned j=0;j<128;j++)w[j]=bf_round(sin(float(j)*.11f)*.3f);
 g.upload(weight,w.data(),w.size()*4);
 for(float magnitude:{0.f,1e-7f,.3f,8.f}){
  for(unsigned j=0;j<512;j++)initial[j]=bf_round(cos(float(j)*.1f)*magnitude);
  for(bool fused:{false,true}){
   g.upload(tail,initial.data(),initial.size()*4);g.zero(keys);
   for(uint32_t pos:{0u,1u,2u,3u,4u,5u,6u,7u,15u,2046u,2047u,2048u,8190u,8191u,65534u,65535u}){
    for(unsigned j=0;j<640;j++)x[j]=bf_round(sin(float((j*7+pos)%8191)*.13f)*magnitude);
    g.upload(input,x.data(),x.size()*4);g.begin();
    if(fused)g.dispatch("prepare",{input,tail,weight,keys},{pos},1);
    else{
     g.dispatch("qsa",{input,tail,input,input},{0,pos},1);
     if(pos%4==3){
      auto pooled=g.floats(128),norm=g.floats(128),key=g.floats(128);
      g.dispatch("qsa",{input,tail,input,pooled},{1},1);
      g.dispatch("rms",{pooled,weight,pooled,norm},{1,128,128,1},1);
      g.dispatch("ops",{norm,norm,norm,key},{14,128,128,0,0,0,pos-3,0},1);
      g.dispatch("qsa",{key,key,key,keys},{4,pos/4},1);
     }
    }
    g.finish();g.release_temporaries();
   }
   g.download(tail,fused?got_tail.data():ref_tail.data(),512*4);
   g.download(keys,fused?got_keys.data():ref_keys.data(),keys.size);
  }
  size_t different=0;for(size_t j=0;j<ref_keys.size();j++)different+=ref_keys[j]!=got_keys[j];
  for(size_t j=0;j<512;j++)different+=memcmp(&ref_tail[j],&got_tail[j],4)!=0;
  std::cout<<"magnitude="<<magnitude<<" different="<<different<<std::endl;
  if(different)throw std::runtime_error("QSA state differs");
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
