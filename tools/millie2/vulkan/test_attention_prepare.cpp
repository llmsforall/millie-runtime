#include "Graph.hpp"
#include "PackedReference.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);
 for(auto k:{"ops","rms","hadamard"})g.kernel(k,std::string(argv[1])+"/"+k+".spv");g.kernel("prepare",std::string(argv[1])+"/attention_prepare.spv");
 for(uint32_t interleaved:{0u,1u}){
  uint32_t heads=interleaved?24:2,n=heads*256;auto input=g.floats(n*(interleaved?2:1)),weight=g.floats(256),output=g.floats(n),gate=g.floats(n);
  std::vector<float>x(n*(interleaved?2:1)),w(256),ref(n),got(n),gates(n);for(size_t j=0;j<w.size();j++)w[j]=bf_round(sin(float(j)*.11f)*.3f);g.upload(weight,w.data(),w.size()*4);
  auto dispatch=[&](bool fused,uint32_t pos){if(fused)g.dispatch("prepare",{input,weight,input,output,gate},{pos,interleaved,256},heads);else{Buffer selected=input;if(interleaved){selected=g.floats(n);g.dispatch("ops",{input,input,input,selected},{16,n,256,0,0,0,0,0},(n+127)/128);g.dispatch("ops",{input,input,input,gate},{16,n,256,0,256,0,0,0},(n+127)/128);}auto normalized=g.floats(n),rope=g.floats(n);g.dispatch("rms",{selected,weight,selected,normalized},{heads,256,256,1},heads);g.dispatch("ops",{normalized,normalized,normalized,rope},{14,n,256,0,0,0,pos,0},(n+127)/128);g.dispatch("hadamard",{rope,rope,rope,output},{256},heads);}};
  for(float magnitude:{0.f,1e-7f,.3f,8.f})for(uint32_t pos:{0u,1u,127u,2048u,65535u}){
   for(size_t j=0;j<x.size();j++)x[j]=bf_round(sin(float((j*7+pos)%8191)*.13f)*magnitude);g.upload(input,x.data(),x.size()*4);
   g.begin();dispatch(false,pos);g.finish();g.download(output,ref.data(),n*4);g.release_temporaries();
   g.begin();dispatch(true,pos);g.finish();g.download(output,got.data(),n*4);g.download(gate,gates.data(),n*4);g.release_temporaries();
   size_t different=0;for(size_t j=0;j<n;j++){different+=memcmp(&ref[j],&got[j],4)!=0;if(interleaved)different+=gates[j]!=x[(j/256)*512+256+j%256];}
   std::cout<<"interleaved="<<interleaved<<" magnitude="<<magnitude<<" pos="<<pos<<" different="<<different<<std::endl;if(different)throw std::runtime_error("Output differs");
  }
  for(bool fused:{false,true}){g.begin();for(int i=0;i<200;i++)dispatch(fused,8192);g.finish();std::cout<<"interleaved="<<interleaved<<" fused="<<fused<<" ms="<<g.execute_seconds*5<<std::endl;g.release_temporaries();}
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
