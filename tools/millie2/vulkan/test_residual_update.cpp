#include "Graph.hpp"
#include "PackedReference.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("Usage: test-residual-update SHADERS");Graph g(0);g.kernel("ops",std::string(argv[1])+"/batch_ops.spv");
 for(uint32_t n:{1,17,512}){
  std::vector<float>x(n*10240),b(n*4),c(n*2560),actual(x.size());
  for(size_t i=0;i<x.size();i++)x[i]=bf_round(std::sin(float(i)*.017f));
  for(size_t i=0;i<b.size();i++)b[i]=bf_round(std::cos(float(i)*.031f));
  for(size_t i=0;i<c.size();i++)c[i]=bf_round(std::sin(float(i)*.023f)*.1f);
  auto residual=g.floats(x.size()),injection=g.floats(b.size()),update=g.floats(c.size());g.upload(residual,x.data(),x.size()*4);g.upload(injection,b.data(),b.size()*4);g.upload(update,c.data(),c.size()*4);
  g.begin();for(int step=0;step<5;step++)g.dispatch("ops",{residual,injection,update,residual},{4,10240,2560},80,n);g.finish();g.download(residual,actual.data(),actual.size()*4);
  for(int step=0;step<5;step++)for(uint32_t t=0;t<n;t++)for(uint32_t j=0;j<10240;j++)x[t*10240+j]=bf_round(x[t*10240+j]+bf_round(b[t*4+j/2560]*c[t*2560+j%2560]));
  if(actual!=x)throw std::runtime_error("In-place residual differs from CPU reference");g.release(update);g.release(injection);g.release(residual);
 }
 std::cout<<"Repeated in-place residual updates match CPU reference at 1, 17, and 512 tokens\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
