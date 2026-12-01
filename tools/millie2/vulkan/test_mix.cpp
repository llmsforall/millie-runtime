#include "Graph.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("Usage: test-mix DEVICE SHADERS");
 Graph g(std::stoul(argv[1]));g.kernel("batch_ops",std::string(argv[2])+"/batch_ops.spv");
 for(uint32_t tokens:{1,17,128,1024}){
  const uint32_t width=2560,streams=4;size_t count=size_t(tokens)*width*streams;
  std::vector<float> a(count),b(count);
  for(size_t i=0;i<count;i++){
   a[i]=std::sin(float(i)*.019f)*((i%11==0)?80.f:8.f);
   b[i]=std::cos(float(i)*.071f)*((i%7==0)?.000001f:2.f);
  }
  auto ab=g.floats(count),bb=g.floats(count);g.upload(ab,a.data(),count*4);g.upload(bb,b.data(),count*4);
  g.begin();auto sigmoid=g.floats(count),reference=g.floats(size_t(tokens)*width),fused=g.floats(size_t(tokens)*width);
  g.dispatch("batch_ops",{ab,ab,ab,sigmoid},{3,width*streams},(width*streams+127)/128,tokens);
  g.dispatch("batch_ops",{sigmoid,bb,bb,reference},{12,width,0,streams},(width+127)/128,tokens);
  g.dispatch("batch_ops",{ab,bb,bb,fused},{20,width,0,streams},(width+127)/128,tokens);g.finish();
  std::vector<float> expected(size_t(tokens)*width),actual(expected.size());
  g.download(reference,expected.data(),expected.size()*4);g.download(fused,actual.data(),actual.size()*4);
  for(size_t i=0;i<actual.size();i++)if(!std::isfinite(actual[i])||actual[i]!=expected[i])throw std::runtime_error("Fused mixing changed rounding at "+std::to_string(i));
  g.release_temporaries();g.release(bb);g.release(ab);
  std::cout<<"Fused mixing exactly matches staged operations: "<<tokens<<" tokens\n";
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
