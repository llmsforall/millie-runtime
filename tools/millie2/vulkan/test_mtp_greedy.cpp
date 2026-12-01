#include "Greedy.hpp"
#include <cmath>
#include <iostream>
#include <limits>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("Usage: test-mtp-greedy DEVICE SHADERS");Graph g(std::stoul(argv[1]));g.kernel("mtp_argmax",std::string(argv[2])+"/mtp_argmax.spv");
 for(uint32_t size:{1u,127u,1025u,248077u})for(uint32_t tokens:{1u,5u})for(uint32_t bad:{0u,1u,2u})for(uint32_t ties:{0u,1u}){
  uint32_t stride=size+13;std::vector<float>values(size_t(tokens)*stride,std::numeric_limits<float>::quiet_NaN());
  for(uint32_t t=0;t<tokens;t++){for(uint32_t i=0;i<size;i++)values[t*stride+i]=std::sin(float(i+t)*.17f)*20;if(size>31){values[t*stride+17]=100;if(ties)values[t*stride+size-2]=100;}if(bad)values[t*stride+size/2]=bad==1?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::infinity();}
  auto input=g.allocate(values.size()*4);g.upload(input,values.data(),values.size()*4);g.begin();auto result=greedy_tokens(g,input,size,stride,tokens);std::vector<uint32_t>host(tokens*4);g.finish_readback(result,host.data(),host.size()*4);g.release_temporaries();
  for(uint32_t t=0;t<tokens;t++){if(bad){if(host[t*4+2]==0)throw std::runtime_error("Nonfinite logit not detected");}else{auto first=values.begin()+t*stride;uint32_t expected=std::max_element(first,first+size)-first;if(greedy_id(host.data()+t*4,size)!=expected)throw std::runtime_error("Greedy token differs");float score;memcpy(&score,&host[t*4],4);if(score!=values[t*stride+expected])throw std::runtime_error("Greedy score differs");float second=-std::numeric_limits<float>::infinity();for(uint32_t i=0;i<size;i++)if(i!=expected)second=std::max(second,values[t*stride+i]);float actual;memcpy(&actual,&host[t*4+3],4);if(second!=actual)throw std::runtime_error("Greedy runner-up differs");}}
  g.release(input);std::cout<<"vocabulary="<<size<<" tokens="<<tokens<<" ties="<<ties<<" nonfinite="<<bad<<" passed=true\n";
 }
 return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
