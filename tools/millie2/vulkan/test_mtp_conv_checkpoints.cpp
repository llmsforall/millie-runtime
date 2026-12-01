#include "Graph.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("DEVICE SHADER");Graph g(std::stoul(argv[1]));g.enable_profile(false);g.kernel("candidate",argv[2]);
 for(uint32_t n:{1u,2u,3u,4u,5u,8u}){
  std::vector<uint32_t>h(3*10240),x(n*16512);uint32_t rng=92;for(auto*values:{&h,&x})for(auto&v:*values){rng=1664525*rng+1013904223;v=rng;}
  auto hb=g.allocate(h.size()*4),xb=g.allocate(x.size()*4),out=g.allocate(size_t(n)*3*10240*4);g.upload(hb,h.data(),h.size()*4);g.upload(xb,x.data(),x.size()*4);
  std::vector<uint32_t>expected(n*3*10240),actual(expected.size());double times[2]{};
  for(int candidate=0;candidate<2;candidate++){
   for(int rep=0;rep<7;rep++){
    g.begin();if(candidate)g.dispatch("candidate",{xb,hb,xb,out},{n},80,n*3);
    else for(uint32_t t=0;t<n;t++)for(uint32_t j=0;j<3;j++){int token=int(t)+int(j)-2;if(token<0)g.copy(hb,out,10240*4,uint32_t(token+3)*10240*4,(t*3+j)*10240*4);else g.copy(xb,out,10240*4,uint32_t(token)*16512*4,(t*3+j)*10240*4);}
    g.finish();g.release_temporaries();if(rep)times[candidate]+=g.execute_seconds/6;
   }g.download(out,candidate?actual.data():expected.data(),expected.size()*4);
  }
  if(actual!=expected)throw std::runtime_error("Convolution checkpoints differ");
  std::cout<<"tokens="<<n<<" reference_ms="<<times[0]*1000<<" candidate_ms="<<times[1]*1000<<" all_checkpoint_bits_exact=true"<<std::endl;
  for(auto b:{hb,xb,out})g.release(b);
 }return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
