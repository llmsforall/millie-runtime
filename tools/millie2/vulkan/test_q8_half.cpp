#include "Attention.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);g.kernel("q8_half",std::string(argv[1])+"/q8_half.spv");
 for(uint32_t context:{1u,17u,65u,2048u,65536u})for(uint32_t tokens:{context,std::max(1u,context/2)}){
  std::vector<uint8_t> packed(2ull*context*272);std::vector<uint16_t> expected(2ull*tokens*256);
  const float scales[]={0,0.000000059604644775390625f,0.0000001f,0.000244140625f,0.003f,1,128};
  for(uint32_t h=0;h<2;h++)for(uint32_t t=0;t<context;t++)for(uint32_t block=0;block<8;block++){
   _Float16 scale=(_Float16)scales[(h*19+t+block)%7];size_t at=(size_t(h)*context+t)*272+block*34;memcpy(packed.data()+at,&scale,2);
   for(uint32_t j=0;j<32;j++){int8_t code=int((h*71+t*37+block*32+j)%256)-128;packed[at+2+j]=uint8_t(code);
    if(t<tokens){_Float16 value=(_Float16)(float(scale)*float(code));memcpy(&expected[(size_t(h)*tokens+t)*256+block*32+j],&value,2);}
   }
  }
  auto input=g.allocate(packed.size());g.upload(input,packed.data(),packed.size());g.begin();auto output=unpack_attention_cache(g,input,context,tokens);g.finish();
  std::vector<uint16_t> actual(expected.size());g.download(output,actual.data(),actual.size()*2);
  if(actual!=expected)throw std::runtime_error("Q8 reconstruction changed half bits at context "+std::to_string(context));
  g.release_temporaries();g.release(input);std::cout<<"Exact half bits: context "<<context<<", filled "<<tokens<<"\n";
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
