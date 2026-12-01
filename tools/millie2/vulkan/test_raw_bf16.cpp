#include "Graph.hpp"
#include "PackedReference.hpp"
#include <nlohmann/json.hpp>
#include <iostream>
#include <cmath>
#include <limits>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);
 for(auto name:{"raw_mv","raw_matrix"})g.kernel(name,std::string(argv[1])+"/"+name+".spv");
 for(auto name:{"raw_bf16_mv","raw_bf16_matrix","raw_bf16_block"})g.kernel(name,std::string(argv[1])+"/"+name+".spv");
 for(uint32_t rows:{513u,640u})for(auto mode: {std::pair<uint32_t,bool>{1,false},{17,false},{17,true},{129,true},{4096,true}}){uint32_t n=mode.first;bool matrix=mode.second;
  constexpr uint32_t cols=2560;
  std::vector<float>w(rows*cols),x(n*cols);std::vector<uint16_t>packed(w.size());
  for(size_t i=0;i<w.size();i++){w[i]=bf_round(sin(float(i%8191)*.017f)*.3f);uint32_t bits;memcpy(&bits,&w[i],4);packed[i]=bits>>16;}
  for(size_t i=0;i<x.size();i++)x[i]=bf_round(cos(float(i%4093)*.019f)*.3f);
  auto wf=g.floats(w.size()),wb=g.allocate(packed.size()*2),in=g.floats(x.size()),out=g.floats(n*rows);
  g.upload(wf,w.data(),w.size()*4);g.upload(wb,packed.data(),packed.size()*2);g.upload(in,x.data(),x.size()*4);
  std::vector<float>ref(n*rows),got(n*rows);
  for(uint32_t variant=0;variant<(matrix?2u:3u);variant++){bool compact=variant!=0;
   std::vector<float>sentinel(n*rows,std::numeric_limits<float>::quiet_NaN());g.upload(out,sentinel.data(),out.size);
   g.begin();for(unsigned rep=0;rep<20;rep++){
    std::string name=variant==2?"raw_bf16_block":compact?(!matrix?"raw_bf16_mv":"raw_bf16_matrix"):(!matrix?"raw_mv":"raw_matrix");
    g.dispatch(name,{compact?wb:wf,in,in,out},{rows,cols,n},!matrix?rows:(rows+31)/32,!matrix?1:(n+31)/32,!matrix?n:1);
   }g.finish();g.download(out,compact?got.data():ref.data(),out.size);g.release_temporaries();
   if(compact)for(size_t i=0;i<got.size();i++)if(!std::isfinite(got[i])||!std::isfinite(ref[i])||memcmp(&got[i],&ref[i],4))throw std::runtime_error("Projection output changed");
   std::cout<<nlohmann::json{{"rows",rows},{"tokens",n},{"matrix",matrix},{"variant",variant},{"ms",g.execute_seconds*50}}.dump()<<std::endl;
  }
  size_t different=0;for(size_t i=0;i<got.size();i++)different+=!std::isfinite(got[i])||!std::isfinite(ref[i])||memcmp(&got[i],&ref[i],4)!=0;
  std::cout<<"different="<<different<<std::endl;if(different)throw std::runtime_error("Projection output changed");
  for(auto b:{wf,wb,in,out})g.release(b);
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
