#include "Graph.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);g.kernel("mv",std::string(argv[1])+"/admission_mv.spv");
 for(uint32_t cols:{8u,2560u})for(uint32_t tokens:{1u,17u}){
  uint32_t rows=cols==8?512:8,stride=rows==512?513:0;std::vector<float>w(rows*cols),x(tokens*cols),base(tokens*513),out(tokens*rows);
  for(size_t j=0;j<w.size();j++)w[j]=sin(float(j)*.13f)*.013f;for(size_t j=0;j<x.size();j++)x[j]=cos(float(j)*.07f)*.4f;for(size_t j=0;j<base.size();j++)base[j]=float(int(j%53)-26)*.125f;
  auto wb=g.floats(w.size()),xb=g.floats(x.size()),bb=g.floats(base.size()),y=g.floats(out.size());g.upload(wb,w.data(),w.size()*4);g.upload(xb,x.data(),x.size()*4);g.upload(bb,base.data(),base.size()*4);
  g.begin();g.dispatch("mv",{wb,xb,bb,y},{rows,cols,stride},rows,1,tokens);g.finish();g.download(y,out.data(),out.size()*4);g.release_temporaries();
  double error=0;for(uint32_t t=0;t<tokens;t++)for(uint32_t r=0;r<rows;r++){double ref=stride?base[t*stride+r]:0.;for(uint32_t k=0;k<cols;k++)ref+=double(w[r*cols+k])*x[t*cols+k];error=std::max(error,std::abs(ref-out[t*rows+r]));}if(error>2e-6)throw std::runtime_error("Admission adapter differs from independent reference");std::cout<<"cols="<<cols<<" tokens="<<tokens<<" max_error="<<error<<'\n';
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
