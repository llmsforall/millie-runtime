#include "Graph.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("Usage: test-split-rms SHADERS");
 Graph g(0);g.kernel("rms",std::string(argv[1])+"/rms.spv");
 for(uint32_t rows:{1,4,24,48})for(uint32_t cols:{128,640,2560})for(uint32_t shift:{0,1}){
  auto x=g.floats(rows*cols),w=g.floats(cols),out=g.floats(rows*cols);
  std::vector<float>a(rows*cols),b(cols),reference(rows*cols),actual(rows*cols);
  for(size_t i=0;i<a.size();i++)a[i]=(i/cols)%3==0?0:std::sin(float(i)*.03f)*((i/cols)%3==1?1e-5f:.7f);
  for(size_t i=0;i<b.size();i++)b[i]=std::cos(float(i)*.04f)*.1f;
  g.upload(x,a.data(),a.size()*4);g.upload(w,b.data(),b.size()*4);
  for(uint32_t parts:{1,2,4,8}){
   g.begin();g.dispatch("rms",{x,w,x,out},{rows,cols,cols,shift},rows,parts);g.finish();
   g.download(out,actual.data(),actual.size()*4);
   for(auto v:actual)if(!std::isfinite(v))throw std::runtime_error("Nonfinite RMS output");
   if(parts==1)reference=actual;else if(actual!=reference)throw std::runtime_error("Split RMS changed output");
  }
  g.release(out);g.release(w);g.release(x);
 }
 std::cout<<"Split RMS matches single-group reduction for 24 cases, both weight conventions, and zero/tiny/ordinary inputs\n";
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
