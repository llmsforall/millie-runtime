#include "Graph.hpp"
#include <cmath>
#include <iostream>
#include <limits>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");
 Graph g(0);g.kernel("rms",std::string(argv[1])+"/rms.spv");g.kernel("ops",std::string(argv[1])+"/ops.spv");g.kernel("fused",std::string(argv[1])+"/residual_norm.spv");
 const uint32_t rows=4,cols=2560;
 auto x=g.floats(rows*cols),w=g.floats(cols),injection=g.floats(rows),update=g.floats(cols),res=g.floats(rows*cols),out=g.floats(rows*cols);
 std::vector<float>a(rows*cols),b(cols),inj(rows),upd(cols),reference(rows*cols),actual(rows*cols),refres(rows*cols),actres(rows*cols),sentinel(rows*cols,std::numeric_limits<float>::quiet_NaN());
 for(float magnitude:{0.f,1e-7f,.7f,8.f})for(uint32_t parts:{1,4,8}){
  for(size_t i=0;i<a.size();i++)a[i]=std::sin(float(i)*.03f)*magnitude;
  for(size_t i=0;i<b.size();i++){b[i]=std::cos(float(i)*.04f)*.1f;upd[i]=std::sin(float(i)*.09f)*magnitude;}
  for(size_t i=0;i<inj.size();i++)inj[i]=float(i)*.25f;
  g.upload(x,a.data(),a.size()*4);g.upload(w,b.data(),b.size()*4);g.upload(injection,inj.data(),inj.size()*4);g.upload(update,upd.data(),upd.size()*4);
  for(uint32_t mode=0;mode<2;mode++){
   g.upload(res,sentinel.data(),res.size);g.upload(out,sentinel.data(),out.size);g.begin();
   for(int rep=0;rep<200;rep++)if(mode==0){g.dispatch("ops",{x,injection,update,res},{4,rows*cols,cols},(rows*cols+127)/128);g.dispatch("rms",{res,w,res,out},{rows,cols,cols,1},rows,parts);}else g.dispatch("fused",{x,w,injection,update,res,out},{rows,cols,cols,1},rows,parts);
   g.finish();g.download(out,mode?actual.data():reference.data(),out.size);g.download(res,mode?actres.data():refres.data(),res.size);g.release_temporaries();std::cout<<"magnitude="<<magnitude<<" parts="<<parts<<" fused="<<mode<<" ms="<<g.execute_seconds*5<<std::endl;
  }
  for(size_t i=0;i<actual.size();i++)if(!std::isfinite(actual[i])||!std::isfinite(actres[i])||memcmp(&actual[i],&reference[i],4)||memcmp(&actres[i],&refres[i],4))throw std::runtime_error("Residual/normalization mismatch");
 }
 std::cout<<"Exact residual and normalization outputs for all cases\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
