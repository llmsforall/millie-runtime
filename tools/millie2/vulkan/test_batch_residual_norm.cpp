#include "Graph.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("SHADERS CANDIDATE");Graph g(0);
 g.kernel("rms",std::string(argv[1])+"/rms.spv");g.kernel("ops",std::string(argv[1])+"/batch_ops.spv");g.kernel("fused",argv[2]);
 for(uint32_t n:{1,17,128,1024,8192}){
 uint32_t cols=2560,rows=n*4;auto x=g.floats(rows*cols),w=g.floats(cols),inj=g.floats(rows),upd=g.floats(n*cols),res=g.floats(rows*cols),out=g.floats(rows*cols);
 std::vector<float>a(rows*cols),b(cols),c(rows),d(n*cols),ref(a.size()),actual(a.size()),refres(a.size()),actres(a.size());
 for(size_t i=0;i<a.size();i++)a[i]=std::sin(float(i)*.03f)*.7f;
 for(size_t i=0;i<b.size();i++)b[i]=std::cos(float(i)*.04f)*.1f;
 for(size_t i=0;i<c.size();i++)c[i]=float(i%9)*.125f;
 for(size_t i=0;i<d.size();i++)d[i]=std::sin(float(i)*.09f)*.3f;
 g.upload(x,a.data(),x.size);g.upload(w,b.data(),w.size);g.upload(inj,c.data(),inj.size);g.upload(upd,d.data(),upd.size);
 for(uint32_t mode=0;mode<3;mode++){
 g.upload(x,a.data(),x.size);g.begin();
 if(mode==0){g.dispatch("ops",{x,inj,upd,res},{4,10240,2560},80,n);g.dispatch("rms",{res,w,res,out},{rows,cols,cols,1},rows,rows<=48?8:1);}
 else g.dispatch("fused",{x,w,inj,upd,mode==2?x:res,out},{rows,cols,cols,1},rows);
 g.finish();g.download(out,mode?actual.data():ref.data(),out.size);g.download(mode==2?x:res,mode?actres.data():refres.data(),res.size);
 if(mode&&(memcmp(actual.data(),ref.data(),out.size)||memcmp(actres.data(),refres.data(),res.size)))throw std::runtime_error("Not bit exact");
 std::cout<<"tokens="<<n<<" mode="<<mode<<" ms="<<g.execute_seconds*1000<<std::endl;
 }
 for(auto v:{out,res,upd,inj,w,x})g.release(v);
 }
 std::cout<<"Batched and in-place residual normalization match exactly\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
