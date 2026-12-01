#include "Graph.hpp"
#include "PackedReference.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("Usage: test-batch-conv SHADERS");Graph g(0);g.kernel("reference",std::string(argv[1])+"/batch_delta_prepare.spv");g.kernel("candidate",std::string(argv[1])+"/batch_delta_direct.spv");g.begin();g.finish();g.release_temporaries();
 for(uint32_t n:{3,4,17,128,513}){
  std::vector<float>x(n*16512),w(40960),h(30720),a(48),b(48),seq((n+3)*10240),ga(n*48),gb(n*48);
  for(size_t i=0;i<x.size();i++)x[i]=bf_round(std::sin(float(i)*.013f)*.7f);
  for(size_t i=0;i<w.size();i++)w[i]=bf_round(std::cos(float(i)*.017f)*.4f);
  for(size_t i=0;i<h.size();i++)h[i]=bf_round(std::sin(float(i)*.019f)*.1f);
  for(size_t i=0;i<a.size();i++){a[i]=std::sin(float(i)*.031f);b[i]=std::cos(float(i)*.033f);}
  std::copy(h.begin(),h.end(),seq.begin());for(uint32_t t=0;t<n;t++){std::copy_n(x.begin()+t*16512,10240,seq.begin()+(t+3)*10240);std::copy_n(x.begin()+t*16512+16384,48,ga.begin()+t*48);std::copy_n(x.begin()+t*16512+16448,48,gb.begin()+t*48);}
  size_t mark=g.buffers.size();auto upload=[&](const std::vector<float>&v){auto p=g.floats(v.size());g.upload(p,v.data(),v.size()*4);return p;};auto input=upload(x),weights=upload(w),hist=upload(h),alog=upload(a),bias=upload(b),sequence=upload(seq),aa=upload(ga),bb=upload(gb);auto conv=g.floats(n*10240),norm=g.floats(n*4096),gates=g.floats(n*96);std::vector<float>rc(n*10240),rn(n*4096),rg(n*96),ac(rc.size()),an(rn.size()),ag(rg.size()),ah(h.size());
  for(int candidate=0;candidate<2;candidate++){g.begin();for(int repeat=0;repeat<10;repeat++){if(candidate)g.dispatch("candidate",{input,weights,hist,conv,norm,gates,alog,bias},{0,n},57,n);else{g.dispatch("reference",{sequence,weights,sequence,conv},{0,10240},80,n);g.dispatch("reference",{conv,conv,conv,norm},{1},8,n);g.dispatch("reference",{aa,bb,bb,gates,alog,bias},{2},1,n);}}g.finish();std::cout<<"tokens="<<n<<" fused="<<candidate<<" ms="<<g.execute_seconds*1000/10<<std::endl;g.download(conv,candidate?ac.data():rc.data(),rc.size()*4);g.download(norm,candidate?an.data():rn.data(),rn.size()*4);g.download(gates,candidate?ag.data():rg.data(),rg.size()*4);}
  if(ac!=rc||an!=rn||ag!=rg)throw std::runtime_error("Prepared outputs changed");g.begin();g.dispatch("candidate",{input,weights,hist,hist,norm,gates,alog,bias},{1,n},80,3);g.finish();g.download(hist,ah.data(),ah.size()*4);for(uint32_t t=0;t<3;t++)for(uint32_t i=0;i<10240;i++)if(ah[t*10240+i]!=x[(n-3+t)*16512+i])throw std::runtime_error("History changed");while(g.buffers.size()>mark)g.release_last();
 }
 std::cout<<"Exact prepared outputs and history for all five chunk sizes\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
