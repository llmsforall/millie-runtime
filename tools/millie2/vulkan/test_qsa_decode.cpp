#include "Graph.hpp"
#include "PackedReference.hpp"
#include <iostream>
#include <numeric>
#include <cmath>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc<2||argc>3)throw std::runtime_error("SHADERS [DEVICE]");Graph g(argc==3?std::stoul(argv[2]):0);if(!g.matrix_cm2)throw std::runtime_error("Matrix path unavailable");
 for(auto name:{"qsa","batch_qsa_matrix","batch_qsa_reduce"})g.kernel(name,std::string(argv[1])+"/"+name+".spv");
 for(uint32_t blocks:{512u,513u,2048u,16384u,65536u})for(bool zero:{false,true}){
  uint32_t count=(blocks+1023)/1024*1024,pos=blocks*4;
  std::vector<float> query(512);std::vector<uint16_t> keys(size_t(blocks)*128);
  for(size_t i=0;i<query.size();i++)query[i]=zero?0:bf_round(sin(float(i)*.123f)*.3f);
  for(uint32_t b=0;b<blocks;b++)for(uint32_t k=0;k<128;k++)keys[size_t(b)*128+k]=bf_storage(bf_round(cos(float(((b%64==0?0:b)*137+k*53)%8191)*.017f)*.2f));
  auto qb=g.floats(query.size()),kb=g.allocate(keys.size()*sizeof(uint16_t)),out=g.floats(size_t(count)*2);g.upload(qb,query.data(),query.size()*4);g.upload(kb,keys.data(),kb.size);
  std::vector<uint32_t> ref(count*2),got(count*2);
  for(bool matrix:{false,true}){g.begin();for(int rep=0;rep<10;rep++){auto mark=g.checkpoint();if(matrix){auto dots=g.floats(blocks*4);g.dispatch("batch_qsa_matrix",{qb,qb,kb,dots},{1,blocks},1,(blocks+63)/64);g.dispatch("batch_qsa_reduce",{dots,dots,dots,out},{pos,count,blocks},(count+127)/128);}else g.dispatch("qsa",{qb,qb,kb,out},{2,pos,blocks,count},(count+127)/128);g.rewind(mark);}g.finish();g.download(out,matrix?got.data():ref.data(),got.size()*4);std::cout<<blocks<<" zero="<<zero<<" matrix="<<matrix<<" ms="<<g.execute_seconds*100<<"\n";g.release_temporaries();}
  std::vector<float> a(blocks),b(blocks);double se=0,sr=0;
  for(uint32_t i=0;i<count;i++){if(ref[2*i+1]!=i||got[2*i+1]!=i)throw std::runtime_error("Index changed");if(i>=blocks){if(ref[2*i]!=got[2*i])throw std::runtime_error("Padding changed");continue;}memcpy(&a[i],&ref[2*i],4);memcpy(&b[i],&got[2*i],4);double d=a[i]-b[i];if(!std::isfinite(d))throw std::runtime_error("Nonfinite score");se+=d*d;sr+=double(a[i])*a[i];}
  double rms=sqrt(se/std::max(sr,1e-30));if(rms>1e-5)throw std::runtime_error("Score precision changed");
  auto top=[](const std::vector<float>&scores){std::vector<uint32_t> ids(scores.size());std::iota(ids.begin(),ids.end(),0);std::stable_sort(ids.begin(),ids.end(),[&](auto i,auto j){return scores[i]>scores[j];});ids.resize(512);std::sort(ids.begin(),ids.end());return ids;};
  if(top(a)!=top(b))throw std::runtime_error("Top-512 selection changed");std::cout<<"RMS="<<rms<<"; exact top-512 and ties\n";
  g.release(out);g.release(kb);g.release(qb);
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
