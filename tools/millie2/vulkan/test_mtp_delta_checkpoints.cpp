#include "Graph.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
Buffer view(Buffer b,size_t start,size_t count){b.offset+=start*4;b.size=count*4;return b;}
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("Usage: test-mtp-delta-checkpoints DEVICE SHADERS");Graph g(std::stoul(argv[1]));g.enable_profile(false);g.kernel("reference",std::string(argv[2])+"/delta.spv");g.kernel("candidate",std::string(argv[2])+"/mtp_delta_checkpoints.spv");
 for(uint32_t n:{1u,2u,3u,4u,5u,8u}){
  const size_t width=48*128*128;std::vector<float>q(n*4096),v(n*10240),gb(n*96),state(width);
  for(size_t i=0;i<q.size();i++)q[i]=std::sin(float(i%8191)*.019f)*.03f;
  for(size_t i=0;i<v.size();i++)v[i]=std::sin(float(i%4093)*.037f);
  for(size_t i=0;i<state.size();i++)state[i]=std::cos(float(i%127)*.1f)*.01f;
  for(uint32_t t=0;t<n;t++)for(uint32_t h=0;h<48;h++){gb[t*96+h]=h%7==0?1.f:h%11==0?0.f:.91f;gb[t*96+48+h]=h%5==0?0.f:.4f;}
  auto upload=[&](const std::vector<float>&a){auto b=g.allocate(a.size()*4);g.upload(b,a.data(),a.size()*4);return b;};
  auto qb=upload(q),vb=upload(v),gbb=upload(gb),sb=upload(state),output=g.allocate(n*6144*4),snapshots=g.allocate(n*width*4);
  std::vector<float>ref(n*6144),got(ref.size()),rs(n*width),cs(rs.size()),rf(width),cf(width);double times[2]{};
  for(int candidate=0;candidate<2;candidate++){
   for(int repeat=0;repeat<7;repeat++){
    g.upload(sb,state.data(),state.size()*4);g.begin();
    if(candidate)g.dispatch("candidate",{qb,vb,gbb,output,sb,snapshots},{n},32,48);
    else for(uint32_t t=0;t<n;t++){g.dispatch("reference",{view(qb,t*4096,4096),view(vb,t*10240,10240),view(gbb,t*96,96),view(output,t*6144,6144),sb},{},32,48);g.copy(sb,snapshots,width*4,0,t*width*4);}
    g.finish();g.release_temporaries();if(repeat)times[candidate]+=g.execute_seconds/6;
   }
   g.download(output,candidate?got.data():ref.data(),ref.size()*4);g.download(snapshots,candidate?cs.data():rs.data(),rs.size()*4);g.download(sb,candidate?cf.data():rf.data(),rf.size()*4);
  }
  if(ref!=got||rs!=cs||rf!=cf)throw std::runtime_error("Recurrent output or checkpoint mismatch");
  std::cout<<"tokens="<<n<<" reference_ms="<<times[0]*1000<<" candidate_ms="<<times[1]*1000<<" output_and_all_checkpoints_exact=true"<<std::endl;
  for(auto b:{qb,vb,gbb,sb,output,snapshots})g.release(b);
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
