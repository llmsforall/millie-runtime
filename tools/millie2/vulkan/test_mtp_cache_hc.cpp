#include "Graph.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
float rounded(float v){uint32_t b;memcpy(&b,&v,4);b=(b+32767+((b>>16)&1))&0xffff0000;memcpy(&v,&b,4);return v;}
std::vector<uint8_t> packed(uint32_t rows,uint32_t cols,uint32_t kind){size_t groups=size_t(rows)*cols/16;std::vector<uint8_t>b((kind==3?groups/32*290:groups*10)+4);for(size_t g=0;g<groups;g++){size_t base=kind==3?(g/32)*290:g*10,at=kind==3?base+34+(g%32)*8:base+2;if(kind==3){b[base+1]=0x20;b[base+2+g%32]=uint8_t(int(g%5)-2);}else{const uint16_t scales[5]={0xa400,0xa000,0,0x2000,0x2400};b[base]=scales[g%5]&255;b[base+1]=scales[g%5]>>8;}for(uint32_t j=0;j<8;j++)b[at+j]=(g*37+j*29)&255;}return b;}
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("Usage: test-mtp-cache-hc DEVICE SHADERS");Graph g(std::stoul(argv[1]));g.enable_profile(false);std::string dir=argv[2];for(auto name:{"hc_down","hc_up","mtp_cache_hc_down","mtp_cache_hc_up"})g.kernel(name,dir+"/"+name+".spv");
 auto d=packed(352,10240,3);auto down=g.allocate(d.size());g.upload(down,d.data(),d.size());auto input=g.allocate(128*10240*4),reference=g.allocate(128*2560*4),candidate=g.allocate(128*2560*4),ri=g.allocate(128*4*4),ci=g.allocate(128*4*4),rp=g.allocate(352*4),ro=g.allocate(2560*4),cp=g.allocate(128*352*4),zero=g.allocate(4);g.zero(zero);std::vector<float>x(128*10240);for(size_t i=0;i<x.size();i++)x[i]=rounded(std::sin(float(i)*.019f)*.7f);g.upload(input,x.data(),x.size()*4);
 for(uint32_t kind:{3u,4u}){auto u=packed(10240,320,kind);auto up=g.allocate(u.size());g.upload(up,u.data(),u.size());
  for(uint32_t n:{1u,2u,5u,127u,128u}){
   g.begin();for(uint32_t t=0;t<n;t++){auto in=input;in.offset=t*10240*4;in.size=10240*4;g.dispatch("hc_down",{down,in,zero,rp},{352,10240,0,0,3,1},352);g.dispatch("hc_up",{up,rp,in,ro},{2560,320,kind},2560);g.copy(ro,reference,2560*4,0,t*2560*4);g.copy(rp,ri,4*4,320*4,t*4*4);}
   g.dispatch("mtp_cache_hc_down",{down,input,zero,cp},{352,10240,0,0,3,1},352,n);g.dispatch("mtp_cache_hc_up",{up,cp,input,candidate,ci},{2560,320,kind,352},2560,n);g.finish();g.release_temporaries();
   std::vector<float>a(n*2560),b(n*2560),ai(n*4),bi(n*4);g.download(reference,a.data(),a.size()*4);g.download(candidate,b.data(),b.size()*4);g.download(ri,ai.data(),ai.size()*4);g.download(ci,bi.data(),bi.size()*4);
   if(memcmp(a.data(),b.data(),a.size()*4)||memcmp(ai.data(),bi.data(),ai.size()*4))throw std::runtime_error("Batched hyperconnection differs from per-token reference");std::cout<<"kind="<<kind<<" tokens="<<n<<" output_and_injection_bitwise_exact=true\n";
  }g.release(up);
 }return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
