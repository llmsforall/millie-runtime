#include "Graph.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
float bf16(float value){uint32_t bits;memcpy(&bits,&value,4);bits=(bits+32767+((bits>>16)&1))&0xffff0000;memcpy(&value,&bits,4);return value;}
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("Usage: test-mtp-cache-dense DEVICE SHADERS");Graph g(std::stoul(argv[1]));g.enable_profile(false);std::string dir=argv[2];g.kernel("reference",dir+"/q4_mv.spv");g.kernel("decode",dir+"/mtp_cache_decode.spv");
 g.kernel("transpose",dir+"/mtp_cache_transpose.spv");
 for(auto shape:{std::pair<uint32_t,uint32_t>{2560,2560},{512,2560}})for(uint32_t kind:{3u})for(uint32_t cap:{2u,4u,8u,16u}){
  auto rows=shape.first,cols=shape.second;g.kernel("candidate",dir+"/mtp_cache_dense.spv",{cap,cols,kind});size_t groups=size_t(rows)*cols/16;std::vector<uint8_t>bytes((kind==3?groups/32*290:groups*10)+4,0);
  for(size_t group=0;group<groups;group++){size_t base=kind==3?(group/32)*290:group*10;uint16_t scale_bits=0x2201+(group/32)%1023;bytes[base]=scale_bits&255;bytes[base+1]=scale_bits>>8;size_t at=kind==3?base+34+(group%32)*8:base+2;if(kind==3)bytes[base+2+group%32]=uint8_t(int(group%7)-3);else{const uint16_t scales[7]={0xc200,0xc000,0xbc00,0,0x3c00,0x4000,0x4200};auto h=scales[group%7];bytes[base]=h&255;bytes[base+1]=h>>8;}for(uint32_t j=0;j<8;j++)bytes[at+j]=uint8_t((group*37+j*29)&255);}
  auto weights=g.allocate(bytes.size()),input=g.allocate(512ull*cols*4),reference=g.allocate(512ull*rows*4),candidate=g.allocate(512ull*rows*4),zero=g.allocate(4);g.zero(zero);g.upload(weights,bytes.data(),bytes.size());std::vector<float>x(512*cols);for(size_t i=0;i<x.size();i++)x[i]=bf16(std::sin(float(i)*.019f)*.13f);g.upload(input,x.data(),x.size()*4);
  auto transposed=g.allocate(512ull*cols*4);g.begin();g.dispatch("transpose",{input,input,input,transposed},{512,cols},(512*cols+127)/128);g.finish();g.release_temporaries();auto decoded=g.allocate(size_t(rows)*cols*4);g.begin();g.dispatch("decode",{weights,input,input,decoded},{rows,cols,0,kind},(rows*cols+127)/128);g.finish();g.release_temporaries();
  auto cached=[&](uint32_t n){
   uint32_t full=n/cap*cap;if(full)g.dispatch("candidate",{decoded,transposed,transposed,candidate},{rows,cols,full,kind},(rows+3)/4,n/cap);
   if(full<n){auto tail_input=input,tail_output=candidate;tail_input.offset+=size_t(full)*cols*4;tail_input.size-=size_t(full)*cols*4;tail_output.offset+=size_t(full)*rows*4;tail_output.size-=size_t(full)*rows*4;
    g.dispatch("reference",{weights,tail_input,zero,tail_output},{rows,cols,0,0,kind,1},(rows+3)/4,1,n-full);}
  };
  for(uint32_t n:{1u,3u,4u,5u,127u,128u,512u}){
   g.begin();g.dispatch("reference",{weights,input,zero,reference},{rows,cols,0,0,kind,1},(rows+3)/4,1,n);cached(n);g.finish();g.release_temporaries();std::vector<float>a(n*rows),b(n*rows);g.download(reference,a.data(),a.size()*4);g.download(candidate,b.data(),b.size()*4);float maximum=0;for(size_t i=0;i<a.size();i++){if(!std::isfinite(b[i]))throw std::runtime_error("Nonfinite candidate");maximum=std::max(maximum,std::abs(a[i]-b[i]));}if(memcmp(a.data(),b.data(),a.size()*4))throw std::runtime_error("Packed dense outputs differ: "+std::to_string(maximum));
   std::vector<double>times;for(bool tiny:{false,true}){double total=0;for(int repeat=0;repeat<6;repeat++){g.begin();if(tiny)cached(n);else g.dispatch("reference",{weights,input,zero,reference},{rows,cols,0,0,kind,1},(rows+3)/4,1,n);g.finish();g.release_temporaries();if(repeat)total+=g.execute_seconds;}times.push_back(total/5);}
   std::cout<<"rows="<<rows<<" cols="<<cols<<" kind="<<kind<<" cap="<<cap<<" tokens="<<n<<" exact=true reference_ms="<<times[0]*1000<<" candidate_ms="<<times[1]*1000<<std::endl;
  }
  for(auto b:{weights,input,reference,candidate,zero,decoded,transposed})g.release(b);
 }
 return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
