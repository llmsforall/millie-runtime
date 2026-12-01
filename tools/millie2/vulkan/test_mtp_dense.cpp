#include "Graph.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
float bf16(float value){uint32_t bits;memcpy(&bits,&value,4);bits=(bits+32767+((bits>>16)&1))&0xffff0000;memcpy(&value,&bits,4);return value;}
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("Usage: test-mtp-dense DEVICE SHADERS");Graph g(std::stoul(argv[1]));g.enable_profile(false);std::string dir=argv[2];g.kernel("reference",dir+"/q4_mv.spv");g.kernel("reference_g16",dir+"/packed_mv.spv");
 for(auto shape:{std::pair<uint32_t,uint32_t>{352,10240},{512,2560},{2560,640},{10240,320},{16512,2560},{2560,6144},{248320,2560}})for(uint32_t kind:{3u,4u}){
  auto rows=shape.first,cols=shape.second;for(uint32_t n=2;n<=5;n++)g.kernel("candidate"+std::to_string(n),dir+"/mtp_q4_batch.spv",{n,cols,kind});size_t groups=size_t(rows)*cols/16;std::vector<uint8_t>bytes((kind==3?groups/32*290:groups*10)+4,0);
  for(size_t group=0;group<groups;group++){size_t base=kind==3?(group/32)*290:group*10;bytes[base]=0;bytes[base+1]=0x3c;size_t at=kind==3?base+34+(group%32)*8:base+2;if(kind==3)bytes[base+2+group%32]=uint8_t(int(group%7)-3);else{const uint16_t scales[7]={0xc200,0xc000,0xbc00,0,0x3c00,0x4000,0x4200};auto h=scales[group%7];bytes[base]=h&255;bytes[base+1]=h>>8;}for(uint32_t j=0;j<8;j++)bytes[at+j]=uint8_t((group*37+j*29)&255);}
  auto weights=g.allocate(bytes.size()),input=g.allocate(5ull*cols*4),reference=g.allocate(5ull*rows*4),candidate=g.allocate(5ull*rows*4),zero=g.allocate(4);g.zero(zero);g.upload(weights,bytes.data(),bytes.size());std::vector<float>x(5*cols);for(size_t i=0;i<x.size();i++)x[i]=bf16(std::sin(float(i)*.019f)*.13f);g.upload(input,x.data(),x.size()*4);
  for(uint32_t n=2;n<=5;n++){
   g.begin();g.dispatch(kind==4?"reference_g16":"reference",{weights,input,zero,reference},{rows,cols,0,0,kind,1},(rows+3)/4,1,n);g.dispatch("candidate"+std::to_string(n),{weights,input,input,candidate},{rows,cols,n,kind},(rows+3)/4);g.finish();g.release_temporaries();std::vector<float>a(n*rows),b(n*rows);g.download(reference,a.data(),a.size()*4);g.download(candidate,b.data(),b.size()*4);float maximum=0;for(size_t i=0;i<a.size();i++){if(!std::isfinite(b[i]))throw std::runtime_error("Nonfinite candidate");maximum=std::max(maximum,std::abs(a[i]-b[i]));}if(memcmp(a.data(),b.data(),a.size()*4))throw std::runtime_error("Packed dense outputs differ: "+std::to_string(maximum));
   std::vector<double>times;for(bool tiny:{false,true}){double total=0;for(int repeat=0;repeat<6;repeat++){g.begin();if(tiny)g.dispatch("candidate"+std::to_string(n),{weights,input,input,candidate},{rows,cols,n,kind},(rows+3)/4);else g.dispatch(kind==4?"reference_g16":"reference",{weights,input,zero,reference},{rows,cols,0,0,kind,1},(rows+3)/4,1,n);g.finish();g.release_temporaries();if(repeat)total+=g.execute_seconds;}times.push_back(total/5);}
   std::cout<<"rows="<<rows<<" cols="<<cols<<" kind="<<kind<<" tokens="<<n<<" exact=true reference_ms="<<times[0]*1000<<" candidate_ms="<<times[1]*1000<<std::endl;
  }
  for(auto b:{weights,input,reference,candidate,zero})g.release(b);
 }
 return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
