#pragma once
#include <array>
#include <thread>
// The Q8 representation copies FP16 scales and integer codebook values exactly.
inline std::vector<uint8_t> q3_to_q8(const uint8_t*src,size_t bytes){
 if(bytes%1570)throw std::runtime_error("Q3 packet extent");
 static constexpr int8_t lut[8]={-8,-5,-3,-1,1,3,5,8};
 std::vector<uint8_t>out(bytes/1570*128*34);
 static const auto table=[](){std::array<uint32_t,4096> values{};for(unsigned word=0;word<4096;word++){uint8_t codes[4];for(unsigned j=0;j<4;j++)codes[j]=uint8_t(lut[(word>>(j*3))&7]);memcpy(&values[word],codes,4);}return values;}();
 auto convert=[&](size_t first,size_t last){
  for(size_t packet=first;packet<last;packet++)for(unsigned group=0;group<32;group++){
   const auto*p=src+packet*1570;_Float16 d=(_Float16)scale(p,group);const auto*c=p+34+group*48;
   for(unsigned quarter=0;quarter<4;quarter++){
    auto*b=out.data()+((packet*32+group)*4+quarter)*34;memcpy(b,&d,2);
    for(unsigned j=0;j<4;j++){unsigned k=(quarter*4+j)*3;uint32_t word=c[k]|uint32_t(c[k+1])<<8|uint32_t(c[k+2])<<16;uint32_t lo=table[word&4095],hi=table[word>>12];memcpy(b+2+j*8,&lo,4);memcpy(b+6+j*8,&hi,4);}
   }
  }
 };
 std::array<std::thread,3> workers;size_t packets=bytes/1570;
 for(size_t i=0;i<3;i++)workers[i]=std::thread(convert,packets*i/4,packets*(i+1)/4);
 convert(packets*3/4,packets);for(auto&worker:workers)worker.join();
 return out;
}
inline std::vector<uint8_t> q3_to_iq4_carrier(const uint8_t*src,size_t bytes){
 if(bytes%1570)throw std::runtime_error("Q3 packet extent");
 static const auto table=[](){std::array<uint32_t,4096> values{};for(unsigned word=0;word<4096;word++){uint8_t codes[4];for(unsigned j=0;j<4;j++)codes[j]=(word>>(j*3))&7;memcpy(&values[word],codes,4);}return values;}();
 std::vector<uint8_t>out(bytes/1570*128*18);
 auto convert=[&](size_t first,size_t last){
  for(size_t packet=first;packet<last;packet++)for(unsigned group=0;group<32;group++){
   const auto*p=src+packet*1570;_Float16 d=(_Float16)scale(p,group);const auto*c=p+34+group*48;
   for(unsigned quarter=0;quarter<4;quarter++){
    auto*b=out.data()+((packet*32+group)*4+quarter)*18;memcpy(b,&d,2);uint8_t codes[32];
    for(unsigned j=0;j<4;j++){unsigned k=(quarter*4+j)*3;uint32_t word=c[k]|uint32_t(c[k+1])<<8|uint32_t(c[k+2])<<16;uint32_t lo=table[word&4095],hi=table[word>>12];memcpy(codes+j*8,&lo,4);memcpy(codes+j*8+4,&hi,4);}
    for(unsigned j=0;j<16;j++)b[2+j]=codes[j]|(codes[j+16]<<4);
   }
  }
 };
 std::array<std::thread,3>workers;size_t packets=bytes/1570;
 for(size_t i=0;i<3;i++)workers[i]=std::thread(convert,packets*i/4,packets*(i+1)/4);
 convert(packets*3/4,packets);for(auto&worker:workers)worker.join();return out;
}
inline float native_unpack(const uint8_t*w,uint32_t index,const std::string&kind){
 if(kind=="binary"){
  uint32_t g=index/128,p=index%128;auto*s=w+size_t(g/32)*546;auto*c=s+34+(g%32)*16;
  return (((c[p/8]>>(p%8))&1)-.5f)*scale(s,g%32);
 }
 if(kind=="q3"){
  static constexpr int8_t lut[8]={-8,-5,-3,-1,1,3,5,8};
  uint32_t g=index/128,p=index%128;auto*s=w+size_t(g/32)*1570;auto*c=s+34+(g%32)*48+(p/8)*3;
  uint32_t word=c[0]|uint32_t(c[1])<<8|uint32_t(c[2])<<16;return lut[(word>>(3*(p%8)))&7]*scale(s,g%32);
 }
 return unpack(w,index,kind=="ternary");
}
