#pragma once
#include "TernaryQ8.hpp"
#include <array>
// Q2_0 has one FP16 scale per64 values, and consecutive 2-bit codes0/1/2
// represent -scale/zero/+scale. Every original128-value scale is copied twice.
// Table expansion deposits the packed sign bits into each8-position mask.
inline std::vector<uint8_t> ternary_to_q2(const uint8_t*src,size_t bytes,unsigned threads=1){
 if(bytes%802||!threads||threads>16)throw std::runtime_error("Invalid ternary Q2 conversion arguments");
 static const auto table=[](){std::array<uint16_t,65536>out{};for(unsigned mask=0;mask<256;mask++)for(unsigned signs=0;signs<256;signs++){unsigned rank=0;uint16_t codes=0;for(unsigned bit=0;bit<8;bit++){unsigned code=1;if(mask&(1u<<bit))code=((signs>>rank++)&1)?2:0;codes|=uint16_t(code<<(2*bit));}out[mask*256+signs]=codes;}return out;}();
 std::vector<uint8_t>out(bytes/802*64*18);
 auto convert=[&](size_t first,size_t end){for(size_t packet=first;packet<end;packet++){
  const uint8_t*p=src+packet*802;
  for(unsigned group=0;group<32;group++){
   _Float16 d=(_Float16)scale(p,group);auto*dst=out.data()+(packet*64+group*2)*18;memcpy(dst,&d,2);memcpy(dst+18,&d,2);
   const uint8_t*codes=p+34+group*24;uint64_t signs;memcpy(&signs,codes+16,8);unsigned rank=0;
   for(unsigned byte=0;byte<16;byte++){unsigned mask=codes[byte],count=__builtin_popcount(mask);if(rank+count>64)throw std::runtime_error("Invalid ternary nonzero count");unsigned sign_byte=rank<64?unsigned(signs>>rank)&255:0;uint16_t values=table[mask*256+sign_byte];memcpy(dst+(byte/8)*18+2+(byte%8)*2,&values,2);rank+=count;}
  }
 }};
 if(threads==1)convert(0,bytes/802);else{
  std::vector<std::thread>workers;std::exception_ptr error;std::mutex lock;
  try{for(unsigned i=0;i<threads;i++)workers.emplace_back([&,i]{try{convert((bytes/802)*i/threads,(bytes/802)*(i+1)/threads);}catch(...){std::lock_guard<std::mutex>guard(lock);if(!error)error=std::current_exception();}});}catch(...){for(auto&worker:workers)worker.join();throw;}
  for(auto&worker:workers)worker.join();if(error)std::rethrow_exception(error);
 }
 return out;
}
