#pragma once
#include <vector>
#include <thread>
#include <mutex>
#include <exception>
#include "../native-opencl/src/PackedReference.hpp"
// Lossless format conversion: copy each FP16 scale to four Q8_0 blocks and
// scatter the packed ternary signs into signed bytes. No floating quantization.
inline std::vector<uint8_t> ternary_to_q8(const uint8_t*src,size_t bytes,unsigned threads=1){
 if(bytes%802)throw std::runtime_error("Invalid ternary packet size");
 if(!threads||threads>16)throw std::runtime_error("Ternary conversion threads must be1..16");
 std::vector<uint8_t>out(bytes/802*128*34,0);
 auto convert=[&](size_t first,size_t end){for(size_t packet=first;packet<end;packet++){
  const uint8_t*p=src+packet*802;
  for(uint32_t group=0;group<32;group++){
   _Float16 d=(_Float16)scale(p,group);const uint8_t*codes=p+34+group*24;uint32_t rank=0;
   for(uint32_t quarter=0;quarter<4;quarter++){
    uint8_t*block=out.data()+((packet*32+group)*4+quarter)*34;memcpy(block,&d,2);uint32_t mask;memcpy(&mask,codes+quarter*4,4);
    while(mask){if(rank>=64)throw std::runtime_error("Invalid ternary nonzero count");uint32_t position=__builtin_ctz(mask);int8_t value=((codes[16+rank/8]>>(rank%8))&1)?1:-1;memcpy(block+2+position,&value,1);mask&=mask-1;rank++;}
   }
  }
 }};
 if(threads==1)convert(0,bytes/802);
 else{
  std::vector<std::thread>workers;std::exception_ptr error;std::mutex lock;
  try{for(unsigned i=0;i<threads;i++)workers.emplace_back([&,i]{try{convert((bytes/802)*i/threads,(bytes/802)*(i+1)/threads);}catch(...){std::lock_guard<std::mutex>guard(lock);if(!error)error=std::current_exception();}});}
  catch(...){for(auto&worker:workers)worker.join();throw;}
  for(auto&worker:workers)worker.join();if(error)std::rethrow_exception(error);
 }
 return out;
}
