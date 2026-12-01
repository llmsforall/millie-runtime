#pragma once
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
namespace millie_htp {
// Independent stages:1=query BF16,2=KV BF16,4=output BF16,8=FP32 sigmoid.
inline unsigned reference_attention_mode(){
 const char*text=std::getenv("MILLIE_Q3_REF_ATTENTION_BF16");if(!text)return 0;
 char*end=nullptr;errno=0;unsigned long value=std::strtoul(text,&end,10);
 if(errno||end==text||*end||value>15)throw std::runtime_error("Reference attention BF16 mask must be0..15");
 return unsigned(value);
}
inline float reference_bf16_store(float value){
 uint32_t bits;std::memcpy(&bits,&value,4);
 if((bits&0x7fffffff)>0x7f800000)bits=(bits&0xffff0000)|0x00400000;
 else bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000;
 std::memcpy(&value,&bits,4);return value;
}
inline float reference_attention_gate_store(float value,float sigmoid){return reference_bf16_store(value*sigmoid);}
inline float reference_q8_decoded(float scale,int8_t code){return reference_bf16_store(float(code)*scale);}
inline void reference_q8_block(float*values){
 float peak=0;for(unsigned j=0;j<32;j++){if(!std::isfinite(values[j]))throw std::runtime_error("Reference Q8 requires finite inputs");peak=std::fmax(peak,std::abs(values[j]));}
 float d=peak/127.f,inverse=d?1.f/d:0.f,scale=float((_Float16)d);
 if(!std::isfinite(inverse)||!std::isfinite(scale))throw std::runtime_error("Reference Q8 scale outside finite range");
 for(unsigned j=0;j<32;j++){
  float q=std::copysign(std::floor(std::abs(values[j]*inverse)+.5f),values[j]);
  values[j]=reference_q8_decoded(scale,int8_t(int(q)));
 }
}
}
