#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
float half_round(float x){return float((_Float16)x);}
float bf_round(float x){uint32_t b;memcpy(&b,&x,4);b=(b+32767+((b>>16)&1))&0xffff0000;memcpy(&x,&b,4);return x;}
float scale(const uint8_t*p,int g){_Float16 d;memcpy(&d,p,2);return half_round(float(d)*float(int8_t(p[2+g])));}
float unpack(const uint8_t*w,uint32_t index,bool tern){
 if(!tern){uint32_t g=index/16,p=index%16;auto s=w+(g/32)*290;int c=(s[34+(g%32)*8+p/2]>>((p%2)*4))&15;return bf_round((c-7.5f)*scale(s,g%32));}
 uint32_t g=index/128,p=index%128;auto s=w+(g/32)*802,c=s+34+(g%32)*24;uint32_t mask;memcpy(&mask,c+(p/32)*4,4);uint32_t bit=p%32;if(!((mask>>bit)&1))return 0;
 int rank=__builtin_popcount(mask&((uint32_t(1)<<bit)-1));for(uint32_t j=0;j<p/32;j++){uint32_t previous;memcpy(&previous,c+j*4,4);rank+=__builtin_popcount(previous);}
 if(rank>=64)throw std::runtime_error("Invalid ternary rank");return ((c[16+rank/8]>>(rank%8))&1)?scale(s,g%32):-scale(s,g%32);
}
