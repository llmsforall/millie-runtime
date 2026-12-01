#pragma once
#include <cstdint>
struct MillieHexagonAttentionRequest {
 uint32_t tokens,past,kv_length;
 const float*q; // token,24,256; GPU query before FP16 operand rounding
 const float*k; // 2,kv_length,256; decoded FP16-rounded cache values
 const float*v;
 const uint32_t*selected; // token,2051; required once causal length exceeds2048
 float*output; // token,24,256
};
using MillieHexagonCreate=void*(*)(char*,uint32_t);
using MillieHexagonRun=int(*)(void*,const MillieHexagonAttentionRequest*,char*,uint32_t);
using MillieHexagonDestroy=void(*)(void*);
struct MillieHexagonDeltaRequest {
 uint32_t tokens;
 const float*qk; // token,4096:16 query and16 key heads of128
 const float*conv; // token,10240:values start at4096
 const float*gb; // token,96:48 decay factors followed by48 beta values
 float*state; // 48,128,128; read initial state, write final state
 float*output; // token,48,128
};
using MillieHexagonDeltaRun=int(*)(void*,const MillieHexagonDeltaRequest*,char*,uint32_t);
struct MillieHexagonAttentionLayout {
 int32_t fd;
 uint32_t tokens,length;
 uint64_t bytes,q,k,v,mask,out;
};
using MillieHexagonAttentionPrepare=int(*)(void*,uint32_t,uint32_t,MillieHexagonAttentionLayout*,char*,uint32_t);
using MillieHexagonAttentionExecute=int(*)(void*,char*,uint32_t);
