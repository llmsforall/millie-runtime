#pragma once
namespace nm {
// Shared by token decoding and layer-major prefill. Explicit FMA and reduction
// order reproduce the validated native recurrent core without lower-precision state.
inline const char* nativeGDNMetalHeader(){return R"GDNHEADER(
inline float native_gdn_dot4(float a0,float a1,float a2,float a3,float b0,float b1,float b2,float b3){
 float result=a1*b1;result=fma(a0,b0,result);result=fma(a2,b2,result);result=fma(a3,b3,result);
 for(ushort offset=16;offset>0;offset>>=1)result=result+simd_shuffle_xor(result,offset);
 return result;
}
)GDNHEADER";}
}
