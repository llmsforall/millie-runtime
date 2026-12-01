#pragma once
#include "engine/NativeModel.hpp"
namespace nm {
inline bool indexQ8Enabled(){const char*v=getenv("KV_INDEX_Q8");return v&&atoi(v);}
inline A packIndexQ8(KernelBank&kb,const A&keys){
 if(keys.dtype()==mx::uint8)return keys;int rows=keys.shape(0);if(!rows)return mx::zeros({0,132},mx::uint8);
 return kb.call("index_q8_pack",{mx::contiguous(keys)},{{rows,132}},{mx::uint8},{rows*32,1,1},{32,1,1})[0];
}
inline A unpackIndexQ8(KernelBank&kb,const A&keys){
 if(keys.dtype()!=mx::uint8)return keys;int rows=keys.shape(0);if(!rows)return mx::zeros({0,128},mx::bfloat16);
 return kb.call("index_q8_unpack",{keys},{{rows,128}},{mx::bfloat16},{rows*128,1,1},{256,1,1})[0];
}
}
