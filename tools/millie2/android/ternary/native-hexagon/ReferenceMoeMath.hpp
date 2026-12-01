#pragma once
#include "ReferenceAttentionMath.hpp"
namespace millie_htp {
inline unsigned reference_moe_mode(){
 const char*text=std::getenv("MILLIE_Q3_REFERENCE_MOE");if(!text)return 0;
 char*end=nullptr;errno=0;unsigned long value=std::strtoul(text,&end,10);
 if(errno||end==text||*end||value>3)throw std::runtime_error("Reference routed MoE mask must be0..3");
 return unsigned(value);
}
inline float reference_moe_weighted_store(float accumulator,float probability){
 const float weight=float((_Float16)reference_bf16_store(probability));
 return float((_Float16)(accumulator*weight));
}
inline float reference_moe_sum_store(float sum){return reference_bf16_store(float((_Float16)sum));}
inline float reference_moe_silu_product(float gate,float up,float sigmoid){
 return float((_Float16)(float((_Float16)(float((_Float16)gate)*sigmoid))*float((_Float16)up)));
}
}
