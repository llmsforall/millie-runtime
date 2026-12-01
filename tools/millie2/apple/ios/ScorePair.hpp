#pragma once
#include "engine/NativeModel.hpp"
namespace prefillopt {
using namespace nm;
inline void installScorePair(KernelBank&kb,const std::string&assets){
 auto spec=json(assets+"/kernels.json").at("swe_qsa_batch_scores");auto body=spec.at("source").get<std::string>();
 auto replace=[&](const std::string&a,const std::string&b){auto at=body.find(a);if(at==std::string::npos)throw std::runtime_error("Score-pair source guard: "+a);body.replace(at,a.size(),b);};
 replace("uint token=threadgroup_position_in_grid.y,block=threadgroup_position_in_grid.x*8;","uint token=threadgroup_position_in_grid.y*2,block=threadgroup_position_in_grid.x*8;");
 replace("r<4?q[(token*4+r)*128+kk+c+j]:0.f","token+r/4<uint(q_shape[0])?q[((token+r/4)*4+r%4)*128+kk+c+j]:0.f");
 replace("r<4?q[(token*4+r)*128+64+kk+c+j]:0.f","token+r/4<uint(q_shape[0])?q[((token+r/4)*4+r%4)*128+64+kk+c+j]:0.f");
 replace("if(r<4&&block+c+j<B)output[(token*4+r)*B+block+c+j]","if(token+r/4<uint(q_shape[0])&&block+c+j<B)output[((token+r/4)*4+r%4)*B+block+c+j]");
 kb.fs["prefill_scores_pair"]=mx::fast::metal_kernel("prefill_scores_pair",{"q","keys"},{"output"},body,spec.at("header").get<std::string>());
}
inline A score(KernelBank&kb,const A&q,const A&keys,bool pair){int n=q.shape(0),b=keys.shape(0);return kb.call(pair?"prefill_scores_pair":"swe_qsa_batch_scores",{q,keys},{{n,4,b}},{mx::float32},{((b+7)/8)*32,pair?(n+1)/2:n,1},{32,1,1})[0];}
}
