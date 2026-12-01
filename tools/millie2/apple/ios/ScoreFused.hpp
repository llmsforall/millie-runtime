#pragma once
#include "ScorePair.hpp"
namespace prefillopt {
inline void installFusedScores(KernelBank&kb,const std::string&assets){
 auto spec=json(assets+"/kernels.json").at("swe_qsa_batch_scores");auto body=spec.at("source").get<std::string>();
 auto replace=[&](const std::string&a,const std::string&b){auto at=body.find(a);if(at==std::string::npos)throw std::runtime_error("Fused score source guard");body.replace(at,a.size(),b);};
 replace("uint token=threadgroup_position_in_grid.y,block=threadgroup_position_in_grid.x*8;","uint token=threadgroup_position_in_grid.y*2,block=threadgroup_position_in_grid.x*8;");
 replace("r<4?q[(token*4+r)*128+kk+c+j]:0.f","token+r/4<uint(q_shape[0])?q[((token+r/4)*4+r%4)*128+kk+c+j]:0.f");
 replace("r<4?q[(token*4+r)*128+64+kk+c+j]:0.f","token+r/4<uint(q_shape[0])?q[((token+r/4)*4+r%4)*128+64+kk+c+j]:0.f");
 auto end=body.find("for(uint j=0;j<2;j++)if(r<4&&block+c+j<B)");if(end==std::string::npos)throw std::runtime_error("Fused output source guard");body.erase(end);
 body+=R"MSL(
 for(uint j=0;j<2;j++){
  float value=max(first.thread_elements()[j]+second.thread_elements()[j],0.f);
  uint base=lane-(r%4)*2;float v0=simd_shuffle(value,ushort(base)),v1=simd_shuffle(value,ushort(base+2)),v2=simd_shuffle(value,ushort(base+4)),v3=simd_shuffle(value,ushort(base+6));
  float sum=ORDER==0?((v0+v1)+v2)+v3:ORDER==1?(v0+v1)+(v2+v3):(v0+v2)+(v1+v3);
  uint query=token+r/4;
  if(r%4==0&&query<uint(q_shape[0])&&block+c+j<B){uint complete=(position+query+1)/4;output[query*B+block+c+j]=block+c+j<complete?sum/11.313708305358887f:-INFINITY;}
 }
 )MSL";
 kb.fs["prefill_scores_fused"]=mx::fast::metal_kernel("prefill_scores_fused",{"q","keys","position"},{"output"},body,spec.at("header").get<std::string>());
}
inline A fusedScore(KernelBank&kb,const A&q,const A&keys,int position,int order=0){int n=q.shape(0),b=keys.shape(0);return kb.call("prefill_scores_fused",{q,keys,A(position,mx::int32)},{{n,b}},{mx::float32},{((b+7)/8)*32,(n+1)/2,1},{32,1,1},{{"ORDER",order}})[0];}
}
