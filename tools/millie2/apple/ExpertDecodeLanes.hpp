#pragma once
#include <TargetConditionals.h>
#if TARGET_OS_IOS
#include "ios/engine/NativeModel.hpp"
#else
#include "engine/NativeModel.hpp"
#endif
// Staged only: fewer SIMD lanes per output; packed weights and routing unchanged.
// Accumulation order changes. Requires full quality checks, never bit-identity assumed.
inline void installQ3ExpertDecodeLanes(nm::Model&m,const std::string&assets,int upLanes,int downLanes){
 using namespace nm;
 auto valid=[](int x){return x==4||x==8||x==16||x==32;};
 if(!valid(upLanes)||!valid(downLanes))throw std::runtime_error("Q3 lane width must be4,8,16,32");
 auto specs=json(assets+"/kernels.json");auto original=specs.at(getenv("Q3_EXPERT_U16_DECODE")?"expert_q3_decode_u16":"expert_q3_decode");
 auto create=[&](int lanes){
  std::string source=original.at("source");
  auto replace=[&](const std::string&a,const std::string&b){auto at=source.find(a);if(at==std::string::npos||source.find(a,at+1)!=std::string::npos)throw std::runtime_error("Q3 lane source mismatch");source.replace(at,a.size(),b);};
  replace("thread_position_in_grid.x % 32","thread_position_in_grid.x % "+std::to_string(lanes));
  replace("thread_position_in_grid.x / 32","thread_position_in_grid.x / "+std::to_string(lanes));
  replace("g += 8","g += "+std::to_string(lanes/4));
  if(lanes!=32)replace("sum = simd_sum(sum);","for(uint delta="+std::to_string(lanes/2)+";delta>0;delta>>=1)sum+=simd_shuffle_down(sum,delta);");
  if(const char*option=getenv("Q3_EXPERT_COEFFICIENT_LUT")){
   std::string mode=option;if(mode!="vector"&&mode!="select")throw std::runtime_error("Unknown coefficient mode");
   replace("float group_scale=scale_at(superblock,group%32);","float group_scale=scale_at(superblock,group%32); float4 coefficients=float4(half4(half(-8.f*group_scale),half(-5.f*group_scale),half(-3.f*group_scale),half(-group_scale)));");
   replace("int nibble = int((2234585944u >> (4 * code)) & 15u); int value = code<4 ? -nibble : nibble;",
    "uint magnitude_index=uint(code)^((code&4)?7u:0u); float coefficient="+(mode=="vector"?std::string("coefficients[magnitude_index]"):std::string("select(select(coefficients.x,coefficients.y,bool(magnitude_index&1u)),select(coefficients.z,coefficients.w,bool(magnitude_index&1u)),bool(magnitude_index&2u))"))+"; if(code&4)coefficient=-coefficient;");
   replace("float(half(float(value)*group_scale)) * float(x[x_base + octet * 8 + j])","coefficient * float(x[x_base + octet * 8 + j])");
  }
  return mx::fast::metal_kernel("q3_decode_lanes"+std::to_string(lanes),original.at("input_names").get<std::vector<std::string>>(),original.at("output_names").get<std::vector<std::string>>(),source,original.at("header").get<std::string>());
 };
 auto up=create(upLanes),down=create(downLanes);
 m.kb.fs.at("expert_q3_decode")=[up,down,upLanes,downLanes](const V&inputs,const std::vector<mx::Shape>&shapes,const std::vector<mx::Dtype>&types,std::tuple<int,int,int>,std::tuple<int,int,int>group,std::vector<std::pair<std::string,mx::fast::TemplateArg>>templates,std::optional<float>init,bool atomic,mx::StreamOrDevice stream){
  if(inputs.size()!=3||shapes.size()!=1||shapes[0].size()!=2||shapes[0][0]!=10||types!=std::vector<mx::Dtype>{mx::float32})throw std::runtime_error("Unexpected Q3 lane decode shape");
  int rows=shapes[0][1],cols=inputs[2].shape().back();bool split=rows==2560;
  if((split&&(cols!=640||inputs[2].size()!=6400))||(!split&&(rows!=1280||cols!=2560||inputs[2].size()!=2560)))throw std::runtime_error("Q3 lane expert dimensions changed");
  int lanes=split?downLanes:upLanes;
  if(std::get<0>(group)%32||rows*lanes%std::get<0>(group))throw std::runtime_error("Unaligned SIMD dispatch");
  return(split?down:up)(inputs,shapes,types,{rows*lanes,10,1},group,templates,init,atomic,stream);
 };
}
