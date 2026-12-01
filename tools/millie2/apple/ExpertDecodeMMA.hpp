#pragma once
#include "engine/NativeModel.hpp"
// Real selected experts, real router and weights. Reuses the working packed-Q3
// prefill MMA kernel at its minimum 8-token tile, with seven padded input rows.
// This is a hardware experiment, not a claim of SIMD accumulation identity.
inline void installExpertDecodeMMA(nm::Model&m,const std::string&assets,int rows){
 using namespace nm;
 if(rows!=16&&rows!=32&&rows!=64)throw std::runtime_error("Unsupported one-token MMA row tile");
 auto specs=json(assets+"/kernels.json");auto spec=specs.at(getenv("Q3_EXPERT_U16_DECODE")?"expert_q3_matrix_bank_u16":"expert_q3_matrix_bank");
 auto matrix=mx::fast::metal_kernel("q3_decode_one_token_mma",spec.at("input_names").get<std::vector<std::string>>(),spec.at("output_names").get<std::vector<std::string>>(),spec.at("source").get<std::string>(),spec.at("header").get<std::string>());
 auto mapping=mx::reshape(mx::arange(0,10,mx::int32),{10,1}),counts=mx::ones({10},mx::int32),offsets=mx::arange(0,10,mx::int32);
 std::vector<int>cpuTiles(20);for(int i=0;i<10;i++)cpuTiles[i*2]=i;auto tiles=A(cpuTiles.data(),{10,2},mx::int32);mx::eval({mapping,counts,offsets,tiles});
 m.kb.fs.at("expert_q3_decode")=[matrix,mapping,counts,offsets,tiles,rows](const V&inputs,const std::vector<mx::Shape>&shapes,const std::vector<mx::Dtype>&types,std::tuple<int,int,int>,std::tuple<int,int,int>,std::vector<std::pair<std::string,mx::fast::TemplateArg>>,std::optional<float>,bool,mx::StreamOrDevice stream){
  if(inputs.size()!=3||shapes.size()!=1||shapes[0].size()!=2||shapes[0][0]!=10||types!=std::vector<mx::Dtype>{mx::float32})throw std::runtime_error("Unexpected one-token Q3 dispatch");
  int output=shapes[0][1],width=inputs[2].shape().back();bool split=output==2560;
  if((split&&(width!=640||inputs[2].size()!=6400))||(!split&&(output!=1280||width!=2560||inputs[2].size()!=2560)))throw std::runtime_error("One-token Q3 matrix shape mismatch");
  V args{inputs[0],inputs[2],mapping,counts,offsets,inputs[1],tiles};
  return matrix(args,shapes,types,{output/rows*(rows*4),10,1},{rows*4,1,1},{{"N",1},{"M",output},{"K",width},{"SPLIT",split},{"BN",8},{"RM",rows},{"TK",136}},std::nullopt,false,stream);
 };
}
