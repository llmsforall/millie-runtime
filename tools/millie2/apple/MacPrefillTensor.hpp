#pragma once
#include "engine/NativeModel.hpp"
// Same packed weights, half dequantization, input mapping and FP32 down output.
// M5 tensor accumulation must be checked independently against the SIMD path.
inline void installMacQ3PrefillTensor(nm::Model&m,const std::string&assets){
 using namespace nm;
 auto spec=json(assets+"/mac-q3-prefill-tensor.json");
 const auto&info=mx::device_info(mx::Device::gpu);
 if(std::get<std::string>(info.at("device_name")).rfind("Apple M5",0)!=0)throw std::runtime_error("Mac tensor prefill requires M5");
 auto fn=mx::fast::metal_kernel("mac_q3_prefill_tensor",spec.at("input_names").get<std::vector<std::string>>(),spec.at("output_names").get<std::vector<std::string>>(),spec.at("source").get<std::string>(),spec.at("header").get<std::string>());
 int bk=getenv("MAC_Q3_TENSOR_BK")?atoi(getenv("MAC_Q3_TENSOR_BK")):128;
 int rm=getenv("MAC_Q3_TENSOR_RM")?atoi(getenv("MAC_Q3_TENSOR_RM")):64;
 int bn=getenv("MAC_Q3_TENSOR_BN")?atoi(getenv("MAC_Q3_TENSOR_BN")):16;
 if((bk!=32&&bk!=64&&bk!=128)||(rm!=32&&rm!=64&&rm!=128)||(bn!=8&&bn!=16&&bn!=32)||size_t(bn+rm)*bk*2+size_t(bn)*rm*4>32768)throw std::runtime_error("Invalid Mac Q3 tensor tile");
 m.kb.fs.at("expert_q3_matrix_buffers")=[fn,bk,rm,bn](const V&inputs,const std::vector<mx::Shape>&shapes,const std::vector<mx::Dtype>&types,std::tuple<int,int,int>grid,std::tuple<int,int,int>group,std::vector<std::pair<std::string,mx::fast::TemplateArg>>templates,std::optional<float>init,bool atomic,mx::StreamOrDevice stream){
  std::vector<std::pair<std::string,mx::fast::TemplateArg>>args;
  for(auto&arg:templates)if(arg.first!="RM"&&arg.first!="BN"&&arg.first!="TK")args.push_back(arg);
  args.insert(args.end(),{{"RM",rm},{"BN",bn},{"BK",bk},{"NT",256}});
  int rows=shapes.at(0).at(1);
  if(rows%rm||inputs.size()!=20)throw std::runtime_error("Mac tensor prefill contract mismatch");
  // Count buffer is tiny and already materialized by the host; use the true
  // max count rather than the SIMD launch's padded token dimension.
  mx::eval(inputs[18]);int maximum=0;for(int i=0;i<16;i++)maximum=std::max(maximum,inputs[18].data<int>()[i]);
  return fn(inputs,shapes,types,{rows/rm*256,(maximum+bn-1)/bn,16},{256,1,1},args,init,atomic,stream);
 };
}
