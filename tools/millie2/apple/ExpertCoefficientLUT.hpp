#pragma once
#include "engine/NativeModel.hpp"

// Only four positive magnitudes exist. Reuse their FP16-rounded coefficients
// across the lane's 32 codes rather than multiply and round every code.
// This is a tiny register lookup; it adds no resident expert storage.
inline void installExpertCoefficientLUT(nm::Model&m,const std::string&assets,const std::string&mode){
 using namespace nm;
 if(mode!="vector"&&mode!="select")throw std::runtime_error("Unknown coefficient lookup mode");
 auto specs=json(assets+"/kernels.json");auto spec=specs.at(getenv("Q3_EXPERT_U16_DECODE")?"expert_q3_decode_u16":"expert_q3_decode");
 std::string source=spec.at("source");
 auto replace=[&](const std::string&before,const std::string&after){auto at=source.find(before);if(at==std::string::npos||source.find(before,at+1)!=std::string::npos)throw std::runtime_error("Coefficient lookup source mismatch");source.replace(at,before.size(),after);};
 replace("float group_scale=scale_at(superblock,group%32);","float group_scale=scale_at(superblock,group%32); float4 coefficients=float4(half4(half(-8.f*group_scale),half(-5.f*group_scale),half(-3.f*group_scale),half(-group_scale)));");
 replace("int nibble = int((2234585944u >> (4 * code)) & 15u); int value = code<4 ? -nibble : nibble;",
  "uint magnitude_index=uint(code)^((code&4)?7u:0u); float coefficient="+(mode=="vector"?std::string("coefficients[magnitude_index]"):std::string("select(select(coefficients.x,coefficients.y,bool(magnitude_index&1u)),select(coefficients.z,coefficients.w,bool(magnitude_index&1u)),bool(magnitude_index&2u))"))+"; if(code&4)coefficient=-coefficient;");
 replace("float(half(float(value)*group_scale)) * float(x[x_base + octet * 8 + j])","coefficient * float(x[x_base + octet * 8 + j])");
 m.kb.fs.at("expert_q3_decode")=mx::fast::metal_kernel("q3_coefficient_lut_"+mode,spec.at("input_names").get<std::vector<std::string>>(),spec.at("output_names").get<std::vector<std::string>>(),source,spec.at("header").get<std::string>());
}

inline void installExpertCoefficientLUTPrefill(nm::Model&m,const std::string&assets,const std::string&mode){
 using namespace nm;
 if(mode!="vector"&&mode!="select")throw std::runtime_error("Unknown prefill coefficient lookup mode");
 auto specs=json(assets+"/kernels.json");
 for(const char*base:{"expert_q3_matrix_bank","expert_q3_matrix_buffers"}){
  auto spec=specs.at(std::string(base)+(getenv("Q3_EXPERT_U16_PREFILL")?"_u16":""));std::string source=spec.at("source");
  auto replace=[&](const std::string&before,const std::string&after){auto at=source.find(before);if(at==std::string::npos||source.find(before,at+1)!=std::string::npos)throw std::runtime_error("Prefill coefficient lookup source mismatch");source.replace(at,before.size(),after);};
  replace("half scale = half(scale_at(s, group % 32));","half scale = half(scale_at(s, group % 32)); half4 coefficients=half4(-8,-5,-3,-1)*scale;");
  replace("int nibble=int((2234585944u >> (4*code)) & 15u); int value=code<4 ? -nibble : nibble;",
   "uint magnitude_index=code^((code&4u)?7u:0u); half coefficient="+(mode=="vector"?std::string("coefficients[magnitude_index]"):std::string("select(select(coefficients.x,coefficients.y,bool(magnitude_index&1u)),select(coefficients.z,coefficients.w,bool(magnitude_index&1u)),bool(magnitude_index&2u))"))+"; if(code&4u)coefficient=-coefficient;");
  replace("half(value) * scale","coefficient");
  m.kb.fs.at(base)=mx::fast::metal_kernel(std::string("q3_prefill_coefficient_lut_")+base+"_"+mode,spec.at("input_names").get<std::vector<std::string>>(),spec.at("output_names").get<std::vector<std::string>>(),source,spec.at("header").get<std::string>());
 }
}
