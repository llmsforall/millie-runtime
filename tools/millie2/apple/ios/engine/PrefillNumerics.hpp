#pragma once
#include <iostream>
// Diagnostic only: identical expert weights, inputs, token mapping and routing.
// Both kernels return FP32 here so we can inspect error before FP16 storage.
namespace nm {
inline void compareExpertArithmetic(Model&m,int layer,const A&bank,const A&input,int rows,int cols,bool split,int n,int total,int tile,const A&mg,const A&cg,const A&og,const A&pg,const A&tg,const std::vector<int>&counts,const std::vector<int>&offset,const std::vector<int>&physical,const std::vector<int>&mapping){
 V inputs{bank,input,mg,cg,og,pg,tg};
 auto simd=m.kb.call("swe_prefill_simd_bank",inputs,{{total,rows}},{mx::float32},{rows/64*256,tg.shape(0),1},{256,1,1},{{"N",n},{"M",rows},{"K",cols},{"SPLIT",split},{"BN",tile},{"RM",64},{"TK",136}})[0];
 auto tensor=m.kb.call("swe_prefill_bank_buffers",inputs,{{total,rows}},{mx::float32},{rows/128*256,tg.shape(0),1},{256,1,1},{{"N",n},{"M",rows},{"K",cols},{"SPLIT",split},{"BN",tile},{"RM",128},{"BK",32},{"NT",256},{"CARRY",true}})[0];
 mx::eval({simd,tensor});auto delta=simd-tensor;auto max=mx::max(mx::abs(delta)),rms=mx::sqrt(mx::mean(delta*delta)),mag=mx::sqrt(mx::mean(simd*simd));auto changed=mx::sum(mx::astype(mx::not_equal(mx::astype(simd,mx::float16),mx::astype(tensor,mx::float16)),mx::int32));auto worst=mx::argmax(mx::reshape(mx::abs(delta),{-1}));mx::eval({max,rms,mag,changed,worst});
 auto halfInput=mx::astype(input,mx::float16);mx::eval(halfInput);const auto*x=(const __fp16*)halfInput.data<void>();const auto*w=bank.data<uint8_t>();const float*s=simd.data<float>(),*t=tensor.data<float>();
 auto half=[](const uint8_t*p){__fp16 a;memcpy(&a,p,2);return float(a);};
 auto weight=[&](int expert,int r,int k){uint64_t index=uint64_t(r)*cols+k;uint64_t group=index/128;int bit=index%128;const uint8_t*super=w+uint64_t(expert)*(split?320800:641600)+(group/32)*802;const uint8_t*c=super+34+(group%32)*24;uint32_t mask;memcpy(&mask,c+(bit/32)*4,4);if(!(mask&(1u<<(bit%32))))return 0.f;int rank=__builtin_popcount(mask&((1u<<(bit%32))-1));for(int j=0;j<bit/32;j++){uint32_t prior;memcpy(&prior,c+j*4,4);rank+=__builtin_popcount(prior);}float scale=float((__fp16)(half(super)*float((int8_t)super[2+group%32])));return (c[16+rank/8]>>(rank%8))&1?scale:-scale;};
 J samples=J::array();double se=0,te=0;int roundedS=0,roundedT=0;
 for(int sample=0;sample<65;sample++){
  uint64_t flat=sample==64?worst.item<uint32_t>():(uint64_t(sample)*15485863+32452843)%simd.size();int r=flat%rows,row=flat/rows;int e=int(std::upper_bound(offset.begin(),offset.end(),row)-offset.begin())-1;while(e+1<int(counts.size())&&row>=offset[e]+counts[e])e++;if(e<0||e>=int(counts.size())||row>=offset[e]+counts[e])throw std::runtime_error("Arithmetic probe mapping");int local=row-offset[e];int source=split?row:mapping[e*n+local]/10;
  double exact=0;for(int k=0;k<cols;k++)exact+=double(x[source*cols+k])*double(weight(physical[e],r,k));double a=s[flat]-exact,b=t[flat]-exact;se+=a*a;te+=b*b;float rounded=float((__fp16)exact);roundedS+=float((__fp16)s[flat])==rounded;roundedT+=float((__fp16)t[flat])==rounded;
  if(sample<4||sample==64)samples.push_back({{"index",flat},{"exact_fp64",exact},{"simd",s[flat]},{"tensor",t[flat]},{"nearest_half",rounded}});
 }
 std::cerr<<"EXPERT_ARITHMETIC "<<J{{"layer",layer},{"position",m.pos},{"projection",split?"down":"gate_up"},{"tokens",n},{"elements",simd.size()},{"max_abs",max.item<float>()},{"rms",rms.item<float>()},{"signal_rms",mag.item<float>()},{"different_half",changed.item<int>()},{"samples",samples},{"sample_simd_rmse",std::sqrt(se/65)},{"sample_tensor_rmse",std::sqrt(te/65)},{"sample_simd_correct_half",roundedS},{"sample_tensor_correct_half",roundedT}}.dump()<<std::endl;
}
inline void compareExpertActivation(Model&m,int layer,const A&bank,const A&input,int n,int total,int tile,const A&mg,const A&cg,const A&og,const A&pg,const A&tg){
 V ins{bank,input,mg,cg,og,pg,tg};
 auto call=[&](const char*name,int rows,bool simd){std::vector<std::pair<std::string,mx::fast::TemplateArg>> args{{"N",n},{"M",1280},{"K",2560},{"SPLIT",false},{"BN",tile},{"RM",simd?64:128}};if(simd)args.push_back({"TK",136});else args.insert(args.end(),{{"BK",32},{"NT",256},{"CARRY",true}});return m.kb.call(name,ins,{{total,rows}},{mx::float16},{1280/(simd?64:128)*256,tg.shape(0),1},{256,1,1},args)[0];};
 auto gu=call("swe_prefill_bank_buffers",1280,false),sgu=call("swe_prefill_simd_bank",1280,true),fused=call("swe_prefill_bank_swiglu",640,false);
 auto activation=[](const A&g){auto pair=mx::split(g,2,-1);return mx::astype(silu(pair[0])*pair[1],mx::float16);};
 auto unfused=activation(gu),simd=activation(sgu);
 auto report=[&](const char*name,const A&a,const A&b){auto d=fp(a)-fp(b);auto max=mx::max(mx::abs(d)),rms=mx::sqrt(mx::mean(d*d)),changed=mx::sum(mx::astype(mx::not_equal(a,b),mx::int32)),mag=mx::sqrt(mx::mean(fp(a)*fp(a)));mx::eval({max,rms,changed,mag});std::cerr<<"ACTIVATION_COMPARE "<<J{{"layer",layer},{"position",m.pos},{"comparison",name},{"max_abs",max.item<float>()},{"rms",rms.item<float>()},{"signal_rms",mag.item<float>()},{"different",changed.item<int>()},{"elements",a.size()}}.dump()<<std::endl;};
 report("tensor_fused_vs_tensor_unfused",fused,unfused);report("tensor_unfused_vs_simd",unfused,simd);
}

}
