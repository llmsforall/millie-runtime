#pragma once
#include <TargetConditionals.h>
#if TARGET_OS_IOS
#include "ios/engine/NativeModel.hpp"
#else
#include "engine/NativeModel.hpp"
#endif

// Experimental prefill-only WY recurrence. Decoder and packed projections are
// unchanged. Mirrors the reference's BF16 intermediate storage boundaries;
// matmul reduction and triangular-inverse order are NOT bitwise Triton copies.
// Not installed by default. No agent-transition mapping is supported here.
inline std::string chunkGDNInverseSource(){return R"MSL(
uint h=threadgroup_position_in_grid.x,c=thread_index_in_threadgroup;
threadgroup float inverse[64*64];
for(uint r=0;r<N;r++)inverse[r*64+c]=float(r==c);
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint r=0;r<N;r++){
 float value=float(r==c);
 for(uint k=0;k<r;k++)value=fma(-float(lower[(h*N+r)*N+k]),inverse[k*64+c],value);
 inverse[r*64+c]=value;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(c<N)out[(h*N+r)*N+c]=bfloat(value);
}
)MSL";}

inline nm::V chunkGDNCore(const nm::V&v,
 const decltype(mlx::core::fast::metal_kernel("",{},{},""))&inverseKernel){
 using namespace nm;
 if(v.size()!=6)throw std::runtime_error("Chunk GDN expects Q,K,V,log-decay,beta,state");
 int count=v[0].shape(1);
 // Inputs Q/K use16 query heads; the recurrence has48 value heads.
 auto expand=[&](const A&x){return mx::reshape(mx::broadcast_to(
   mx::reshape(x,{count,16,1,128}),{count,16,3,128}),{count,48,128});};
 auto q=mx::transpose(expand(bf(v[0])),{1,0,2});
 auto k=mx::transpose(expand(bf(v[1])),{1,0,2});
 auto value=mx::transpose(mx::reshape(bf(v[2]),{count,48,128}),{1,0,2});
 auto logDecay=mx::transpose(mx::reshape(fp(v[3]),{count,48}),{1,0});
 auto beta=mx::transpose(mx::reshape(fp(v[4]),{count,48}),{1,0});
 auto state=mx::reshape(fp(v[5]),{48,128,128});V outputs;
 auto dot=[](const A&a,const A&b){return mx::matmul(fp(a),fp(b));};
 auto transpose=[](const A&a){return mx::swapaxes(a,-1,-2);};
 for(int start=0;start<count;start+=64){
  int n=std::min(64,count-start);
  auto qq=cut(q,start,start+n,1),kk=cut(k,start,start+n,1),vv=cut(value,start,start+n,1);
  auto bb=mx::expand_dims(cut(beta,start,start+n,1),-1);
  auto g=mx::cumsum(cut(logDecay,start,start+n,1),1);
  auto gi=mx::expand_dims(g,-1),gj=mx::expand_dims(g,-2);
  auto row=mx::reshape(mx::arange(n,mx::int32),{n,1});
  auto column=mx::reshape(mx::arange(n,mx::int32),{1,n});
  auto strict=mx::greater(row,column),causal=mx::greater_equal(row,column);
  // Mask BEFORE exponentiation: the unused upper triangle can overflow.
  auto decay=mx::exp(mx::where(causal,gi-gj,A(0.f)));
  auto lower=mx::where(strict,dot(fp(kk)*bb,transpose(kk))*decay,A(0.f));
  auto inverse=inverseKernel({mx::contiguous(lower)},{{48,n,n}},{mx::bfloat16},
       {48*64,1,1},{64,1,1},{{"N",n}},std::nullopt,false,mx::default_stream(mx::Device::gpu))[0];
  auto u=bf(dot(inverse,bf(fp(vv)*bb)));
  auto w=bf(dot(inverse,bf(fp(kk)*bb*mx::exp(gi))));
  auto snapshot=bf(state);
  // The reference H kernel accumulates two64-key products separately.
  auto prediction=dot(cut(w,0,64,2),transpose(cut(snapshot,0,64,2)))+
                  dot(cut(w,64,128,2),transpose(cut(snapshot,64,128,2)));
  auto delta=fp(u)-prediction;
  auto newValue=bf(delta);
  auto scores=bf(mx::where(causal,dot(qq,transpose(kk))*decay,A(0.f)));
  auto output=bf(dot(qq,transpose(snapshot))*mx::exp(gi)*A(float(1./std::sqrt(128.)))+dot(scores,newValue)*A(float(1./std::sqrt(128.))));
  outputs.push_back(mx::transpose(output,{1,0,2}));
  auto last=mx::expand_dims(cut(g,n-1,n,1),-1);
  // State consumes unrounded delta, decays it, then stores BF16 for the dot.
  auto weighted=bf(delta*mx::exp(last-gi));
  state=state*mx::exp(last)+dot(transpose(weighted),kk);
 }
 return {mx::reshape(mx::concatenate(outputs,0),{1,count,48,128}),
         mx::reshape(state,{1,48,128,128})};
}

inline nm::J installChunkGDNPrefill(nm::Model&m,const std::string&assets){
 using namespace nm;
 auto inverse=mx::fast::metal_kernel("q3_chunk_gdn_inverse64",{"lower"},{"out"},chunkGDNInverseSource());
 J units=J::array();
 for(int n:{1,17,64}){
  std::vector<float> lower(3*n*n,0.f),expected(3*n*n,0.f);
  for(int h=0;h<3;h++)for(int r=0;r<n;r++)for(int c=0;c<r;c++)lower[(h*n+r)*n+c]=float((r*7+c*3+h)%11-5)/64.f;
  for(int h=0;h<3;h++)for(int r=0;r<n;r++)for(int c=0;c<n;c++){
   float value=float(r==c);
   for(int k=0;k<r;k++)value=std::fma(-lower[(h*n+r)*n+k],expected[(h*n+k)*n+c],value);
   expected[(h*n+r)*n+c]=value;
  }
  auto actual=fp(inverse({A(lower.data(),{3,n,n},mx::float32)},{{3,n,n}},{mx::bfloat16},
      {3*64,1,1},{64,1,1},{{"N",n}},std::nullopt,false,mx::default_stream(mx::Device::gpu))[0]);
  auto reference=fp(bf(A(expected.data(),{3,n,n},mx::float32)));
  auto error=mx::max(mx::abs(actual-reference));mx::eval(error);
  float maximum=error.item<float>();
  if(maximum!=0.f)throw std::runtime_error("Chunk GDN inverse device unit failed");
  units.push_back(J{{"N",n},{"heads",3},{"BF16_inverse_max_abs",maximum}});
 }
 auto unit=json(assets+"/chunk-gdn-unit.json");
 if(!unit.at("synthetic_mathematical_unit_only").get<bool>())throw std::runtime_error("Invalid chunk GDN mathematical fixture");
 std::ifstream stream(assets+"/chunk-gdn-unit.f32",std::ios::binary);
 std::vector<float> raw(unit.at("bytes").get<size_t>()/sizeof(float));
 if(!stream.read(reinterpret_cast<char*>(raw.data()),raw.size()*sizeof(float)))throw std::runtime_error("Truncated chunk GDN unit");
 V tensors;for(auto&t:unit.at("tensors"))tensors.push_back(A(raw.data()+t.at("offset_bytes").get<size_t>()/sizeof(float),t.at("shape").get<mx::Shape>(),mx::float32));
 if(tensors.size()!=8)throw std::runtime_error("Incorrect chunk GDN unit tensor count");
 auto actualUnit=chunkGDNCore(V(tensors.begin(),tensors.begin()+6),inverse);
 J unitErrors=J::array();
 for(int i=0;i<2;i++){
  auto actual=fp(actualUnit[i]),expected=tensors[i+6],error=actual-expected;
  auto relative=mx::sqrt(mx::sum(error*error)/mx::maximum(mx::sum(expected*expected),A(1e-30f)));
  auto maximum=mx::max(mx::abs(error));mx::eval(V{relative,maximum});
  float rel=relative.item<float>(),abs=maximum.item<float>();
  if(!std::isfinite(rel)||!std::isfinite(abs)||rel>unit.at("device_relative_L2_tolerance").get<float>()||abs>unit.at("device_max_abs_tolerance").get<float>())throw std::runtime_error("Chunk GDN full device algebra unit failed");
  unitErrors.push_back(J{{"output",i},{"relative_L2",rel},{"max_abs",abs}});
 }
 auto fn=std::function<V(const V&)>([&m,inverse](const V&v){
  if(v.size()!=10)throw std::runtime_error("Chunk GDN cannot track agent recurrence transitions");
  int n=v[0].shape(0);auto seq=mx::concatenate({v[8],v[0]},0);
  auto conv=m.kb.call("swe_prefill_conv4",{seq,v[4]},{{n,10240}},
      {getenv("Q3_GPU_CONV")?mx::float32:mx::bfloat16},{n*10240,1,1},{256,1,1},{{"N",n}})[0];
  auto cv=getenv("Q3_GPU_CONV_ROUNDED")?conv:bf(silu(conv));
  auto parts=mx::split(cv,{2048,4096},-1);
  auto q=fp(mx::reshape(parts[0],{1,n,16,128})),k=fp(mx::reshape(parts[1],{1,n,16,128}));
  q=q*mx::rsqrt(mx::sum(mx::power(q,A(2.f)),-1,true)+A(1e-6f));
  k=k*mx::rsqrt(mx::sum(mx::power(k,A(2.f)),-1,true)+A(1e-6f));
  auto logDecay=-mx::exp(fp(v[6]))*mx::logaddexp(fp(v[2])+fp(v[7]),A(0.f));
  auto result=chunkGDNCore({bf(q),bf(k),mx::reshape(parts[2],{1,n,48,128}),logDecay,mx::sigmoid(fp(v[3])),v[9]},inverse);
  auto y=fp(bf(mx::reshape(result[0],{n,48,128})));
  y=y*mx::rsqrt(mx::mean(y*y,-1,true)+A(1e-6f));
  y=gpuFused(4)?y*fp(v[5]):bf(y*fp(v[5]));
  y=bf(fp(y)*mx::sigmoid(fp(mx::reshape(v[1],{n,48,128}))));
  return V{mx::reshape(y,{n,6144}),cut(seq,n,n+3),result[1]};
 });
 m.batchNativeDeltaFn=mx::compile(fn);
 return J{{"inverse_device_units",units},{"full_core_device_unit",unitErrors},
   {"fixture_sha256",unit.at("sha256")},{"unit_not_model_quality_evidence",true},
   {"bitwise_Triton_equivalence_claimed",false}};
}
