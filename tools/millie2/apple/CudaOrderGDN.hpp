#pragma once
#include "engine/NativeModel.hpp"
// Private diagnostic: reproduce the operation order of vLLM's native CUDA
// post-conv GDN preparation and fused gated norm, with the validated recurrent
// core unchanged. Source inspected at vllm-project/vllm commit
// 02f2b4c15dd987d9436e125aab29604447c77405, fused_gdn_decode_kernel.cu.
// Metal and CUDA elementary functions can still differ; this is not asserted
// to be bit-exact CUDA emulation. Default execution is untouched.
inline void installCudaDotOrderGDN(nm::Model&m){
 using namespace nm;
 const std::string header=R"METAL(
#pragma clang fp reassociate(off)
inline float q3_cuda_dot4(float a0,float a1,float a2,float a3,float b0,float b1,float b2,float b3){
float x=a0*b0;x=fma(a1,b1,x);x=fma(a2,b2,x);x=fma(a3,b3,x);
for(ushort offset=16;offset>0;offset>>=1)x=x+simd_shuffle_xor(x,offset);return x;}
)METAL";
 m.kb.fs.at("native_gdn_core")=mx::fast::metal_kernel("q3_cuda_dot_gdn_core",{"q","k","v","g","beta","before","length"},{"core","state"},R"METAL(
uint lane=thread_position_in_grid.x,row=thread_position_in_grid.y,head=thread_position_in_grid.z;
uint qbase=(head/3)*128+lane*4,base=(head*128+row)*128+lane*4;
float s[4];for(uint j=0;j<4;j++)s[j]=before[base+j]*g[head];
float mem=q3_cuda_dot4(s[0],s[1],s[2],s[3],k[qbase],k[qbase+1],k[qbase+2],k[qbase+3]);
float delta=(v[head*128+row]-mem)*beta[head];
for(uint j=0;j<4;j++){s[j]=fma(k[qbase+j],delta,s[j]);state[base+j]=s[j];}
float result=q3_cuda_dot4(s[0],s[1],s[2],s[3],q[qbase],q[qbase+1],q[qbase+2],q[qbase+3]);
if(lane==0)core[head*128+row]=result;
)METAL",header);
 m.kb.fs.at("native_gdn_prefill_core")=mx::fast::metal_kernel("q3_cuda_dot_gdn_prefill_core",{"q","k","v","g","beta","state_in"},{"y","state_out"},R"METAL(
uint hv=thread_position_in_grid.z,hk=hv/3,row0=thread_position_in_grid.y*VP,lane=thread_position_in_threadgroup.x;
float state[VP][4];
for(uint r=0;r<VP;r++)for(uint j=0;j<4;j++)state[r][j]=state_in[(hv*128+row0+r)*128+lane*4+j];
for(uint t=0;t<T;t++){
float qs[4],ks[4];for(uint j=0;j<4;j++){qs[j]=q[(t*16+hk)*128+lane*4+j];ks[j]=k[(t*16+hk)*128+lane*4+j];}
float decay=g[t*48+hv],b=beta[t*48+hv];
for(uint r=0;r<VP;r++){
for(uint j=0;j<4;j++)state[r][j]=state[r][j]*decay;
float mem=q3_cuda_dot4(state[r][0],state[r][1],state[r][2],state[r][3],ks[0],ks[1],ks[2],ks[3]);
float delta=(v[(t*48+hv)*128+row0+r]-mem)*b;
for(uint j=0;j<4;j++)state[r][j]=fma(ks[j],delta,state[r][j]);
float result=q3_cuda_dot4(state[r][0],state[r][1],state[r][2],state[r][3],qs[0],qs[1],qs[2],qs[3]);
if(lane==0)y[(t*48+hv)*128+row0+r]=result;
}}
for(uint r=0;r<VP;r++)for(uint j=0;j<4;j++)state_out[(hv*128+row0+r)*128+lane*4+j]=state[r][j];
)METAL",header);
}
inline void installCudaOrderGDN(nm::Model&m){
 using namespace nm;
 if(!m.nativeGDNCore||m.trackAgentRecurrence)throw std::runtime_error("CUDA-order preparation requires the plain native recurrent core");
 m.kb.fs.emplace("q3_cuda_order_gdn_prep",mx::fast::metal_kernel("q3_cuda_order_gdn_prep",{"cv","a","b","alog","bias"},{"oq","ok","ov","og","ob"},R"METAL(
#pragma clang fp reassociate(off)
uint lane=thread_position_in_grid.x,h=thread_position_in_grid.y,t=thread_position_in_grid.z;
float qv[4],kv[4];float qs=0.f,ks=0.f;
for(uint j=0;j<4;j++){uint d=lane+j*32;qv[j]=float(cv[t*10240+h*128+d]);kv[j]=float(cv[t*10240+2048+h*128+d]);qs=fma(qv[j],qv[j],qs);ks=fma(kv[j],kv[j],ks);}
for(ushort offset=16;offset>0;offset>>=1){qs=qs+simd_shuffle_xor(qs,offset);ks=ks+simd_shuffle_xor(ks,offset);}
float qscale=rsqrt(qs+1.e-6f),kscale=rsqrt(ks+1.e-6f);
if(!PREFILL)qscale=qscale*0.08838834764831845f;
for(uint j=0;j<4;j++){uint d=lane+j*32;float q=qv[j]*qscale,k=kv[j]*kscale;if(PREFILL){q=float(bfloat(q))*0.08838834764831845f;k=float(bfloat(k));}oq[(t*16+h)*128+d]=q;ok[(t*16+h)*128+d]=k;}
for(uint v=0;v<3;v++){uint hv=h*3+v;for(uint j=0;j<4;j++){uint d=lane+j*32;ov[(t*48+hv)*128+d]=float(cv[t*10240+4096+hv*128+d]);}
 if(lane==0){float z=float(a[t*48+hv])+float(bias[hv]);float soft=z>20.f?z:log1p(fast::exp2(z*1.4426950408889634f));float logdecay=-fast::exp2(float(alog[hv])*1.4426950408889634f)*soft;og[t*48+hv]=fast::exp2(logdecay*1.4426950408889634f);ob[t*48+hv]=1.f/(1.f+fast::exp2(-float(b[t*48+hv])*1.4426950408889634f));}
}
)METAL"));
 m.kb.fs.emplace("q3_cuda_order_gdn_norm",mx::fast::metal_kernel("q3_cuda_order_gdn_norm",{"core","z","weight"},{"out"},R"METAL(
#pragma clang fp reassociate(off)
uint lane=thread_position_in_grid.x,h=thread_position_in_grid.y,t=thread_position_in_grid.z;
float value[4],sum=0.f;
for(uint j=0;j<4;j++){uint d=lane+j*32;value[j]=float(bfloat(core[(t*48+h)*128+d]));sum=fma(value[j],value[j],sum);}
for(ushort offset=16;offset>0;offset>>=1)sum=sum+simd_shuffle_xor(sum,offset);
float rstd=rsqrt(sum*0.0078125f+1.e-6f);
for(uint j=0;j<4;j++){uint d=lane+j*32,id=(t*48+h)*128+d;float gate=1.f/(1.f+fast::exp2(-float(z[id])*1.4426950408889634f));float result=value[j]*rstd;result=result*float(weight[d]);result=result*gate;out[id]=bfloat(result);}
)METAL"));
 auto fn=[&m](bool batch,bool observe){return mx::compile(std::function<V(const V&)>([&m,batch,observe](const V&v){
  if(v.size()!=10)throw std::runtime_error("Unexpected CUDA-order GDN arguments");int n=batch?v[0].shape(0):1;
  auto input=batch?v[0]:mx::reshape(v[0],{1,10240});auto seq=mx::concatenate({v[8],input},0);
  auto cv=m.kb.call("swe_prefill_conv4",{seq,v[4]},{{n,10240}},{mx::bfloat16},{n*10240,1,1},{256,1,1},{{"N",n}})[0];
  auto prep=m.kb.call("q3_cuda_order_gdn_prep",{cv,v[2],v[3],v[6],v[7]},{{n,16,128},{n,16,128},{n,48,128},{n,48},{n,48}},{mx::float32,mx::float32,mx::float32,mx::float32,mx::float32},{32,16,n},{32,1,1},{{"PREFILL",batch}});
  auto r=batch?m.kb.call("native_gdn_prefill_core",{prep[0],prep[1],prep[2],prep[3],prep[4],v[9]},{{1,n,48,128},{1,48,128,128}},{mx::float32,mx::float32},{32,32,48},{32,4,1},{{"T",n},{"VP",4}}):m.kb.call("native_gdn_core",{prep[0],prep[1],prep[2],prep[3],prep[4],v[9],A(1,mx::int32)},{{1,1,48,128},{1,48,128,128}},{mx::float32,mx::float32},{32,128,48},{32,4,1});
  auto out=m.kb.call("q3_cuda_order_gdn_norm",{r[0],v[1],v[5]},{{n,6144}},{mx::bfloat16},{32,48,n},{32,1,1})[0];
  V result{batch?out:mx::reshape(out,{6144}),cut(seq,n,n+3),r[1]};
  if(observe){auto y=fp(bf(mx::reshape(r[0],{48,128})));auto rms=y*mx::rsqrt(mx::mean(y*y,-1,true)+A(1e-6f));result.insert(result.end(),{r[0],rms,rms*fp(v[5]),mx::reshape(v[1],{48,128}),mx::reshape(cv,{10240}),prep[0],prep[1],prep[2],prep[3],prep[4]});}
  return result;
 }));};
 m.deltaNativeCoreFn=fn(false,false);m.deltaNativeCoreTraceFn=fn(false,true);m.batchNativeDeltaFn=fn(true,false);
}
