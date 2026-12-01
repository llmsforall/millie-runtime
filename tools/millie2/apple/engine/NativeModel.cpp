#include "NativeModel.hpp"
#include "PrefillTrace.hpp"
#ifdef MILLIE_MAC_CHAT
#include "../ios/engine/QSA.hpp"
#else
#include "QSA.hpp"
#endif
#include "KVCache.hpp"
#include "GDNDecayDiagnostic.hpp"
#include "GDNArithmetic.hpp"
#include <numeric>
#include <cmath>
#include <cstring>
#include <chrono>
#include <iostream>
namespace nm {
static void trace(const A&x,int pos,std::string label){const char*dir=getenv("NATIVE_TRACE");int target=getenv("NATIVE_TRACE_POS")?atoi(getenv("NATIVE_TRACE_POS")):0;if(!dir||pos!=target)return;auto v=fp(x);mx::eval(v);std::ofstream f(std::string(dir)+"/"+label+".f32",std::ios::binary);f.write((char*)v.data<float>(),v.nbytes());}

// Match the GPU's fused HC kernels: sigmoid, gated mean, and injection
// stay FP32 until the final mixed/residual output is stored as BF16.
V Model::gpuHC(const A&x,const std::string&p,bool inject){

 if(getenv("MAC_COMPILE_GPU_HC")){
  auto&fn=inject?compiledGpuHC:compiledGpuEarly;
  if(!fn)fn=mx::compile(std::function<V(const V&)>([this,inject](const V&v){
 const auto&x=v[0];bool one=x.ndim()==1;int n=one?1:x.shape(0);
 auto y=mx::reshape(fp(x),{n,4,2560});y=y*mx::rsqrt(mx::mean(y*y,-1,true)+A(1e-6f));
 auto flat=mx::reshape(y,{n,10240});auto weight=fp(v[1]);auto normalized=bf(flat+flat*weight);
 auto project=[&](const A&input,int slot,int rows,int cols){const auto&packed=v[slot];return one?mx::reshape(bf(kb.q4(packed,mx::reshape(input,{-1}),rows,cols)),{n,rows}):batchPacked(packed,input,rows,cols);};
 auto lo=fp(project(normalized,2,320,10240))/A(4.f);auto activated=bf(lo*mx::sigmoid(lo));
 auto gate=fp(project(activated,3,10240,320));auto products=mx::reshape(mx::sigmoid(gate)*fp(normalized),{n,4,2560});
 auto streams=mx::split(products,4,1);auto acc=streams[0]+streams[1];acc=acc+streams[2];acc=acc+streams[3];auto out=getenv("Q3_GPU_RESIDUAL_FMA")?kb.call("q3_hc_gate_mix_fma",{normalized,gate},{{n,2560}},{mx::bfloat16},{n*2560,1,1},{256,1,1})[0]:bf(mx::reshape(acc/A(4.f),{n,2560}));
 if(one)out=mx::reshape(out,{2560});V result{out};
 if(inject){auto logits=fp(project(normalized,4,4,10240));auto injection=A(2.f)*mx::sigmoid(logits/A(4.f));result.push_back(one?mx::reshape(injection,{4}):injection);}
 return result;
  }));
  V input{x,w.get(p+".hc_norm.weight"),w.get(p+".input_mix_weight_down.weight"),w.get(p+".input_mix_weight_up.weight")};
  if(inject)input.push_back(w.get(p+".block_inject_weight.weight"));
  return fn(input);
 }
 bool one=x.ndim()==1;int n=one?1:x.shape(0);
 auto y=mx::reshape(fp(x),{n,4,2560});y=y*mx::rsqrt(mx::mean(y*y,-1,true)+A(1e-6f));
 auto flat=mx::reshape(y,{n,10240});auto weight=fp(w.get(p+".hc_norm.weight"));auto normalized=bf(flat+flat*weight);
 auto project=[&](const A&input,const std::string&name,int rows,int cols){auto packed=w.get(p+"."+name+".weight");return one?mx::reshape(bf(kb.q4(packed,mx::reshape(input,{-1}),rows,cols)),{n,rows}):batchPacked(packed,input,rows,cols);};
 auto lo=fp(project(normalized,"input_mix_weight_down",320,10240))/A(4.f);auto activated=bf(lo*mx::sigmoid(lo));
 auto gate=fp(project(activated,"input_mix_weight_up",10240,320));auto products=mx::reshape(mx::sigmoid(gate)*fp(normalized),{n,4,2560});
 auto streams=mx::split(products,4,1);auto acc=streams[0]+streams[1];acc=acc+streams[2];acc=acc+streams[3];auto out=getenv("Q3_GPU_RESIDUAL_FMA")?kb.call("q3_hc_gate_mix_fma",{normalized,gate},{{n,2560}},{mx::bfloat16},{n*2560,1,1},{256,1,1})[0]:bf(mx::reshape(acc/A(4.f),{n,2560}));
 if(one)out=mx::reshape(out,{2560});V result{out};
 if(inject){auto logits=fp(project(normalized,"block_inject_weight",4,10240));auto injection=A(2.f)*mx::sigmoid(logits/A(4.f));result.push_back(one?mx::reshape(injection,{4}):injection);}
 return result;
}

// Actual Inductor PLE split: unrounded gate/value determines the RMS
// statistic, while the following normalization reads the stored BF16 value.
V Model::compiledPLEMix(const A&x,const A&projected,const A&value){
 bool one=x.ndim()==1;int n=one?1:x.shape(0);auto p=P+"layers.1.ple";
 auto normalized=[&](const A&input,const std::string&name){auto z=mx::reshape(fp(input),{n,4,2560});z=z*mx::rsqrt(mx::mean(z*z,-1,true)+A(1e-6f));return z*mx::reshape(fp(w.get(p+"."+name+".weight"))+A(1.f),{1,4,2560});};
 auto key=normalized(projected,"norm_key"),query=normalized(x,"norm_query");auto gate=mx::sum(key*query,-1,true)*A(0.01976423537605237f);gate=mx::sign(gate)*mx::sqrt(mx::maximum(mx::abs(gate),A(1e-6f)));
 auto unrounded=mx::sigmoid(gate)*mx::reshape(fp(value),{n,1,2560});auto gv=bf(unrounded);auto cv=bf(fp(gv)*mx::rsqrt(mx::mean(unrounded*unrounded,-1,true)+A(1e-6f))*mx::reshape(fp(w.get(p+".norm_conv.weight"))+A(1.f),{1,4,2560}));
 return {mx::reshape(gv,one?mx::Shape{10240}:mx::Shape{n,10240}),mx::reshape(cv,one?mx::Shape{10240}:mx::Shape{n,10240})};
}

void Model::buildMappedExpertCache(int i,const std::vector<int>&ids){
 if(!mappedExperts||int(ids.size())!=hot||i<0||i>=48)throw std::runtime_error("Invalid mapped cache construction");std::set<int>unique(ids.begin(),ids.end());if(unique.size()!=ids.size()||*unique.begin()<0||*unique.rbegin()>=512)throw std::runtime_error("Mapped cache expert IDs invalid");
 auto&c=caches[i];std::map<int,std::future<std::pair<A,A>>>reads;for(int e:ids)if(!c.data.count(e))reads.emplace(e,w.io.submit([this,i,e]{return readMappedExpert(i,e);}));
 std::map<int,Expert>next;for(int e:ids){auto found=c.data.find(e);if(found!=c.data.end())next.emplace(e,found->second);else{auto pair=reads.at(e).get();next.emplace(e,Expert(std::move(pair.first),std::move(pair.second)));}}
 c.gpuUp.reset();c.gpuDown.reset();c.slots.clear();c.freeSlots.clear();for(int j=0;j<hot;j++)c.slots[ids[j]]=j;c.data=std::move(next);c.queue=std::deque<int>(ids.begin(),ids.end());c.gpuIDs=A(ids.data(),{hot},mx::int32);mx::eval(*c.gpuIDs);
}
A Model::projectMappedExperts(int i,const A&ids,const A&input,int rows,int cols,bool split){
 if(!mappedExperts||(hot!=32&&hot!=48)||i<0||i>=48)throw std::runtime_error("Invalid mapped expert dispatch");if(mappedExpertProjection)return mappedExpertProjection(i,ids,input,rows,cols,split);auto&c=caches[i];if(c.slots.size()!=size_t(hot)||c.data.size()!=size_t(hot))throw std::runtime_error("Mapped cache incomplete");std::vector<const Expert*>physical(hot,nullptr);for(auto[e,slot]:c.slots){if(slot<0||slot>=hot||physical[slot])throw std::runtime_error("Mapped slot invalid");physical[slot]=&c.data.at(e);}std::optional<A>result;
 for(int half=0;half<hot/16;half++){V args;for(int j=0;j<16;j++){auto*part=physical[half*16+j];if(!part)throw std::runtime_error("Empty mapped slot");args.push_back(split?part->down:part->up);}args.push_back(ids);args.push_back(input);
  auto value=kb.call("expert_q3_decode_views",args,{{10,rows}},{mx::float32},{rows*32,10,1},{kb.terngroup,1,1},{{"M",rows},{"K",cols},{"STRIDE",split?expertDownBytes:expertUpBytes},{"SPLIT",split},{"HALF",half}})[0];
  result=result?mx::where(mx::reshape(mx::greater_equal(ids,A(half*16,mx::int32)),{10,1}),value,*result):value;
 }
 return *result;
}

Model::Model(std::string path,std::string assets,int hot_,float bias_,bool skip_,bool fixed_,bool buffered,std::atomic<bool>*cancel_,const Model*sharedWeights):kb(assets),w(path,assets,kb,buffered),hot(hot_),bias(bias_),skipping(skip_),fixed(fixed_),cancel(cancel_){
 if(hot<10||hot>512||!std::isfinite(bias)||bias<0)throw std::runtime_error("Invalid cache settings");
 q3Experts=w.layouts.at(expertName(0,false)).at("kind")=="q3";
 if(mappedExperts){if(!q3Experts||!skipping||fixed||!slab||directReads||(hot!=32&&hot!=48)||sharedWeights)throw std::runtime_error("Mapped backend supports standalone streaming Q3/32 or48 experts only");directSlabReads=false;}
 if(q3Experts){
  expertUpBytes=1256000;
  expertDownBytes=628000;
  for(int i=0;i<48;++i)for(bool down:{false,true}){
   const auto& d=w.layouts.at(expertName(i,down));
   int stride=down?expertDownBytes:expertUpBytes;
   if(d.at("kind")!="q3"||d.at("super_weights")!=4096||d.at("super_bytes")!=1570||
      d.at("bytes_per_expert")!=stride||d.at("nbytes")!=512*stride)
    throw std::runtime_error("Invalid signed Q3 expert layout");
  }
  if(!slab||!skipping||fixed||!decodeRouteMode.empty())
   throw std::runtime_error("Q3 requires normal streaming decode with expert slabs");
 }
 if(directReads||(!skipping&&hot!=512&&!fixed))throw std::runtime_error("Use early admission or full residency (512 experts)");
 if(w.manifest["routing"]["type"]!="skip_lora_admission_local_selection")throw std::runtime_error("Wrong routing contract");
 if(directSlabReads&&!slab)throw std::runtime_error("Direct slab reads require slab cache");
 if(slab&&directReads)throw std::runtime_error("Slab and direct reads are separate experiments");
 auto prefix=P+"layers.1.ple.ple_embedding.";mult=w.integers(prefix+"layer_multipliers");vsizes=w.integers(prefix+"ngram_heads_vocab_sizes");offsets=w.integers(prefix+"ngram_heads_offsets");
 for(auto&[n,d]:w.layouts.items())if(d.contains("ngram_global_row_start"))shards.push_back({d["ngram_global_row_start"],n});std::sort(shards.begin(),shards.end());
 if(sharedWeights){w.loaded=sharedWeights->w.loaded;projections=sharedWeights->projections;combinedMixer=sharedWeights->combinedMixer;}
 const bool cold=getenv("BENCH_COLD_PREFILL_MODEL");
 for(int i=0;i<48;i++){releaseCacheOnPressure();
  if(cancel&&cancel->load())throw std::runtime_error("Cancelled during model loading");
  auto&c=caches[i];for(int j=0;j<hot;j++){if(cancel&&cancel->load())throw std::runtime_error("Cancelled during model loading");int e=skipping?w.manifest["seeds"][i][j].get<int>():j;if(cold){c.queue.push_back(e);continue;}if(mappedExperts){auto parts=readMappedExpert(i,e);c.data.emplace(e,Expert(std::move(parts.first),std::move(parts.second)));c.queue.push_back(e);continue;}auto [u,d]=readExpert(i,e);A up=w.packed(u),down=w.packed(d);mx::eval({up,down});c.data.emplace(e,Expert(up,down));c.queue.push_back(e);}
  if(sharedWeights)continue;
  std::string base=P+"layers."+std::to_string(i)+".";
  for(auto&[n,d]:w.layouts.items())if(n.rfind(base,0)==0&&n.find(".experts.")==std::string::npos&&n.find(".ngram_embedding.")==std::string::npos&&d["ggml_type"]!="I64")w.get(n);
  std::vector<std::pair<std::string,std::vector<std::string>>>groups{{base+"mlp.shared_expert.",{"gate_proj","up_proj"}}};
  if(i%4!=3)groups.push_back({base+"linear_attn.",{"in_proj_qkv","in_proj_z","in_proj_a","in_proj_b"}});
  for(auto&[pr,parts]:groups){V arrays;std::vector<int>lens;for(auto&part:parts){arrays.push_back(w.get(pr+part+".weight"));lens.push_back(w.layouts[pr+part+".weight"]["logical_shape"][0]);}A packed=mx::concatenate(arrays);mx::eval(packed);projections.emplace(pr,std::make_pair(packed,lens));int offset=0;for(int j=0;j<int(parts.size());j++){int size=arrays[j].size();w.loaded.insert_or_assign(pr+parts[j]+".weight",cut(packed,offset,offset+size));offset+=size;}}
  if(kb.fuseMixer)for(std::string type:{"attn_hyper_connection","mlp_hyper_connection"}){auto p=base+type;auto down=w.get(p+".input_mix_weight_down.weight"),inject=w.get(p+".block_inject_weight.weight");auto packed=mx::concatenate({down,inject});mx::eval(packed);combinedMixer.emplace(p,packed);w.loaded.insert_or_assign(p+".input_mix_weight_down.weight",cut(packed,0,down.size()));w.loaded.insert_or_assign(p+".block_inject_weight.weight",cut(packed,down.size(),packed.size()));}
  // Slabs are only mutated after the preceding step has completed and before
  // this layer's expert dispatch; do not pipeline concurrent calls to step().
  if(!cold&&mappedExperts){std::vector<int>keys(c.queue.begin(),c.queue.end());for(int j=0;j<hot;j++)c.slots[keys[j]]=j;c.gpuIDs=A(keys.data(),{hot},mx::int32);mx::eval(*c.gpuIDs);}
  else if(!cold&&(fixed||slab)){V ups,downs;std::vector<int>keys(c.queue.begin(),c.queue.end());for(int e:keys){c.slots[e]=int(ups.size());ups.push_back(c.data.at(e).up);downs.push_back(c.data.at(e).down);}c.gpuUp=mx::concatenate(ups);c.gpuDown=mx::concatenate(downs);c.gpuIDs=A(keys.data(),{hot},mx::int32);mx::eval({*c.gpuUp,*c.gpuDown,*c.gpuIDs});c.data.clear();}
  if(i%8==7)std::cerr<<"loaded "<<i+1<<"/48\n";
 }
 for(auto s:{"hc_norm","input_mix_weight_down","input_mix_weight_up"})w.get(P+"hyper_connection_mixer."+s+".weight");w.get("lm_head.weight");w.bytes=0;
 auto mixed=[this](const V&v){auto y=mx::reshape(fp(v[0]),{4,2560});y=y*mx::rsqrt(mx::mean(y*y,-1,true)+A(1e-6f));auto norm=bf(mx::reshape(y,{-1})*(fp(v[1])+A(1.f)));bool fused=kb.fuseMixer&&v.size()==5;auto projected=bf(kb.q4(v[2],norm,fused?324:320,10240));auto lo=fused?cut(projected,0,320):projected;auto mix=bf(silu(lo/A(4.f,mx::bfloat16)));mix=bf(mx::sigmoid(bf(kb.q4(v[3],mix,10240,320))));auto out=bf(mx::mean(mx::reshape(mix*norm,{4,2560}),0));return V{norm,out,fused?cut(projected,320,324):A(0.f)};};
 earlyFn=mx::compile(std::function<V(const V&)>([mixed](const V&v){return V{mixed(v)[1]};}));
 hcFn=mx::compile(std::function<V(const V&)>([this,mixed](const V&v){auto r=mixed(v);auto inject=bf(A(2.f,mx::bfloat16)*mx::sigmoid((kb.fuseMixer?r[2]:bf(kb.q4(v[4],r[0],4,10240)))/A(4.f,mx::bfloat16)));return V{r[1],inject};}));
 if(getenv("BENCH_MIXER_ALTERNATE")){
  if(!kb.q4Settings.empty()||kb.fuseMixer)throw std::runtime_error("Mixer alternation requires original unfused baseline");
  auto p=P+"layers.0.attn_hyper_connection";V input{mx::zeros({10240},mx::bfloat16),w.get(p+".hc_norm.weight"),w.get(p+".input_mix_weight_down.weight"),w.get(p+".input_mix_weight_up.weight"),w.get(p+".block_inject_weight.weight")};
  hcBaseFn=hcFn;earlyBaseFn=earlyFn;mx::eval(hcBaseFn(input));V earlyInput(input.begin(),input.begin()+4);mx::eval(earlyBaseFn(earlyInput));mx::synchronize();
  kb.setQ4Tuning(json(assets+"/q4-tuning-v3.json"));
 earlyTunedFn=mx::compile(std::function<V(const V&)>([mixed](const V&v){return V{mixed(v)[1]};}));
 hcTunedFn=mx::compile(std::function<V(const V&)>([this,mixed](const V&v){auto r=mixed(v);auto inject=bf(A(2.f,mx::bfloat16)*mx::sigmoid((kb.fuseMixer?r[2]:bf(kb.q4(v[4],r[0],4,10240)))/A(4.f,mx::bfloat16)));return V{r[1],inject};}));
  mx::eval(hcTunedFn(input));mx::eval(earlyTunedFn(earlyInput));mx::synchronize();kb.setQ4Tuning(J::object());
 }

 actFn=mx::compile([](const V&v){auto gu=mx::astype(v[0],mx::float16);auto pieces=mx::split(gu,2,-1);return V{mx::astype(silu(pieces[0])*pieces[1],mx::float16)};});
 gpuExpertActFn=mx::compile([](const V&v){auto gu=mx::astype(v[0],mx::float16);auto pieces=mx::split(gu,2,-1);auto gate=fp(pieces[0]);auto activated=mx::astype(gate*mx::sigmoid(gate),mx::float16);return V{mx::astype(activated*pieces[1],mx::float16)};});
 reduceFn=mx::compile([](const V&v){auto result=bf(mx::sum(fp(mx::astype(v[0],mx::float16))*mx::reshape(v[1],{10,1}),0));return V{bf(result+v[2]*mx::sigmoid(v[3]))};});
 gpuExpertReduceFn=mx::compile([](const V&v){auto weights=fp(mx::astype(v[1],mx::float16));auto weighted=mx::astype(fp(v[0])*mx::reshape(weights,{10,1}),mx::float16);auto routed=bf(mx::astype(mx::sum(fp(weighted),0),mx::float16));if(gpuFused(1))return V{bf(fp(routed)+fp(v[2])*mx::sigmoid(fp(v[3])))};auto gate=bf(mx::sigmoid(fp(v[3])));return V{bf(routed+bf(v[2]*gate))};});
 kb.fs.emplace("native_gdn_core",mx::fast::metal_kernel("native_gdn_core",{"q","k","v","g","beta","before","length"},{"core","state"},R"NGDN(
uint lane=thread_position_in_grid.x,row=thread_position_in_grid.y,head=thread_position_in_grid.z;
uint qbase=(head/3)*128+lane*4,base=(head*128+row)*128+lane*4;
float s[4];for(uint j=0;j<4;j++)s[j]=before[base+j]*g[head];
float mem=native_gdn_dot4(s[0],s[1],s[2],s[3],k[qbase],k[qbase+1],k[qbase+2],k[qbase+3]);
float delta=(v[head*128+row]-mem)*beta[head];
for(uint j=0;j<4;j++){s[j]=fma(k[qbase+j],delta,s[j]);state[base+j]=s[j];}
float result=native_gdn_dot4(s[0],s[1],s[2],s[3],q[qbase],q[qbase+1],q[qbase+2],q[qbase+3]);
if(lane==0)core[head*128+row]=result;
)NGDN",nativeGDNMetalHeader()));
 // Same state transition and dot-product order as the corrected single-token core.
 kb.fs.emplace("native_gdn_prefill_core",mx::fast::metal_kernel("native_gdn_prefill_core",{"q","k","v","g","beta","state_in"},{"y","state_out"},R"PREFILLGDN(
uint hv=thread_position_in_grid.z,hk=hv/3;
uint row0=thread_position_in_grid.y*VP,lane=thread_position_in_threadgroup.x;
float state[VP][4];
for(uint r=0;r<VP;r++)for(uint j=0;j<4;j++)state[r][j]=state_in[(hv*128+row0+r)*128+lane*4+j];
for(uint t=0;t<T;t++){
 float qs[4],ks[4];for(uint j=0;j<4;j++){qs[j]=q[(t*16+hk)*128+lane*4+j];ks[j]=k[(t*16+hk)*128+lane*4+j];}
 float decay=g[t*48+hv],b=beta[t*48+hv];
 for(uint r=0;r<VP;r++){
  for(uint j=0;j<4;j++)state[r][j]=state[r][j]*decay;
  float mem=native_gdn_dot4(state[r][0],state[r][1],state[r][2],state[r][3],ks[0],ks[1],ks[2],ks[3]);
  float delta=(v[(t*48+hv)*128+row0+r]-mem)*b;
  for(uint j=0;j<4;j++)state[r][j]=fma(ks[j],delta,state[r][j]);
  float result=native_gdn_dot4(state[r][0],state[r][1],state[r][2],state[r][3],qs[0],qs[1],qs[2],qs[3]);
  if(lane==0)y[(t*48+hv)*128+row0+r]=result;
 }
}
for(uint r=0;r<VP;r++)for(uint j=0;j<4;j++)state_out[(hv*128+row0+r)*128+lane*4+j]=state[r][j];
)PREFILLGDN",nativeGDNMetalHeader()));
 kb.fs.emplace("diagnostic_native_gdn_readout_only",mx::fast::metal_kernel("diagnostic_native_gdn_readout_only",{"q","k","v","g","beta","before","length"},{"core","state"},R"HYBRID(
uint lane=thread_position_in_grid.x,row=thread_position_in_grid.y,head=thread_position_in_grid.z;
uint qbase=(head/3)*128+lane*4,base=(head*128+row)*128+lane*4;
float s[4];for(uint j=0;j<4;j++)s[j]=before[base+j]*g[head];
float mem=0.f;for(uint j=0;j<4;j++)mem=fma(s[j],k[qbase+j],mem);
for(ushort offset=1;offset<32;offset<<=1)mem=mem+simd_shuffle_xor(mem,offset);
float delta=(v[head*128+row]-mem)*beta[head];
for(uint j=0;j<4;j++){s[j]=fma(k[qbase+j],delta,s[j]);state[base+j]=s[j];}
float result=native_gdn_dot4(s[0],s[1],s[2],s[3],q[qbase],q[qbase+1],q[qbase+2],q[qbase+3]);
if(lane==0)core[head*128+row]=result;
)HYBRID",nativeGDNMetalHeader()));

 kb.fs.emplace("diagnostic_native_gdn_state_only",mx::fast::metal_kernel("diagnostic_native_gdn_state_only",{"q","k","v","g","beta","before","length"},{"core","state"},R"HYBRID(
uint lane=thread_position_in_grid.x,row=thread_position_in_grid.y,head=thread_position_in_grid.z;
uint qbase=(head/3)*128+lane*4,base=(head*128+row)*128+lane*4;
float s[4];for(uint j=0;j<4;j++)s[j]=before[base+j]*g[head];
float mem=native_gdn_dot4(s[0],s[1],s[2],s[3],k[qbase],k[qbase+1],k[qbase+2],k[qbase+3]);
float delta=(v[head*128+row]-mem)*beta[head];
for(uint j=0;j<4;j++){s[j]=fma(k[qbase+j],delta,s[j]);state[base+j]=s[j];}
float result=0.f;for(uint j=0;j<4;j++)result=fma(s[j],q[qbase+j],result);
for(ushort offset=1;offset<32;offset<<=1)result=result+simd_shuffle_xor(result,offset);
if(lane==0)core[head*128+row]=result;
)HYBRID",nativeGDNMetalHeader()));

 auto makeDelta=[this](bool observe,bool sourceDecay=false,bool tableDecay=false,int nativeCore=0){return mx::compile(std::function<V(const V&)>([this,observe,sourceDecay,tableDecay,nativeCore](const V&v){
  auto seq=mx::concatenate({v[8],mx::reshape(v[0],{1,10240})},0);auto cv=getenv("Q3_GPU_CONV_ROUNDED")?mx::reshape(kb.call("swe_prefill_conv4",{seq,v[4]},{{1,10240}},{mx::bfloat16},{10240,1,1},{256,1,1},{{"N",1}})[0],{10240}):getenv("Q3_GPU_CONV")?mx::reshape(bf(silu(kb.call("swe_prefill_conv4",{seq,v[4]},{{1,10240}},{mx::float32},{10240,1,1},{256,1,1},{{"N",1}})[0])),{10240}):bf(silu(bf(mx::sum(mx::transpose(seq)*mx::reshape(v[4],{10240,4}),-1))));auto parts=mx::split(cv,{2048,4096},0);
  auto q=fp(mx::reshape(parts[0],{1,1,16,128})),k=fp(mx::reshape(parts[1],{1,1,16,128})),value=fp(mx::reshape(parts[2],{1,1,48,128}));
  q=q*mx::rsqrt(mx::sum(mx::power(q,A(2.f)),-1,true)+A(1e-6f))/A(float(std::sqrt(128.)));k=k*mx::rsqrt(mx::sum(mx::power(k,A(2.f)),-1,true)+A(1e-6f));
  auto a=fp(mx::reshape(v[2],{1,1,48})),b=fp(mx::reshape(v[3],{1,1,48}));auto z=a+fp(v[7]);auto soft=mx::logaddexp(z,A(0.f));auto g=tableDecay?v[10]:(sourceDecay?diagnosticSourceDecay(a,v[6],v[7]):mx::exp(-mx::exp(fp(v[6]))*soft));auto beta=mx::sigmoid(b);
  auto r=nativeCore?kb.call(nativeCore==2?"diagnostic_native_gdn_readout_only":nativeCore==3?"diagnostic_native_gdn_state_only":"native_gdn_core",{q,k,value,g,beta,v[9],A(1,mx::int32)},{{1,1,48,128},{1,48,128,128}},{mx::float32,mx::float32},{32,128,48},{32,4,1}):kb.call("gated_delta_step",{q,k,value,g,beta,v[9],A(1,mx::int32)},{{1,1,48,128},{1,48,128,128}},{mx::float32,mx::float32},{32,128,48},{32,4,1},{{"InT",mx::float32},{"Dk",128},{"Dv",128},{"Hk",16},{"Hv",48}});
  auto y=fp(bf(mx::reshape(r[0],{48,128})));y=y*mx::rsqrt(mx::mean(y*y,-1,true)+A(1e-6f));auto rmsNormalized=y;y=gpuFused(4)?y*fp(v[5]):bf(y*fp(v[5]));auto weightedNorm=y;auto zInput=mx::reshape(v[1],{48,128});y=bf(fp(y)*mx::sigmoid(fp(zInput)));V result{mx::reshape(y,{6144}),cut(seq,1,4),r[1]};
  if(v.size()==11&&!tableDecay){
   auto zero=mx::zeros({1,1,48,128},mx::float32);
   auto transition=kb.call(nativeCore?"native_gdn_core":"gated_delta_step",{q,k,zero,g,beta,v[10],A(1,mx::int32)},{{1,1,48,128},{1,48,128,128}},{mx::float32,mx::float32},{32,128,48},{32,4,1},nativeCore?std::vector<std::pair<std::string,mx::fast::TemplateArg>>{}:std::vector<std::pair<std::string,mx::fast::TemplateArg>>{{"InT",mx::float32},{"Dk",128},{"Dv",128},{"Hk",16},{"Hv",48}});
   result.insert(result.end(),{transition[1],k,value,g,beta});
  }
  if(observe)result.insert(result.end(),{r[0],rmsNormalized,weightedNorm,zInput,cv,q,k,value,g,beta});
  return result;
 }));};deltaFn=makeDelta(false);deltaTraceFn=makeDelta(true);deltaSourceDecayFn=makeDelta(false,true);deltaSourceDecayTraceFn=makeDelta(true,true);deltaTableDecayFn=makeDelta(false,false,true);deltaTableDecayTraceFn=makeDelta(true,false,true);deltaNativeCoreFn=makeDelta(false,false,false,true);deltaNativeCoreTraceFn=makeDelta(true,false,false,true);deltaNativeCoreTableFn=makeDelta(false,false,true,true);deltaNativeCoreTableTraceFn=makeDelta(true,false,true,true);deltaNativeReadoutOnlyFn=makeDelta(false,false,false,2);deltaNativeReadoutOnlyTraceFn=makeDelta(true,false,false,2);deltaNativeStateOnlyFn=makeDelta(false,false,false,3);deltaNativeStateOnlyTraceFn=makeDelta(true,false,false,3);
}
Route Model::routeCPU(int i,A ids,A raw){
 auto evalStart=std::chrono::steady_clock::now();int pollUs=getenv("BENCH_ROUTE_POLL_US")?atoi(getenv("BENCH_ROUTE_POLL_US")):0;if(pollUs>0){auto until=evalStart+std::chrono::microseconds(pollUs);while((!ids.is_available()||!raw.is_available())&&std::chrono::steady_clock::now()<until)std::this_thread::yield();}ids.eval();raw.eval();Route r;r.evalSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-evalStart).count();auto id=ids.data<int>();auto val=raw.data<float>();r.ids.assign(id,id+10);for(int e:r.ids)if(e<0||e>=512)throw std::runtime_error("Router ID out of bounds");float largest=*std::max_element(val,val+10);r.weights.resize(10);for(int j=0;j<10;j++)r.weights[j]=std::exp(val[j]-largest);auto&v=r.weights;float sum=((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));sum+=v[8];sum+=v[9];for(auto&x:r.weights)x/=sum;
 std::map<int,float>original;for(int j=0;j<10;j++)original[r.ids[j]]=val[j];std::sort(r.ids.begin(),r.ids.end(),[&](int a,int b){return original[a]==original[b]?a<b:original[a]>original[b];});
 if(decodeRouteMode=="capture"||decodeRouteMode=="admission_capture_only"){std::lock_guard lock(decodeAdmissionOracleGate);decodeAdmissionOracle[{pos,i}]=r.ids;}
 if(decodeRouteMode=="sparse_replay"||decodeRouteMode=="admission_only_replay")r.ids=decodeAdmissionOracle.at({pos,i});

 if(diagnosticFrozenExpertPool){
  // Preserve global router computation/readback. Only suppress new admissions;
  // localExperts still selects ten from all32 on each token's normal input.
  auto&cache=caches[i];
  if(!directSlabReads||!slab||mappedExperts||fixed||hot!=32||!decodeRouteMode.empty()||diagnosticForcedExpertRouting||cache.slots.size()!=32||cache.queue.size()!=32)throw std::runtime_error("Invalid frozen expert pool diagnostic");
  std::vector<int>retained;for(int e:r.ids)if(cache.slots.count(e))retained.push_back(e);
  for(int e:cache.queue){if(retained.size()==10)break;if(std::find(retained.begin(),retained.end(),e)==retained.end())retained.push_back(e);}
  if(retained.size()!=10)throw std::runtime_error("Incomplete frozen expert pool");
  r.ids=std::move(retained);
 }
 traceDecodeIDs(r.ids,"admission",i,pos);
 auto&c=caches[i];for(int e:r.ids)if(!(slab?c.slots.count(e):c.data.count(e))){r.cold.push_back(e);if(mappedExperts){r.directReads.push_back(w.io.submit([this,i,e]{return readMappedExpert(i,e);}));continue;}if(directSlabReads)continue;if(directReads)r.directReads.push_back(w.io.submit([this,i,e]{return std::make_pair(w.readPacked(expertName(i,false),uint64_t(e)*expertUpBytes,expertUpBytes),w.readPacked(expertName(i,true),uint64_t(e)*expertDownBytes,expertDownBytes));}));else if(getenv("BENCH_SPLIT_READS")&&atoi(getenv("BENCH_SPLIT_READS")))r.splitReads.emplace_back(w.io.submit([this,i,e]{return w.read(expertName(i,false),uint64_t(e)*expertUpBytes,expertUpBytes);}),w.io.submit([this,i,e]{return w.read(expertName(i,true),uint64_t(e)*expertDownBytes,expertDownBytes);}));else r.reads.push_back(w.io.submit([this,i,e]{return readExpert(i,e);}));}
 if(diagnosticExpertOracleValidate)diagnosticExpertOracleValidate(i,r.ids,r.cold);
 if(directSlabReads){
  // Each token is completed before the next step begins. This layer's previous
  // expert dispatch is therefore finished; this step cannot use its slabs until
  // the returned futures have been joined in moe(). Do not pipeline step calls.
  for(auto it=c.queue.rbegin();int(c.queue.size()+r.cold.size())>hot;){int e=*it;if(std::find(r.ids.begin(),r.ids.end(),e)!=r.ids.end()){++it;continue;}auto f=std::next(it).base();c.freeSlots.push_back(c.slots.at(e));c.slots.erase(e);it=std::make_reverse_iterator(c.queue.erase(f));}
  auto up=c.gpuUp->data<uint8_t>(),down=c.gpuDown->data<uint8_t>();
  for(int e:r.cold){int slot=c.freeSlots.back();c.freeSlots.pop_back();c.slots[e]=slot;if(diagnosticExpertOracleClaim){r.slabReads.push_back(diagnosticExpertOracleClaim(i,e,slot));}else if(nativeSlabPairRead){
   if(getenv("Q3_SPLIT_SLAB_READS"))throw std::runtime_error("Native IO and split pread are separate transports");
   r.slabReads.push_back(w.io.submit([this,i,e,slot]{nativeSlabPairRead(i,e,slot);}));
  }else if(getenv("Q3_SPLIT_SLAB_READS")){
   r.slabReads.push_back(w.io.submit([this,i,e,slot,up]{w.readInto(expertName(i,false),uint64_t(e)*expertUpBytes,expertUpBytes,up+uint64_t(slot)*expertUpBytes);}));
   r.slabDownReads.push_back(w.io.submit([this,i,e,slot,down]{w.readInto(expertName(i,true),uint64_t(e)*expertDownBytes,expertDownBytes,down+uint64_t(slot)*expertDownBytes);}));
  }else{r.slabReads.push_back(w.io.submit([this,i,e,slot,up,down]{w.readInto(expertName(i,false),uint64_t(e)*expertUpBytes,expertUpBytes,up+uint64_t(slot)*expertUpBytes);w.readInto(expertName(i,true),uint64_t(e)*expertDownBytes,expertDownBytes,down+uint64_t(slot)*expertDownBytes);}));}}
 }
 if(decodeRouteMode=="oracle_pack"||decodeRouteMode=="predict_pack"){
  if(directSlabReads||directReads||!slab)throw std::runtime_error("Packing diagnostic requires ordinary slabs");
  auto start=std::chrono::steady_clock::now();for(size_t j=0;j<r.cold.size();j++)r.stagedCold.push_back(r.splitReads.empty()?r.reads[j].get():std::make_pair(r.splitReads[j].first.get(),r.splitReads[j].second.get()));
  auto ids=decodeRouteMode=="oracle_pack"?decodeOracle.at({pos,i}):r.ids;
  auto upBuffer=mx::allocator::malloc(10*expertUpBytes),downBuffer=mx::allocator::malloc(10*expertDownBytes);if(!upBuffer.ptr()||!downBuffer.ptr())throw std::bad_alloc();A upArray(upBuffer,{10*expertUpBytes},mx::uint8),downArray(downBuffer,{10*expertDownBytes},mx::uint8);auto up=static_cast<uint8_t*>(upBuffer.raw_ptr()),down=static_cast<uint8_t*>(downBuffer.raw_ptr());
  for(int j=0;j<10;j++){
   int e=ids[j];auto found=c.slots.find(e);if(found!=c.slots.end()){memcpy(up+size_t(j)*expertUpBytes,c.gpuUp->data<uint8_t>()+size_t(found->second)*expertUpBytes,expertUpBytes);memcpy(down+size_t(j)*expertDownBytes,c.gpuDown->data<uint8_t>()+size_t(found->second)*expertDownBytes,expertDownBytes);}
   else{auto it=std::find(r.cold.begin(),r.cold.end(),e);if(it==r.cold.end())throw std::runtime_error("Predicted expert unavailable");auto&b=r.stagedCold.at(it-r.cold.begin());memcpy(up+size_t(j)*expertUpBytes,b.first.data(),expertUpBytes);memcpy(down+size_t(j)*expertDownBytes,b.second.data(),expertDownBytes);}
  }
  r.preparedUp=upArray;r.preparedDown=downArray;r.preparedIDs=ids;r.prepareSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
 }

 return r;
}
std::future<Route> Model::begin(int i,const A&logits){
 markDecode("routing_admission_logits_"+std::to_string(i),{logits});
 trace(logits,pos,"admission_"+std::to_string(i));
 std::vector<uint8_t>mask(512);for(int e:caches[i].queue)mask[e]=1;
 auto r=kb.call("swe_admission_top10",{fp(logits),A(mask.data(),{512},mx::uint8),A({bias},mx::float32)},{{10},{10}},{mx::int32,mx::float32},{32,1,1},{32,1,1});
 mx::async_eval(r);auto queued=std::chrono::steady_clock::now();return coordinator.submit([this,i,ids=r[0],raw=r[1],queued]{double delay=std::chrono::duration<double>(std::chrono::steady_clock::now()-queued).count();auto result=routeCPU(i,ids,raw);result.queueSeconds=delay;return result;});
}
A Model::moe(const A&x,int i,Route r){
 const bool overlapDown=getenv("MAC_OVERLAP_DOWN_READS");
 if(overlapDown&&(!q3Experts||!directSlabReads||!getenv("Q3_SPLIT_SLAB_READS")||!pendingDecodeDownReads.empty()))throw std::runtime_error("Invalid overlapped down-read configuration");
 const int overlapWork=getenv("MAC_OVERLAP_MOE_WORK")?atoi(getenv("MAC_OVERLAP_MOE_WORK")):0;
 if(overlapWork&&(overlapWork<1||overlapWork>3||!q3Experts||!directSlabReads||fixed||!skipping||mappedExperts||!decodeRouteMode.empty()||!decodeLocalRouterMode.empty()||diagnosticForcedExpertRouting||macPreparedShared||macPreparedRouter))throw std::runtime_error("Invalid overlapped MoE work configuration");
 // Slot assignments are final once routeCPU returns, although cold bytes can
 // still be in flight. Routing and the shared expert do not read those bytes.
 auto&cache=caches[i];
 if(overlapWork&&(!decodeReuseIDs||!r.cold.empty())){std::vector<int>keys(hot);for(auto&[e,slot]:cache.slots)keys[slot]=e;cache.gpuIDs=A(keys.data(),{hot},mx::int32);}
 V ahead;
 if(overlapWork&1){macPreparedShared=macSharedExpert(x,i);ahead.insert(ahead.end(),macPreparedShared->begin(),macPreparedShared->end());}
 if(overlapWork&2){auto logits=lin(x,P+"layers."+std::to_string(i)+".mlp.gate");auto route=kb.call(decodeTightRouter?"early_tight_local_top10":"swe_local_top10",{logits,*cache.gpuIDs},{{10},{10}},{mx::int32,mx::float32},{32,1,1},{32,1,1},{{"C",hot}});macPreparedRouter=V{logits,route[0],route[1]};ahead.insert(ahead.end(),route.begin(),route.end());}
 if(!ahead.empty())mx::async_eval(ahead);

 auto&c=caches[i];for(auto it=c.queue.rbegin();!directSlabReads&&int(c.queue.size()+r.cold.size())>hot;){int e=*it;if(std::find(r.ids.begin(),r.ids.end(),e)!=r.ids.end()){++it;continue;}auto f=std::next(it).base();if(slab){c.freeSlots.push_back(c.slots.at(e));c.slots.erase(e);}c.data.erase(e);it=std::make_reverse_iterator(c.queue.erase(f));}
 auto start=std::chrono::steady_clock::now();for(size_t j=0;j<r.cold.size();j++){if(directSlabReads){r.slabReads[j].get();if(!overlapDown&&!r.slabDownReads.empty())r.slabDownReads[j].get();}else if(directReads||mappedExperts){auto [u,d]=r.directReads[j].get();c.data.emplace(r.cold[j],Expert(u,d));if(mappedExperts){if(c.freeSlots.empty())throw std::runtime_error("No free mapped slot");int slot=c.freeSlots.back();c.freeSlots.pop_back();c.slots[r.cold[j]]=slot;}}else{auto [u,d]=!r.stagedCold.empty()?std::move(r.stagedCold[j]):r.splitReads.empty()?r.reads[j].get():std::make_pair(r.splitReads[j].first.get(),r.splitReads[j].second.get());if(slab){int slot=c.freeSlots.back();c.freeSlots.pop_back();c.slots[r.cold[j]]=slot;memcpy(c.gpuUp->data<uint8_t>()+uint64_t(slot)*expertUpBytes,u.data(),expertUpBytes);memcpy(c.gpuDown->data<uint8_t>()+uint64_t(slot)*expertDownBytes,d.data(),expertDownBytes);}else c.data.emplace(r.cold[j],Expert(w.packed(u),w.packed(d)));}c.queue.push_back(r.cold[j]);}readWait+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();c.misses+=r.cold.size();
 if(!fixed)for(auto it=r.ids.rbegin();it!=r.ids.rend();++it){auto p=std::find(c.queue.begin(),c.queue.end(),*it);c.queue.erase(p);c.queue.push_front(*it);}
 if(!overlapWork&&(!decodeReuseIDs||!r.cold.empty())){std::vector<int>keys(hot);for(auto&[e,slot]:c.slots)keys[slot]=e;c.gpuIDs=A(keys.data(),{hot},mx::int32);}
 if(getenv("SWE_ROUTE_TRACE")){J j={{"token",pos},{"layer",i},{"admitted",r.ids},{"resident_order",std::vector<int>(c.queue.begin(),c.queue.end())},{"cold",r.cold}};std::ofstream f(getenv("SWE_ROUTE_TRACE"),std::ios::app);f<<j.dump()<<"\n";}
 if(!decodeRouteMode.empty())decodeAdmission[i]=r.ids;
 decodePreparedUp=r.preparedUp;decodePreparedDown=r.preparedDown;decodePreparedIDs=r.preparedIDs;decodePrepareSeconds+=r.prepareSeconds;
 if(overlapDown)for(auto&f:r.slabDownReads)if(f.valid())pendingDecodeDownReads.push_back(std::move(f));
 markDecode("expert_wait_copy",{});
 auto result=localExperts(x,i);macPreparedShared.reset();macPreparedRouter.reset();decodePreparedUp.reset();decodePreparedDown.reset();decodePreparedIDs.clear();return result;
}
V Model::macSharedExpert(const A&x,int i){auto p=P+"layers."+std::to_string(i)+".mlp";auto sh=group(x,p+".shared_expert.");auto sharedActivation=diagnosticGPUExperts?bf(fp(sh[0])*mx::sigmoid(fp(sh[0]))):silu(sh[0]);auto sharedInput=(diagnosticFusedShared||q3Experts)?bf(fp(sh[0])*mx::sigmoid(fp(sh[0]))*fp(sh[1])):bf(sharedActivation*sh[1]);markDecode("shared_expert_primitives",{sh[0],sh[1],sharedInput});auto shared=lin(sharedInput,p+".shared_expert.down_proj");auto gate=lin(x,p+".shared_expert_gate");markDecode("shared_expert",{shared,gate});return {shared,gate};}
A Model::localExperts(const A&x,int i){auto&c=caches[i];auto p=P+"layers."+std::to_string(i)+".mlp";A localLogits(0.f);bool hotRouter=!decodeLocalRouterMode.empty();
 if(hotRouter&&(decodeRouteMode=="oracle"||decodeRouteMode=="oracle_pack"||decodeRouteMode=="early_commit"))throw std::runtime_error("Incompatible oracle and hot-only router");
 if(hotRouter){auto weight=w.get(p+".gate.weight");A selected(0.f);
  if(decodeLocalRouterMode=="gather")selected=mx::take(weight,*c.gpuIDs,0);
  else if(decodeLocalRouterMode=="cached"){
   if(weight.dtype()!=mx::bfloat16||weight.shape()!=mx::Shape({512,2560}))throw std::runtime_error("Unexpected router layout");
   if(!decodeRouterBanks[i]){auto buffer=mx::allocator::malloc(size_t(hot)*2560*2);if(!buffer.ptr())throw std::bad_alloc();decodeRouterBanks[i]=A(buffer,{hot,2560},mx::bfloat16);decodeRouterBankIDs[i].assign(hot,-1);}
   auto target=(uint8_t*)decodeRouterBanks[i]->data<void>();auto source=(const uint8_t*)weight.data<void>();for(auto[e,slot]:c.slots)if(decodeRouterBankIDs[i][slot]!=e){memcpy(target+size_t(slot)*5120,source+size_t(e)*5120,5120);decodeRouterBankIDs[i][slot]=e;}selected=*decodeRouterBanks[i];
  }else throw std::runtime_error("Invalid local router mode");
  localLogits=bf(mx::matmul(x,mx::transpose(selected)));
 }else localLogits=macPreparedRouter?(*macPreparedRouter)[0]:lin(x,p+".gate");V routed;
 if(macPreparedRouter)routed={(*macPreparedRouter)[1],(*macPreparedRouter)[2]};
 else if(diagnosticForcedExpertRouting)routed=*diagnosticForcedExpertRouting;
 else if((decodeRouteMode=="oracle"||decodeRouteMode=="oracle_pack")||(decodeRouteMode=="early_commit"&&i>0)){
  auto ids=(decodeRouteMode=="oracle"||decodeRouteMode=="oracle_pack")?decodeOracle.at({pos,i}):decodeAdmission.at(i);std::vector<int>slots;for(int e:ids)slots.push_back(c.slots.at(e));
  auto idArray=A(ids.data(),{10},mx::int32),slotArray=A(slots.data(),{10},mx::int32);
  auto weights=kb.call("cause_forced_local",{localLogits,idArray,slotArray},{{10},{10}},{mx::int32,mx::float32},{32,1,1},{32,1,1});
  // Expert dispatch depends on the known slots, not on the late router kernel.
  routed={slotArray,weights[1]};
 }else routed=kb.call(hotRouter?"early_hot_local_top10":decodeTightRouter?"early_tight_local_top10":"swe_local_top10",{localLogits,*c.gpuIDs},{{10},{10}},{mx::int32,mx::float32},{32,1,1},{32,1,1},{{"C",hot}});
 if(decodeRouteMode=="sparse_replay"){auto ids=decodeOracle.at({pos,i});std::vector<int>slots;for(int e:ids)slots.push_back(c.slots.at(e));routed=kb.call("input_sparse_forced_local",{localLogits,A(ids.data(),{10},mx::int32),A(slots.data(),{10},mx::int32),routed[0]},{{10},{10}},{mx::int32,mx::float32},{32,1,1},{32,1,1});}
 if(decodeRouteMode=="capture"){
  mx::eval(routed);mx::eval(*c.gpuIDs);std::vector<int>ids;auto slots=routed[0].data<int>(),keys=c.gpuIDs->data<int>();for(int j=0;j<10;j++)ids.push_back(keys[slots[j]]);decodeOracle[{pos,i}]=ids;
  std::vector<int>early=decodeAdmission.at(i),raw;
  if(decodeEarlyLocal[i]){auto logits=fp(*decodeEarlyLocal[i]);mx::eval(logits);raw.assign(c.queue.begin(),c.queue.end());auto a=logits.data<float>();std::partial_sort(raw.begin(),raw.begin()+10,raw.end(),[&](int u,int v){return a[u]==a[v]?u<v:a[u]>a[v];});raw.resize(10);}
  int hit=0,rawHit=0;for(int e:ids){hit+=std::find(early.begin(),early.end(),e)!=early.end();rawHit+=std::find(raw.begin(),raw.end(),e)!=raw.end();}
  decodeRouteRecords.push_back(J{{"position",pos},{"layer",i},{"final",ids},{"admission",early},{"early_local",raw},{"admission_hits",hit},{"early_local_hits",rawHit}});
 }

 if(decodePreparedUp){std::vector<int>mapping(hot);std::iota(mapping.begin(),mapping.end(),0);for(int j=0;j<int(decodePreparedIDs.size());j++)mapping[c.slots.at(decodePreparedIDs[j])]=hot+j;
  if(decodeRouteMode=="oracle_pack")routed[0]=mx::arange(hot,hot+10,mx::int32);
  else routed[0]=kb.call("early_map_slots",{routed[0],A(mapping.data(),{hot},mx::int32)},{{10}},{mx::int32},{32,1,1},{32,1,1})[0];
 }
 markDecode("local_router_logits",{localLogits,*c.gpuIDs});
 markDecode("local_router",routed);
 if(getenv("MILLIE_TRACE_DECODE")&&pos>=8192){mx::eval(routed);mx::eval(*c.gpuIDs);std::vector<int>physical;for(int j=0;j<10;j++)physical.push_back(c.gpuIDs->data<int>()[routed[0].data<int>()[j]]);if(traceDecodeIDs(physical,"local",i,pos)){std::vector<int>slots;for(int e:physical)slots.push_back(c.slots.at(e));routed=kb.call("cause_forced_local",{localLogits,A(physical.data(),{10},mx::int32),A(slots.data(),{10},mx::int32)},{{10},{10}},{mx::int32,mx::float32},{32,1,1},{32,1,1});}}
 if(getenv("SWE_ROUTE_TRACE")){mx::eval(routed);auto slots=routed[0].data<int>(),keys=c.gpuIDs->data<int>();std::vector<int>ids;for(int j=0;j<10;j++)ids.push_back(keys[slots[j]]);J j={{"token",pos},{"layer",i},{"local_ids",ids}};std::ofstream f(getenv("SWE_ROUTE_TRACE"),std::ios::app);f<<j.dump()<<"\n";}
 auto project=[&](const A&w,const A&input,int rows,int cols,int stride,bool split){int lanes=getenv(split?"BENCH_TERN_DOWN_L":"BENCH_TERN_UP_L")?atoi(getenv(split?"BENCH_TERN_DOWN_L":"BENCH_TERN_UP_L")):4;int group=getenv(split?"BENCH_TERN_DOWN_GROUP":"BENCH_TERN_UP_GROUP")?atoi(getenv(split?"BENCH_TERN_DOWN_GROUP":"BENCH_TERN_UP_GROUP")):kb.terngroup;if(lanes!=4&&lanes!=8&&lanes!=16&&lanes!=32)throw std::runtime_error("Invalid ternary lane count");if(q3Experts)return kb.call("expert_q3_decode",{w,routed[0],input},{{10,rows}},{mx::float32},{rows*32,10,1},{group,1,1},{{"M",rows},{"K",cols},{"STRIDE",stride},{"SPLIT",split}})[0];if(decodePreparedUp)return kb.call("mtp_dual_tern",{w,split?*decodePreparedDown:*decodePreparedUp,routed[0],input},{{10,rows}},{mx::float32},{rows*32,10,1},{group,1,1},{{"M",rows},{"K",cols},{"L",lanes},{"STRIDE",stride},{"SPLIT",split},{"C",hot}})[0];return kb.call(kb.ternKernel(true),{w,routed[0],input},{{10,rows}},{mx::float32},{rows*32,10,1},{group,1,1},{{"M",rows},{"K",cols},{"L",lanes},{"STRIDE",stride},{"SPLIT",split}})[0];};
 auto gu=mappedExperts?projectMappedExperts(i,routed[0],mx::astype(x,mx::float16),1280,2560,false):project(*c.gpuUp,mx::astype(x,mx::float16),1280,2560,expertUpBytes,false);markDecode("expert_up",{gu});auto act=((diagnosticGPUExperts||q3Experts)?gpuExpertActFn:actFn)({gu})[0];markDecode("expert_activation",{act});if(!pendingDecodeDownReads.empty()){mx::async_eval(act);auto wait=std::chrono::steady_clock::now();for(auto&read:pendingDecodeDownReads)read.get();pendingDecodeDownReads.clear();readWait+=std::chrono::duration<double>(std::chrono::steady_clock::now()-wait).count();}auto out=mappedExperts?projectMappedExperts(i,routed[0],act,2560,640,true):project(*c.gpuDown,act,2560,640,expertDownBytes,true);markDecode("expert_down",{out});auto sharedValues=macPreparedShared?*macPreparedShared:macSharedExpert(x,i);auto shared=sharedValues[0],gate=sharedValues[1];auto result=((diagnosticGPUExperts||q3Experts)?gpuExpertReduceFn:reduceFn)({out,routed[1],shared,gate})[0];markDecode("expert_combine",{result});return result;
}
A Model::ple(const A&x){
 markDecode("ple_input",{x});
 auto p=P+"layers.1.ple";int t[3]={history.back(),248044,248044};for(int j=1;j<=2;j++){int idx=int(history.size())-1-j;if(idx>=0&&std::find(history.begin()+idx,history.end()-1,248044)==history.end()-1)t[j]=history[idx];}
 std::vector<uint64_t>ids;for(int order:{2,3}){uint64_t z=uint64_t(t[0])*mult[0];for(int j=1;j<order;j++)z^=uint64_t(t[j])*mult[j];for(int h=(order-2)*8;h<(order-1)*8;h++)ids.push_back(z%vsizes[h]+offsets[h]);}
 markDecode("ple_ngram_ids",{A(ids.data(),{int(ids.size())},mx::uint64)});
 V rows;std::vector<std::pair<std::string,uint64_t>>sources;std::vector<std::future<std::vector<uint8_t>>>reads;for(auto id:ids){auto it=std::upper_bound(shards.begin(),shards.end(),std::make_pair(id,std::string(1,char(127))));if(it==shards.begin())throw std::runtime_error("PLE shard");--it;auto name=it->second;uint64_t row=id-it->first;if(!parallelPle)rows.push_back(w.row(name,row));else{sources.push_back({name,row});reads.push_back(w.io.submit([this,name,row]{auto d=w.layouts.at(name);uint64_t cols=d["logical_shape"][1],sw=d["super_weights"],sb=d["super_bytes"],flat=row*cols,first=flat/sw,last=(flat+cols+sw-1)/sw;return w.read(name,first*sb,(last-first)*sb);}));}}if(parallelPle)for(size_t j=0;j<sources.size();j++){auto b=reads[j].get();rows.push_back(w.row(sources[j].first,sources[j].second,&b));}auto emb=mx::concatenate(rows);
 if(getenv("Q3_GPU_PLE_COMPILED")){
  auto mixed=compiledPLEMix(x,lin(emb,p+".key_proj"),lin(emb,p+".value_proj"));auto gv=mixed[0],cv=mixed[1];auto&st=states[1];auto past=st.count("ple")?st.at("ple"):mx::zeros({9,10240},mx::bfloat16);auto seq=mx::concatenate({past,mx::reshape(cv,{1,10240})},0);st.insert_or_assign("ple",cut(seq,1,10));auto sub=mx::take(seq,A({0,3,6,9},mx::int32),0);auto conv=bf(mx::sum(fp(mx::transpose(sub))*fp(mx::reshape(w.get(p+".conv1d.weight"),{10240,4})),-1));auto activated=bf(fp(conv)*mx::sigmoid(fp(conv)));return bf(fp(x)+(fp(gv)+fp(activated)));
 }
 auto key=mx::reshape(norm(lin(emb,p+".key_proj"),p+".norm_key",2560),{4,2560});auto query=mx::reshape(norm(x,p+".norm_query",2560),{4,2560});auto val=lin(emb,p+".value_proj");markDecode("ple_projected",{emb,key,query,val});auto gate=diagnosticGPUPLE>=2?bf(fp(bf(mx::sum(fp(key*query),-1,true)))/A(float(std::sqrt(2560.)))):bf(mx::sum(fp(key*query),-1,true)/A(float(std::sqrt(2560.))));markDecode("ple_dot_gate",{gate});gate=bf(mx::sqrt(mx::maximum(mx::abs(gate),A(1e-6f,mx::bfloat16)))*mx::sign(gate));markDecode("ple_transformed_gate",{gate});auto gateProb=diagnosticGPUPLE>=2?bf(mx::sigmoid(fp(gate))):mx::sigmoid(gate);auto gv=bf(mx::reshape(gateProb*val,{-1}));auto cv=norm(gv,p+".norm_conv",2560);auto&st=states[1];auto past=st.count("ple")?st.at("ple"):mx::zeros({9,10240},mx::bfloat16);markDecode("ple_gated_value_normconv_history_before",{gv,cv,past});auto seq=mx::concatenate({past,mx::reshape(cv,{1,10240})},0);st.insert_or_assign("ple",cut(seq,1,10));markDecode("ple_history_after",{st.at("ple")});auto sub=mx::take(seq,A({0,3,6,9},mx::int32),0);auto convWeights=mx::reshape(w.get(p+".conv1d.weight"),{10240,4});auto conv=diagnosticGPUPLE>=2?bf(mx::sum(fp(mx::transpose(sub))*fp(convWeights),-1)):bf(mx::sum(mx::transpose(sub)*convWeights,-1));auto activated=diagnosticGPUPLE>=2?bf(fp(conv)*mx::sigmoid(fp(conv))):silu(conv);auto result=diagnosticGPUPLE>=1?bf(x+bf(gv+activated)):bf(x+gv+activated);markDecode("ple_conv_and_output",{conv,activated,result});return result;
}
A Model::attention(const A&x,int i){auto&st=states[i];auto base=P+"layers."+std::to_string(i)+".";
 if(i%4!=3){auto p=base+"linear_attn";auto g=group(x,p+".");markDecode("recurrent_input_projections",g);g.push_back(w.get(p+".conv1d.weight"));g.push_back(w.get(p+".norm.weight"));g.push_back(w.get(p+".A_log"));g.push_back(w.get(p+".dt_bias"));g.push_back(st.count("conv")?st.at("conv"):mx::zeros({3,10240},mx::bfloat16));g.push_back(st.count("recurrent")?st.at("recurrent"):mx::zeros({1,48,128,128},mx::float32));if(trackAgentRecurrence)g.push_back(st.count("agent_transition")?st.at("agent_transition"):mx::broadcast_to(mx::eye(128,mx::float32),{1,48,128,128}));if(diagnosticDeltaCapture&&trackAgentRecurrence)throw std::runtime_error("GDN stage capture incompatible with agent recurrence");if(diagnosticGDNDecayTables){if(trackAgentRecurrence)throw std::runtime_error("Compact decay diagnostic cannot change agent recurrence tracking");g.push_back(diagnosticTableDecay(g[2],diagnosticGDNDecayTables->first,diagnosticGDNDecayTables->second,i));}if(nativeGDNCore&&diagnosticGDNSourceDecay)throw std::runtime_error("Native GDN core diagnostic incompatible with agent transitions or legacy source decay");if(diagnosticGDNCoreHybrid&&(!nativeGDNCore||diagnosticGDNDecayTables||trackAgentRecurrence))throw std::runtime_error("Hybrid GDN diagnostic requires plain native-core diagnostic only");auto r=(diagnosticGDNCoreHybrid==1?(diagnosticDeltaCapture?deltaNativeReadoutOnlyTraceFn:deltaNativeReadoutOnlyFn):diagnosticGDNCoreHybrid==2?(diagnosticDeltaCapture?deltaNativeStateOnlyTraceFn:deltaNativeStateOnlyFn):nativeGDNCore?(diagnosticGDNDecayTables?(diagnosticDeltaCapture?deltaNativeCoreTableTraceFn:deltaNativeCoreTableFn):(diagnosticDeltaCapture?deltaNativeCoreTraceFn:deltaNativeCoreFn)):diagnosticGDNDecayTables?(diagnosticDeltaCapture?deltaTableDecayTraceFn:deltaTableDecayFn):diagnosticGDNSourceDecay?(diagnosticDeltaCapture?deltaSourceDecayTraceFn:deltaSourceDecayFn):(diagnosticDeltaCapture?deltaTraceFn:deltaFn))(g);if(trackAgentRecurrence){st.insert_or_assign("agent_transition",r[3]);if(agentRecurrenceTrace)agentRecurrenceTrace(i,V{r[4],r[5],r[6],r[7]});}markDecode("recurrent_update",r);st.insert_or_assign("conv",r[1]);st.insert_or_assign("recurrent",r[2]);auto out=lin(r[0],p+".out_proj");markDecode("recurrent_output_projection",{out});return out;}
 auto p=base+"self_attn";
 bool profile=getenv("BENCH_PROFILE_ATTENTION")&&atoi(getenv("BENCH_PROFILE_ATTENTION"));
 J timing={{"position",pos},{"layer",i}};
 using Clock=std::chrono::steady_clock;auto began=Clock::now();
 if(profile)mx::eval(x);
 auto tick=Clock::now();
 auto measure=[&](const char*name,const V&arrays){if(profile){mx::eval(arrays);auto now=Clock::now();timing[name]=std::chrono::duration<double,std::milli>(now-tick).count();tick=now;}};
 auto qg=mx::split(mx::reshape(lin(x,p+".q_proj"),{24,512}),2,-1);
 auto normalizedQuery=norm(qg[0],p+".q_norm");auto q=rope(normalizedQuery);
 auto canonicalKey=norm(mx::reshape(lin(x,p+".k_proj"),{2,256}),p+".k_norm");auto k=rope(canonicalKey);
 auto v=mx::reshape(lin(x,p+".v_proj"),{2,256});
 measure("projections_ms",{q,qg[1],k,v});
 auto query=kvRotate(q,256);markDecode("sparse_query_stages",{x,qg[0],normalizedQuery,q,query});
 
 auto keys=mx::reshape(kvPack(kvRotate(k,256)),{2,1,272});
 auto values=mx::reshape(kvPack(kvRotate(v,64)),{2,1,272});
 measure("pack_rotate_ms",{query,keys,values});
 auto projection=lin(x,p+".indexer.index_qk_proj");if(agentCanonicalSink)agentCanonicalSink(i,pos,mx::reshape(canonicalKey,{1,2,256}),mx::transpose(values,{1,0,2}),mx::reshape(cut(projection,512,640),{1,128}));
 if(kvAttention){auto attended=kvAttention(i,query,keys,values,projection);markDecode("sparse_attention_primitives",{query,attended,qg[1]});auto y=kvOutput(attended);return lin(mx::reshape(gateAttention(y,qg[1]),{-1}),p+".o_proj");}

 appendKV(st,keys,values,pos);
 if(profile){V arrays;for(auto&[name,a]:st)if(name[0]=='k'||name[0]=='v')arrays.push_back(a);measure("cache_append_ms",arrays);}
 auto index=p+".indexer";
 measure("index_projection_ms",{projection});
 auto chosen=qsaUpdate(projection,w.get(index+".q_layernorm.weight"),w.get(index+".k_layernorm.weight"),st,pos,profile?&timing:nullptr,&kb,&ropePositions);
 if(profile){V arrays;for(auto&[name,a]:st)if(name.find("index_")==0)arrays.push_back(a);if(chosen)arrays.push_back(*chosen);measure("index_total_ms",arrays);}
 A attended(0);
 if(pagedKV()||(getenv("SWE_INDEXED_KV")&&atoi(getenv("SWE_INDEXED_KV")))){
  attended=indexedKVAttention(kb,query,st,pos+1,pos,chosen,false);
 }else {
  keys=st.at("k");values=st.at("v");
  auto ak=chosen?mx::take(keys,*chosen,1):keys;
  auto av=chosen?mx::take(values,*chosen,1):values;
  measure("gather_ms",{ak,av});
  attended=kvAttend(query,ak,av);
 }
 measure("attention_ms",{attended});
 auto y=kvOutput(attended);
 auto out=lin(mx::reshape(gateAttention(y,qg[1]),{-1}),p+".o_proj");
 measure("output_ms",{out});
 if(profile){timing["total_including_input_wait_ms"]=std::chrono::duration<double,std::milli>(Clock::now()-began).count();std::cerr<<"attention-profile "<<timing<<"\n";}
 return out;
}
A Model::step(int token,bool logits){
 using Tick=std::chrono::steady_clock;auto began=Tick::now();double routingWait=0,pleTime=0,moeTime=0,recoveryTime=0;J routeEvents=J::array();double previousReadWait=readWait;auto elapsed=[](Tick::time_point t){return std::chrono::duration<double>(Tick::now()-t).count();};
 if(pos>=MaxContext)throw std::runtime_error("Context limit 1048576");history.push_back(token);auto x=mx::tile(inputEmbedding(token,pos),{4});std::future<Route>pending;trace(x,pos,"embedding");markDecode("embedding",{x});
 for(int i=0;i<48;i++){if(diagnosticExpertOracleSchedule)diagnosticExpertOracleSchedule(i);auto recoverStart=Tick::now();releaseCacheOnPressure();recoveryTime+=elapsed(recoverStart);if(cancel&&cancel->load())throw std::runtime_error("Cancelled");if(i==1){auto t=Tick::now();x=ple(x);pleTime+=elapsed(t);trace(x,pos,"ple");markDecode("ple",{x});}if(kvEarly&&i%4==2)kvEarly(i+1,x);markDecode("layer_residual_before_attention_"+std::to_string(i),{x});auto p=P+"layers."+std::to_string(i)+".";auto h=hc(x,p+"attn_hyper_connection");trace(h[0],pos,"attn_in_"+std::to_string(i));markDecode("attention_mixer",h);auto a=attention(h[0],i);trace(a,pos,"attn_out_"+std::to_string(i));markDecode(i%4==3?"sparse_attention_all":"attention_tail",{a});x=combineResidual(x,a,h[1]);markDecode("layer_residual_after_attention_"+std::to_string(i),{x});std::future<Route>next;
  if(skipping&&i<47){auto dest=P+"layers."+std::to_string(i+1)+".";auto early=hc(x,dest+"mlp_hyper_connection",false)[0];markDecode("early_mixer",{early});auto earlyBase=lin(early,dest+"mlp.gate");if(decodeRouteMode=="capture")decodeEarlyLocal[i+1]=earlyBase;auto admission=fp(earlyBase)+mx::matmul(mx::matmul(fp(early),mx::transpose(w.get(dest+"mlp.skip_router_lora_A.weight"))),mx::transpose(w.get(dest+"mlp.skip_router_lora_B.weight")));markDecode("early_router",{admission});next=begin(i+1,admission);}
  h=hc(x,p+"mlp_hyper_connection");markDecode("expert_mixer",h);if(!coalesceEval)mx::async_eval({h[0]});auto routeStart=Tick::now();auto route=!skipping?Route{}:(skipping&&i>0)?pending.get():normal(i,lin(h[0],p+"mlp.gate"));double routeWall=elapsed(routeStart);markDecode("admission_wait",{});routingWait+=routeWall;if(profileDecode&&routeWall>.005)routeEvents.push_back(J{{"layer",i},{"wait",routeWall},{"queue",route.queueSeconds},{"gpu_eval",route.evalSeconds}});trace(h[0],pos,"moe_in_"+std::to_string(i));auto moeStart=Tick::now();auto y=skipping?moe(h[0],i,std::move(route)):localExperts(h[0],i);moeTime+=elapsed(moeStart);trace(y,pos,"moe_out_"+std::to_string(i));x=combineResidual(x,y,h[1]);markDecode("layer_residual_after_moe_"+std::to_string(i),{x});trace(x,pos,"residual_"+std::to_string(i));if (!coalesceEval) {
   V evals{x};
   for (auto &[_, value] : states[i]) evals.push_back(value);
   mx::async_eval(evals);
  }pending=std::move(next);
 }pos++;if(!logits){if(coalesceEval){V outputs{x};for(auto&st:states)for(auto&[_,v]:st)outputs.push_back(v);mx::eval(outputs);}else mx::eval(x);return A(0.f);}auto y=hc(x,P+"hyper_connection_mixer",false)[0];markDecode("output_mixer",{y});auto out=fp(cut(lin(y,"lm_head"),0,248320));markDecode("output_head",{out});auto finalStart=Tick::now();if(coalesceEval){V outputs{out};for(auto&st:states)for(auto&[_,v]:st)outputs.push_back(v);mx::eval(outputs);}else mx::eval(out);if(profileDecode)stepProfile.push_back(J{{"route_events",routeEvents},{"position",pos-1},{"wall",elapsed(began)},{"routing_wait",routingWait},{"ple",pleTime},{"moe_host_and_wait",moeTime},{"expert_wait_pack",readWait-previousReadWait},{"cache_recovery",recoveryTime},{"final_eval",elapsed(finalStart)}});return out;
}
}
