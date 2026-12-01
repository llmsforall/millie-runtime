#include "NativeModel.hpp"
#ifdef MILLIE_MAC_CHAT
#include "../ios/engine/QSA.hpp"
#else
#include "QSA.hpp"
#endif
#include "KVCache.hpp"
#include "PrefillNumerics.hpp"
#include "PrefillTrace.hpp"
#include <numeric>
#include <cmath>
#include <set>
#include <iostream>

namespace nm {
static bool prefillTensor(){
 if(const char* option=getenv("SWE_PREFILL_TENSOR"))return atoi(option)!=0;
 static bool supported=[] {const auto& info=mx::device_info(mx::Device::gpu);auto it=info.find("device_name");if(it==info.end()||!std::holds_alternative<std::string>(it->second))return false;return std::get<std::string>(it->second).rfind("Apple M5",0)==0;}();
 return supported;
}
static A row(const A&x,int t){return mx::squeeze(cut(x,t,t+1),0);}

A Model::batchPacked(const A&packed,const A&x,int rows,int cols){
 int n=x.shape(0);
 if(layerMajorActive&&anePackedDense)return anePackedDense(x,packed,rows,cols);
 if(getenv("VERIFY_SMALL_Q4")&&n>=2&&n<=5&&rows>4){int lanes=cols<=320?4:(rows<=320||rows>100000)?8:16;
 if(getenv("VERIFY_LANES"))lanes=atoi(getenv("VERIFY_LANES"));
 if(getenv("VERIFY_HEAD_LANES")&&rows>100000)lanes=atoi(getenv("VERIFY_HEAD_LANES"));
 return bf(kb.call("verify_q4_small",{packed,x},{{n,rows}},{mx::float32},{rows*lanes,1,1},{128,1,1},{{"M",rows},{"K",cols},{"N",n},{"L",lanes}})[0]);}
 bool dense=(n>=16||bool(aneDense))&&!(getenv("SWE_PREFILL_EXACT")&&atoi(getenv("SWE_PREFILL_EXACT")));
 if(dense&&(rows>4||aneDense)){
  // Expand just this projection, use the matrix engine, then release it.
  // Expanded matrices are never retained in the model's weight cache.
  bool retain=layerMajorActive&&getenv("LAYER_DENSE_CACHE")&&!packed.is_tracer();
  A matrix(0.f);auto found=layerDenseWeights.find(packed.id());
  if(retain&&found!=layerDenseWeights.end()){matrix=found->second;denseReuseHits++;}
  else{matrix=kb.call("swe_prefill_unpack_q4",{packed},{{rows,cols}},{mx::bfloat16},
    {rows*cols/16,1,1},{256,1,1},{{"N",rows*cols}})[0];
    if(retain){mx::eval(matrix);layerDenseWeights.emplace(packed.id(),matrix);denseReuseMisses++;uint64_t bytes=0;for(auto&entry:layerDenseWeights)bytes+=entry.second.nbytes();densePeakBytes=std::max(densePeakBytes,bytes);}}

  auto out=aneDense?aneDense(x,matrix):bf(mx::matmul(x,mx::transpose(matrix)));if(getenv("SWE_PREFILL_SYNC_PROJECTIONS"))mx::eval(out);return out;
 }
 return bf(kb.call("swe_prefill_q4",{packed,x},{{n,rows}},{mx::float32},
   {rows*32,n,1},{128,1,1},{{"M",rows},{"K",cols},{"SPLIT",true}})[0]);
}

A Model::batchLinear(const A&x,const std::string&name){
 auto full=name+".weight";auto d=w.layouts.at(full);auto weight=w.get(full);
 if(d["kind"]=="raw"){
  if(getenv("SWE_PREFILL_EXACT")&&atoi(getenv("SWE_PREFILL_EXACT"))){V out;for(int t=0;t<x.shape(0);t++)out.push_back(lin(row(x,t),name));return mx::stack(out);}
  return aneDense?aneDense(x,weight):bf(mx::matmul(x,mx::transpose(weight)));
 }
 return batchPacked(weight,x,d["logical_shape"][0],d["logical_shape"][1]);
}

V Model::batchGroup(const A&x,const std::string&prefix){
 auto&g=projections.at(prefix);auto name=prefix+(prefix.find("shared_expert")!=std::string::npos?"gate_proj":"in_proj_qkv")+".weight";
 auto out=batchPacked(g.first,x,std::accumulate(g.second.begin(),g.second.end(),0),w.layouts[name]["logical_shape"][1]);
 std::vector<int>ends;int sum=0;for(int j=0;j<int(g.second.size())-1;j++){sum+=g.second[j];ends.push_back(sum);}
 return mx::split(out,mx::Shape(ends.begin(),ends.end()),-1);
}

V Model::batchHC(const A&x,const std::string&p,bool inject){
 if(getenv("Q3_GPU_HC"))return gpuHC(x,p,inject);
 if(!getenv("SWE_PREFILL_UNCOMPILED")){
  if(!batchHCFn){
   auto mixed=[this](const V&v){int n=v[0].shape(0);auto y=mx::reshape(fp(v[0]),{n,4,2560});y=y*mx::rsqrt(mx::mean(y*y,-1,true)+A(1e-6f));auto normalized=bf(mx::reshape(y,{n,10240})*(fp(v[1])+A(1.f)));auto lo=batchPacked(v[2],normalized,320,10240);auto mix=bf(silu(lo/A(4.f,mx::bfloat16)));mix=bf(mx::sigmoid(batchPacked(v[3],mix,10240,320)));auto out=bf(mx::mean(mx::reshape(mix*normalized,{n,4,2560}),1));return V{normalized,out};};
   batchEarlyFn=mx::compile(std::function<V(const V&)>([mixed](const V&v){return V{mixed(v)[1]};}));
   batchHCFn=mx::compile(std::function<V(const V&)>([this,mixed](const V&v){auto r=mixed(v);auto injection=bf(A(2.f,mx::bfloat16)*mx::sigmoid(batchPacked(v[4],r[0],4,10240)/A(4.f,mx::bfloat16)));return V{r[1],injection};}));
  }
  V v{x,w.get(p+".hc_norm.weight"),w.get(p+".input_mix_weight_down.weight"),w.get(p+".input_mix_weight_up.weight")};if(inject){v.push_back(w.get(p+".block_inject_weight.weight"));return batchHCFn(v);}return batchEarlyFn(v);
 }
 int n=x.shape(0);auto normalized=norm(x,p+".hc_norm",2560);
 if(aneHC||aneHCConstant){
  auto expanded=[&](const std::string&name){auto full=p+"."+name+".weight";auto packed=w.get(full);auto layout=w.layouts.at(full);if(layout["kind"]=="raw")return packed;auto found=layerDenseWeights.find(packed.id());if(found!=layerDenseWeights.end())return found->second;int rows=layout["logical_shape"][0],cols=layout["logical_shape"][1];auto matrix=kb.call("swe_prefill_unpack_q4",{packed},{{rows,cols}},{mx::bfloat16},{rows*cols/16,1,1},{256,1,1},{{"N",rows*cols}})[0];mx::eval(matrix);layerDenseWeights.emplace(packed.id(),matrix);return matrix;};
  if(aneHCConstant){auto result=aneHCConstant(normalized,p,inject);static bool validated=false;if(getenv("BENCH_COREAI_HC_REAL_VALIDATE")&&!validated&&aneHC){auto reference=aneHC(normalized,expanded("input_mix_weight_down"),expanded("input_mix_weight_up"),inject?expanded("block_inject_weight"):A(0.f),inject);V values;for(auto&v:result)values.push_back(fp(v));for(auto&v:reference)values.push_back(fp(v));mx::eval(values);double error=0,scale=0,maximum=0;for(size_t j=0;j<result.size();j++){auto a=values[j].data<float>(),b=values[j+result.size()].data<float>();for(size_t k=0;k<values[j].size();k++){double d=double(a[k])-b[k];error+=d*d;scale+=double(b[k])*b[k];maximum=std::max(maximum,std::abs(d));}}double relative=std::sqrt(error/std::max(scale,1e-30));std::cerr<<"CONSTANT_HC_REFERENCE "<<J{{"prefix",p},{"relative_l2",relative},{"max_abs_error",maximum}}.dump()<<std::endl;if(!std::isfinite(relative)||relative>.02)throw std::runtime_error("Constant HC weight/output mismatch");validated=true;}return result;}
  return aneHC(normalized,expanded("input_mix_weight_down"),expanded("input_mix_weight_up"),inject?expanded("block_inject_weight"):A(0.f),inject);
 }

 auto lo=batchLinear(normalized,p+".input_mix_weight_down");auto mix=bf(silu(lo/A(4.f,mx::bfloat16)));mix=bf(mx::sigmoid(batchLinear(mix,p+".input_mix_weight_up")));
 auto out=bf(mx::mean(mx::reshape(mix*normalized,{n,4,2560}),1));if(!inject)return {out};
 auto injection=bf(A(2.f,mx::bfloat16)*mx::sigmoid(batchLinear(normalized,p+".block_inject_weight")/A(4.f,mx::bfloat16)));return {out,injection};
}

A Model::batchPle(const A&x,const std::vector<int>&tokens){
  int n=int(tokens.size());using Key=std::pair<std::string,uint64_t>;
  std::vector<std::vector<Key>> keys;std::map<Key,std::future<std::vector<uint8_t>>> reads;
  
  for(int token:tokens){history.push_back(token);int ts[3]={token,248044,248044};for(int j=1;j<=2;j++){int idx=int(history.size())-1-j;if(idx>=0&&std::find(history.begin()+idx,history.end()-1,248044)==history.end()-1)ts[j]=history[idx];}
   std::vector<Key> selected;
   for(int order:{2,3}){uint64_t z=uint64_t(ts[0])*mult[0];for(int j=1;j<order;j++)z^=uint64_t(ts[j])*mult[j];for(int h=(order-2)*8;h<(order-1)*8;h++){uint64_t id=z%vsizes[h]+offsets[h];auto it=std::upper_bound(shards.begin(),shards.end(),std::make_pair(id,std::string(1,char(127))));if(it==shards.begin())throw std::runtime_error("PLE shard");--it;Key key={it->second,id-it->first};selected.push_back(key);if(!reads.count(key))reads.emplace(key,w.io.submit([this,key]{auto d=w.layouts.at(key.first);uint64_t cols=d["logical_shape"][1],sw=d["super_weights"],sb=d["super_bytes"],flat=key.second*cols,first=flat/sw,last=(flat+cols+sw-1)/sw;return w.read(key.first,first*sb,(last-first)*sb);}));}}
   keys.push_back(std::move(selected));
  }
  int cols=w.layouts.at(keys[0][0].first)["logical_shape"][1];std::map<Key,int> rowIndex;std::vector<uint8_t> packed;std::vector<int> offsets,within,selected;
  std::string embeddingKind=w.layouts.at(keys[0][0].first).at("kind");
  if(embeddingKind!="ternary"&&embeddingKind!="binary")throw std::runtime_error("Unsupported embedding encoding");
  for(auto&[key,f]:reads){auto d=w.layouts.at(key.first);if(d["kind"]!=embeddingKind||d["logical_shape"][1]!=cols||d["super_weights"]!=4096)throw std::runtime_error("Unsupported embedding layout");rowIndex[key]=int(offsets.size());offsets.push_back(int(packed.size()));within.push_back(int(key.second*cols%4096));auto bytes=f.get();packed.insert(packed.end(),bytes.begin(),bytes.end());}
  for(auto& row:keys)for(auto&key:row)selected.push_back(rowIndex.at(key));int count=int(offsets.size());
  auto emb=kb.call(embeddingKind=="binary"?"swe_prefill_binary_rows":"swe_prefill_embedding_rows",{w.packed(packed),A(offsets.data(),{count},mx::int32),A(within.data(),{count},mx::int32),A(selected.data(),{n*16},mx::int32)},{{n,16*cols}},{mx::bfloat16},{n*16*cols,1,1},{256,1,1},{{"N",n*16*cols},{"COLS",cols}})[0];auto p=P+"layers.1.ple";
 if(getenv("Q3_GPU_PLE_COMPILED")){
  auto mixed=compiledPLEMix(x,batchLinear(emb,p+".key_proj"),batchLinear(emb,p+".value_proj"));auto gv=mixed[0],cv=mixed[1];auto&st=states[1];auto past=st.count("ple")?st.at("ple"):mx::zeros({9,10240},mx::bfloat16);auto seq=mx::concatenate({past,cv},0);st.insert_or_assign("ple",cut(seq,n,n+9));V windows;for(int t=0;t<n;t++)windows.push_back(mx::take(seq,A({t,t+3,t+6,t+9},mx::int32),0));auto conv=bf(mx::sum(fp(mx::transpose(mx::stack(windows),{0,2,1}))*fp(mx::reshape(w.get(p+".conv1d.weight"),{1,10240,4})),-1));auto activated=bf(fp(conv)*mx::sigmoid(fp(conv)));return bf(fp(x)+(fp(gv)+fp(activated)));
 }
 auto key=mx::reshape(norm(batchLinear(emb,p+".key_proj"),p+".norm_key",2560),{n,4,2560});
 auto query=mx::reshape(norm(x,p+".norm_query",2560),{n,4,2560});auto value=batchLinear(emb,p+".value_proj");
 auto gate=diagnosticGPUPLE>=2?bf(fp(bf(mx::sum(fp(key*query),-1,true)))/A(float(std::sqrt(2560.)))):bf(mx::sum(fp(key*query),-1,true)/A(float(std::sqrt(2560.))));gate=bf(mx::sqrt(mx::maximum(mx::abs(gate),A(1e-6f,mx::bfloat16)))*mx::sign(gate));
 auto gateProb=diagnosticGPUPLE>=2?bf(mx::sigmoid(fp(gate))):mx::sigmoid(gate);auto gv=bf(mx::reshape(gateProb*mx::reshape(value,{n,1,2560}),{n,10240}));auto cv=norm(gv,p+".norm_conv",2560);
 auto&st=states[1];auto past=st.count("ple")?st.at("ple"):mx::zeros({9,10240},mx::bfloat16);auto seq=mx::concatenate({past,cv},0);st.insert_or_assign("ple",cut(seq,n,n+9));
 V windows;for(int t=0;t<n;t++)windows.push_back(mx::take(seq,A({t,t+3,t+6,t+9},mx::int32),0));
 auto convInput=mx::transpose(mx::stack(windows),{0,2,1});auto convWeight=mx::reshape(w.get(p+".conv1d.weight"),{1,10240,4});auto conv=diagnosticGPUPLE>=2?bf(mx::sum(fp(convInput)*fp(convWeight),-1)):bf(mx::sum(convInput*convWeight,-1));auto activated=diagnosticGPUPLE>=2?bf(fp(conv)*mx::sigmoid(fp(conv))):silu(conv);return diagnosticGPUPLE>=1?bf(x+bf(gv+activated)):bf(x+gv+activated);
}

A Model::batchAttention(const A&x,int i){
 auto&st=states[i];int n=x.shape(0);auto base=P+"layers."+std::to_string(i)+".";V outputs;
 if(i%4!=3){
  if(trackAgentRecurrence&&(aneProjectedAttention||aneFullDelta||aneDelta))throw std::runtime_error("Agent tracking currently requires GPU recurrence");
  auto p=base+"linear_attn";
  if(aneProjectedAttention){
   auto&g=projections.at(p+".");if(g.second!=std::vector<int>({10240,6144,48,48})||w.layouts.at(p+".out_proj.weight")["kind"]!="q4")throw std::runtime_error("Unexpected projected attention weight layout");
   auto conv=st.count("conv")?st.at("conv"):mx::zeros({3,10240},mx::bfloat16);auto recurrent=st.count("recurrent")?st.at("recurrent"):mx::zeros({1,48,128,128},mx::float32);
   auto result=aneProjectedAttention(V{x,g.first,w.get(p+".out_proj.weight"),conv,recurrent},i);
   if(getenv("BENCH_COREAI_PROJECTED_VALIDATE")){static int validated=0;if(validated++<3){
    auto saved=st;auto projectedCallback=aneProjectedAttention;auto denseCallback=aneDense;auto packedCallback=anePackedDense;auto fullCallback=aneFullDelta;auto deltaCallback=aneDelta;
    auto restore=[&]{st=saved;aneProjectedAttention=projectedCallback;aneDense=denseCallback;anePackedDense=packedCallback;aneFullDelta=fullCallback;aneDelta=deltaCallback;};V reference;
    aneProjectedAttention={};aneDense={};anePackedDense={};aneFullDelta={};aneDelta={};
    try{auto output=batchAttention(x,i);reference={output,st.at("conv"),st.at("recurrent")};mx::eval(reference);}catch(...){restore();throw;}restore();
    for(int j=0;j<3;j++){auto actual=fp(result[j]),expected=fp(reference[j]),error=actual-expected;float relative=mx::sqrt(mx::sum(error*error)/mx::maximum(mx::sum(expected*expected),A(1e-30f))).item<float>();float maximum=mx::max(mx::abs(error)).item<float>();std::cerr<<"PROJECTED_GPU_REFERENCE "<<J{{"layer",i},{"output",j},{"relative_l2",relative},{"max_abs",maximum}}.dump()<<std::endl;if(!mx::all(mx::isfinite(actual)).item<bool>()||!std::isfinite(relative)||relative>.15f)throw std::runtime_error("Projected attention GPU reference mismatch");}
   }}
   st.insert_or_assign("conv",result[1]);st.insert_or_assign("recurrent",result[2]);return result[0];
  }
  auto projected=batchGroup(x,p+".");
  V weights{w.get(p+".conv1d.weight"),w.get(p+".norm.weight"),w.get(p+".A_log"),w.get(p+".dt_bias")};
  A conv=st.count("conv")?st.at("conv"):mx::zeros({3,10240},mx::bfloat16);
  A recurrent=st.count("recurrent")?st.at("recurrent"):mx::zeros({1,48,128,128},mx::float32);
  bool exact=getenv("SWE_PREFILL_EXACT")&&atoi(getenv("SWE_PREFILL_EXACT"));
  if(!exact){
   const bool nativeCore=nativeGDNCore;
   if(nativeCore&&(aneDelta||aneFullDelta))throw std::runtime_error("Native prefill core requires GPU recurrence without agent transitions");
   auto& selectedDeltaFn=nativeCore?batchNativeDeltaFn:batchDeltaFn;
   if(!selectedDeltaFn){auto fn=std::function<V(const V&)>([this,nativeCore](const V&v){int n=v[0].shape(0);
   auto seq=mx::concatenate({v[8],v[0]},0);
   auto conv=kb.call("swe_prefill_conv4",{seq,v[4]},{{n,10240}},{getenv("Q3_GPU_CONV")?mx::float32:mx::bfloat16},{n*10240,1,1},{256,1,1},{{"N",n}})[0];auto cv=getenv("Q3_GPU_CONV_ROUNDED")?conv:bf(silu(conv));
   auto parts=mx::split(cv,{2048,4096},-1);
   auto q=fp(mx::reshape(parts[0],{1,n,16,128})),k=fp(mx::reshape(parts[1],{1,n,16,128})),value=fp(mx::reshape(parts[2],{1,n,48,128}));
   q=q*mx::rsqrt(mx::sum(mx::power(q,A(2.f)),-1,true)+A(1e-6f));
   k=k*mx::rsqrt(mx::sum(mx::power(k,A(2.f)),-1,true)+A(1e-6f));
   // GPU fused_post_conv_prep stores normalized Q/K in conv_output.dtype
   // (BF16) before the chunk recurrence applies its query scale.
   if(getenv("Q3_GPU_PREFILL_QK_BF16")){q=fp(bf(q));k=fp(bf(k));}
   q=q/A(float(std::sqrt(128.)));
   auto z=fp(v[2])+fp(v[7]);auto logDecay=-mx::exp(fp(v[6]))*mx::logaddexp(z,A(0.f));auto decay=mx::exp(logDecay);auto beta=mx::sigmoid(fp(v[3]));
   int vp=(n<=5&&getenv("VERIFY_DELTA_VP"))?atoi(getenv("VERIFY_DELTA_VP")):4;
   auto r=aneDelta?aneDelta(V{q,k,value,logDecay,beta,v[9]}):kb.call(nativeCore?"native_gdn_prefill_core":"swe_prefill_delta",{q,k,value,decay,beta,v[9]},{{1,n,48,128},{1,48,128,128}},{mx::float32,mx::float32},{32,128/vp,48},{32,4,1},{{"T",n},{"VP",vp}});
   if(aneDelta&&getenv("BENCH_COREAI_DELTA_VALIDATE")){
    static int validated=0;
    if(!mx::all(mx::isfinite(r[0])).item<bool>()||!mx::all(mx::isfinite(r[1])).item<bool>())throw std::runtime_error("NPU recurrence produced nonfinite values");
    if(validated++<3){auto ref=kb.call("swe_prefill_delta",{q,k,value,decay,beta,v[9]},{{1,n,48,128},{1,48,128,128}},{mx::float32,mx::float32},{32,128/vp,48},{32,4,1},{{"T",n},{"VP",vp}});
     for(int j=0;j<2;j++){auto error=r[j]-ref[j];float rel=mx::sqrt(mx::sum(error*error)/mx::maximum(mx::sum(ref[j]*ref[j]),A(1e-30f))).item<float>();float maximum=mx::max(mx::abs(error)).item<float>();std::cerr<<"DELTA_GPU_REFERENCE "<<J({{"output",j},{"tokens",n},{"relative_l2",rel},{"max_abs",maximum}}).dump()<<std::endl;if(!std::isfinite(rel)||rel>.1f)throw std::runtime_error("NPU recurrent reference mismatch");}
    }
   }
   auto y=fp(bf(mx::reshape(r[0],{n,48,128})));y=y*mx::rsqrt(mx::mean(y*y,-1,true)+A(1e-6f));y=gpuFused(4)?y*fp(v[5]):bf(y*fp(v[5]));y=bf(fp(y)*mx::sigmoid(fp(mx::reshape(v[1],{n,48,128}))));
   V result{mx::reshape(y,{n,6144}),cut(seq,n,n+3),r[1]};
   if(v.size()==11){auto zero=mx::zeros({1,n,48,128},mx::float32);auto mapping=kb.call(nativeCore?"native_gdn_prefill_core":"swe_prefill_delta",{q,k,zero,decay,beta,v[10]},{{1,n,48,128},{1,48,128,128}},{mx::float32,mx::float32},{32,128/vp,48},{32,4,1},{{"T",n},{"VP",vp}});result.push_back(mapping[1]);}
   return result;
   });selectedDeltaFn=aneDelta?fn:mx::compile(fn);}
   V args=projected;args.insert(args.end(),weights.begin(),weights.end());args.push_back(conv);args.push_back(recurrent);if(trackAgentRecurrence)args.push_back(st.count("agent_transition")?st.at("agent_transition"):mx::broadcast_to(mx::eye(128,mx::float32),{1,48,128,128}));V r;
   if(aneFullDelta){V full=projected;full.push_back(conv);full.push_back(recurrent);r=aneFullDelta(full,i);
    if(getenv("BENCH_COREAI_DELTA_FULL_VALIDATE")){static int validated=0;if(validated++<3){auto reference=batchDeltaFn(args);mx::eval(reference);for(int j=0;j<3;j++){auto actual=fp(r[j]),expected=fp(reference[j]);auto error=actual-expected;float relative=mx::sqrt(mx::sum(error*error)/mx::maximum(mx::sum(expected*expected),A(1e-30f))).item<float>();float maximum=mx::max(mx::abs(error)).item<float>();std::cerr<<"FULL_DELTA_GPU_REFERENCE "<<J{{"layer",i},{"output",j},{"relative_l2",relative},{"max_abs",maximum}}.dump()<<std::endl;if(!mx::all(mx::isfinite(actual)).item<bool>()||!std::isfinite(relative)||relative>.15f||(j==1&&maximum!=0))throw std::runtime_error("Full NPU recurrent reference mismatch");}}}
   }else r=selectedDeltaFn(args);
   if(trackAgentRecurrence)st.insert_or_assign("agent_transition",r[3]);st.insert_or_assign("conv",r[1]);st.insert_or_assign("recurrent",r[2]);return batchLinear(r[0],p+".out_proj");
  }
  for(int t=0;t<n;t++){
   V args;for(auto&v:projected)args.push_back(row(v,t));args.insert(args.end(),weights.begin(),weights.end());args.push_back(conv);args.push_back(recurrent);
   if(trackAgentRecurrence)args.push_back(st.count("agent_transition")?st.at("agent_transition"):mx::broadcast_to(mx::eye(128,mx::float32),{1,48,128,128}));auto r=(nativeGDNCore?deltaNativeCoreFn:deltaFn)(args);if(trackAgentRecurrence)st.insert_or_assign("agent_transition",r[3]);outputs.push_back(r[0]);conv=r[1];recurrent=r[2];
  }
  st.insert_or_assign("conv",conv);st.insert_or_assign("recurrent",recurrent);
  return batchLinear(mx::stack(outputs),p+".out_proj");
 }
 auto p=base+"self_attn";auto qg=mx::split(mx::reshape(batchLinear(x,p+".q_proj"),{n,24,512}),2,-1);
 auto keys=mx::reshape(batchLinear(x,p+".k_proj"),{n,2,256});auto vals=mx::reshape(batchLinear(x,p+".v_proj"),{n,2,256});
 auto index=p+".indexer";auto projections=batchLinear(x,index+".index_qk_proj");auto qw=w.get(index+".q_layernorm.weight"),kw=w.get(index+".k_layernorm.weight");
 if(agentCanonicalSink)agentCanonicalSink(i,pos,norm(keys,p+".k_norm"),kvPack(kvRotate(vals,64)),cut(projections,512,640,1));
 if(kvAttention&&kvBatchEarly){
  auto angles=mx::reshape(ropeAngles(pos,n,1,&ropePositions),{n,1,32});auto cs=rotaryCos(angles),sn=rotarySin(angles);auto rotate=[&](const A&v){auto a=cut(v,0,32,2),b=cut(v,32,64,2);if(getenv("Q3_GPU_ROPE"))return bf(mx::concatenate({fp(a)*fp(cs)-fp(b)*fp(sn),fp(b)*fp(cs)+fp(a)*fp(sn),cut(v,64,256,2)},-1));return bf(mx::concatenate({a*cs-b*sn,b*cs+a*sn,cut(v,64,256,2)},-1));};
  auto q=kvRotate(rotate(norm(qg[0],p+".q_norm")),256);auto k=kvPack(kvRotate(rotate(norm(keys,p+".k_norm")),256));auto v=kvPack(kvRotate(vals,64));if(kvBatchCache)kvBatchCache(i,k,v);V rows;int original=pos;struct RestorePos{int&pos;int original;~RestorePos(){pos=original;}}guard{pos,original};
  for(int t=0;t<n;t++){if(cancel&&cancel->load())throw std::runtime_error("Cancelled during disk attention prefill");pos=original+t;kvBatchEarly(i,t);auto out=kvAttention(i,row(q,t),mx::reshape(row(k,t),{2,1,272}),mx::reshape(row(v,t),{2,1,272}),row(projections,t));mx::eval(out);rows.push_back(out);}
  pos=original;auto y=kvOutput(mx::stack(rows));return batchLinear(mx::reshape(gateAttention(y,qg[1]),{n,6144}),p+".o_proj");
 }
 bool batchSparse=!getenv("SWE_BATCH_SPARSE")||atoi(getenv("SWE_BATCH_SPARSE"));
 if((pos+n<=2048||batchSparse)&&!getenv("SWE_SERIAL_ATTENTION")){
  auto angles=mx::reshape(ropeAngles(pos,n,1,&ropePositions),{n,1,32});
  auto cs=rotaryCos(angles),sn=rotarySin(angles);
  auto rotate=[&](const A&v){auto a=cut(v,0,32,2),b=cut(v,32,64,2);if(getenv("Q3_GPU_ROPE"))return bf(mx::concatenate({fp(a)*fp(cs)-fp(b)*fp(sn),fp(b)*fp(cs)+fp(a)*fp(sn),cut(v,64,256,2)},-1));return bf(mx::concatenate({a*cs-b*sn,b*cs+a*sn,cut(v,64,256,2)},-1));};
  auto q=kvRotate(rotate(norm(qg[0],p+".q_norm")),256);
  auto k=mx::transpose(kvPack(kvRotate(rotate(norm(keys,p+".k_norm")),256)),{1,0,2});auto v=mx::transpose(kvPack(kvRotate(vals,64)),{1,0,2});
  appendKV(st,k,v,pos);
  if(getenv("SWE_SERIAL_INDEX")){for(int t=0;t<n;t++)qsaUpdate(row(projections,t),qw,kw,st,pos+t,nullptr,nullptr,&ropePositions);}else qsaAppendBatch(projections,kw,st,pos,&ropePositions);
  auto selectionProjections=prefillIndexerQueryOverride?prefillIndexerQueryOverride(i,projections):projections;
  int total=pos+n;bool sparse=total>2048;int parts=sparse?33:(total+63)/64;
  A y(0);
  if(aneAttention&&pagedKV()){
   std::optional<A> chosen;if(sparse){chosen=qsaSelectBatch(selectionProjections,qw,st.at("index_keys"),pos,kb,&ropePositions);if(layerMajorActive)chosen=traceSelection(*chosen,i,pos);}
   V unpack=kvPageInputs(st,total);unpack.push_back(A({total,pos},mx::int32));auto kv=kb.call("swe_unpack_paged_kv",unpack,{{2,total,256},{2,total,256}},{mx::float16,mx::float16},{2*total*256,1,1},{256,1,1});
   y=aneAttention(q,kv[0],kv[1],chosen?*chosen:A(0,mx::int32),pos,sparse);
  }else if(pagedKV()){
   std::optional<A> chosen;
   if(sparse){chosen=qsaSelectBatch(selectionProjections,qw,st.at("index_keys"),pos,kb,&ropePositions);if(layerMajorActive)chosen=traceSelection(*chosen,i,pos);}
   V inputs{fp(q)};auto pages=kvPageInputs(st,total);
   bool halfCache=sparse&&layerMajorActive&&getenv("SWE_ATTENTION_HALF");
   if(halfCache){V unpack=pages;unpack.push_back(A({total,pos},mx::int32));auto kv=kb.call("swe_unpack_paged_kv",unpack,{{2,total,256},{2,total,256}},{mx::float16,mx::float16},{2*total*256,1,1},{256,1,1});inputs.insert(inputs.end(),kv.begin(),kv.end());}
   else inputs.insert(inputs.end(),pages.begin(),pages.end());
   inputs.push_back(A({total,pos},mx::int32));if(chosen)inputs.push_back(*chosen);
   auto partial=kb.call(halfCache?"swe_half_sparse_batch_attend":sparse?"swe_q8_paged_sparse_batch_attend":"swe_q8_paged_batch_attend",inputs,{{n,24,parts,256},{n,24,parts}},{mx::float32,mx::float32},{parts*32,24,n},{32,1,1});
   partial.push_back(A({parts},mx::int32));
   y=kb.call("swe_q8_batch_merge",partial,{{n,24,256}},{mx::float32},{256,24,n},{32,1,1})[0];
  }else {
   k=st.at("k");v=st.at("v");
   V inputs{fp(q),k,v,A({total,pos},mx::int32)};
   if(sparse)inputs.push_back(qsaSelectBatch(selectionProjections,qw,st.at("index_keys"),pos,kb,&ropePositions));
   auto partial=kb.call(sparse?"swe_q8_sparse_batch_attend":"swe_q8_batch_attend",inputs,{{n,24,parts,256},{n,24,parts}},{mx::float32,mx::float32},{parts*32,24,n},{32,1,1});
   partial.push_back(A({parts},mx::int32));
   y=kb.call("swe_q8_batch_merge",partial,{{n,24,256}},{mx::float32},{256,24,n},{32,1,1})[0];
  }
  y=kvOutput(y);
  auto gated=mx::reshape(gateAttention(y,qg[1]),{n,6144});
  return batchLinear(gated,p+".o_proj");
 }
 V queries,packedKeys,packedValues;
 int original=pos;
 for(int t=0;t<n;t++){
  pos=original+t;queries.push_back(kvRotate(rope(norm(row(qg[0],t),p+".q_norm")),256));
  packedKeys.push_back(kvPack(kvRotate(rope(norm(row(keys,t),p+".k_norm")),256)));
  packedValues.push_back(kvPack(kvRotate(row(vals,t),64)));
 }
 pos=original;
 auto k=mx::stack(packedKeys,1),v=mx::stack(packedValues,1);
 appendKV(st,k,v,pos);k=flatKV(st,"k",pos+n);v=flatKV(st,"v",pos+n);
 for(int t=0;t<n;t++){
  auto chosen=qsaUpdate(row(projections,t),qw,kw,st,original+t,nullptr,nullptr,&ropePositions);auto ak=chosen?mx::take(k,*chosen,1):cut(k,0,original+t+1,1);auto av=chosen?mx::take(v,*chosen,1):cut(v,0,original+t+1,1);auto y=kvOutput(kvAttend(queries[t],ak,av));
  outputs.push_back(mx::reshape(gateAttention(y,row(qg[1],t)),{-1}));
 }
 return batchLinear(mx::stack(outputs),p+".o_proj");
}

std::future<PrefillReads> Model::prefetchExperts(int i,const A&admission){
 auto initial=caches[i].queue;auto slots=caches[i].slots;
 A poolScores(0.f);if(poolPolicy==2&&admission.shape(0)>4){poolScores=mx::sum(mx::softmax(fp(admission),-1),0);mx::async_eval(poolScores);}
 return coordinator.submit([this,i,admission,initial,slots,poolScores]()mutable{
  if(poolPolicy==2&&admission.shape(0)>4){
   auto scores=poolScores;mx::eval(scores);const float*s=scores.data<float>();std::vector<int>ids(512);std::iota(ids.begin(),ids.end(),0);std::partial_sort(ids.begin(),ids.begin()+128,ids.end(),[&](int a,int b){return s[a]==s[b]?a<b:s[a]>s[b];});ids.resize(128);PrefillReads reads;
   for(int e:ids)if(!slots.count(e))reads.emplace(e,w.io.submit([this,i,e]{return readPrefillExpert(i,e);}));
   return reads;
  }
  mx::eval(admission);const float*a=admission.data<float>();PrefillReads reads;auto order=initial;
  for(int t=0;t<admission.shape(0);t++){
   if(cancel&&cancel->load())throw std::runtime_error("Cancelled during expert prefetch");
   std::vector<bool>resident(512);for(int e:order)resident[e]=true;
   int cold=-1;for(int e=0;e<512;e++)if(!resident[e]&&(cold<0||a[t*512+e]>a[t*512+cold]))cold=e;
   std::vector<int>ids(512);std::iota(ids.begin(),ids.end(),0);
   auto score=[&](int e){return double(a[t*512+e])+((resident[e]||e==cold)?double(bias):0.);};
   std::partial_sort(ids.begin(),ids.begin()+10,ids.end(),[&](int u,int v){double su=score(u),sv=score(v);if(su!=sv)return su>sv;if(resident[u]!=resident[v])return resident[u]>resident[v];return u<v;});ids.resize(10);
   std::set<int>chosen(ids.begin(),ids.end());std::vector<int>incoming;
   for(int e:ids)if(!resident[e]){incoming.push_back(e);if(!slots.count(e)&&!reads.count(e))reads.emplace(e,w.io.submit([this,i,e]{return readPrefillExpert(i,e);}));}
   for(auto it=order.rbegin();int(order.size()+incoming.size())>hot;){int e=*it;if(chosen.count(e)){++it;continue;}it=std::make_reverse_iterator(order.erase(std::next(it).base()));}
   for(int e:incoming)order.push_back(e);
   std::sort(ids.begin(),ids.end(),[&](int u,int v){return a[t*512+u]==a[t*512+v]?u<v:a[t*512+u]>a[t*512+v];});
   for(auto it=ids.rbegin();it!=ids.rend();++it){order.erase(std::find(order.begin(),order.end(),*it));order.push_front(*it);}
  }
  return reads;
 });
}

A Model::batchMoe(const A&x,int i,const A&admission,PrefillReads reads){
 if(q3Experts&&(poolPolicy||fixed||(getenv("VERIFY_HOT_DUAL")&&!getenv("Q3_VERIFY_DUAL"))))throw std::runtime_error("Unsupported Q3 prefill mode");
 if(poolPolicy)return pooledMoe(x,i,admission,std::move(reads));
 bool detailed=getenv("LAYER_PROFILE");
 if(detailed)mx::synchronize();
 auto profileStart=std::chrono::steady_clock::now();
 int n=x.shape(0);auto p=P+"layers."+std::to_string(i)+".mlp";auto&c=caches[i];
 if(fixed&&getenv("VERIFY_COMPILE_MOE")&&n<=5){
  if(!batchFixedMoeFn)batchFixedMoeFn=mx::compile(std::function<V(const V&)>([this](const V&v){
   int n=v[0].shape(0),capacity=v[2].size();
   auto local=fp(bf(mx::matmul(v[0],mx::transpose(v[1]))));
   auto r=kb.call("verify_route",{local,v[2]},{{n,10},{n,10}},{mx::int32,mx::float32},{32,n,1},{32,1,1},{{"C",capacity}});
   int ternL=getenv("VERIFY_TERN_L")?atoi(getenv("VERIFY_TERN_L")):4;
   auto project=[&](const A&packed,const A&input,int rows,int cols,int stride,bool split){return kb.call(getenv("VERIFY_TERN_REUSE")&&n==4?"verify_tern_reuse":"tern_grouped_10_1_1_0",{packed,r[0],input},{{n,10,rows}},{mx::float32},{rows*32,n*10,1},{128,1,1},{{"M",rows},{"K",cols},{"L",ternL},{"STRIDE",stride},{"SPLIT",split}})[0];};
   auto gu=mx::astype(project(v[3],mx::astype(v[0],mx::float16),1280,2560,expertUpBytes,false),mx::float16);auto split=mx::split(gu,2,-1);auto act=mx::astype((q3Experts?q3SiluHalf(split[0]):silu(split[0]))*split[1],mx::float16);
   auto out=mx::astype(project(v[4],act,2560,640,expertDownBytes,true),mx::float16);
   auto sh=mx::split(batchPacked(v[5],v[0],1280,2560),2,-1);auto shared=batchPacked(v[6],(q3Experts?bf(fp(sh[0])*mx::sigmoid(fp(sh[0]))*fp(sh[1])):bf(silu(sh[0])*sh[1])),2560,640);auto gate=bf(mx::matmul(v[0],mx::transpose(v[7])));
   return V{bf(bf(mx::sum(fp(out)*mx::reshape(r[1],{n,10,1}),1))+shared*mx::sigmoid(gate))};
  }));
  return batchFixedMoeFn({x,w.get(p+".gate.weight"),*c.gpuIDs,*c.gpuUp,*c.gpuDown,projections.at(p+".shared_expert.").first,w.get(p+".shared_expert.down_proj.weight"),w.get(p+".shared_expert_gate.weight")})[0];
 }
 if(fixed&&getenv("VERIFY_GPU_ROUTE")&&n<=5){
  auto routed=kb.call("verify_route",{fp(batchLinear(x,p+".gate")),*c.gpuIDs},{{n,10},{n,10}},{mx::int32,mx::float32},{32,n,1},{32,1,1},{{"C",hot}});
  int ternL=getenv("VERIFY_TERN_L")?atoi(getenv("VERIFY_TERN_L")):4;
  auto project=[&](const A&packed,const A&input,int rows,int cols,int stride,bool split){return kb.call(getenv("VERIFY_TERN_REUSE")&&n==4?"verify_tern_reuse":"tern_grouped_10_1_1_0",{packed,routed[0],input},{{n,10,rows}},{mx::float32},{rows*32,n*10,1},{128,1,1},{{"M",rows},{"K",cols},{"L",ternL},{"STRIDE",stride},{"SPLIT",split}})[0];};
  auto gu=mx::astype(project(*c.gpuUp,mx::astype(x,mx::float16),1280,2560,expertUpBytes,false),mx::float16);auto split=mx::split(gu,2,-1);auto act=mx::astype((q3Experts?q3SiluHalf(split[0]):silu(split[0]))*split[1],mx::float16);
  auto out=mx::astype(project(*c.gpuDown,act,2560,640,expertDownBytes,true),mx::float16);
  auto sh=batchGroup(x,p+".shared_expert.");auto shared=batchLinear((q3Experts?bf(fp(sh[0])*mx::sigmoid(fp(sh[0]))*fp(sh[1])):bf(silu(sh[0])*sh[1])),p+".shared_expert.down_proj");
  return bf(bf(mx::sum(fp(out)*mx::reshape(routed[1],{n,10,1}),1))+shared*mx::sigmoid(batchLinear(x,p+".shared_expert_gate")));
 }
 const bool unrestricted=layerMajorActive&&getenv("MILLIE_LONG_UNRESTRICTED");
 if(unrestricted&&c.slots.size()!=512)throw std::runtime_error("Unrestricted prefill requires complete expert bank");
 auto local=fp(batchLinear(x,p+".gate"));auto early=fp(admission);mx::eval({local,early});
 auto profileLocal=std::chrono::steady_clock::now();
 const float* a=early.data<float>();const float* l=local.data<float>();
 if(const char*dir=getenv("LAYER_CAPTURE")){if(pos==28672&&(i==0||i==7||i==31||i==47)){
  auto stem=std::string(dir)+"/moe-"+std::to_string(i);
  auto input=mx::contiguous(x);mx::eval(input);
  std::ofstream xf(stem+"-x.bin",std::ios::binary);xf.write((char*)input.data<void>(),input.nbytes());
  std::ofstream af(stem+"-a.bin",std::ios::binary);af.write((char*)early.data<void>(),early.nbytes());
  std::ofstream jf(stem+".json");jf<<J{{"layer",i},{"tokens",n},{"position",pos},{"queue",c.queue},{"hot",hot},{"bias",bias}}.dump();
 }}
 auto order=c.queue;std::vector<int>selected(n*10);std::vector<float>weights(n*10);
 RouteTrace routeTrace(i,pos,n,hot,layerMajorActive);
 std::set<int>needed;
 uint64_t misses=0;std::vector<double> seedMass(unrestricted?512:0,0.);
 // The cache trajectory is causal even though the logits were computed in a batch.
 for(int t=0;t<n;t++){
  if(cancel&&cancel->load())throw std::runtime_error("Cancelled during prefill routing");
  if(skipping&&!unrestricted){
  std::vector<bool>resident(512);for(int e:order)resident[e]=true;
  int cold=-1;for(int e=0;e<512;e++){if(!std::isfinite(a[t*512+e])||!std::isfinite(l[t*512+e]))throw std::runtime_error("Nonfinite prefill router");if(!resident[e]&&(cold<0||a[t*512+e]>a[t*512+cold]))cold=e;}
  std::vector<int>ids(512);std::iota(ids.begin(),ids.end(),0);
  auto score=[&](int e){return double(a[t*512+e])+((resident[e]||e==cold)?double(bias):0.);};
  std::partial_sort(ids.begin(),ids.begin()+10,ids.end(),[&](int u,int v){double su=score(u),sv=score(v);if(su!=sv)return su>sv;if(resident[u]!=resident[v])return resident[u]>resident[v];return u<v;});ids.resize(10);
  std::set<int>chosen(ids.begin(),ids.end());std::vector<int>incoming;
  for(int e:ids)if(!resident[e]){incoming.push_back(e);misses++;}
  for(auto it=order.rbegin();int(order.size()+incoming.size())>hot;){int e=*it;if(chosen.count(e)){++it;continue;}it=std::make_reverse_iterator(order.erase(std::next(it).base()));}
  for(int e:incoming)order.push_back(e);
  std::sort(ids.begin(),ids.end(),[&](int u,int v){return a[t*512+u]==a[t*512+v]?u<v:a[t*512+u]>a[t*512+v];});
  for(auto it=ids.rbegin();it!=ids.rend();++it){order.erase(std::find(order.begin(),order.end(),*it));order.push_front(*it);}
  }
  std::vector<int>active;if(unrestricted){active.resize(512);std::iota(active.begin(),active.end(),0);for(int e:active)if(!std::isfinite(l[t*512+e]))throw std::runtime_error("Nonfinite unrestricted router");}else active.assign(order.begin(),order.end());
  std::partial_sort(active.begin(),active.begin()+10,active.end(),[&](int u,int v){return l[t*512+u]==l[t*512+v]?u<v:l[t*512+u]>l[t*512+v];});active.resize(10);
  routeTrace.token(t,active,order);
  float sum=0,largest=l[t*512+active[0]];
  for(int j=0;j<10;j++){selected[t*10+j]=active[j];needed.insert(active[j]);weights[t*10+j]=std::exp(l[t*512+active[j]]-largest);sum+=weights[t*10+j];}
  for(int j=0;j<10;j++){weights[t*10+j]/=sum;if(unrestricted)seedMass[selected[t*10+j]]+=weights[t*10+j];}
 }
 if(unrestricted){std::vector<int>seed(512);std::iota(seed.begin(),seed.end(),0);std::partial_sort(seed.begin(),seed.begin()+hot,seed.end(),[&](int a,int b){return seedMass[a]==seedMass[b]?a<b:seedMass[a]>seedMass[b];});order.assign(seed.begin(),seed.begin()+hot);}
 routeTrace.finish();
 auto profilePlan=std::chrono::steady_clock::now();
 if(unrestricted)std::cerr<<"UNRESTRICTED_ROUTE "<<J{{"layer",i},{"position",pos},{"tokens",n},{"unique_experts",needed.size()},{"route_seconds",std::chrono::duration<double>(profilePlan-profileLocal).count()}}.dump()<<std::endl;
 needed.insert(order.begin(),order.end());
 for(int e:needed)if(!c.slots.count(e)&&!reads.count(e))reads.emplace(e,w.io.submit([this,i,e]{return readPrefillExpert(i,e);}));
 // Shared work overlaps cold-expert disk reads.
 auto sh=batchGroup(x,p+".shared_expert.");auto shared=batchLinear((q3Experts?bf(fp(sh[0])*mx::sigmoid(fp(sh[0]))*fp(sh[1])):bf(silu(sh[0])*sh[1])),p+".shared_expert.down_proj");auto sharedGate=batchLinear(x,p+".shared_expert_gate");mx::async_eval({shared,sharedGate});if(detailed){mx::eval({shared,sharedGate});mx::synchronize();}
 auto profileShared=std::chrono::steady_clock::now();
 if(skipping&&n<=5&&getenv("VERIFY_HOT_DUAL")){
  if(q3Experts&&(!getenv("Q3_VERIFY_DUAL")||getenv("VERIFY_DUAL_MATRIX")||getenv("VERIFY_DUAL_REUSE")||getenv("VERIFY_DUAL_HALFSELECT")))throw std::runtime_error("Unsupported Q3 dual variant");
  auto coldWaitStart=std::chrono::steady_clock::now();
  std::map<int,std::pair<std::vector<uint8_t>,std::vector<uint8_t>>> cold;
  std::map<int,int> physical=c.slots;V cu,cd;
  for(int e:needed)if(!physical.count(e)){auto bytes=reads.at(e).get();physical[e]=hot+int(cu.size());cu.push_back(w.packed(bytes.first));cd.push_back(w.packed(bytes.second));cold.emplace(e,std::move(bytes));}
  auto dualLoaded=std::chrono::steady_clock::now();readWait+=std::chrono::duration<double>(dualLoaded-coldWaitStart).count();
  auto newUp=cu.empty()?mx::zeros({16384},mx::uint8):mx::concatenate(cu);auto newDown=cd.empty()?mx::zeros({16384},mx::uint8):mx::concatenate(cd);
  std::vector<int> routes=selected;for(auto&e:routes)e=physical.at(e);auto rid=A(routes.data(),{n,10},mx::int32);auto mix=fp(bf(A(weights.data(),{n,10},mx::float32)));
  const bool reuseWeights=q3Experts&&getenv("Q3_VERIFY_EXPERT_REUSE");
  const bool productHalf=q3Experts&&getenv("Q3_VERIFY_PRODUCT_HALF");if(productHalf&&!reuseWeights)throw std::runtime_error("Half products require natural reuse");
  V reusePlan;std::vector<int>reuseRestore;int reuseExperts=0;
  if(reuseWeights){
   std::map<int,std::vector<int>>uses;for(int j=0;j<n*10;j++)uses[routes[j]].push_back(j);
   reuseExperts=int(uses.size());std::vector<int>mapping(reuseExperts*n),counts(reuseExperts),offsets(reuseExperts),physicalIDs(reuseExperts);int group=0,total=0;
   for(auto&[slot,original]:uses){if(original.empty()||original.size()>size_t(n))throw std::runtime_error("Natural reuse group count");physicalIDs[group]=slot;counts[group]=original.size();offsets[group]=total;
    for(int j=0;j<int(original.size());j++){mapping[group*n+j]=original[j];reuseRestore.push_back(original[j]);total++;}group++;}
   if(total!=n*10)throw std::runtime_error("Incomplete natural reuse mapping");verificationReuseGroups.fetch_add(reuseExperts);verificationReuseAssignments.fetch_add(n*10);
   reusePlan={A(mapping.data(),{reuseExperts,n},mx::int32),A(counts.data(),{reuseExperts},mx::int32),A(offsets.data(),{reuseExperts},mx::int32),A(physicalIDs.data(),{reuseExperts},mx::int32)};
  }
  auto project=[&](const A&bank,const A&incoming,const A&input,int rows,int cols,int stride,bool split){if(reuseWeights){
   V args{bank,incoming,input};args.insert(args.end(),reusePlan.begin(),reusePlan.end());if(productHalf&&split)args.push_back(mix);
   auto grouped=kb.call(productHalf&&split?"q3_verify_weighted_reuse":"q3_verify_reuse_weights",args,{{n*10,rows}},{productHalf&&split?mx::float16:mx::float32},{rows*32,reuseExperts,1},{128,1,1},{{"N",n},{"M",rows},{"K",cols},{"STRIDE",stride},{"SPLIT",split},{"C",hot}})[0];
   return kb.call("q3_verify_scatter_rows",{mx::astype(grouped,mx::float16),A(reuseRestore.data(),{n*10},mx::int32)},{{n,10,rows}},{mx::float16},{n*10*rows,1,1},{256,1,1},{{"N",n},{"M",rows}})[0];
  }if(q3Experts)return kb.call("expert_q3_batch_dual",{bank,incoming,rid,input},{{n,10,rows}},{mx::float32},{rows*32,n*10,1},{128,1,1},{{"M",rows},{"K",cols},{"STRIDE",stride},{"SPLIT",split},{"C",hot}})[0];return kb.call(getenv("VERIFY_DUAL_REUSE")&&n==4?"verify_dual_reuse":getenv("VERIFY_DUAL_HALFSELECT")?"verify_dual_halfselect":"mtp_dual_tern",{bank,incoming,rid,input},{{n,10,rows}},{mx::float32},{rows*32,n*10,1},{128,1,1},{{"M",rows},{"K",cols},{"L",getenv("VERIFY_DUAL_L")?atoi(getenv("VERIFY_DUAL_L")):4},{"STRIDE",stride},{"SPLIT",split},{"C",hot}})[0];};
  auto gu=mx::astype(project(*c.gpuUp,newUp,mx::astype(x,mx::float16),1280,2560,expertUpBytes,false),mx::float16);auto halves=mx::split(gu,2,-1);auto act=mx::astype((q3Experts?q3SiluHalf(halves[0]):silu(halves[0]))*halves[1],mx::float16);A out(0.f);
  if(getenv("VERIFY_DUAL_MATRIX")){
   std::map<int,std::vector<int>> uses;for(int j=0;j<n*10;j++)uses[routes[j]].push_back(j);
   std::vector<int> execution;for(auto&[slot,_]:uses)execution.push_back(slot);
   std::stable_sort(execution.begin(),execution.end(),[&](int a,int b){return uses[a].size()>uses[b].size();});
   V pieces;std::vector<int> restore;
   for(int first=0;first<int(execution.size());first+=16){
    std::vector<int> mapping(16*n),counts(16),offsets(16);V up,down;int total=0;
    for(int e=0;e<16;e++){
     int slot=execution[std::min(first+e,int(execution.size())-1)];
     up.push_back(slot<hot?cut(*c.gpuUp,slot*expertUpBytes,(slot+1)*expertUpBytes):cut(newUp,(slot-hot)*expertUpBytes,(slot-hot+1)*expertUpBytes));
     down.push_back(slot<hot?cut(*c.gpuDown,slot*expertDownBytes,(slot+1)*expertDownBytes):cut(newDown,(slot-hot)*expertDownBytes,(slot-hot+1)*expertDownBytes));
     offsets[e]=total;if(first+e>=int(execution.size()))continue;counts[e]=uses[slot].size();
     for(int j=0;j<counts[e];j++){mapping[e*n+j]=uses[slot][j];restore.push_back(uses[slot][j]);}total+=counts[e];
    }
    auto mg=A(mapping.data(),{16,n},mx::int32),cg=A(counts.data(),{16},mx::int32),og=A(offsets.data(),{16},mx::int32);
    auto matrix=[&](V weights,const A&input,int rows,int cols,bool split){weights.push_back(input);weights.push_back(mg);weights.push_back(cg);weights.push_back(og);return kb.call("swe_prefill_matrix_buffers",weights,{{total,rows}},{mx::float16},{rows/64*256,1,16},{256,1,1},{{"N",n},{"M",rows},{"K",cols},{"SPLIT",split},{"BN",8},{"RM",64},{"TK",136}})[0];};
    auto gateUp=matrix(up,mx::astype(x,mx::float16),1280,2560,false);auto parts=mx::split(gateUp,2,-1);auto activation=mx::astype(silu(parts[0])*parts[1],mx::float16);pieces.push_back(matrix(down,activation,2560,640,true));
   }
   out=kb.call("swe_prefill_scatter",{mx::concatenate(pieces,0),A(restore.data(),{n*10},mx::int32)},{{n,10,2560}},{mx::float16},{n*10*2560,1,1},{256,1,1},{{"N",n}})[0];
  }else out=mx::astype(project(*c.gpuDown,newDown,act,2560,640,expertDownBytes,true),mx::float16);
  A routedOut(0.f);
  if(productHalf){std::vector<int>identity(n*10);std::iota(identity.begin(),identity.end(),0);routedOut=bf(kb.call("q3_verify_sum_half_products",{mx::reshape(out,{n*10,2560}),A(identity.data(),{n*10},mx::int32),mix},{{n,2560}},{mx::float32},{n*2560/4,1,1},{256,1,1},{{"N",n},{"M",2560}})[0]);}
  else routedOut=bf(mx::sum(fp(out)*mx::reshape(mix,{n,10,1}),1));auto result=q3Experts?(gpuFused(1)?bf(fp(routedOut)+fp(shared)*mx::sigmoid(fp(sharedGate))):bf(routedOut+bf(shared*bf(mx::sigmoid(fp(sharedGate)))))):bf(routedOut+shared*mx::sigmoid(sharedGate));bool deferredCommit=getenv("VERIFY_COMMIT_ASYNC");if(deferredCommit)mx::async_eval(result);else{mx::eval(result);if(!getenv("VERIFY_COMMIT_LOCAL_WAIT"))mx::synchronize();}
  auto completion=result.event();
  auto dualComputed=std::chrono::steady_clock::now();
  std::set<int>wanted(order.begin(),order.end());std::vector<int>free;for(auto it=c.slots.begin();it!=c.slots.end();){if(!wanted.count(it->first)){free.push_back(it->second);it=c.slots.erase(it);}else ++it;}
  std::vector<std::pair<int,int>> installs;for(int e:order)if(!c.slots.count(e)){int slot=free.back();free.pop_back();installs.emplace_back(e,slot);c.slots[e]=slot;}
  auto upOwner=*c.gpuUp,downOwner=*c.gpuDown;auto up=upOwner.data<uint8_t>(),down=downOwner.data<uint8_t>();
  // Capture the event by value: the worker never mutates MLX array descriptors.
  // Keep source bytes and bank owners alive until GPU readers have completed.
  uint64_t retained=0;for(auto&[_,b]:cold)retained+=b.first.size()+b.second.size();if(q3Experts&&verificationCommitBytes.load()+retained>256ull*1024*1024)finishVerificationCommits();auto pending=verificationCommitBytes.fetch_add(retained)+retained;auto peak=verificationCommitPeak.load();while(peak<pending&&!verificationCommitPeak.compare_exchange_weak(peak,pending)){}
  auto commit=[this,retained,completion,cold=std::move(cold),installs=std::move(installs),upOwner,downOwner,up,down]()mutable{if(completion.valid())completion.wait();for(auto[e,slot]:installs){auto&b=cold.at(e);memcpy(up+size_t(slot)*expertUpBytes,b.first.data(),expertUpBytes);memcpy(down+size_t(slot)*expertDownBytes,b.second.data(),expertDownBytes);}cold.clear();installs.clear();verificationCommitBytes.fetch_sub(retained);};
  if(deferredCommit)verificationCommits.push_back(verificationCommitPool.submit(std::move(commit)));else commit();
  std::vector<int>keys(hot);for(auto[e,slot]:c.slots)keys[slot]=e;c.gpuIDs=A(keys.data(),{hot},mx::int32);c.queue=order;c.misses+=misses;
  if(detailed)std::cerr<<"VERIFY_MOE "<<J{{"layer",i},{"position",pos},{"router",std::chrono::duration<double>(profileLocal-profileStart).count()},{"cpu_route",std::chrono::duration<double>(profilePlan-profileLocal).count()},{"shared",std::chrono::duration<double>(profileShared-profilePlan).count()},{"load",std::chrono::duration<double>(dualLoaded-profileShared).count()},{"experts",std::chrono::duration<double>(dualComputed-dualLoaded).count()},{"commit",std::chrono::duration<double>(std::chrono::steady_clock::now()-dualComputed).count()}}.dump()<<std::endl;
  return result;
 }
 std::map<int,int>slots;V ups,downs;auto start=std::chrono::steady_clock::now();
 for(int e:needed){slots[e]=int(ups.size());auto found=c.slots.find(e);if(found!=c.slots.end()){ups.push_back(cut(*c.gpuUp,found->second*expertUpBytes,(found->second+1)*expertUpBytes));downs.push_back(cut(*c.gpuDown,found->second*expertDownBytes,(found->second+1)*expertDownBytes));}else{auto bytes=reads.at(e).get();if(bytes.direct){ups.push_back(bytes.direct->first);downs.push_back(bytes.direct->second);}else{ups.push_back(w.packed(bytes.first));downs.push_back(w.packed(bytes.second));}}}
 readWait+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
 auto profileRead=std::chrono::steady_clock::now();
 for(auto&e:selected)e=slots.at(e);
 auto ids=A(selected.data(),{n,10},mx::int32);auto mix=fp(bf(A(weights.data(),{n,10},mx::float32)));
 int expertCount=int(needed.size());std::vector<int>mapping(expertCount*n),counts(expertCount);
 for(int t=0;t<n;t++)for(int j=0;j<10;j++){int e=selected[t*10+j];mapping[e*n+counts[e]++]=t*10+j;}
 bool matrix=q3Experts?n>=8:n>=8&&!(getenv("SWE_PREFILL_EXACT")&&atoi(getenv("SWE_PREFILL_EXACT")));
 const bool weightedHalf=q3Experts&&matrix&&layerMajorActive&&!aneExperts&&!getenv("Q3_LAYER_BUFFER_KERNELS")&&getenv("Q3_PREFILL_WEIGHTED_HALF");
 A out(0.f);std::optional<A> weighted;
 auto weightedGather=[&](const A&values,const std::vector<int>&restore){std::vector<int>inverse(n*10);for(int row=0;row<int(restore.size());row++)inverse.at(restore[row])=row;return kb.call(weightedHalf?"q3_prefill_sum_weighted_half":q3Experts?"q3_gpu_weighted_gather":"swe_prefill_weighted_gather",{values,A(inverse.data(),{n*10},mx::int32),mix},{{n,2560}},{mx::float32},{n*2560/4,1,1},{256,1,1},{{"N",n},{"M",2560}})[0];};
 auto profileExperts=std::chrono::steady_clock::now();
 if(aneExperts&&layerMajorActive){std::vector<int>physicalIDs;physicalIDs.reserve(selected.size());std::vector<int>slotToExpert(expertCount);for(int e:needed)slotToExpert[slots.at(e)]=c.slots.at(e);for(int e:selected)physicalIDs.push_back(slotToExpert.at(e));weighted=aneExperts(*c.gpuUp,*c.gpuDown,x,physicalIDs,mix);if(getenv("BENCH_ANE_GPU_COMBINE")&&!getenv("BENCH_COREAI_EXPERT_ACCUMULATE")){if(weighted->shape(0)!=n*10)throw std::runtime_error("ANE raw expert output shape mismatch");std::vector<int>identity(n*10);std::iota(identity.begin(),identity.end(),0);weighted=weightedGather(*weighted,identity);}
 }else if(matrix&&layerMajorActive&&((q3Experts&&!getenv("Q3_LAYER_BUFFER_KERNELS"))||(prefillTensor()&&getenv("SWE_EXPERT_FULLBANK"))||getenv("SWE_EXPERT_SIMD_BANK"))){
  bool simdBank=q3Experts||getenv("SWE_EXPERT_SIMD_BANK");
  int tile=getenv("SWE_EXPERT_TILE")?atoi(getenv("SWE_EXPERT_TILE")):(q3Experts?16:32);
  int simdRows=q3Experts?(tile<=16?64:32):(getenv("SWE_EXPERT_RM32")?32:64);
  if(q3Experts&&tile>32)throw std::runtime_error("Q3 bank tile exceeds iPhone threadgroup memory budget");
  if(simdRows==32&&!q3Experts&&!getenv("SWE_EXPERT_REUSE_SCRATCH"))throw std::runtime_error("RM32 requires scratch reuse");
  bool fused=!simdBank&&!getenv("SWE_UNFUSED_EXPERTS");
  std::vector<int>offset(expertCount),physical,tiles,restore;int total=0;
  if(tile!=8&&tile!=16&&tile!=32&&tile!=64)throw std::runtime_error("Bad expert tile");if(tile==64&&(!simdBank||(!getenv("SWE_EXPERT_BK64")&&simdRows!=32)))throw std::runtime_error("Expert tile64 requires BK64 or RM32");
  for(int e:needed)physical.push_back(c.slots.at(e));
  for(int e=0;e<expertCount;e++){offset[e]=total;total+=counts[e];for(int t=0;t<counts[e];t++)restore.push_back(mapping[e*n+t]);for(int t=0;t<counts[e];t+=tile){tiles.push_back(e);tiles.push_back(t);}}
  if(getenv("MILLIE_LAYOUT_PROFILE"))std::cerr<<"EXPERT_LAYOUT "<<J{{"layer",i},{"position",pos},{"tokens",n},{"used_experts",std::count_if(counts.begin(),counts.end(),[](int c){return c>0;})},{"assignments",total},{"tiles",tiles.size()/2},{"tile_size",tile},{"padded_assignments",tiles.size()/2*tile}}.dump()<<std::endl;
  auto mg=A(mapping.data(),{expertCount,n},mx::int32),cg=A(counts.data(),{expertCount},mx::int32),og=A(offset.data(),{expertCount},mx::int32),pg=A(physical.data(),{expertCount},mx::int32),tg=A(tiles.data(),{int(tiles.size()/2),2},mx::int32);
  auto project=[&](const A&bank,const A&input,int rows,int cols,bool split){if(getenv("MILLIE_PREFILL_COMPARE")&&pos<512&&(i==0||i==7||i==23||i==47))compareExpertArithmetic(*this,i,bank,input,rows,cols,split,n,total,tile,mg,cg,og,pg,tg,counts,offset,physical,mapping);std::vector<std::pair<std::string,mx::fast::TemplateArg>>args{{"N",n},{"M",rows},{"K",cols},{"SPLIT",split},{"BN",tile},{"RM",simdBank?simdRows:128}};if(simdBank)args.push_back({"TK",!q3Experts&&getenv("SWE_EXPERT_BK64")?72:136});else args.insert(args.end(),{{"BK",32},{"NT",256},{"CARRY",true}});V projectInputs{bank,input,mg,cg,og,pg,tg};if(weightedHalf&&split)projectInputs.push_back(mix);return kb.call(weightedHalf&&split?"q3_prefill_weighted_half_bank":q3Experts?"expert_q3_matrix_bank":simdBank?(getenv("SWE_EXPERT_BK64")?"swe_prefill_simd_bank_bk64":getenv("SWE_EXPERT_REUSE_SCRATCH")?"swe_prefill_simd_bank_reuse":"swe_prefill_simd_bank"):(split||!fused)?"swe_prefill_bank_buffers":"swe_prefill_bank_swiglu",projectInputs,{{total,!fused||split?rows:rows/2}},{q3Experts&&split&&!weightedHalf?mx::float32:mx::float16},{rows/(simdBank?simdRows:128)*(simdBank?simdRows*4:256),int(tiles.size()/2),1},{simdBank?simdRows*4:256,1,1},args)[0];};
  auto act=project(*c.gpuUp,mx::astype(x,mx::float16),1280,2560,false);
  if(!fused){auto split=mx::split(act,2,-1);act=mx::astype((q3Experts?q3SiluHalf(split[0]):silu(split[0]))*split[1],mx::float16);}
  if(getenv("MILLIE_ACTIVATION_COMPARE")&&pos<512&&(i==0||i==7||i==23||i==47))compareExpertActivation(*this,i,*c.gpuUp,mx::astype(x,mx::float16),n,total,tile,mg,cg,og,pg,tg);
  if(getenv("SWE_EXPERT_STAGE_EVAL"))mx::eval(act);
  auto values=project(*c.gpuDown,act,2560,640,true);
  if(q3Experts||getenv("SWE_WEIGHTED_GATHER"))weighted=weightedGather(values,restore);else out=kb.call("swe_prefill_scatter",{values,A(restore.data(),{n*10},mx::int32)},{{n,10,2560}},{mx::float16},{n*10*2560,1,1},{256,1,1},{{"N",n}})[0];
 }else if(matrix){
  // Read immutable expert buffers directly: no full temporary weight-bank copy.
  V pieces;std::vector<int>restore;
  
  std::vector<int> execution;for(int e=0;e<expertCount;e++)if(counts[e])execution.push_back(e);
  std::stable_sort(execution.begin(),execution.end(),[&](int a,int b){return counts[a]>counts[b];});
  for(int first=0;first<int(execution.size());first+=16){
   std::vector<int>map(16*n),count(16),offset(16);int total=0,maxCount=0;V wu,wd;
   for(int e=0;e<16;e++){
    int global=execution[std::min(first+e,int(execution.size())-1)];wu.push_back(ups[global]);wd.push_back(downs[global]);offset[e]=total;
    if(first+e>=int(execution.size()))continue;count[e]=counts[global];maxCount=std::max(maxCount,count[e]);
    for(int j=0;j<count[e];j++){map[e*n+j]=mapping[global*n+j];restore.push_back(map[e*n+j]);}total+=count[e];
   }
   if(!total)continue;
   auto mg=A(map.data(),{16,n},mx::int32),cg=A(count.data(),{16},mx::int32),og=A(offset.data(),{16},mx::int32);
   int q3Rows=getenv("MAC_Q3_PREFILL_ROWS")?atoi(getenv("MAC_Q3_PREFILL_ROWS")):64;if(q3Rows!=16&&q3Rows!=32&&q3Rows!=64)throw std::runtime_error("Q3 prefill row tile must be16,32,64");
   bool tensor=!q3Experts&&prefillTensor();int simdBK=getenv("SWE_SIMD_BK")?atoi(getenv("SWE_SIMD_BK")):128;if(q3Experts)simdBK=128;if(simdBK!=32&&simdBK!=64&&simdBK!=128)throw std::runtime_error("Invalid SIMD BK");
   int tile=maxCount<=8?8:maxCount<=16||!tensor?16:32;
   if(const char*option=getenv("SWE_EXPERT_TILE")){int value=atoi(option);if(value!=8&&value!=16&&value!=32)throw std::runtime_error("Bad expert tile");tile=value;}
   auto project=[&](V weights,const A&input,int rows,int cols,bool split){weights.push_back(input);weights.push_back(mg);weights.push_back(cg);weights.push_back(og);std::vector<std::pair<std::string,mx::fast::TemplateArg>> args{{"N",n},{"M",rows},{"K",cols},{"SPLIT",split},{"BN",tile},{"RM",tensor?128:(q3Experts?q3Rows:64)}};if(tensor){args.insert(args.end(),{{"BK",32},{"NT",256},{"CARRY",true}});}else{args.push_back({"TK",simdBK+8});if(simdBK!=128)args.push_back({"BK",simdBK});}bool fused=tensor&&!split&&!getenv("SWE_UNFUSED_EXPERTS");return kb.call(q3Experts?"expert_q3_matrix_buffers":fused?"swe_prefill_tensor_swiglu":tensor?"swe_prefill_tensor_buffers":simdBK==128?"swe_prefill_matrix_buffers":getenv("SWE_SIMD_CARRY")?"swe_prefill_matrix_small_carry":"swe_prefill_matrix_small_bk",weights,{{total,fused?rows/2:rows}},{q3Experts&&split?mx::float32:mx::float16},{q3Experts?rows*4:rows/(tensor?128:64)*256,(maxCount+tile-1)/tile,16},{q3Experts?q3Rows*4:256,1,1},args)[0];};
   auto gu=project(wu,mx::astype(x,mx::float16),1280,2560,false);A act=gu;if(!tensor||getenv("SWE_UNFUSED_EXPERTS")){auto split=mx::split(gu,2,-1);act=mx::astype((q3Experts?q3SiluHalf(split[0]):silu(split[0]))*split[1],mx::float16);}pieces.push_back(project(wd,act,2560,640,true));
  }
  if(int(restore.size())!=n*10)throw std::runtime_error("Incomplete prefill expert map");
  if(q3Experts||getenv("SWE_WEIGHTED_GATHER"))weighted=weightedGather(mx::concatenate(pieces,0),restore);else out=kb.call("swe_prefill_scatter",{mx::concatenate(pieces,0),A(restore.data(),{n*10},mx::int32)},{{n,10,2560}},{mx::float16},{n*10*2560,1,1},{256,1,1},{{"N",n}})[0];
 }else{
  auto up=skipping?mx::concatenate(ups):*c.gpuUp,down=skipping?mx::concatenate(downs):*c.gpuDown;
  auto project=[&](const A&packed,const A&input,int rows,int cols,int stride,bool split){if(q3Experts)return kb.call("expert_q3_batch",{packed,ids,input},{{n,10,rows}},{mx::float32},{rows*32,n*10,1},{128,1,1},{{"M",rows},{"K",cols},{"STRIDE",stride},{"SPLIT",split}})[0];return kb.call("tern_grouped_10_1_1_0",{packed,ids,input},{{n,10,rows}},{mx::float32},{rows*32,n*10,1},{128,1,1},{{"M",rows},{"K",cols},{"L",4},{"STRIDE",stride},{"SPLIT",split}})[0];};
  auto gu=mx::astype(project(up,mx::astype(x,mx::float16),1280,2560,expertUpBytes,false),mx::float16);auto split=mx::split(gu,2,-1);
  auto act=mx::astype((q3Experts?q3SiluHalf(split[0]):silu(split[0]))*split[1],mx::float16);out=mx::astype(project(down,act,2560,640,expertDownBytes,true),mx::float16);
 }
 auto routedOut=bf(weighted?*weighted:mx::sum(fp(out)*mx::reshape(mix,{n,10,1}),1));auto result=gpuFused(1)?bf(fp(routedOut)+fp(shared)*mx::sigmoid(fp(sharedGate))):bf(routedOut+(q3Experts?bf(shared*bf(mx::sigmoid(fp(sharedGate)))):shared*mx::sigmoid(sharedGate)));
 // During layer-major prefill, the immutable full bank stays resident while
 // the small logical cache trajectory remains identical to streaming prefill.
 if(layerMajorActive){c.queue=order;c.misses+=misses;
  if(detailed){mx::eval(result);mx::synchronize();auto end=std::chrono::steady_clock::now();
   std::vector<int>hist(6);for(int count:counts)if(count)hist[count<=8?0:count<=16?1:count<=32?2:count<=64?3:count<=128?4:5]++;
   std::cerr<<"MOE_DETAIL "<<J{{"layer",i},{"position",pos},{"tokens",n},{"router",std::chrono::duration<double>(profileLocal-profileStart).count()},{"cpu_route",std::chrono::duration<double>(profilePlan-profileLocal).count()},{"shared",std::chrono::duration<double>(profileShared-profilePlan).count()},{"bank_setup",std::chrono::duration<double>(profileExperts-profileShared).count()},{"experts_and_combine",std::chrono::duration<double>(end-profileExperts).count()},{"expert_token_histogram",hist}}.dump()<<std::endl;
  }
  return result;}
 // Immutable arrays retain the old slabs until their dependent kernels finish.
 V keepUp,keepDown;std::vector<int>keys(order.begin(),order.end());c.slots.clear();
 for(int e:keys){c.slots[e]=int(keepUp.size());keepUp.push_back(ups[slots.at(e)]);keepDown.push_back(downs[slots.at(e)]);}
 auto finalUp=skipping?mx::concatenate(keepUp):*c.gpuUp,finalDown=skipping?mx::concatenate(keepDown):*c.gpuDown;mx::async_eval({result,finalUp,finalDown});
 c.gpuUp=finalUp;c.gpuDown=finalDown;c.gpuIDs=A(keys.data(),{hot},mx::int32);c.queue=order;c.misses+=misses;
 if(detailed){mx::eval({result,finalUp,finalDown});mx::synchronize();}
 if(getenv("SWE_PREFILL_PROFILE")||detailed){auto end=std::chrono::steady_clock::now();std::cerr<<"PREFILL_MOE "<<J{{"layer",i},{"tokens",n},{"experts",needed.size()},{"read_experts",reads.size()},{"wait_local",std::chrono::duration<double>(profileLocal-profileStart).count()},{"cpu_route",std::chrono::duration<double>(profilePlan-profileLocal).count()},{"plan",std::chrono::duration<double>(profilePlan-profileStart).count()},{"read_shared",std::chrono::duration<double>(profileRead-profilePlan).count()},{"compute",std::chrono::duration<double>(end-profileRead).count()},{"synchronized",detailed}}.dump()<<"\n";}
 return result;
}

A Model::prefillChunk(const std::vector<int>&tokens,bool logits){
 if(mappedExperts)throw std::runtime_error("Mapped backend prototype requires layer-major prefill or a restored prefix");
 finishVerificationCommits();struct CommitGuard{Model&m;~CommitGuard(){m.verificationCommitPool.drain();}}commitGuard{*this};
 int n=int(tokens.size());V embeddings;std::map<int,A> unique;for(int token:tokens){if(!unique.count(token))unique.emplace(token,w.row(P+"embed_tokens.weight",token));embeddings.push_back(mx::tile(imageEmbeddings.count(pos+int(embeddings.size()))?imageEmbeddings.at(pos+int(embeddings.size())):unique.at(token),{4}));}
 auto x=mx::stack(embeddings);std::optional<A>admission;std::future<PrefillReads>pendingReads;
 for(int i=0;i<48;i++){
  releaseCacheOnPressure();if(cancel&&cancel->load())throw std::runtime_error("Cancelled during prefill");
  if(i==1){if(getenv("SWE_SERIAL_PLE")){V ys;for(int t=0;t<n;t++){history.push_back(tokens[t]);ys.push_back(ple(row(x,t)));}x=mx::stack(ys);}else x=batchPle(x,tokens);}
  auto layerStart=std::chrono::steady_clock::now();
  auto p=P+"layers."+std::to_string(i)+".";
  if(kvBatchEarly&&i%4==2)kvEarly(i+1,x);auto h=batchHC(x,p+"attn_hyper_connection");if(batchKVEnter&&i%4==3)batchKVEnter(i);auto a=[&](){try{return batchAttention(h[0],i);}catch(const std::exception&e){throw std::runtime_error("Batch attention layer="+std::to_string(i)+" pos="+std::to_string(pos)+": "+e.what());}}();
  if(getenv("SWE_PREFILL_DETAIL"))mx::eval(a);auto attentionDone=std::chrono::steady_clock::now();
  x=combineResidual(x,a,h[1]);
  PrefillReads readyReads;if(pendingReads.valid())readyReads=pendingReads.get();
  std::optional<A>next;
  if(skipping&&i<47){auto dest=P+"layers."+std::to_string(i+1)+".";auto z=batchHC(x,dest+"mlp_hyper_connection",false)[0];
   next=fp(batchLinear(z,dest+"mlp.gate"))+mx::matmul(mx::matmul(fp(z),mx::transpose(w.get(dest+"mlp.skip_router_lora_A.weight"))),mx::transpose(w.get(dest+"mlp.skip_router_lora_B.weight")));mx::async_eval(*next);if(!getenv("SWE_NO_PREFETCH"))pendingReads=prefetchExperts(i+1,*next);}
  h=batchHC(x,p+"mlp_hyper_connection");auto early=!skipping?A(0.f):admission?*admission:batchLinear(h[0],p+"mlp.gate");
  auto y=[&](){try{return batchMoe(h[0],i,early,std::move(readyReads));}catch(const std::exception&e){throw std::runtime_error("Batch experts layer="+std::to_string(i)+" pos="+std::to_string(pos)+": "+e.what());}}();x=combineResidual(x,y,h[1]);
  V done{x};for(auto&[_,v]:states[i])done.push_back(v);if(!getenv("VERIFY_COALESCE")||n>5)mx::async_eval(done);admission=next;
  if(batchKVExit&&i%4==3){mx::eval(done);batchKVExit(i);}
  if(getenv("SWE_PREFILL_PROFILE"))std::cerr<<"PREFILL_LAYER "<<J{{"layer",i},{"tokens",n},{"attention",std::chrono::duration<double>(attentionDone-layerStart).count()},{"seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-layerStart).count()}}.dump()<<"\n";
 }
 pos+=n;if(!logits){finishVerificationCommits();return A(0.f);}
 if(getenv("VERIFY_ALL")){auto mixed=batchHC(x,P+"hyper_connection_mixer",false)[0];auto full=fp(batchLinear(mixed,"lm_head"));auto out=mx::slice(full,{0,0},{n,248320});V done{out};for(auto&st:states)for(auto&[_,v]:st)done.push_back(v);mx::eval(done);finishVerificationCommits();return out;}
 auto mixed=hc(row(x,n-1),P+"hyper_connection_mixer",false)[0];auto out=fp(cut(lin(mixed,"lm_head"),0,248320));mx::eval(out);finishVerificationCommits();return out;
}

A Model::prefill(const std::vector<int>&tokens,int chunk){
 if(chunk==0)chunk=hot>=128&&prefillTensor()?512:64;
 if(tokens.empty()||chunk<1||chunk>4096||pos+tokens.size()>MaxContext)throw std::runtime_error("Invalid prefill length/chunk");
 struct RestoreCache {size_t previous;~RestoreCache(){mx::set_cache_limit(previous);}} cacheGuard{mx::set_cache_limit(size_t(getenv("SWE_PREFILL_CACHE_MIB")?atoi(getenv("SWE_PREFILL_CACHE_MIB")):128)*1024*1024)};
 if(tokens.size()<32&&chunk>1)chunk=1;
 A out(0.f);if(prefillProgress)prefillProgress(0,int(tokens.size()));
 for(size_t start=0;start<tokens.size();start+=chunk){size_t end=std::min(tokens.size(),start+chunk);
  if(end-start==1)out=step(tokens[start],end==tokens.size());
  else out=prefillChunk(std::vector<int>(tokens.begin()+start,tokens.begin()+end),end==tokens.size());
  if(prefillProgress)prefillProgress(int(end),int(tokens.size()));
 }
 return out;
}
}
