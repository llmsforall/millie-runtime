#pragma once
// Causal QSA indexer with optional multimodal positions, following the kit's
// Qwen4ExpTextQSAIndexer: four-token pooling, 512 blocks plus current tail.
namespace nm {
inline A qsaNorm(const A&x,const A&weight){auto y=fp(x);return bf(y*mx::rsqrt(mx::mean(y*y,-1,true)+A(1e-6f))*(fp(weight)+A(1.f)));}
inline A qsaRope(const A&x,int position,const RopePositions* positions=nullptr){
 auto f=ropeFreq();
 auto angle=mx::reshape(ropeAngles(position,1,1,positions),{32});auto c=rotaryCos(angle),s=rotarySin(angle);
 auto a=cut(x,0,32,x.ndim()-1),b=cut(x,32,64,x.ndim()-1);
 return bf(mx::concatenate({a*c-b*s,b*c+a*s,cut(x,64,x.shape(-1),x.ndim()-1)},-1));
}
// Pool complete four-token blocks together. Selection remains causal even
// though all index keys for this chunk are appended before attention.
inline void qsaAppendBatch(const A&projection,const A&kw,std::map<std::string,A>&state,int position,const RopePositions* positions=nullptr){
 auto raw=cut(projection,512,640,1);int tail=0;
 if(state.count("index_tail")){tail=state.at("index_tail").shape(0);raw=mx::concatenate({state.at("index_tail"),raw},0);}
 int blocks=raw.shape(0)/4,complete=blocks*4;
 if(blocks){
  auto pooled=bf(mx::mean(fp(mx::reshape(cut(raw,0,complete),{blocks,4,128})),1));
  auto normalized=qsaNorm(pooled,kw);
  auto f=ropeFreq();
  auto angle=ropeAngles(position-tail,blocks,4,positions);
  auto c=rotaryCos(angle),sn=rotarySin(angle),a=cut(normalized,0,32,1),b=cut(normalized,32,64,1);
  auto keys=bf(mx::concatenate({a*c-b*sn,b*c+a*sn,cut(normalized,64,128,1)},-1));
  if(state.count("index_keys"))keys=mx::concatenate({state.at("index_keys"),keys},0);
  state.insert_or_assign("index_keys",keys);
 }
 if(complete<raw.shape(0))state.insert_or_assign("index_tail",cut(raw,complete,raw.shape(0)));else state.erase("index_tail");
}
// Pooling has appended all keys for the chunk, but each query may select
// only blocks completed at its own position. Future block scores are masked.
inline A qsaSelectBatch(const A&projection,const A&qw,const A&keys,int position,KernelBank&kb,const RopePositions* positions=nullptr){
 int n=projection.shape(0),blocks=keys.shape(0);
 // Bound long-context score intermediates to at most 16 query positions.
 if(n>16){V chunks;for(int at=0;at<n;at+=16)chunks.push_back(qsaSelectBatch(cut(projection,at,std::min(at+16,n)),qw,keys,position+at,kb,positions));return mx::concatenate(chunks,0);}

 auto q=qsaNorm(mx::reshape(cut(projection,0,512,1),{n,4,128}),qw);
 auto f=ropeFreq();
 auto angle=mx::reshape(ropeAngles(position,n,1,positions),{n,1,32});
 auto c=rotaryCos(angle),sn=rotarySin(angle),a=cut(q,0,32,2),b=cut(q,32,64,2);
 q=bf(mx::concatenate({a*c-b*sn,b*c+a*sn,cut(q,64,128,2)},-1));
 // Match the original split-K FP32 GEMM: two 64-feature accumulations,
 // followed by their sum. A single 128-feature reduction changes top-k ties.
 auto products=kb.call("swe_qsa_batch_scores",{fp(q),keys},{{n,4,blocks}},{mx::float32},{((blocks+7)/8)*32,n,1},{32,1,1})[0];
 auto scores=mx::sum(mx::maximum(products,A(0.f)),1)/A(float(std::sqrt(128.)));
 auto completed=mx::reshape(mx::floor_divide(mx::arange(position,position+n,1,mx::int32)+A(1,mx::int32),A(4,mx::int32)),{n,1});
 scores=mx::where(mx::reshape(mx::arange(blocks,mx::int32),{1,blocks})<completed,scores,A(-INFINITY));
 return mx::sort(mx::astype(cut(mx::argsort(-scores,-1),0,512,1),mx::int32),-1);
}
inline std::optional<A> qsaUpdate(const A&projection,const A&qw,const A&kw,std::map<std::string,A>&state,int position,J*timing=nullptr,KernelBank*bank=nullptr,const RopePositions* positions=nullptr){
 using Clock=std::chrono::steady_clock;auto tick=Clock::now();
 auto mark=[&](const char*name,const V&values){if(timing){mx::eval(values);auto now=Clock::now();(*timing)[name]=std::chrono::duration<double,std::milli>(now-tick).count();tick=now;}};
 auto raw=mx::reshape(cut(projection,512,640),{1,128});
 if(state.count("index_tail"))raw=mx::concatenate({state.at("index_tail"),raw},0);
 if(raw.shape(0)==4){
  auto pooled=bf(mx::mean(fp(raw),0));auto key=mx::reshape(qsaRope(qsaNorm(pooled,kw),position-3,positions),{1,128});
  if(state.count("index_keys"))key=mx::concatenate({state.at("index_keys"),key},0);
  state.insert_or_assign("index_keys",key);state.erase("index_tail");
 }else state.insert_or_assign("index_tail",raw);
 if(timing){V values;for(auto&[name,a]:state)if(name.find("index_")==0)values.push_back(a);mark("index_append_ms",values);}
 if(position+1<=2048)return std::nullopt;
 auto q=qsaRope(qsaNorm(mx::reshape(cut(projection,0,512),{4,128}),qw),position,positions);
 A products(0);
 if(bank&&(!getenv("SWE_INDEX_SCORES")||atoi(getenv("SWE_INDEX_SCORES")))){
  int blocks=state.at("index_keys").shape(0);
  // Same split-K FP32 accumulations as the established batch scorer. Read
  // BF16 keys directly rather than materializing a full FP32 key-cache copy.
  products=mx::reshape(bank->call("swe_qsa_batch_scores",{fp(q),state.at("index_keys")},{{1,4,blocks}},{mx::float32},{((blocks+7)/8)*32,1,1},{32,1,1})[0],{4,blocks});
 }else products=mx::matmul(fp(q),mx::transpose(fp(state.at("index_keys"))));
 auto scores=mx::sum(mx::maximum(products,A(0.f)),0)/A(float(std::sqrt(128.)));
 mark("index_scores_ms",{scores});
 auto blocks=mx::sort(mx::astype(cut(mx::argsort(-scores),0,512),mx::int32));
 auto ids=mx::reshape(mx::reshape(blocks,{512,1})*A(4,mx::int32)+mx::arange(0,4,1,mx::int32),{-1});
 int complete=(position+1)/4*4;if(complete<position+1)ids=mx::concatenate({ids,mx::arange(complete,position+1,1,mx::int32)},0);
 mark("index_select_ms",{ids});
 return ids;
}
}
