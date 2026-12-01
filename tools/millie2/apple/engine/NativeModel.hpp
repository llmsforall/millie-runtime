#pragma once
#include <string_view>
#include <initializer_list>
#include <mlx/mlx.h>
#include "YarnFrequencies.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <unordered_map>
#include <mutex>
#include <thread>
#include <pthread.h>
#include <chrono>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#ifndef MILLIE_MAPPED_RESIDENCY_FIX
#define MILLIE_MAPPED_RESIDENCY_FIX 0
#endif
namespace nm {
namespace mx=mlx::core;
using A=mx::array; using J=nlohmann::json; using V=std::vector<A>;
inline thread_local std::function<A(const A&,const A&)> aneDense;
inline thread_local std::function<A(const A&,const A&,int,int)> anePackedDense;
inline thread_local std::function<V(const A&,const A&,const A&,const A&,bool)> aneHC;
inline thread_local std::function<void()> anePrefillDone;
inline thread_local std::function<V(const A&,const std::string&,bool)> aneHCConstant;
inline thread_local std::function<A(const A&,const A&,const A&,const A&,int,bool)> aneAttention;
inline thread_local std::function<V(const V&)> aneDelta;
inline thread_local std::function<V(const V&,int)> aneFullDelta;
inline thread_local std::function<V(const V&,int)> aneProjectedAttention;
inline thread_local std::function<A(const A&,const A&,const A&,const std::vector<int>&,const A&)> aneExperts;
inline thread_local std::function<void(int)> aneLayer;
inline std::atomic<bool> memoryPressure{false};
inline void releaseCacheOnPressure(){if(memoryPressure.exchange(false)){mx::set_cache_limit(0);mx::clear_cache();mx::set_cache_limit(size_t(std::clamp(getenv("BENCH_RECOVERY_CACHE_MIB")?atoi(getenv("BENCH_RECOVERY_CACHE_MIB")):64,0,64))*1024*1024);}}
inline constexpr int MaxContext=1048576;
inline const std::string P="model.language_model.";
inline A bf(const A&x){return mx::astype(x,mx::bfloat16);}
inline A fp(const A&x){return mx::astype(x,mx::float32);}
inline bool gpuFused(int bit){const char*v=getenv("Q3_GPU_FUSED_OPS");return v&&(atoi(v)&bit);}
inline A silu(const A&x){if(getenv("Q3_GPU_SILU")){auto f=fp(x);return mx::astype(f*mx::sigmoid(f),x.dtype());}return x*mx::sigmoid(x);}
inline A q3SiluHalf(const A&x){return mx::astype(fp(x)*mx::sigmoid(fp(x)),mx::float16);}
inline A cut(const A&x,int a,int b,int axis=0){auto st=mx::Shape(x.ndim(),0),en=x.shape();st[axis]=a;en[axis]=b;return mx::slice(x,st,en);}
// A saved attention cache must use the same rotary basis throughout its lifetime.
inline float &requestYarnFactor() {
 static float factor=[] {
  const char *setting=getenv("MILLIE_YARN_FACTOR");
  float value=setting?std::stof(setting):1.f;
  if(value!=1.f && value!=2.f && value!=4.f) throw std::runtime_error("YaRN factor must be 1, 2 or 4");
  return value;
 }();
 return factor;
}
inline float yarnFactor(){return requestYarnFactor();}
inline A ropeFreq(){if(yarnFactor()!=1.f)return A(yarnFactor()==2.f?YarnFreq2:YarnFreq4,{32},mx::float32);return mx::exp(-mx::arange(0,64,2,mx::float32)/A(64.f)*A(float(std::log(1e7))));}
using RopePositions=std::vector<std::array<int,3>>;
inline A ropeAngles(int start,int count=1,int stride=1,const RopePositions*positions=nullptr){
 if(!positions||positions->empty())return mx::reshape(mx::arange(start,start+count*stride,stride,mx::float32),{count,1})*ropeFreq();
 std::vector<float> values(count*32);int end=std::max({positions->back()[0],positions->back()[1],positions->back()[2]})+1;
 for(int t=0;t<count;t++){int index=start+t*stride;std::array<int,3> xyz=index<int(positions->size())?positions->at(index):std::array<int,3>{end+index-int(positions->size()),end+index-int(positions->size()),end+index-int(positions->size())};for(int j=0;j<32;j++){int axis=(j%3==1&&j<33)?1:(j%3==2&&j<30)?2:0;values[t*32+j]=xyz[axis];}}
 return A(values.data(),{count,32},mx::float32)*ropeFreq();
}
inline float ropeScale(){return yarnFactor()==1.f?1.f:float(1.+.1*std::log(yarnFactor()));}
inline A rotaryCos(const A&angle){return bf(mx::cos(angle)*A(ropeScale()));}
inline A rotarySin(const A&angle){return bf(mx::sin(angle)*A(ropeScale()));}
inline J json(const std::string&p){std::ifstream f(p);if(!f)throw std::runtime_error("Missing "+p);return J::parse(f);}
class Pool {
 std::vector<std::thread> workers;std::deque<std::function<void()>> jobs;std::mutex mu;std::condition_variable cv;bool stop=false;int active=0;
 public:explicit Pool(int n){for(int i=0;i<n;i++)workers.emplace_back([this]{if(getenv("BENCH_WORKER_QOS")&&atoi(getenv("BENCH_WORKER_QOS")))pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);for(;;){std::function<void()>job;{std::unique_lock l(mu);cv.wait(l,[&]{return stop||!jobs.empty();});if(stop&&jobs.empty())return;job=std::move(jobs.front());jobs.pop_front();++active;}job();{std::lock_guard l(mu);--active;}cv.notify_all();}});}
 void drain(){std::unique_lock l(mu);cv.wait(l,[&]{return jobs.empty()&&active==0;});}
 ~Pool(){shutdown();}
 void shutdown(){{std::lock_guard l(mu);stop=true;}cv.notify_all();for(auto&t:workers)if(t.joinable())t.join();}
 template<class F>auto submit(F f){using R=decltype(f());auto task=std::make_shared<std::packaged_task<R()>>(std::move(f));auto future=task->get_future();{std::lock_guard l(mu);jobs.emplace_back([task]{(*task)();});}cv.notify_one();return future;}
};
struct KernelBank {
 int q4group=std::clamp(getenv("BENCH_Q4_GROUP")?atoi(getenv("BENCH_Q4_GROUP")):128,32,512);
 int terngroup=std::clamp(getenv("BENCH_TERN_GROUP")?atoi(getenv("BENCH_TERN_GROUP")):128,32,512);
 bool fuseMixer=getenv("BENCH_FUSE_MIXER")&&atoi(getenv("BENCH_FUSE_MIXER"));
 bool q4mixer=getenv("BENCH_Q4_MIXER")&&atoi(getenv("BENCH_Q4_MIXER"));
 std::string q4Variant=getenv("BENCH_Q4_VARIANT")?getenv("BENCH_Q4_VARIANT"):"";
 bool q4unroll=getenv("BENCH_Q4_UNROLL")&&atoi(getenv("BENCH_Q4_UNROLL"));
 std::string ternVariant=getenv("BENCH_TERN_VARIANT")?getenv("BENCH_TERN_VARIANT"):"";
 std::string ternKernel(bool slab)const{return std::string(slab?"tern_grouped_10_1_0_0":"tern_grouped_10_0_0_0")+(ternVariant.empty()?"":"_"+ternVariant);}
 struct Q4Setting{std::string kernel;int group,lanes,rows;};
 std::unordered_map<uint64_t,Q4Setting>q4Settings;
 void setQ4Tuning(const J&configuration){q4Settings.clear();for(auto&[shape,t]:configuration.items()){auto split=shape.find('x');int m=std::stoi(shape.substr(0,split)),k=std::stoi(shape.substr(split+1));q4Settings.emplace((uint64_t(m)<<32)|uint32_t(k),Q4Setting{t.at("kernel").get<std::string>(),t.at("group").get<int>(),t.value("lanes",32),t.value("rows_per_warp",1)});}}
 std::map<std::string,mx::fast::CustomKernelFunction> fs;
 std::string prefillKernelAssets;std::once_flag prefillKernelInit;
 explicit KernelBank(const std::string&dir):prefillKernelAssets(dir){if(getenv("BENCH_Q4_TUNING")&&atoi(getenv("BENCH_Q4_TUNING")))setQ4Tuning(json(dir+(atoi(getenv("BENCH_Q4_TUNING"))==3?"/q4-tuning-v3.json":atoi(getenv("BENCH_Q4_TUNING"))==2?"/q4-tuning-v2.json":"/q4-tuning.json")));auto j=json(dir+"/kernels.json");
 if(getenv("Q3_GPU_Q8_BF16")){for(auto&[name,spec]:j.items())if(name.rfind("swe_q8_",0)==0){
  auto replace=[](std::string value,const std::string&from,const std::string&to){size_t at=0;while((at=value.find(from,at))!=std::string::npos){value.replace(at,from.size(),to);at+=to.size();}return value;};
  spec["header"]=replace(spec.value("header",std::string()),"return float(half(","return float(bfloat(");
  spec["source"]=replace(spec.at("source").get<std::string>(),"float(half(q[","float(bfloat(q[");
 }}
 if(getenv("Q3_GPU_CONV"))j["swe_prefill_conv4"]["source"]=R"CONV(
uint ix=thread_position_in_grid.x;if(ix>=N*10240)return;
uint t=ix/10240,c=ix%10240;float acc=0.f;
for(uint k=0;k<4;k++)acc=fma(float(seq[(t+k)*10240+c]),float(weight[c*4+k]),acc);
out[ix]=acc;
)CONV";
 if(getenv("Q3_GPU_CONV_ROUNDED"))j["swe_prefill_conv4"]["source"]=R"CONVPTX(
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
uint ix=thread_position_in_grid.x;if(ix>=N*10240)return;
uint t=ix/10240,c=ix%10240;float acc=0.f;
for(uint k=0;k<4;k++){bfloat product=bfloat(float(seq[(t+k)*10240+c])*float(weight[c*4+k]));acc=acc+float(product);}
out[ix]=bfloat(acc/(1.f+exp2(-acc*1.4426950216293335f)));
)CONVPTX";
 if(getenv("Q3_EXPERT_U16_PREFILL"))for(const char*name:{"expert_q3_matrix_buffers","expert_q3_matrix_bank"})j[name]=j.at(std::string(name)+"_u16");
 if(getenv("Q3_PREFILL_WEIGHTED_HALF")){
  auto spec=j.at("expert_q3_matrix_bank");std::string source=spec.at("source");
  const std::string before="uint index=uint(offsets[e])+token0+t;out[index*M+row0+row]=result[j];";
  auto at=source.find(before);if(at==std::string::npos||source.find(before,at+1)!=std::string::npos)throw std::runtime_error("Weighted-half bank source mismatch");
  source.replace(at,before.size(),"uint index=uint(offsets[e])+token0+t;uint original=uint(mapping[e*N+token0+t]);out[index*M+row0+row]=half(result[j]*float(half(mix[original])));");
  auto names=spec.at("input_names").get<std::vector<std::string>>();names.push_back("mix");spec["input_names"]=names;spec["source"]=source;j["q3_prefill_weighted_half_bank"]=spec;
  auto gather=j.at("q3_gpu_weighted_gather");source=gather.at("source");
  const std::string fp="device const float4* v=(device const float4*)values;";at=source.find(fp);if(at==std::string::npos)throw std::runtime_error("Weighted-half gather type mismatch");source.replace(at,fp.size(),"device const half4* v=(device const half4*)values;");
  const std::string product="float4(half4(v[uint(inverse[t*10+e])*(M/4)+col]*float(half(mix[t*10+e]))))";at=source.find(product);if(at==std::string::npos)throw std::runtime_error("Weighted-half gather product mismatch");source.replace(at,product.size(),"float4(v[uint(inverse[t*10+e])*(M/4)+col])");
  gather["source"]=source;j["q3_prefill_sum_weighted_half"]=gather;
 }
 if(getenv("Q3_EXPERT_U16_DECODE"))for(const char*name:{"expert_q3_decode","expert_q3_batch"})j[name]=j.at(std::string(name)+"_u16");
 {
  auto spec=j.at("expert_q3_batch");std::string source=spec.at("source");
  const std::string before="device const uchar* weights = w + uint(ids[expert]) * STRIDE;";
  auto at=source.find(before);if(at==std::string::npos||source.find(before,at+1)!=std::string::npos)throw std::runtime_error("Q3 dual kernel source mismatch");
  source.replace(at,before.size(),"uint slot=uint(ids[expert]);device const uchar* weights=slot<C?w+slot*STRIDE:cold+(slot-C)*STRIDE;");
  spec["source"]=source;spec["input_names"]={"w","cold","ids","x"};j["expert_q3_batch_dual"]=spec;
 }
 if(getenv("Q3_VERIFY_EXPERT_REUSE")){
  auto spec=j.at("expert_q3_batch");std::string source=spec.at("source");
  auto replace=[&](const std::string&old,const std::string&value){auto at=source.find(old);if(at==std::string::npos||source.find(old,at+1)!=std::string::npos)throw std::runtime_error("Expert reuse kernel source mismatch");source.replace(at,old.size(),value);};
  replace("device const uchar* weights = w + uint(ids[expert]) * STRIDE;","uint slot=uint(physical[expert]);device const uchar* weights=slot<C?w+slot*STRIDE:cold+(slot-C)*STRIDE;");
  replace("const uint input_base = SPLIT ? expert * K : (expert / 10) * K;","");
  replace("float sum = 0;","float sum[N];for(uint use=0;use<N;use++)sum[use]=0.f;");
  replace("uint x_base = input_base + g * 128 + (lane % 4) * 32;","uint x_offset=g*128+(lane%4)*32;");
  replace("float dot = 0; float group_scale=scale_at(superblock,group%32);","float dot[N];for(uint use=0;use<N;use++)dot[use]=0.f;float group_scale=scale_at(superblock,group%32);");
  replace("dot += float(half(float(value)*group_scale)) * float(x[x_base + octet * 8 + j]);","float coefficient=float(half(float(value)*group_scale));\n#pragma unroll\nfor(uint use=0;use<N;use++)if(use<uint(counts[expert])){uint original=uint(mapping[expert*N+use]);uint input_base=(SPLIT?original:original/10)*K;dot[use]+=coefficient*float(x[input_base+x_offset+octet*8+j]);}");
  replace("sum += dot;","for(uint use=0;use<N;use++)sum[use]+=dot[use];");
  replace("sum = simd_sum(sum);\nif (lane == 0) out[expert * M + row] = sum;","for(uint use=0;use<N;use++)if(use<uint(counts[expert])){float reduced=simd_sum(sum[use]);if(lane==0)out[(uint(offsets[expert])+use)*M+row]=reduced;}");
  if(!getenv("Q3_VERIFY_REUSE_ARRAY")){
   replace("float sum[N];for(uint use=0;use<N;use++)sum[use]=0.f;","float4 sumA=float4(0.f);float sumB=0.f;");
   replace("float dot[N];for(uint use=0;use<N;use++)dot[use]=0.f;float group_scale=scale_at(superblock,group%32);","float4 dotA=float4(0.f);float dotB=0.f;float group_scale=scale_at(superblock,group%32);");
   replace("dot[use]+=coefficient*float(x[input_base+x_offset+octet*8+j]);","if(use<4)dotA[use]+=coefficient*float(x[input_base+x_offset+octet*8+j]);else dotB+=coefficient*float(x[input_base+x_offset+octet*8+j]);");
   replace("for(uint use=0;use<N;use++)sum[use]+=dot[use];","sumA+=dotA;sumB+=dotB;");
   replace("float reduced=simd_sum(sum[use]);","float reduced=simd_sum(use<4?sumA[use]:sumB);");
  }
  replace("for (uint g = lane / 4; g < K / 128; g += 8) {","uint4 inputBasesA=uint4(0);uint inputBaseB=0;\n#pragma unroll\nfor(uint use=0;use<N;use++)if(use<uint(counts[expert])){uint original=uint(mapping[expert*N+use]);uint computed=(SPLIT?original:original/10)*K;if(use<4)inputBasesA[use]=computed;else inputBaseB=computed;}\nfor (uint g = lane / 4; g < K / 128; g += 8) {");
  replace("uint original=uint(mapping[expert*N+use]);uint input_base=(SPLIT?original:original/10)*K;","uint input_base=use<4?inputBasesA[use]:inputBaseB;");
  spec["source"]=source;spec["input_names"]={"w","cold","x","mapping","counts","offsets","physical"};j["q3_verify_reuse_weights"]=spec;
  auto scatter=j.at("swe_prefill_scatter");std::string scatterSource=scatter.at("source");size_t scatterAt=0;int replacedRows=0;
  while((scatterAt=scatterSource.find("2560",scatterAt))!=std::string::npos){scatterSource.replace(scatterAt,4,"M");scatterAt++;replacedRows++;}
  if(replacedRows!=4)throw std::runtime_error("Generic expert scatter source mismatch");scatter["source"]=scatterSource;j["q3_verify_scatter_rows"]=scatter;
  if(getenv("Q3_VERIFY_PRODUCT_HALF")){
   auto weighted=spec;std::string weightedSource=source;
   const std::string store="out[(uint(offsets[expert])+use)*M+row]=reduced;";auto storeAt=weightedSource.find(store);
   if(storeAt==std::string::npos||weightedSource.find(store,storeAt+1)!=std::string::npos)throw std::runtime_error("Weighted reuse epilogue mismatch");
   weightedSource.replace(storeAt,store.size(),"out[(uint(offsets[expert])+use)*M+row]=half(reduced*float(half(mix[uint(mapping[expert*N+use])])));");
   auto weightedNames=weighted.at("input_names").get<std::vector<std::string>>();weightedNames.push_back("mix");weighted["input_names"]=weightedNames;weighted["source"]=weightedSource;j["q3_verify_weighted_reuse"]=weighted;
   auto gather=j.at("q3_gpu_weighted_gather");std::string sumSource=gather.at("source");
   const std::string type="device const float4* v=(device const float4*)values;";auto typeAt=sumSource.find(type);if(typeAt==std::string::npos)throw std::runtime_error("Half product sum type mismatch");sumSource.replace(typeAt,type.size(),"device const half4* v=(device const half4*)values;");
   const std::string product="float4(half4(v[uint(inverse[t*10+e])*(M/4)+col]*float(half(mix[t*10+e]))))";auto productAt=sumSource.find(product);if(productAt==std::string::npos)throw std::runtime_error("Half product sum expression mismatch");sumSource.replace(productAt,product.size(),"float4(v[uint(inverse[t*10+e])*(M/4)+col])");
   gather["source"]=sumSource;j["q3_verify_sum_half_products"]=gather;
  }


 }
 if(getenv("BENCH_MAP_EXPERTS")&&atoi(getenv("BENCH_MAP_EXPERTS"))){
  auto spec=j.at("expert_q3_decode");std::string source=spec.at("source");std::string before="device const uchar* weights = w + uint(ids[expert]) * STRIDE;";auto at=source.find(before);if(at==std::string::npos||source.find(before,at+1)!=std::string::npos)throw std::runtime_error("Mapped expert kernel source mismatch");
  std::string choose="uint physical=uint(ids[expert]);if(physical/16!=HALF){if(lane==0)out[expert*M+row]=0.f;return;}device const uchar* weights;switch(physical%16){";std::vector<std::string>names;
  for(int k=0;k<16;k++){names.push_back("w"+std::to_string(k));choose+="case "+std::to_string(k)+":weights=w"+std::to_string(k)+";break;";}choose+="default:weights=w0;break;}";source.replace(at,before.size(),choose);names.push_back("ids");names.push_back("x");spec["source"]=source;spec["input_names"]=names;j["expert_q3_decode_views"]=spec;
 }
 for(auto&[name,s]:j.items()){std::string source=s["source"];if(getenv("BENCH_Q4_FACTORED")&&(name=="native_q4_mv_1"||name=="native_q4_mv_unroll"||name=="swe_prefill_q4")){source="if constexpr(M<100000){\n"+std::string(R"FACTOR(uint lane=thread_position_in_grid.x%32,row=thread_position_in_grid.x/32,e=thread_position_in_grid.y;
if(row>=M)return;float sum=0;
for(uint g=lane;g<K/16;g+=32){uint group=row*(K/16)+g;device const uchar*s=w0+(group/32)*290;float scale=scale_at(s,group%32);device const uchar*c=s+34+(group%32)*8;float dot=0;
#pragma unroll
for(uint j=0;j<8;j++){uint ix=(SPLIT?e*K:0)+g*16+2*j;dot+=(float(c[j]&15)-7.5f)*float(x[ix])+(float(c[j]>>4)-7.5f)*float(x[ix+1]);}
sum+=dot*scale;}sum=simd_sum(sum);if(lane==0)out[e*M+row]=sum;
)FACTOR")+"\n}else{\n"+source+"\n}";}if(getenv("SWE_TENSOR_ZERO")){std::string needle="auto accum=mm.template get_destination_cooperative_tensor<decltype(tA),decltype(tB),float>();";auto at=source.find(needle);if(at!=std::string::npos)source.insert(at+needle.size(),"\n#pragma unroll\nfor(uint z=0;z<accum.get_capacity();z++)if(accum.is_valid_element(z))accum[z]=0.0f;\n");}fs.emplace(name,mx::fast::metal_kernel(name,s["input_names"].get<std::vector<std::string>>(),s["output_names"].get<std::vector<std::string>>(),source,s["header"]));}}
 V call(std::string name,V inputs,std::vector<mx::Shape> shapes,std::vector<mx::Dtype> types,std::tuple<int,int,int> grid,std::tuple<int,int,int> group,std::vector<std::pair<std::string,mx::fast::TemplateArg>> args={}){auto it=fs.find(name);if(it==fs.end())throw std::runtime_error("Missing Metal kernel: "+name);return it->second(inputs,shapes,types,grid,group,args,std::nullopt,false,mx::Device::gpu);}
 A q4(const A&w,const A&x,int m,int k){int persistent=getenv("BENCH_Q4_PERSISTENT_ROWS")?atoi(getenv("BENCH_Q4_PERSISTENT_ROWS")):0;if(persistent>0){int rows=std::min(m,std::clamp(persistent,4,8192));return mx::reshape(call("native_q4_mv_persistent",{w,x},{{1,m}},{mx::float32},{rows*32,1,1},{q4group,1,1},{{"M",m},{"K",k},{"SPLIT",false},{"ROW_STRIDE",rows}})[0],{m});}bool tuned=q4mixer&&(((m==320||m==324)&&k==10240)||(m==10240&&k==320));std::string name=!q4Variant.empty()?"native_q4_mv_1_"+q4Variant:(q4unroll||tuned)?"native_q4_mv_unroll":"native_q4_mv_1";int group=tuned?512:q4group,lanes=32,rows=1;if(!q4Settings.empty()){auto found=q4Settings.find((uint64_t(m)<<32)|uint32_t(k));if(found!=q4Settings.end()){const auto&t=found->second;name=t.kernel;group=t.group;lanes=t.lanes;rows=t.rows;}}return mx::reshape(call(name,{w,x},{{1,m}},{mx::float32},{m*lanes/rows,1,1},{group,1,1},{{"M",m},{"K",k},{"SPLIT",false}})[0],{m});}

 A tern(V ws,const A&x,int m,int k,bool split){ws.push_back(x);return call(ternKernel(false),ws,{{10,m}},{mx::float32},{m*32,10,1},{terngroup,1,1},{{"M",m},{"K",k},{"L",4},{"SPLIT",split}})[0];}
};
struct Weights {
 bool cacheReads=false;std::mutex readCacheMutex;std::map<std::tuple<std::string,uint64_t,uint64_t>,std::vector<uint8_t>> readCache;
 std::function<A(const A&,const A&,int,int,const std::string&)> sparseLinear;
 int fd=-1;J manifest,layouts;KernelBank&kb;std::map<std::string,A> loaded;Pool io;std::atomic<uint64_t>bytes{0},alignedSlabExtraBytes{0};
 Weights(std::string path,std::string assets,KernelBank&k,bool buffered):manifest(json(assets+"/manifest.json")),layouts(manifest["tensors"]),kb(k),io(std::clamp(getenv("BENCH_READERS")?atoi(getenv("BENCH_READERS")):8,1,16)){fd=open(path.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("Cannot open model: "+path);struct stat st{};fstat(fd,&st);if(uint64_t(st.st_size)!=manifest["file_bytes"].get<uint64_t>())throw std::runtime_error("Model size mismatch");if(!buffered&&fcntl(fd,F_NOCACHE,1)<0)throw std::runtime_error("F_NOCACHE failed");}
 ~Weights(){io.shutdown();if(fd>=0)close(fd);}
 std::vector<uint8_t> read(std::string name,uint64_t offset=0,uint64_t size=0){auto d=layouts.at(name);uint64_t length=d["nbytes"];if(!size)size=length-offset;if(offset>length||size>length-offset)throw std::runtime_error("Tensor bounds "+name+" offset="+std::to_string(offset)+" size="+std::to_string(size)+" length="+std::to_string(length));auto cacheKey=std::make_tuple(name,offset,size);if(cacheReads){std::lock_guard<std::mutex> lock(readCacheMutex);auto it=readCache.find(cacheKey);if(it!=readCache.end())return it->second;}std::vector<uint8_t>b(size);uint64_t at=d["offset"].get<uint64_t>()+offset,done=0;
 if(size>=65536 && getenv("BENCH_ALIGNED_READS") && atoi(getenv("BENCH_ALIGNED_READS"))){
  uint64_t base=at&~uint64_t(16383),end=std::min((at+size+16383)&~uint64_t(16383),manifest["file_bytes"].get<uint64_t>()),length=end-base;
  void*ptr=nullptr;if(posix_memalign(&ptr,16384,length))throw std::bad_alloc();std::unique_ptr<uint8_t,decltype(&free)>buf(static_cast<uint8_t*>(ptr),free);
  while(done<length){auto n=pread(fd,buf.get()+done,length-done,base+done);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("Aligned model read failed "+name);done+=n;}
  memcpy(b.data(),buf.get()+(at-base),size);bytes+=size;if(cacheReads){std::lock_guard<std::mutex> lock(readCacheMutex);readCache[cacheKey]=b;}return b;
 }
 while(done<size){auto n=pread(fd,b.data()+done,size-done,at+done);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("Model read failed "+name);done+=n;}bytes+=size;if(cacheReads){std::lock_guard<std::mutex> lock(readCacheMutex);readCache[cacheKey]=b;}return b;}
 void readInto(const std::string&name,uint64_t offset,uint64_t size,uint8_t*dest){
  const auto &d=layouts.at(name);uint64_t length=d.at("nbytes");
  if(offset>length||size>length-offset)throw std::runtime_error("Slab read bounds");
  uint64_t at=d.at("offset").get<uint64_t>()+offset,done=0;
  if(const char*option=getenv("MAC_ALIGNED_SLAB_READS")){
   // F_NOCACHE can otherwise bounce unaligned expert extents through the
   // kernel. Each IO worker reuses one aligned buffer, then copies exact bytes
   // into the existing persistent GPU slot. Routing and slab lifetime unchanged.
   size_t alignment=std::strtoull(option,nullptr,10);
   if(alignment==1)alignment=getpagesize();
   if(alignment!=512&&alignment!=4096&&alignment!=16384)throw std::runtime_error("Unsupported aligned read size");
   uint64_t begin=at&~uint64_t(alignment-1),end=std::min((at+size+alignment-1)&~uint64_t(alignment-1),manifest.at("file_bytes").get<uint64_t>());
   size_t count=end-begin;
   struct Scratch{void*p=nullptr;size_t capacity=0,alignment=0;~Scratch(){free(p);}};
   static thread_local Scratch scratch;
   if(scratch.capacity<count||scratch.alignment!=alignment){void*p=nullptr;if(posix_memalign(&p,alignment,count))throw std::bad_alloc();free(scratch.p);scratch.p=p;scratch.capacity=count;scratch.alignment=alignment;}
   while(done<count){auto n=pread(fd,static_cast<uint8_t*>(scratch.p)+done,count-done,begin+done);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("Aligned slab read failed");done+=n;}
   memcpy(dest,static_cast<uint8_t*>(scratch.p)+(at-begin),size);bytes+=size;alignedSlabExtraBytes+=count-size;return;
  }
  while(done<size){auto n=pread(fd,dest+done,size-done,at+done);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("Slab read failed");done+=n;}bytes+=size;
 }
 A readPacked(std::string name,uint64_t offset,uint64_t size){auto d=layouts.at(name);uint64_t length=d["nbytes"];if(offset>length||size>length-offset)throw std::runtime_error("Direct read bounds");auto buffer=mx::allocator::malloc(size);if(!buffer.ptr())throw std::bad_alloc();A result(buffer,{int(size)},mx::uint8);auto dest=static_cast<uint8_t*>(buffer.raw_ptr());uint64_t at=d["offset"].get<uint64_t>()+offset,done=0;while(done<size){auto n=pread(fd,dest+done,size-done,at+done);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("Direct expert read failed");done+=n;}bytes+=size;return result;}
 std::function<void(void*)>mappedBufferAdded,mappedBufferRemoving;
 std::function<void(void*,void*,size_t)>mappedBufferAdoptMapping;
 A mappedRange(const std::string&name,uint64_t relative,uint64_t size){
  if(!MILLIE_MAPPED_RESIDENCY_FIX)throw std::runtime_error("Mapped experts require corrected residency allocator");
  auto d=layouts.at(name);uint64_t tensor=d.at("nbytes"),start=d.at("offset"),total=manifest.at("file_bytes");if(!size||relative>tensor||size>tensor-relative||start>total||tensor>total-start)throw std::runtime_error("Mapped expert range bounds");
  uint64_t offset=start+relative;size_t page=getpagesize();uint64_t aligned=offset&~uint64_t(page-1);size_t delta=offset-aligned,length=(delta+size+page-1)&~(page-1);if(length>INT_MAX)throw std::runtime_error("Mapped expert range exceeds array limit");
  void*base=mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,off_t(aligned));if(base==MAP_FAILED)throw std::runtime_error("Mapped expert mmap failed");madvise(base,length,MADV_WILLNEED);volatile const uint8_t*data=(volatile const uint8_t*)base;uint8_t sink=0;for(size_t at=0;at<delta+size;at+=page)sink^=data[at];asm volatile("" : : "r"(sink) : "memory");
  auto buffer=mx::allocator::make_buffer(base,length);if(!buffer.ptr()){munmap(base,length);throw std::runtime_error("Mapped expert Metal registration failed");}std::optional<A>owner;bool adopted=false;
  try{if(mappedBufferAdoptMapping){mappedBufferAdoptMapping(buffer.ptr(),base,length);adopted=true;}owner.emplace(buffer,mx::Shape{int(length)},mx::uint8,[base,length,adopted,removing=mappedBufferRemoving](mx::allocator::Buffer b){if(removing)removing(b.ptr());mx::allocator::release(b);if(!adopted)munmap(base,length);});}catch(...){mx::allocator::release(buffer);if(!adopted)munmap(base,length);throw;}
  if(mappedBufferAdded)mappedBufferAdded(buffer.ptr());
  bytes+=size;if(!getenv("Q3_MAPPED_READY_VIEWS"))return cut(*owner,int(delta),int(delta+size));
  // Immutable mapped bytes are already CPU-ready. Share the same Data owner
  // and native-buffer lifetime without introducing an asynchronous Slice node.
  A view(mx::Shape{int(size)},mx::uint8,nullptr,{});
  view.copy_shared_buffer(*owner,mx::Strides{1},owner->flags(),size,int64_t(delta));
  view.set_status(A::Status::available);
  return view;
 }

 std::pair<A,A> mappedExpertPair(const std::string&upName,uint64_t upRelative,uint64_t upSize,const std::string&downName,uint64_t downRelative,uint64_t downSize){
  if(!MILLIE_MAPPED_RESIDENCY_FIX)throw std::runtime_error("Paired mapped experts require corrected external-buffer residency");
  const size_t page=getpagesize();
  struct Part {uint64_t aligned,size;size_t delta,length;};
  auto part=[&](const std::string&name,uint64_t relative,uint64_t size){
   auto d=layouts.at(name);uint64_t tensor=d.at("nbytes"),start=d.at("offset"),total=manifest.at("file_bytes");
   if(!size||size>uint64_t(INT_MAX)-2*page||relative>tensor||size>tensor-relative||start>total||tensor>total-start)throw std::runtime_error("Paired mapped expert bounds");
   uint64_t offset=start+relative,aligned=offset&~uint64_t(page-1);size_t delta=size_t(offset-aligned),length=(delta+size+page-1)&~(page-1);
   return Part{aligned,size,delta,length};
  };
  auto up=part(upName,upRelative,upSize),down=part(downName,downRelative,downSize);
  if(up.length>size_t(INT_MAX)-down.length)throw std::runtime_error("Paired mapped arena exceeds array limit");
  size_t length=up.length+down.length;
  void*base=mmap(nullptr,length,PROT_NONE,MAP_PRIVATE|MAP_ANON,-1,0);
  if(base==MAP_FAILED)throw std::runtime_error("Paired mapped arena reservation failed");
  auto fail=[&](const char*message){munmap(base,length);throw std::runtime_error(message);};
  if(mmap(base,up.length,PROT_READ,MAP_PRIVATE|MAP_FIXED,fd,off_t(up.aligned))!=base)fail("Paired up file mapping failed");
  void*downBase=static_cast<uint8_t*>(base)+up.length;
  if(mmap(downBase,down.length,PROT_READ,MAP_PRIVATE|MAP_FIXED,fd,off_t(down.aligned))!=downBase)fail("Paired down file mapping failed");
  madvise(base,length,MADV_WILLNEED);volatile const uint8_t*data=static_cast<volatile const uint8_t*>(base);uint8_t sink=0;
  for(size_t at=0;at<length;at+=page)sink^=data[at];asm volatile("" : : "r"(sink) : "memory");
  auto buffer=[&](){try{return mx::allocator::make_buffer(base,length);}catch(...){munmap(base,length);throw;}}();
  if(!buffer.ptr())fail("Paired mapped Metal registration failed");
  std::optional<A>owner;bool adopted=false;
  try{
   if(mappedBufferAdoptMapping){mappedBufferAdoptMapping(buffer.ptr(),base,length);adopted=true;}
   owner.emplace(buffer,mx::Shape{int(length)},mx::uint8,[base,length,adopted,removing=mappedBufferRemoving](mx::allocator::Buffer b){if(removing)removing(b.ptr());mx::allocator::release(b);if(!adopted)munmap(base,length);});
  }catch(...){mx::allocator::release(buffer);if(!adopted)munmap(base,length);throw;}
  if(mappedBufferAdded)mappedBufferAdded(buffer.ptr());
  auto view=[&](size_t offset,size_t size){
   if(!getenv("Q3_MAPPED_READY_VIEWS"))return cut(*owner,int(offset),int(offset+size));
   A result(mx::Shape{int(size)},mx::uint8,nullptr,{});result.copy_shared_buffer(*owner,mx::Strides{1},owner->flags(),size,int64_t(offset));result.set_status(A::Status::available);return result;
  };
  auto a=view(up.delta,upSize),b=view(up.length+down.delta,downSize);bytes+=upSize+downSize;
  return {std::move(a),std::move(b)};
 }
 A mappedPacked(const std::string&name){
  if(!MILLIE_MAPPED_RESIDENCY_FIX)throw std::runtime_error("Mapped dense weights require the external-buffer residency fix");
  auto d=layouts.at(name);uint64_t offset=d.at("offset"),size=d.at("nbytes");size_t page=getpagesize();uint64_t aligned=offset&~uint64_t(page-1);size_t delta=offset-aligned,length=(delta+size+page-1)&~(page-1);
  if(size==0||length>uint64_t(INT_MAX)||offset>manifest.at("file_bytes").get<uint64_t>()||size>manifest.at("file_bytes").get<uint64_t>()-offset)throw std::runtime_error("Mapped dense tensor bounds");
  void*base=mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,off_t(aligned));if(base==MAP_FAILED)throw std::runtime_error("Mapped dense weights mmap failed");
  madvise(base,length,MADV_WILLNEED);volatile const uint8_t*data=(volatile const uint8_t*)base;uint8_t sink=0;for(size_t at=0;at<delta+size;at+=page)sink^=data[at];asm volatile("" : : "r"(sink) : "memory");
  auto buffer=mx::allocator::make_buffer(base,length);if(!buffer.ptr()){munmap(base,length);throw std::runtime_error("Mapped dense Metal buffer failed");}
  A owner(buffer,{int(length)},mx::uint8,[base,length](mx::allocator::Buffer b){mx::allocator::release(b);munmap(base,length);});bytes+=size;return cut(owner,int(delta),int(delta+size));
 }
 A packed(const std::vector<uint8_t>&b){return A(b.data(),{int(b.size())},mx::uint8);}
 A get(std::string name){auto it=loaded.find(name);if(it!=loaded.end())return it->second;auto d=layouts.at(name);if(getenv("BENCH_MAP_DENSE")&&d["kind"]!="raw"){auto a=mappedPacked(name);mx::eval(a);loaded.emplace(name,a);return a;}auto b=read(name);A a(0);if(d["kind"]=="raw"){
  if(d["ggml_type"]=="F32"){auto sh=d["logical_shape"].get<std::vector<int>>();std::vector<float>v(b.size()/4);memcpy(v.data(),b.data(),b.size());a=A(v.data(),mx::Shape(sh.begin(),sh.end()),mx::float32);mx::eval(a);loaded.emplace(name,a);return a;}
  if(d["ggml_type"]!="BF16")throw std::runtime_error("Expected BF16 "+name);std::vector<float>values(b.size()/2);for(size_t i=0;i<values.size();i++){uint32_t u=(uint32_t(b[2*i])|uint32_t(b[2*i+1])<<8)<<16;memcpy(&values[i],&u,4);}auto sh=d["logical_shape"].get<std::vector<int>>();a=bf(A(values.data(),mx::Shape(sh.begin(),sh.end()),mx::float32));
 }else a=packed(b);mx::eval(a);loaded.emplace(name,a);return a;}
 A linear(const A&x,std::string name){auto d=layouts.at(name);if(d["kind"]=="raw")return bf(mx::matmul(x,mx::transpose(get(name))));if(sparseLinear)return bf(sparseLinear(get(name),x,d["logical_shape"][0],d["logical_shape"][1],name));return bf(kb.q4(get(name),x,d["logical_shape"][0],d["logical_shape"][1]));}
 A row(std::string name,uint64_t row,const std::vector<uint8_t>*preloaded=nullptr){auto d=layouts.at(name);int cols=d["logical_shape"][1],sw=d["super_weights"],sb=d["super_bytes"];uint64_t flat=row*cols,first=flat/sw,last=(flat+cols+sw-1)/sw;auto raw=packed(preloaded?*preloaded:read(name,first*sb,(last-first)*sb));return bf(kb.call("native_decode_"+d["kind"].get<std::string>(),{raw},{{cols}},{mx::float32},{cols,1,1},{256,1,1},{{"N",cols},{"OFFSET",int(flat-first*sw)}})[0]);}
 std::vector<int64_t> integers(std::string name){auto b=read(name);std::vector<int64_t>v(b.size()/8);memcpy(v.data(),b.data(),b.size());return v;}
};
struct Expert{A up,down;Expert(A a,A b):up(a),down(b){}};
struct Route{std::vector<std::pair<std::vector<uint8_t>,std::vector<uint8_t>>>stagedCold;std::optional<A> preparedUp,preparedDown;std::vector<int>preparedIDs;double prepareSeconds=0;std::vector<std::future<void>> slabReads,slabDownReads;double queueSeconds=0,evalSeconds=0;std::vector<std::pair<std::future<std::vector<uint8_t>>,std::future<std::vector<uint8_t>>>>splitReads;std::vector<std::future<std::pair<A,A>>>directReads;std::vector<int>ids;std::vector<float>weights;std::vector<int>cold;std::vector<std::future<std::pair<std::vector<uint8_t>,std::vector<uint8_t>>>>reads;};
struct Cache{std::map<int,int>slots;std::vector<int>freeSlots;std::optional<A>gpuUp,gpuDown,gpuIDs;std::deque<int>queue;std::map<int,Expert>data;uint64_t misses=0;};
struct PrefillExpertBuffers:std::pair<std::vector<uint8_t>,std::vector<uint8_t>>{
 std::optional<std::pair<A,A>> direct;
 PrefillExpertBuffers(std::pair<std::vector<uint8_t>,std::vector<uint8_t>> bytes):std::pair<std::vector<uint8_t>,std::vector<uint8_t>>(std::move(bytes)){}
 PrefillExpertBuffers(std::pair<A,A> arrays):direct(std::move(arrays)){}
};
using PrefillReads=std::map<int,std::future<PrefillExpertBuffers>>;
class Model {
 public:
 J layerPrefillMetrics=J::object();
 bool trackAgentRecurrence=false;
 std::function<void(int,const V&)> agentRecurrenceTrace;
 std::function<void(int,int,const A&,const A&,const A&)> agentCanonicalSink;
 RopePositions ropePositions;std::map<int,A> imageEmbeddings;
 A inputEmbedding(int token,int at){auto found=imageEmbeddings.find(at);return found==imageEmbeddings.end()?w.row(P+"embed_tokens.weight",token):found->second;}
 KernelBank kb;Weights w;int hot,pos=0;float bias;bool skipping,fixed;Pool coordinator{2};Pool verificationCommitPool{1};std::atomic<uint64_t> verificationCommitBytes{0},verificationCommitPeak{0},verificationReuseGroups{0},verificationReuseAssignments{0};std::vector<std::future<void>> verificationCommits;void finishVerificationCommits(){for(auto&f:verificationCommits)if(f.valid())f.get();verificationCommits.clear();}std::vector<Cache>caches{48};std::vector<std::map<std::string,A>>states{48};std::vector<int>history;std::vector<int64_t>mult,vsizes,offsets;std::vector<std::pair<uint64_t,std::string>>shards;
 std::map<std::string,A>combinedMixer;
 // Private decode diagnostics; empty callbacks/mode preserve the production path.
 std::function<void(const std::string&,const V&)> decodeStage;
 // Isolated fixed-history parity trial; default retains original arithmetic.
 bool diagnosticFP32AttentionGate=false;
 bool diagnosticDeltaCapture=false;
 bool diagnosticGPUExperts=false,diagnosticFusedShared=false;
 std::optional<V> diagnosticForcedExpertRouting;
 int diagnosticGPUPLE=0;
 bool diagnosticGDNSourceDecay=false;
 bool nativeGDNCore=true; // Validated shared prefill/decode recurrent arithmetic.
 int diagnosticGDNCoreHybrid=0; // Private decomposition:1readout-only,2state-only; boolabove must also be true.
 std::function<V(const V&)> deltaNativeReadoutOnlyFn,deltaNativeReadoutOnlyTraceFn,deltaNativeStateOnlyFn,deltaNativeStateOnlyTraceFn;
 std::function<V(const V&)> deltaSourceDecayFn,deltaSourceDecayTraceFn;
 std::optional<std::pair<A,A>> diagnosticGDNDecayTables; // Private compact metadata/data, never checkpointed.
 std::function<V(const V&)> deltaTableDecayFn,deltaTableDecayTraceFn;
 std::function<V(const V&)> deltaNativeCoreFn,deltaNativeCoreTraceFn,deltaNativeCoreTableFn,deltaNativeCoreTableTraceFn;
 A gateAttention(const A&y,const A&gate){return gpuFused(2)?bf(fp(y)*mx::sigmoid(fp(gate))):bf(y*attentionOutputGate(gate));}
 A attentionOutputGate(const A&gate){return diagnosticFP32AttentionGate?bf(mx::sigmoid(fp(gate))):mx::sigmoid(gate);}
 void markDecode(std::string_view name, const V &values) {
  if (decodeStage) decodeStage(std::string(name), values);
 }
 void markDecode(std::string_view name, std::initializer_list<A> values) {
  if (decodeStage) decodeStage(std::string(name), V(values));
 }
 std::string decodeRouteMode,decodeLocalRouterMode;
 bool decodeReuseIDs=false;bool decodeTightRouter=getenv("BENCH_TIGHT_ROUTER")&&atoi(getenv("BENCH_TIGHT_ROUTER"));std::vector<std::optional<A>>decodeRouterBanks{48};std::vector<std::vector<int>>decodeRouterBankIDs{48};
 std::map<std::pair<int,int>,std::vector<int>> decodeOracle,decodeAdmissionOracle;std::mutex decodeAdmissionOracleGate;
 std::function<A(std::string)> sparseHCUp;
 std::vector<std::vector<int>> decodeAdmission{48};
 std::vector<std::optional<A>> decodeEarlyLocal{48};
 J decodeRouteRecords=J::array();
 std::optional<A> decodePreparedUp,decodePreparedDown;std::vector<int>decodePreparedIDs;double decodePrepareSeconds=0;
 std::map<std::string,std::pair<A,std::vector<int>>>projections;
 std::function<V(const V&)> hcBaseFn,earlyBaseFn,hcTunedFn,earlyTunedFn;
 std::function<V(const V&)> hcFn,earlyFn,deltaFn,deltaTraceFn,actFn,reduceFn,gpuExpertActFn,gpuExpertReduceFn,batchHCFn,batchEarlyFn,batchDeltaFn,batchNativeDeltaFn,batchFixedMoeFn;
 std::function<void(int,int)> prefillProgress;
 std::function<void(int,const A&)> kvEarly;
 std::function<void(int,int)> kvBatchEarly;
 // Optional selection-query override; native indexer keys remain untouched.
 std::function<A(int,const A&)> prefillIndexerQueryOverride;
 std::function<void(int,const A&,const A&)> kvBatchCache;
 std::function<A(int,const A&,const A&,const A&,const A&)> kvAttention;
 std::atomic<bool>*cancel=nullptr;double readWait=0;
 bool coalesceEval=getenv("BENCH_COALESCE_EVAL")&&atoi(getenv("BENCH_COALESCE_EVAL"));
 bool profileDecode=getenv("BENCH_PROFILE_DECODE")&&atoi(getenv("BENCH_PROFILE_DECODE"));
 std::vector<std::future<void>> pendingDecodeDownReads;
 std::optional<V> macPreparedShared,macPreparedRouter;
 V macSharedExpert(const A&x,int i);
 J stepProfile=J::array();
 Model(std::string path,std::string assets,int hot_,float bias_,bool skip_=true,bool fixed_=false,bool buffered=false,std::atomic<bool>*cancel_=nullptr,const Model*sharedWeights=nullptr);
 ~Model(){verificationCommitPool.shutdown();coordinator.shutdown();w.io.shutdown();}
 void reset(){throw std::runtime_error("Recreate model to reset causal resident state");}
 A kvRotate(const A&x,int n){return kb.call("swe_hadamard",{fp(x)},{x.shape()},{mx::float32},{x.size(),1,1},{n,1,1},{{"N",n}})[0];}
 A kvOutput(const A&x){return getenv("Q3_GPU_Q8_BF16")?bf(kvRotate(bf(x),64)):kvRotate(x,64);}
 A kvPack(const A&x){auto shape=x.shape();shape.back()=shape.back()/32*34;return kb.call("swe_q8_pack",{fp(x)},{shape},{mx::uint8},{x.size()/32,1,1},{32,1,1},{{"B",int(x.size()/32)}})[0];}
 A kvAttend(const A&q,const A&k,const A&v){int t=k.shape(1),parts=(t+63)/64;auto partial=kb.call("swe_q8_attend",{fp(q),k,v,A({t},mx::int32)},{{24,parts,256},{24,parts}},{mx::float32,mx::float32},{parts*32,24,1},{32,1,1});partial.push_back(A({parts},mx::int32));return kb.call("swe_q8_merge",partial,{{24,256}},{mx::float32},{256,24,1},{32,1,1})[0];}
 A lin(const A&x,std::string name){return w.linear(x,name+".weight");}
 A norm(const A&x,std::string name,int group=0,bool shift=true){auto y=fp(x);if(group)y=mx::reshape(y,{-1,group});y=y*mx::rsqrt(mx::mean(y*y,-1,true)+A(1e-6f));return bf(mx::reshape(y,x.shape())*(fp(w.get(name+".weight"))+A(shift?1.f:0.f)));}
 A sparseLinearGroup(const A&wgt,const A&x,int rows,int cols,const std::string&key){return w.sparseLinear(wgt,x,rows,cols,key);}
 V group(const A&x,std::string prefix){auto [packed,lens]=projections.at(prefix);int cols=w.layouts[prefix+(prefix.find("shared_expert")!=std::string::npos?"gate_proj":"in_proj_qkv")+".weight"]["logical_shape"][1];int rows=std::accumulate(lens.begin(),lens.end(),0);auto a=bf(w.sparseLinear?sparseLinearGroup(packed,x,rows,cols,prefix):kb.q4(packed,x,rows,cols));std::vector<int>ends;int sum=0;for(int i=0;i<int(lens.size())-1;i++){sum+=lens[i];ends.push_back(sum);}return mx::split(a,mx::Shape(ends.begin(),ends.end()),0);}
 V gpuHC(const A&x,const std::string&p,bool inject);
 A combineResidual(const A&x,const A&block,const A&injection){
  const int n=x.size()/10240;
  if(getenv("Q3_GPU_RESIDUAL_FMA")){
   if(!getenv("Q3_GPU_HC"))throw std::runtime_error("FP32 residual FMA requires GPU HC injection arithmetic");
   return kb.call("q3_residual_fma",{x,block,fp(injection)},{x.shape()},{mx::bfloat16},{n*10240,1,1},{256,1,1})[0];
  }
  return bf(x+mx::reshape(mx::reshape(injection,{n,4,1})*mx::reshape(block,{n,1,2560}),x.shape()));
 }

 std::function<V(const V&)> compiledGpuHC,compiledGpuEarly;
 V compiledPLEMix(const A&x,const A&projected,const A&value);
 V hc(const A&x,std::string p,bool inject=true){if(getenv("Q3_GPU_HC"))return gpuHC(x,p,inject);V v{x,w.get(p+".hc_norm.weight"),w.get(p+".input_mix_weight_down.weight"),sparseHCUp?sparseHCUp(p+".input_mix_weight_up.weight"):w.get(p+".input_mix_weight_up.weight")};if(inject){if(kb.fuseMixer)v[2]=combinedMixer.at(p);v.push_back(w.get(p+".block_inject_weight.weight"));return hcFn(v);}return earlyFn(v);}
 A rope(const A&x){auto angle=mx::reshape(ropeAngles(pos,1,1,&ropePositions),{32});auto c=rotaryCos(angle),s=rotarySin(angle);markDecode("sparse_rope_coefficients",{c,s});auto a=cut(x,0,32,x.ndim()-1),b=cut(x,32,64,x.ndim()-1);if(getenv("Q3_GPU_ROPE")){a=fp(a);b=fp(b);c=fp(c);s=fp(s);}return bf(mx::concatenate({a*c-b*s,b*c+a*s,cut(x,64,x.shape(-1),x.ndim()-1)},-1));}
 bool parallelPle=getenv("BENCH_PARALLEL_PLE")&&atoi(getenv("BENCH_PARALLEL_PLE"));
 A prefill(const std::vector<int>&tokens,int chunk=0);
 std::map<std::uintptr_t,A> layerDenseWeights;uint64_t denseReuseHits=0,denseReuseMisses=0,densePeakBytes=0;
 int poolPolicy=0;double poolRouteSeconds=0,poolLoadSeconds=0;uint64_t poolReadExperts=0,poolPrefetched=0,poolReadyAtEntry=0,poolLateLoads=0;A pooledMoe(const A&x,int i,const A&admission,PrefillReads reads);
 std::function<void(int)> batchKVEnter,batchKVExit;std::function<void(int)> layerPrefillComplete,layerPrefillEnter;bool prefillNoDecodeCache=false;std::function<void(const A&)> layerPrefillReady;
 bool layerMajorActive=false;
 A prefillLayerMajor(const std::vector<int>&tokens,int chunk);
 A prefillChunk(const std::vector<int>&tokens,bool logits);
 A batchLinear(const A&x,const std::string&name);A batchPacked(const A&w,const A&x,int rows,int cols);
 V batchGroup(const A&x,const std::string&prefix);V batchHC(const A&x,const std::string&p,bool inject=true);
 A batchPle(const A&x,const std::vector<int>&tokens);
 A batchAttention(const A&x,int i);A batchMoe(const A&x,int i,const A&admission,PrefillReads reads={});
 std::future<PrefillReads> prefetchExperts(int i,const A&admission);
 A ple(const A&x);A attention(const A&x,int i);A moe(const A&x,int i,Route r);A localExperts(const A&x,int i);A step(int token,bool logits=true);
 std::string expertName(int layer,bool down){return P+"layers."+std::to_string(layer)+".mlp.experts."+(down?"down_proj":"gate_up_proj");}
 bool mappedExperts=getenv("BENCH_MAP_EXPERTS")&&atoi(getenv("BENCH_MAP_EXPERTS"));
 void buildMappedExpertCache(int i,const std::vector<int>&ids);
 A projectMappedExperts(int i,const A&ids,const A&input,int rows,int cols,bool split);
 std::function<A(int,const A&,const A&,int,int,bool)>mappedExpertProjection;
 bool q3Experts=false;
 int expertUpBytes=641600,expertDownBytes=320800;
 std::pair<std::vector<uint8_t>,std::vector<uint8_t>>readExpert(int i,int e){return {w.read(expertName(i,false),uint64_t(e)*expertUpBytes,expertUpBytes),w.read(expertName(i,true),uint64_t(e)*expertDownBytes,expertDownBytes)};}
 PrefillExpertBuffers readPrefillExpert(int i,int e){
  if(getenv("MAC_PREFILL_DIRECT")&&skipping&&!fixed&&!poolPolicy&&!getenv("VERIFY_HOT_DUAL")){
   auto read=[&](bool down){size_t bytes=down?expertDownBytes:expertUpBytes;auto b=mx::allocator::malloc(bytes);if(!b.ptr())throw std::bad_alloc();A out(b,{int(bytes)},mx::uint8);w.readInto(expertName(i,down),uint64_t(e)*bytes,bytes,static_cast<uint8_t*>(b.raw_ptr()));return out;};
   return std::make_pair(read(false),read(true));
  }
  return readExpert(i,e);
 }
 std::function<std::pair<A,A>(int,int)>mappedExpertReader;
 std::pair<A,A>readMappedExpert(int i,int e){if(mappedExpertReader)return mappedExpertReader(i,e);return {w.mappedRange(expertName(i,false),uint64_t(e)*expertUpBytes,expertUpBytes),w.mappedRange(expertName(i,true),uint64_t(e)*expertDownBytes,expertDownBytes)};}
 std::function<void(int)>diagnosticExpertOracleSchedule;
 std::function<void(int,const std::vector<int>&,const std::vector<int>&)>diagnosticExpertOracleValidate;
 std::function<std::future<void>(int,int,int)>diagnosticExpertOracleClaim;
 std::function<void(int,int,int)>nativeSlabPairRead; // Optional transport; unchanged routing/math.
 bool diagnosticFrozenExpertPool=false; // Only enabled after normal prefill.
 bool slab=true;
 bool directSlabReads=getenv("BENCH_DIRECT_SLAB")&&atoi(getenv("BENCH_DIRECT_SLAB"));
 bool directReads=getenv("BENCH_DIRECT_READS")&&atoi(getenv("BENCH_DIRECT_READS"));
 Route routeCPU(int i,A ids,A raw);std::future<Route> begin(int i,const A&logits);Route normal(int i,const A&logits){return begin(i,logits).get();}
};
}
