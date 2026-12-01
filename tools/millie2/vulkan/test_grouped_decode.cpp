#include "Compute.hpp"
#include <nlohmann/json.hpp>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>
using J=nlohmann::json;
#include "PackedReference.hpp"
int main(int argc,char**argv){try{
 if(argc!=6)throw std::runtime_error("Usage: test-grouped-decode DEVICE SHADER MODEL MANIFEST TENSOR");
 std::ifstream mf(argv[4]);J manifest=J::parse(mf);auto t=manifest.at("tensors").at(argv[5]);auto shape=t.at("logical_shape").get<std::vector<uint32_t>>();bool tern=t.at("kind")=="ternary";if(!tern&&t.at("kind")!="q4")throw std::runtime_error("Unsupported tensor kind");
 uint32_t rows=shape[shape.size()-2],cols=shape.back(),experts=tern?10:1,stride=tern?t.at("bytes_per_expert").get<uint32_t>():0,split=tern&&std::string(argv[5]).find("down_proj")!=std::string::npos;
 uint64_t size=t.at("nbytes");std::vector<uint8_t> weights(size+4,0);std::ifstream f(argv[3],std::ios::binary);f.seekg(t.at("offset").get<uint64_t>());f.read((char*)weights.data(),size);if(!f)throw std::runtime_error("Model tensor read failed");
 std::vector<float> x(cols*(split?experts:1));for(size_t i=0;i<x.size();i++)x[i]=half_round(std::sin(float(i)*.17f)*.3f);
 std::vector<uint32_t> ids(experts);for(uint32_t e=0;e<experts;e++)ids[e]=tern?(e*47+13)%shape[0]:0;
 millie_vk::Compute gpu(std::stoul(argv[1]));if(size+4>gpu.properties.limits.maxStorageBufferRange)throw std::runtime_error("Tensor exceeds storage buffer range");gpu.load(argv[2]);
 bool grouped=getenv("BENCH_GROUP16")!=nullptr;if(tern)throw std::runtime_error("Dense only");std::vector<uint8_t> converted(size_t(rows)*cols/16*10+4,0);for(size_t group=0;group<size_t(rows)*cols/16;group++){auto src=weights.data()+group/32*290;_Float16 d=(_Float16)scale(src,group%32);memcpy(converted.data()+group*10,&d,2);memcpy(converted.data()+group*10+2,src+34+group%32*8,8);}auto &layout=grouped?converted:weights;
 auto w=gpu.allocate(layout.size()),input=gpu.allocate(x.size()*4),which=gpu.allocate(ids.size()*4),out=gpu.allocate(rows*experts*4);gpu.upload(w,layout.data(),layout.size());gpu.upload(input,x.data(),x.size()*4);gpu.upload(which,ids.data(),ids.size()*4);
 uint32_t dispatch_rows=std::string(argv[2]).find("q4_wide")!=std::string::npos?rows*4:rows;
 uint32_t push[6]={rows,cols,stride,split,grouped?4u:3u,experts};std::vector<millie_vk::Buffer> bs={w,input,which,out};gpu.run(bs,push,dispatch_rows,experts,1);std::vector<float> actual(rows*experts);gpu.download(out,actual.data(),actual.size()*4);
 double se=0,sr=0,maxerr=0,maxref=0;for(uint32_t e=0;e<experts;e++)for(uint32_t r=0;r<rows;r++){
  double expected=0;for(uint32_t k=0;k<cols;k++)expected+=double(unpack(weights.data()+uint64_t(ids[e])*stride,r*cols+k,tern))*x[(split?e*cols:0)+k];
  expected=bf_round(float(expected));double error=actual[e*rows+r]-expected;se+=error*error;sr+=expected*expected;maxerr=std::max(maxerr,std::abs(error));maxref=std::max(maxref,std::abs(expected));
 }
 double relative=std::sqrt(se/std::max(sr,1e-30));bool valid=relative<.001&&maxerr<.003*(1+maxref);
 std::vector<double> timings;for(int i=0;i<5;i++)timings.push_back(gpu.run(bs,push,dispatch_rows,experts,100));std::sort(timings.begin(),timings.end());
 std::cout<<J{{"device",gpu.properties.deviceName},{"tensor",argv[5]},{"rows",rows},{"cols",cols},{"experts",experts},{"split",split},{"relative_rms_error",relative},{"max_absolute_error",maxerr},{"max_reference",maxref},{"valid",valid},{"median_ms",timings[2]},{"all_ms",timings}}.dump()<<std::endl;return valid?0:2;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
