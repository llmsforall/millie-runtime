#include "Compute.hpp"
#include <nlohmann/json.hpp>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>
using J=nlohmann::json;
#include "PackedReference.hpp"
int main(int argc,char**argv){try{
 if(argc!=6)throw std::runtime_error("Usage: test-packed DEVICE SHADER MODEL MANIFEST TENSOR");
 std::ifstream mf(argv[4]);J manifest=J::parse(mf);auto t=manifest.at("tensors").at(argv[5]);auto shape=t.at("logical_shape").get<std::vector<uint32_t>>();auto kind=t.at("kind");
 bool tern=kind=="ternary",q3=kind=="q3",expert=tern||q3;
 if(!expert&&kind!="q4")throw std::runtime_error("Unsupported tensor kind");
 uint32_t rows=shape[shape.size()-2],cols=shape.back(),experts=expert?10:1,stride=expert?t.at("bytes_per_expert").get<uint32_t>():0,split=expert&&std::string(argv[5]).find("down_proj")!=std::string::npos;
 uint64_t size=t.at("nbytes");std::vector<uint8_t> weights(size+4,0);std::ifstream f(argv[3],std::ios::binary);f.seekg(t.at("offset").get<uint64_t>());f.read((char*)weights.data(),size);if(!f)throw std::runtime_error("Model tensor read failed");
 std::vector<float> x(cols*(split?experts:1));for(size_t i=0;i<x.size();i++)x[i]=half_round(std::sin(float(i)*.17f)*.3f);
 std::vector<uint32_t> ids(experts);for(uint32_t e=0;e<experts;e++)ids[e]=expert?(e*47+13)%shape[0]:0;
 millie_vk::Compute gpu(std::stoul(argv[1]));if(size+4>gpu.properties.limits.maxStorageBufferRange)throw std::runtime_error("Tensor exceeds storage buffer range");gpu.load(argv[2]);
 auto w=gpu.allocate(weights.size()),input=gpu.allocate(x.size()*4),which=gpu.allocate(ids.size()*4),out=gpu.allocate(rows*experts*4);gpu.upload(w,weights.data(),weights.size());gpu.upload(input,x.data(),x.size()*4);gpu.upload(which,ids.data(),ids.size()*4);
 uint32_t dispatch_rows=std::string(argv[2]).find("q4_wide")!=std::string::npos?rows*4:rows;
 uint32_t push[6]={rows,cols,stride,split,tern?0u:q3?2u:1u,experts};std::vector<millie_vk::Buffer> bs={w,input,which,out};gpu.run(bs,push,dispatch_rows,experts,1);std::vector<float> actual(rows*experts);gpu.download(out,actual.data(),actual.size()*4);
 double se=0,sr=0,maxerr=0,maxref=0;for(uint32_t e=0;e<experts;e++)for(uint32_t r=0;r<rows;r++){
  double expected=0;
  const auto* expert_weights=weights.data()+uint64_t(ids[e])*stride;
  for(uint32_t k=0;k<cols;k++){
   const auto index=r*cols+k;
   const float weight=q3?unpack_q3(expert_weights,index):unpack(expert_weights,index,tern);
   expected+=double(weight)*x[(split?e*cols:0)+k];
  }
  double error=actual[e*rows+r]-expected;se+=error*error;sr+=expected*expected;maxerr=std::max(maxerr,std::abs(error));maxref=std::max(maxref,std::abs(expected));
 }
 double relative=std::sqrt(se/std::max(sr,1e-30));bool valid=relative<1e-5&&maxerr<.003*(1+maxref);
 std::vector<double> timings;for(int i=0;i<5;i++)timings.push_back(gpu.run(bs,push,dispatch_rows,experts,100));std::sort(timings.begin(),timings.end());
 std::cout<<J{{"device",gpu.properties.deviceName},{"tensor",argv[5]},{"rows",rows},{"cols",cols},{"experts",experts},{"split",split},{"relative_rms_error",relative},{"max_absolute_error",maxerr},{"max_reference",maxref},{"valid",valid},{"median_ms",timings[2]},{"all_ms",timings}}.dump()<<std::endl;return valid?0:2;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
