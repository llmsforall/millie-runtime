#include "Graph.hpp"
#include "PackedReference.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <iostream>
using namespace millie_vk;using J=nlohmann::json;
int main(int argc,char**argv){try{
 if(argc!=5)throw std::runtime_error("SHADERS MODEL MANIFEST TENSOR");
 Graph g(0);g.kernel("baseline",std::string(argv[1])+"/raw_bf16_mv.spv");g.kernel("candidate",std::string(argv[1])+"/raw_bf16_block.spv");
 std::ifstream mf(argv[3]);auto d=J::parse(mf).at("tensors").at(argv[4]);if(d.at("ggml_type")!="BF16")throw std::runtime_error("BF16 weights required");
 uint32_t rows=d.at("logical_shape")[0],cols=d.at("logical_shape")[1];std::vector<uint16_t> bytes(size_t(rows)*cols);std::ifstream model(argv[2],std::ios::binary);model.seekg(d.at("offset").get<uint64_t>());model.read((char*)bytes.data(),bytes.size()*2);if(!model)throw std::runtime_error("Read failed");
 if(rows==512){std::vector<uint16_t> last(bytes.begin(),bytes.begin()+cols);bytes.insert(bytes.end(),last.begin(),last.end());rows++;}
 auto w=g.allocate(bytes.size()*2),input=g.floats(cols),out=g.floats(rows);g.upload(w,bytes.data(),bytes.size()*2);
 std::vector<float>x(cols),reference(rows),actual(rows),decoded(bytes.size());for(size_t i=0;i<decoded.size();i++){uint32_t bits=uint32_t(bytes[i])<<16;memcpy(&decoded[i],&bits,4);}
 for(float magnitude:{.3f,3.f,1e-7f}){
  for(size_t i=0;i<x.size();i++)x[i]=bf_round(sin(float(i)*.07f)*magnitude);g.upload(input,x.data(),x.size()*4);
  for(bool candidate:{false,true}){g.begin();for(unsigned rep=0;rep<100;rep++)g.dispatch(candidate?"candidate":"baseline",{w,input,input,out},{rows,cols},rows);g.finish();g.download(out,candidate?actual.data():reference.data(),out.size);g.release_temporaries();std::cout<<J{{"candidate",candidate},{"magnitude",magnitude},{"ms",g.execute_seconds*10}}.dump()<<std::endl;}
  double se=0,sr=0,refse=0;size_t differences=0;for(uint32_t r=0;r<rows;r++){double expected=0;for(uint32_t k=0;k<cols;k++)expected+=double(decoded[r*cols+k])*x[k];expected=bf_round(expected);if(!std::isfinite(actual[r]))throw std::runtime_error("Nonfinite output");double error=actual[r]-expected;se+=error*error;sr+=expected*expected;refse+=(reference[r]-expected)*(reference[r]-expected);differences+=actual[r]!=reference[r];}double rms=sqrt(se/std::max(sr,1e-30));std::cout<<J{{"different_values",differences},{"relative_rms",rms},{"baseline_relative_rms",sqrt(refse/std::max(sr,1e-30))}}.dump()<<std::endl;if(rms>.001)throw std::runtime_error("Error exceeds tolerance");
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
