#include "Graph.hpp"
#include "PackedReference.hpp"
#include <nlohmann/json.hpp>
#include <iostream>
#include <cmath>
#include <limits>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=6)throw std::runtime_error("DEVICE SHADER MODEL MANIFEST TENSOR");
 std::ifstream mf(argv[4]);auto d=nlohmann::json::parse(mf).at("tensors").at(argv[5]);
 auto shape=d.at("logical_shape").get<std::vector<uint32_t>>();
 if(d.at("kind")!="q4"||shape.size()!=2)throw std::runtime_error("Dense Q4 matrix required");
 uint32_t rows=shape[0],cols=shape[1];
 std::vector<uint8_t> bytes(d.at("nbytes").get<size_t>()+4);
 std::ifstream file(argv[3],std::ios::binary);file.seekg(d.at("offset").get<uint64_t>());file.read((char*)bytes.data(),bytes.size()-4);
 if(!file)throw std::runtime_error("Tensor read failed");
 Graph g(std::stoul(argv[1]));g.kernel("generic",argv[2]);g.kernel("specialized",argv[2],{cols});
 auto w=g.allocate(bytes.size()),in=g.floats(cols),id=g.floats(1),out=g.floats(rows);
 g.upload(w,bytes.data(),bytes.size());g.zero(id);
 std::vector<float> x(cols),reference(rows),actual(rows),sentinel(rows,std::numeric_limits<float>::quiet_NaN());
 for(float magnitude:{0.f,1e-6f,.3f,3.f}){
  for(uint32_t i=0;i<cols;i++)x[i]=bf_round(sin(float(i)*.17f)*magnitude);
  g.upload(in,x.data(),x.size()*4);
  for(auto name:{"generic","specialized"}){
   g.upload(out,sentinel.data(),out.size);g.begin();
   for(unsigned rep=0;rep<20;rep++)g.dispatch(name,{w,in,id,out},{rows,cols,0,0,3,1},(rows+3)/4);
   g.finish();g.download(out,std::string(name)=="generic"?reference.data():actual.data(),out.size);g.release_temporaries();
   std::cout<<name<<" magnitude="<<magnitude<<" ms="<<g.execute_seconds*50<<std::endl;
  }
  size_t different=0;for(uint32_t r=0;r<rows;r++)different+=!std::isfinite(actual[r])||!std::isfinite(reference[r])||memcmp(&actual[r],&reference[r],4)!=0;
  std::cout<<"different="<<different<<std::endl;if(different)throw std::runtime_error("Specialization changed output");
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
