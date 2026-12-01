#include "Graph.hpp"
#include "HostRows.hpp"
#include "PackedReference.hpp"
#include <nlohmann/json.hpp>
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=4)throw std::runtime_error("SHADERS MODEL MANIFEST");Graph g(0);g.kernel("row",std::string(argv[1])+"/row.spv");g.kernel("host",std::string(argv[1])+"/host_rows.spv");
 std::ifstream mf(argv[3]);auto tensors=nlohmann::json::parse(mf).at("tensors");std::ifstream model(argv[2],std::ios::binary);
 std::vector<std::string>names{"model.language_model.embed_tokens.weight"};for(auto&[name,d]:tensors.items())if(d.contains("ngram_global_row_start")){names.push_back(name);break;}
 for(auto&name:names){auto d=tensors.at(name);uint32_t cols=d["logical_shape"][1],sw=d["super_weights"],sb=d["super_bytes"],kind=embedding_encoding(d.at("kind"));
  size_t bytes=((size_t(1024)*cols+sw-1)/sw)*sb;std::vector<uint8_t>raw(bytes+4,0);model.seekg(d["offset"].get<uint64_t>());if(!model.read((char*)raw.data(),bytes))throw std::runtime_error("Read failed");
  HostRows rows;rows.tables.emplace(name,HostRows::Table{raw,1024,cols,sw,sb,kind});std::vector<HostRows::Request>requests;for(uint32_t row:{0u,1u,2u,25u,26u,31u,32u,511u,512u,777u,1023u,1u})requests.push_back({name,row,uint32_t(requests.size()*cols)});
  auto packet=rows.gather(requests);auto original=g.allocate(raw.size()),packed=g.allocate(packet.bytes.size()),entries=g.allocate(packet.entries.size()*4),out=g.floats(requests.size()*cols);
  g.upload(original,raw.data(),raw.size());g.upload(packed,packet.bytes.data(),packet.bytes.size());g.upload(entries,packet.entries.data(),packet.entries.size()*4);
  std::vector<float>ref(requests.size()*cols),actual(ref.size());g.begin();for(auto&r:requests)g.dispatch("row",{original,original,original,out},{cols,r.row,kind,r.output},(cols+127)/128);g.finish();g.download(out,ref.data(),ref.size()*4);g.release_temporaries();
  g.begin();g.dispatch("host",{packed,entries,entries,out},{uint32_t(requests.size())},requests.size());g.finish();g.download(out,actual.data(),actual.size()*4);g.release_temporaries();
  if(kind==2)for(size_t row=0;row<requests.size();row++)for(uint32_t j=0;j<cols;j++){
   const auto index=requests[row].row*cols+j,group=index/128,within=index%128;
   const auto* superblock=raw.data()+(group/32)*546;
   const int bit=(superblock[34+(group%32)*16+within/8]>>(within%8))&1;
   const auto expected=bf_round((float(bit)-0.5f)*scale(superblock,group%32));
   if(actual[row*cols+j]!=expected)throw std::runtime_error("Incorrect binary row decode");
  }
  if(memcmp(ref.data(),actual.data(),actual.size()*4))throw std::runtime_error("Host row decode differs");
  bool rejected=false;try{rows.gather({{name,1024,0}});}catch(const std::runtime_error&){rejected=true;}if(!rejected)throw std::runtime_error("Invalid row accepted");
  std::cout<<name<<" exact_rows="<<requests.size()<<" packet_bytes="<<packet.bytes.size()<<std::endl;
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
