#pragma once
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
namespace millie_vk {
class GGUFMetadata {
 const std::vector<unsigned char>&data;size_t at=0;
 void require(uint64_t n){if(n>data.size()-at)throw std::runtime_error("Truncated GGUF metadata");}
 template<class T>T get(){require(sizeof(T));T value;memcpy(&value,data.data()+at,sizeof(T));at+=sizeof(T);return value;}
 void skip(uint64_t n){require(n);at+=n;}
 std::string string(){auto n=get<uint64_t>();require(n);std::string value((const char*)data.data()+at,n);at+=n;return value;}
 uint32_t width(uint32_t type){switch(type){case 0:case 1:case 7:return 1;case 2:case 3:return 2;case 4:case 5:case 6:return 4;case 10:case 11:case 12:return 8;default:return 0;}}
 void skip_value(uint32_t type,uint32_t depth=0){if(depth>4)throw std::runtime_error("Nested GGUF metadata too deep");if(auto size=width(type)){skip(size);return;}if(type==8){skip(get<uint64_t>());return;}if(type==9){auto element=get<uint32_t>();auto count=get<uint64_t>();if(auto size=width(element)){if(count>(data.size()-at)/size)throw std::runtime_error("Invalid GGUF array length");skip(count*size);}else{if(count>data.size()-at)throw std::runtime_error("Invalid GGUF array length");for(uint64_t i=0;i<count;i++)skip_value(element,depth+1);}return;}throw std::runtime_error("Unsupported GGUF metadata type");}
public:
 explicit GGUFMetadata(const std::vector<unsigned char>&bytes):data(bytes){}
 uint64_t context_limit(){if(get<uint32_t>()!=0x46554747)throw std::runtime_error("Invalid GGUF magic");auto version=get<uint32_t>();if(version!=2&&version!=3)throw std::runtime_error("Unsupported GGUF version");get<uint64_t>();auto count=get<uint64_t>();if(count>(data.size()-at)/12)throw std::runtime_error("Invalid GGUF metadata count");std::string architecture;std::map<std::string,uint64_t> limits;
  for(uint64_t i=0;i<count;i++){auto key=string();auto type=get<uint32_t>();if(key=="general.architecture"&&type==8)architecture=string();else if(key.size()>=15&&key.compare(key.size()-15,15,".context_length")==0&&(type==4||type==10))limits[key]=type==4?get<uint32_t>():get<uint64_t>();else skip_value(type);}
  auto found=limits.find(architecture+".context_length");if(found==limits.end()||found->second==0)throw std::runtime_error("GGUF model context limit missing");return found->second;
 }
};
}
