#pragma once
#include <nlohmann/json.hpp>
#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <sys/stat.h>
#include <cstdio>
namespace millie_state {
using J=nlohmann::json;
inline std::string path(const std::string&dir,unsigned layer,const std::string&name){return dir+"/layer-"+std::to_string(layer)+"-"+name+".bin";}
inline void create(const std::string&dir){if(mkdir(dir.c_str(),0700))throw std::runtime_error("Checkpoint directory must be new: "+dir);}
inline void write(const std::string&file,const void*data,size_t bytes){std::ofstream f(file,std::ios::binary);if(bytes)f.write((const char*)data,bytes);f.close();if(!f)throw std::runtime_error("Checkpoint write: "+file);}
inline std::vector<uint8_t> read(const std::string&file,size_t expected){std::ifstream f(file,std::ios::binary|std::ios::ate);if(!f||f.tellg()!=std::streamoff(expected))throw std::runtime_error("Checkpoint extent: "+file);std::vector<uint8_t>b(expected);f.seekg(0);if(expected)f.read((char*)b.data(),expected);if(!f)throw std::runtime_error("Checkpoint read: "+file);return b;}
inline void commit(const std::string&dir,const J&header){auto s=header.dump(2)+"\n";write(dir+"/state.json.tmp",s.data(),s.size());if(std::rename((dir+"/state.json.tmp").c_str(),(dir+"/state.json").c_str()))throw std::runtime_error("Checkpoint commit");}
inline J header(const std::string&dir){std::ifstream f(dir+"/state.json");if(!f)throw std::runtime_error("Checkpoint metadata missing");return J::parse(f);}
inline void little_endian(){uint32_t n=1;if(*(uint8_t*)&n!=1||sizeof(float)!=4)throw std::runtime_error("Checkpoint requires little-endian float32");}
}
