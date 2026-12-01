#pragma once
#include "DiskWeights.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
namespace millie_vk {
inline uint32_t embedding_encoding(const std::string& kind){
 if(kind=="ternary")return 0;
 if(kind=="q4")return 1;
 if(kind=="binary")return 2;
 throw std::runtime_error("Unsupported embedding format: "+kind);
}
// Immutable packed tables remain in ordinary RAM. Only requested superblocks
// cross to the GPU; row decoding and its rounding stay in the shader.
class HostRows {
public:
 struct Table {std::vector<uint8_t> bytes;uint32_t rows,columns,super_weights,super_bytes,kind;uint64_t file_offset=0,file_bytes=0;};
 struct Request {std::string name;uint32_t row,output;};
 struct Packet {std::vector<uint8_t> bytes;std::vector<uint32_t> entries;};
 std::map<std::string,Table> tables;DiskWeights*disk=nullptr;
 uint64_t resident_bytes()const{uint64_t n=0;for(auto&[_,t]:tables)n+=t.bytes.size();return n;}
 Packet gather(const std::vector<Request>&requests)const{
  struct Read {uint64_t source;size_t destination,bytes;};std::vector<Read>reads;
  Packet p;std::map<std::pair<std::string,uint32_t>,uint32_t> cached;
  for(auto&r:requests){const auto&t=tables.at(r.name);if(r.row>=t.rows||!t.super_weights||!t.super_bytes)throw std::runtime_error("Host embedding row out of bounds");
   uint64_t flat=uint64_t(r.row)*t.columns,first=flat/t.super_weights,last=(flat+t.columns+t.super_weights-1)/t.super_weights;
   uint64_t start=first*t.super_bytes,bytes=(last-first)*t.super_bytes;
   uint64_t table_bytes=disk?t.file_bytes:t.bytes.size();
   if(start>table_bytes||bytes>table_bytes-start)throw std::runtime_error("Host embedding superblock out of bounds");
   auto key=std::make_pair(r.name,r.row);auto found=cached.find(key);uint32_t offset;
   if(found!=cached.end())offset=found->second;else{size_t aligned=(p.bytes.size()+3)&~size_t(3);if(aligned+bytes+4>UINT32_MAX)throw std::runtime_error("Host embedding packet too large");p.bytes.resize(aligned+bytes);if(disk)reads.push_back({t.file_offset+start,aligned,size_t(bytes)});else memcpy(p.bytes.data()+aligned,t.bytes.data()+start,bytes);offset=uint32_t(aligned);cached.emplace(key,offset);}
   p.entries.insert(p.entries.end(),{offset,uint32_t(flat-first*t.super_weights),t.columns,r.output,t.kind});
  }
  p.bytes.resize((p.bytes.size()+7)&~size_t(3),0);if(disk){std::vector<DiskWeights::Range>ranges;for(auto&r:reads)ranges.push_back({r.source,p.bytes.data()+r.destination,r.bytes});disk->read_many(ranges);}return p;
 }
};
}
