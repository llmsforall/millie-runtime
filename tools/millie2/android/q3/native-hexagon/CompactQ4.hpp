#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <string>
namespace millie_htp {
template<class PoolT>
inline std::vector<uint8_t> pack_compact_q4(const std::vector<uint8_t>&raw,uint32_t rows,uint32_t cols,PoolT&pool){
 if(!rows||!cols||rows%32||cols%128||raw.size()!=uint64_t(rows)*cols/512*290)throw std::runtime_error("Compact Q4 source extent");
 std::vector<uint8_t>packed(size_t(rows/32)*(cols/128)*2368);
  pool.run(size_t(rows/32)*(cols/128),[&](size_t task){uint32_t ct=task/(cols/128),kt=task%(cols/128);auto*dst=packed.data()+task*2368;
   for(uint32_t row=0;row<32;row++){size_t flat=size_t(ct*32+row)*cols+kt*128;const auto*packet=raw.data()+(flat/512)*290;uint32_t group=(flat%512)/16;memcpy(dst+2304+row*2,packet,2);
    for(uint32_t part=0;part<4;part++){dst[2048+part*64+row*2]=packet[2+group+part*2];dst[2048+part*64+row*2+1]=packet[3+group+part*2];const auto*codes=packet+34+(group+part*2)*8;auto code=[&](uint32_t k){return (codes[k/2]>>((k%2)*4))&15;};
     for(uint32_t g=0;g<4;g++)for(uint32_t j=0;j<4;j++)dst[part*512+g*128+row*4+j]=code(g*8+j)|(code(g*8+4+j)<<4);
    }
   }
  });
 return packed;
}
template<class PoolT>
inline std::vector<uint8_t> compact_q4_metadata(const std::vector<uint8_t>&raw,uint32_t rows,uint32_t cols,PoolT&pool){
 if(!rows||!cols||rows%32||cols%128||raw.size()!=uint64_t(rows)*cols/512*290)throw std::runtime_error("Compact metadata source extent");
 std::vector<uint8_t>metadata(size_t(rows/32)*(cols/128)*320);
 pool.run(size_t(rows/32)*(cols/128),[&](size_t task){
  uint32_t ct=task/(cols/128),kt=task%(cols/128);auto*dst=metadata.data()+task*320;
  for(uint32_t row=0;row<32;row++){
   size_t flat=size_t(ct*32+row)*cols+kt*128;const auto*packet=raw.data()+(flat/512)*290;uint32_t group=(flat%512)/16;
   memcpy(dst+256+row*2,packet,2);
   for(uint32_t part=0;part<4;part++){dst[part*64+row*2]=packet[2+group+part*2];dst[part*64+row*2+1]=packet[3+group+part*2];}
  }
 });return metadata;
}
inline void compact_q4_in_place(uint8_t*data,size_t blocks,const std::vector<uint8_t>&metadata){
 if(metadata.size()!=blocks*320)throw std::runtime_error("Compact metadata extent");
 // Compression must run forward within each matrix: later destinations can
 // overlap earlier source blocks. Separate matrices may run concurrently.
 for(size_t block=0;block<blocks;block++){
  auto*dst=data+block*2368;const auto*source=data+block*2560;
  for(size_t part=0;part<4;part++)memmove(dst+part*512,source+part*640,512);
  memcpy(dst+2048,metadata.data()+block*320,320);
 }
}
inline bool compact_q4_projection_name(const std::string&name){
 return name=="lm_head.weight"||name.find(".linear_attn.out_proj.weight")!=std::string::npos||name.find(".self_attn.o_proj.weight")!=std::string::npos||name.find(".linear_attn.in_proj_qkv.weight")!=std::string::npos||name.find(".linear_attn.in_proj_z.weight")!=std::string::npos||name.find(".self_attn.q_proj.weight")!=std::string::npos;
}
}
