#pragma once
#include "Q3.hpp"
// Each32x128 tile has four384-byte code quarters and32 original FP16 scales.
inline std::vector<uint8_t> q3_to_native_tiles(const uint8_t*source,size_t bytes,unsigned rows,unsigned cols){
 if(!rows||rows>4096||rows%32||!cols||cols>8192||cols%128)throw std::runtime_error("Native Q3 matrix shape");
 size_t packet_bytes=size_t(rows)*cols/4096*1570;
 if(!bytes||bytes%packet_bytes||bytes/packet_bytes>512)throw std::runtime_error("Native Q3 source extent");
 size_t experts=bytes/packet_bytes,kblocks=cols/128,tiles_per_expert=size_t(rows/32)*kblocks,total=experts*tiles_per_expert;
 std::vector<uint8_t>result(total*1600,0);
 static const auto table=[](){std::array<uint32_t,4096>values{};for(unsigned word=0;word<4096;word++){uint8_t codes[4];for(unsigned j=0;j<4;j++)codes[j]=(word>>(3*j))&7;memcpy(&values[word],codes,4);}return values;}();
 auto convert=[&](size_t first,size_t last){
  for(size_t tile=first;tile<last;tile++){
   size_t expert=tile/tiles_per_expert,local=tile%tiles_per_expert,kblock=local%kblocks,first_row=local/kblocks*32;
   auto*out=result.data()+tile*1600;
   for(unsigned row=0;row<32;row++){
    size_t group=(first_row+row)*kblocks+kblock;const auto*packet=source+expert*packet_bytes+(group/32)*1570;const auto*packed=packet+34+(group%32)*48;
    _Float16 d=(_Float16)scale(packet,group%32);memcpy(out+1536+row*2,&d,2);
    for(unsigned quarter=0;quarter<4;quarter++){
     // Four lanes share a row: combine their bitplanes with32-bit operations.
     for(unsigned pair=0;pair<4;pair++){
      const auto*p=packed+(quarter*4+pair)*3;
      uint32_t bits=p[0]|uint32_t(p[1])<<8|uint32_t(p[2])<<16;
      for(unsigned half=0;half<2;half++){
       unsigned vector=pair*2+half;uint32_t codes=table[(bits>>(half*12))&4095];
       uint32_t low=(codes&0x03030303u)<<(2*(vector%4)),high=((codes>>2)&0x01010101u)<<vector,old;
       auto*lo=out+quarter*384+(vector/4)*128+row*4;
       auto*hi=out+quarter*384+256+row*4;
       memcpy(&old,lo,4);old|=low;memcpy(lo,&old,4);
       memcpy(&old,hi,4);old|=high;memcpy(hi,&old,4);
      }
     }
    }
   }
  }
 };
 std::array<std::thread,3>workers;for(size_t i=0;i<3;i++)workers[i]=std::thread(convert,total*i/4,total*(i+1)/4);convert(total*3/4,total);for(auto&worker:workers)worker.join();return result;
}
inline float native_q3_tile_value(const uint8_t*source,unsigned rows,unsigned cols,size_t expert,unsigned row,unsigned col){
 static constexpr int8_t values[8]={-8,-5,-3,-1,1,3,5,8};
 size_t kblocks=cols/128,tile=expert*size_t(rows/32)*kblocks+size_t(row/32)*kblocks+col/128;const auto*p=source+tile*1600;
 unsigned quarter=(col%128)/32,vector=(col%32)/4,lane=(row%32)*4+col%4;
 unsigned low=(p[quarter*384+(vector/4)*128+lane]>>(2*(vector%4)))&3,high=(p[quarter*384+256+lane]>>vector)&1;
 _Float16 d;memcpy(&d,p+1536+(row%32)*2,2);return values[low|(high<<2)]*float(d);
}
