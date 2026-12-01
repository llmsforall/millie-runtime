#pragma once
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
namespace millie_htp {
struct PackedIndexStore {
 std::vector<uint16_t> values;size_t base=0;bool bounded_growth=getenv("MILLIE_INDEX_BOUNDED_GROWTH")!=nullptr;
 bool q8_enabled=getenv("MILLIE_INDEX_Q8")!=nullptr;std::vector<uint8_t>q8;
 size_t size()const{return base+values.size();}
 size_t capacity_bytes()const{return values.capacity()*2+q8.capacity();}
 bool empty()const{return size()==0;}
 static float unpack(uint16_t code){uint32_t bits=uint32_t(code)<<16;float x;memcpy(&x,&bits,4);return x;}
 static uint16_t pack(float x){uint32_t bits;memcpy(&bits,&x,4);bits+=0x7fff+((bits>>16)&1);return uint16_t(bits>>16);}
 void reserve(size_t n){if(n>base){values.reserve(n-base);if(q8_enabled)q8.reserve((n-base)/128*132);}}
 void push_back(uint16_t value){constexpr size_t step=4096*128;if(bounded_growth&&values.size()>=step&&values.size()==values.capacity())values.reserve((values.size()/step+1)*step);values.push_back(value);if(q8_enabled&&values.size()%128==0){size_t first=values.size()-128,offset=q8.size();if(bounded_growth&&offset>=4096*132&&offset+132>q8.capacity())q8.reserve(((offset+132+4096*132-1)/(4096*132))*(4096*132));q8.resize(offset+132);float peak=0;for(unsigned j=0;j<128;j++)peak=std::max(peak,std::abs(unpack(values[first+j])));_Float16 hs=(_Float16)(peak>0?std::max(peak/127.f,0x1p-24f):1.f);float scale=float(hs);memcpy(q8.data()+offset+128,&hs,2);q8[offset+130]=q8[offset+131]=0;for(unsigned j=0;j<128;j++){int quant=std::clamp(int(std::nearbyint(unpack(values[first+j])/scale)),-127,127);q8[offset+j]=uint8_t(int8_t(quant));values[first+j]=pack(scale*float(quant));}}}
 void append_encoded_rows(const uint8_t*data,size_t rows,bool encoded_q8){
  if(encoded_q8!=q8_enabled||values.size()%128||base%128)throw std::runtime_error("Encoded selector format mismatch");
  if(encoded_q8){size_t first=values.size(),offset=q8.size();values.resize(first+rows*128);q8.insert(q8.end(),data,data+rows*132);
   for(size_t row=0;row<rows;row++){_Float16 scale;memcpy(&scale,data+row*132+128,2);for(unsigned j=0;j<128;j++)values[first+row*128+j]=pack(float(scale)*float(int8_t(data[row*132+j])));}
  }else{size_t first=values.size();values.resize(first+rows*128);if(rows)memcpy(values.data()+first,data,rows*256);}
 }
 void resize(size_t n){if(n<base)throw std::runtime_error("Selector rollback exceeds CPU tail");values.resize(n-base);if(q8_enabled){if((n-base)%128)throw std::runtime_error("Q8 selector partial key rollback");q8.resize((n-base)/128*132);}}
 void clear(){std::vector<uint16_t>{}.swap(values);std::vector<uint8_t>{}.swap(q8);base=0;}
 uint16_t operator[](size_t i)const{if(i<base||i>=size())throw std::runtime_error("Selector key outside CPU tail");return values[i-base];}
 const uint8_t*q8_row(size_t row)const{if(!q8_enabled||row*128<base||(row+1)*128>size())throw std::runtime_error("Q8 selector row outside CPU tail");return q8.data()+(row-base/128)*132;}
 const std::vector<uint16_t>&host_vector()const{if(base)throw std::runtime_error("Full CPU selector history has moved to GPU");return values;}
 void drop_prefix(size_t keep){if(values.size()<=keep*2)return;if(q8_enabled&&(keep%128||values.size()%128))throw std::runtime_error("Q8 selector drop extent");std::vector<uint16_t>tail(values.end()-keep,values.end());if(q8_enabled){std::vector<uint8_t>packed(q8.end()-keep/128*132,q8.end());q8.swap(packed);}base+=values.size()-keep;values.swap(tail);}
 auto begin()const{return values.begin();}auto end()const{return values.end();}
};
}
