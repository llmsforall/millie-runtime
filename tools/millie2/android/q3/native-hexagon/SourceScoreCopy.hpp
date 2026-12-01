#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
namespace millie_htp {
// The score format and scratch owner are constant during one admission call.
// Resolve their environment-controlled accessors once before copying the row.
inline void copy_source_score_row(float*out,const float*raw,const _Float16*half,bool use_half,size_t offset,size_t count){
 if(count&&(!out||(use_half?!half:!raw)))throw std::runtime_error("Source score row pointer");
 if(use_half)for(size_t i=0;i<count;i++)out[i]=float(half[offset+i]);
 else if(count)std::copy_n(raw+offset,count,out);
}
}
