#pragma once
#include "Graph.hpp"
namespace millie_vk {
// Raw-logit greedy selection preserves the first index on ties and reports
// nonfinite values. Return only the selection, rather than a vocabulary readback.
inline Buffer greedy_tokens(Graph&g,Buffer logits,uint32_t vocabulary,uint32_t stride,uint32_t tokens){
 if(!vocabulary||stride<vocabulary||!tokens||size_t(stride)*tokens*4>logits.size)throw std::runtime_error("Invalid greedy logits");
 uint32_t groups=(vocabulary+1023)/1024;auto partial=g.floats(size_t(tokens)*groups*4),result=g.floats(size_t(tokens)*4);
 g.dispatch("mtp_argmax",{logits,logits,logits,partial},{vocabulary,stride,0,groups},groups,tokens);
 g.dispatch("mtp_argmax",{partial,partial,partial,result},{groups,groups*4,1,1},1,tokens);return result;
}
inline float greedy_margin(const uint32_t*result){float best,second;memcpy(&best,result,4);memcpy(&second,result+3,4);return best-second;}
inline uint32_t greedy_id(const uint32_t*result,uint32_t vocabulary){
 if(result[2]||result[1]>=vocabulary)throw std::runtime_error("Invalid greedy result");return result[1];
}
}
