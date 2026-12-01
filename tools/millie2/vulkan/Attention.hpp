#pragma once
#include "Graph.hpp"
namespace millie_vk {
// Reconstruct the same FP16 operands from Q8 storage into temporary graph scratch.
inline Buffer unpack_attention_cache(Graph&g,Buffer packed,uint32_t context,uint32_t tokens){auto out=g.floats(size_t(tokens)*256);g.dispatch("q8_half",{packed,packed,packed,out},{context,tokens},std::min(tokens,4096u),2);return out;}
struct AttentionPayload {Buffer k,v;uint32_t pitch;};

inline AttentionPayload gather_attention_payload(Graph&g,Buffer k,Buffer v,Buffer ids,
                                                 uint32_t first_length,uint32_t context,uint32_t queries){
 uint32_t pitch=std::min(first_length+queries-1,2051u);
 const auto words=size_t(queries)*2*pitch*68;
 auto gathered_k=g.floats(words),gathered_v=g.floats(words);
 g.dispatch("gather_kv",{k,v,ids,gathered_k,gathered_v},{first_length,context,pitch},(pitch+3)/4,2,queries);
 return {gathered_k,gathered_v,pitch};
}

inline AttentionPayload stage_attention_payload(Graph&g,Buffer k,Buffer v,uint32_t context,uint32_t length){
 const auto half=size_t(length)*272;
 auto staged_k=g.floats(half/2),staged_v=g.floats(half/2);
 for(uint32_t head=0;head<2;head++){
  const auto source=size_t(head)*context*272,destination=head*half;
  g.copy(k,staged_k,half,source,destination);
  g.copy(v,staged_v,half,source,destination);
 }
 return {staged_k,staged_v,length};
}
// Scratch is released only after commands consuming it have been recorded.
inline void matrix_attention(Graph&g,Buffer query,Buffer keys,Buffer values,Buffer ids,Buffer output,uint32_t first_length,uint32_t context,uint32_t tokens,bool decoded=false,bool gathered=false){
 auto mark=g.checkpoint();uint32_t maximum=std::min(first_length+tokens-1,2051u),stride=(maximum+15)/16*16,parts=(maximum+255)/256;
 auto scores=g.floats(size_t(tokens)*24*stride),probabilities=g.floats(size_t(tokens)*24*stride),partial=g.floats(size_t(tokens)*24*parts*256);
 g.dispatch(decoded?"attention_scores_half":"attention_scores",{query,keys,values,scores,ids},{first_length,context,stride,parts,gathered?1u:0u},stride/16,2,tokens);
 g.dispatch("attention_softmax",{scores,scores,scores,probabilities},{first_length,context,stride,parts},tokens*24);
 g.dispatch(decoded?"attention_values_half":"attention_values",{probabilities,keys,values,partial,ids},{first_length,context,stride,parts,gathered?1u:0u},parts*16,2,tokens);
 g.dispatch("attention_sum",{partial,partial,partial,output},{parts},2,24,tokens);g.rewind(mark);
}
}
