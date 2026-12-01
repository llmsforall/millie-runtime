#pragma once
#include "Graph.hpp"
namespace millie_vk {
// Update completed pooled keys before scoring, while masking each query to its
// own completed blocks. Tail updates follow pooling so prior keys remain readable.
inline Buffer sparse_batch(Graph&g,Buffer projection,Buffer tail,Buffer keys,Buffer query_norm,Buffer key_norm,uint32_t start,uint32_t tokens,bool matrix=true,bool update_keys_only=false){
 uint32_t completed=(start+tokens)/4-start/4;
 if(completed)g.dispatch("batch_qsa_keys",{projection,tail,key_norm,keys},{0,start,tokens},completed);
 g.dispatch("batch_qsa_keys",{projection,tail,key_norm,keys},{1,start,tokens},2);
 if(update_keys_only||start+tokens<=2048)return {};
 auto query=g.floats(tokens*512),normalized=g.floats(tokens*512),rotated=g.floats(tokens*512);
 g.dispatch("batch_ops",{projection,projection,projection,query},{0,512,512,0,0,640,start},4,tokens);
 g.dispatch("rms",{query,query_norm,query,normalized},{tokens*4,128,uint32_t(query_norm.size/4),1},tokens*4);
 g.dispatch("batch_ops",{normalized,normalized,normalized,rotated},{14,512,128,0,0,0,start},4,tokens);
 uint32_t count=((start+tokens)/4+1023)/1024*1024;
 auto scores=g.floats(size_t(tokens)*count*2);if(matrix&&g.matrix_cm2&&!getenv("MILLIE_VULKAN_DISABLE_QSA_MATRIX")){auto temporary=g.checkpoint();uint32_t blocks=(start+tokens)/4;auto dots=g.floats(size_t(tokens)*4*blocks);g.dispatch("batch_qsa_matrix",{rotated,rotated,keys,dots},{tokens,blocks},(tokens*4+31)/32,(blocks+63)/64);g.dispatch("batch_qsa_reduce",{dots,dots,dots,scores},{start,count,blocks},(count+127)/128,tokens);g.rewind(temporary);}else g.dispatch("batch_qsa_scores",{rotated,rotated,keys,scores},{start,count},(count+127)/128,tokens);
 uint32_t groups=(count+1023)/1024;auto top=g.floats(size_t(tokens)*groups*512*2);
 g.dispatch("qsa_top",{scores,scores,scores,top},{0,count,groups,count,groups*512},groups,tokens);
 while(groups>1){uint32_t next_groups=(groups+1)/2;auto next=g.floats(size_t(tokens)*next_groups*512*2);g.dispatch("qsa_top",{top,top,top,next},{1,0,groups,groups*512,next_groups*512},next_groups,tokens);top=next;groups=next_groups;}
 auto ids=g.floats(size_t(tokens)*2051);g.dispatch("qsa_ids",{top,top,top,ids},{start+1,2051,512},1,tokens);return ids;
}
}
