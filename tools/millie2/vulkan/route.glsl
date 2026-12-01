layout(binding=0,std430) readonly buffer Logits {float logits[];};
layout(binding=1,std430) readonly buffer Residents {uint resident[];};
layout(binding=2,std430) writeonly buffer IDs {uint ids[];};
layout(binding=3,std430) writeonly buffer Weights {float weights[];};
void route_token(uint t){uint lane=gl_SubgroupInvocationID;float values[16];uint residents[16];float chosen[10];
 for(uint j=0;j<16;j++){uint slot=lane+32*j;residents[j]=slot<p.count?resident[slot
#ifdef CACHE_PER_TOKEN
+t*p.count
#endif
]:0xffffffffu;values[j]=slot<p.count?logits[t*(p.stride==0?512:p.stride)+residents[j]]:-1.0/0.0;}
 for(uint k=0;k<p.top;k++){float best=-1.0/0.0;for(uint j=0;j<16;j++)best=max(best,values[j]);best=subgroupMax(best);uint id=0xffffffffu;for(uint j=0;j<16;j++)if(values[j]==best)id=min(id,residents[j]);id=subgroupMin(id);uint slot=0xffffffffu;for(uint j=0;j<16;j++)if(residents[j]==id){slot=lane+32*j;values[j]=-1.0/0.0;}slot=subgroupMin(slot);if(lane==0)ids[t*p.top+k]=
#ifdef VERIFY_BANK_MAP
p.bank_map!=0?resident[p.bank_map+id]:id;
#elif defined(GLOBAL_EXPERT_IDS)
id;
#else
slot;
#endif
chosen[k]=best;}
 if(lane==0){float sum=0,largest=chosen[0];for(uint k=0;k<p.top;k++){chosen[k]=exp(chosen[k]-largest);sum+=chosen[k];}for(uint k=0;k<p.top;k++)weights[t*p.top+k]=bf(chosen[k]/sum);}
}
