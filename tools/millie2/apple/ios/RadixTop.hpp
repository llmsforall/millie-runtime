#pragma once
#include "engine/NativeModel.hpp"
namespace prefillopt {
using namespace nm;
inline void installRadixTop(KernelBank&kb){
 const std::string head=R"MSL(
inline uint ordered_score(float x){if(x==0.f)x=0.f;uint b=as_type<uint>(x);return (b&0x80000000u)?~b:(b^0x80000000u);}
)MSL";
 auto add=[&](const char*name,std::vector<std::string>in,std::vector<std::string>out,const std::string&source,bool atom=false){kb.fs[name]=mx::fast::metal_kernel(name,in,out,source,head,true,atom);};
 add("prefill_radix_hist",{"scores","state"},{"hist"},R"MSL(
 uint tid=thread_position_in_threadgroup.x,g=threadgroup_position_in_grid.x,q=threadgroup_position_in_grid.y;
 uint width=scores_shape[1],groups=(width+4095)/4096;
 threadgroup atomic_uint bins[256];atomic_store_explicit(bins+tid,0u,memory_order_relaxed);threadgroup_barrier(mem_flags::mem_threadgroup);
 uint prefix=state[q*2],mask=SHIFT==24?0u:(0xffffffffu<<((SHIFT+8)&31));
 for(uint i=g*4096+tid;i<min((g+1)*4096,width);i+=256){uint k=ordered_score(scores[q*width+i]);if((k&mask)==prefix)atomic_fetch_add_explicit(bins+((k>>SHIFT)&255u),1u,memory_order_relaxed);}
 threadgroup_barrier(mem_flags::mem_threadgroup);hist[(q*groups+g)*256+tid]=atomic_load_explicit(bins+tid,memory_order_relaxed);
 )MSL");
 add("prefill_radix_refine",{"hist","state"},{"next"},R"MSL(
 uint tid=thread_position_in_threadgroup.x,q=threadgroup_position_in_grid.y,groups=hist_shape[1];
 uint sum=0;for(uint g=0;g<groups;g++)sum+=hist[(q*groups+g)*256+tid];
 threadgroup uint bins[256];bins[tid]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
 if(tid==0){uint rank=state[q*2+1];for(int b=255;b>=0;b--){uint count=bins[b];if(rank<count){next[q*2]=state[q*2]|(uint(b)<<SHIFT);next[q*2+1]=rank;break;}rank-=count;}}
 )MSL");
 add("prefill_radix_count",{"scores","state"},{"counts"},R"MSL(
 uint tid=thread_position_in_threadgroup.x,g=threadgroup_position_in_grid.x,q=threadgroup_position_in_grid.y,width=scores_shape[1],groups=(width+4095)/4096;
 uint gt=0,eq=0,threshold=state[q*2];for(uint i=g*4096+tid;i<min((g+1)*4096,width);i+=256){uint k=ordered_score(scores[q*width+i]);gt+=uint(k>threshold);eq+=uint(k==threshold);}
 gt=simd_sum(gt);eq=simd_sum(eq);threadgroup uint sums[16];if(tid%32==0){sums[tid/32]=gt;sums[8+tid/32]=eq;}threadgroup_barrier(mem_flags::mem_threadgroup);
 if(tid==0){uint a=0,b=0;for(uint s=0;s<8;s++){a+=sums[s];b+=sums[8+s];}counts[(q*groups+g)*2]=a;counts[(q*groups+g)*2+1]=b;}
 )MSL");
 add("prefill_radix_gather",{"scores","state","counts","equal_prefix"},{"ids","selected_count"},R"MSL(
 uint tid=thread_position_in_threadgroup.x,lane=tid%32,warp=tid/32,g=threadgroup_position_in_grid.x,q=threadgroup_position_in_grid.y,width=scores_shape[1],groups=(width+4095)/4096;
 uint threshold=state[q*2],need=state[q*2+1]+1,equal_before=equal_prefix[q*groups+g];
 if(counts[(q*groups+g)*2]==0&&equal_before>=need)return;
 threadgroup uint warp_counts[8];uint seen=0;
 for(uint start=g*4096;start<min((g+1)*4096,width);start+=256){
  uint i=start+tid,k=i<width?ordered_score(scores[q*width+i]):0u;uint eq=uint(i<width&&k==threshold);
  uint within=simd_prefix_exclusive_sum(eq),total=simd_sum(eq);if(lane==0)warp_counts[warp]=total;threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before=0,all=0;for(uint w=0;w<8;w++){if(w<warp)before+=warp_counts[w];all+=warp_counts[w];}
  bool take=i<width&&(k>threshold||(eq&&equal_before+seen+before+within<need));
  if(take){uint at=atomic_fetch_add_explicit(selected_count+q,1u,memory_order_relaxed);if(at<512)atomic_store_explicit(ids+q*512+at,i,memory_order_relaxed);}
  seen+=all;threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 )MSL",true);
}
inline A radixTop(KernelBank&kb,const A&scores,bool validate=false){
 int n=scores.shape(0),width=scores.shape(1),groups=(width+4095)/4096;
 std::vector<uint32_t> initial(n*2);for(int q=0;q<n;q++)initial[q*2+1]=511;
 A state(initial.data(),{n,2},mx::uint32);
 for(int shift:{24,16,8,0}){
  auto hist=kb.call("prefill_radix_hist",{scores,state},{{n,groups,256}},{mx::uint32},{groups*256,n,1},{256,1,1},{{"SHIFT",shift}})[0];
  state=kb.call("prefill_radix_refine",{hist,state},{{n,2}},{mx::uint32},{256,n,1},{256,1,1},{{"SHIFT",shift}})[0];
 }
 auto counts=kb.call("prefill_radix_count",{scores,state},{{n,groups,2}},{mx::uint32},{groups*256,n,1},{256,1,1})[0];
 auto equal=mx::reshape(cut(counts,1,2,2),{n,groups});auto before=mx::cumsum(equal,1)-equal;
 auto out=kb.fs.at("prefill_radix_gather")({scores,state,counts,before},{{n,512},{n}},{mx::uint32,mx::uint32},{groups*256,n,1},{256,1,1},{},0.f,false,mx::Device::gpu);
 if(validate){mx::eval(out);if(!mx::all(out[1]==A(512u)).item<bool>())throw std::runtime_error("Radix top512 count mismatch");}
 return mx::sort(mx::astype(out[0],mx::int32),1);
}
}
