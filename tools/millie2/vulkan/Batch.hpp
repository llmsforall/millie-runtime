#pragma once
#include "Model.hpp"
#include "Greedy.hpp"
#include "SparseBatch.hpp"
namespace millie_vk {
// Layer-at-a-time prefill. Recurrent updates remain ordered within each chunk.
class Batch {
 friend class MTP;
 Model&m;Graph&g;uint32_t n=0;bool verification=false;const VerificationBuffers* checkpoints=nullptr;size_t owned_start;Buffer residual,row_pairs,expert_weight_temp,expert_input_temp,host_packet,host_entries,host_output,offload_selected;std::array<Buffer,2>early_buffers{},admission_host{},resident_maps{};std::array<void*,2>admission_ptr{};std::array<bool,48> direct_experts{};struct Gather {Buffer weights;uint32_t first,count,kind;};std::vector<Gather> ple_gathers;
 // A speculative sequence restores only a strict prefix. The final state is
 // already live when every proposal is accepted. Diagnostics keep all rows.
 uint32_t checkpoint_rows()const{return n-uint32_t(m.mtp_sequence_checkpoints);}
 Buffer view(Buffer b,size_t first,size_t count){b.offset+=first*4;b.size=count*4;return b;}
 Buffer op(uint32_t code,uint32_t size,uint32_t k,uint32_t groups,Buffer a,Buffer b={},Buffer c={},uint32_t offset=0,uint32_t stride=0){auto out=g.floats(size*n);if(!b.buffer)b=a;if(!c.buffer)c=a;g.dispatch("batch_ops",{a,b,c,out},{code,size,k,groups,offset,stride,m.position},(size+127)/128,n);return out;}
 Buffer norm(Buffer x,uint32_t size,uint32_t group,const std::string&name){return m.norm(x,size*n,group,name);}
 void trace_first(Buffer x,const std::string&label,size_t width){
  const char*dir=getenv("MILLIE_VULKAN_TRACE");if(!dir||!verification)return;
  const char*at=getenv("MILLIE_VULKAN_TRACE_POSITION");if(at&&m.position!=std::stoul(at))return;
  auto saved=g.allocate(width*4);g.copy(x,saved,width*4);m.traces.push_back({"batch-"+label,saved});
 }
 Buffer linear(Buffer x,const std::string&name){const auto& w=m.weights.at(name+".weight");auto rows=w.shape[0],cols=w.shape[1];auto out=g.floats(rows*n);
  if(verification&&(m.host_routing()||getenv("MILLIE_VULKAN_MTP_EXACT_PROJECTIONS"))){
   if(w.kind=="raw"||w.kind=="raw_bf16"){
    bool block=w.kind=="raw_bf16"&&cols%512==0&&!getenv("MILLIE_VULKAN_DISABLE_RAW_BLOCK_LOADS");
    g.dispatch(block?"raw_bf16_block":w.kind=="raw_bf16"?"raw_bf16_mv":"raw_mv",{w.buffer,x,x,out},{rows,cols},rows,1,n);
   }else if(w.kind=="q4"&&rows<=352&&cols>=2560){for(uint32_t t=0;t<n;t++)g.dispatch("q4_wide",{w.buffer,view(x,t*cols,cols),m.zero_id,view(out,t*rows,rows)},{rows,cols,0,0,3,1},rows);}
   else g.dispatch(w.kind=="q4"?m.decode_kernel(cols):"packed_mv",{w.buffer,x,m.zero_id,out},{rows,cols,0,0,w.kind=="q4g16"?4u:3u,1},(rows+3)/4,1,n);
   return out;
  }
  if(verification&&m.mtp_dense_weights.count(name)){
   uint32_t kind=w.kind=="q4g16"?4:3,tile=kind==4?512:256,padded=(cols+tile-1)/tile*tile;auto mark=g.checkpoint();auto input=g.floats(size_t(n)*padded);
   g.dispatch("mtp_dense_input",{x,x,x,input},{n,cols,padded,kind},(n*padded+127)/128);
   g.dispatch("mtp_dense_cached_"+std::to_string(n)+"_"+std::to_string(cols)+"_"+std::to_string(kind),{m.mtp_dense_weights.at(name),input,input,out},{rows,cols,n,kind},(rows+3)/4);
   g.rewind(mark);return out;
  }
  if(verification&&m.mtp_dense_ready&&g.matrix_cm2&&g.mtp_matrix&&n>=3&&(rows>512||getenv("MILLIE_VULKAN_MTP_MATRIX_SMALL"))&&((w.kind=="q4"&&cols%512==0)||(w.kind=="q4g16"&&cols%16==0&&getenv("MILLIE_VULKAN_MTP_MATRIX_G16")))&&rows%16==0&&getenv("MILLIE_VULKAN_MTP_MATRIX")){
   std::string matrix=w.kind=="q4g16"?"mtp_q4g16_matrix":"mtp_q4_matrix";if(getenv("MILLIE_VULKAN_MTP_PADDED"))matrix+="_padded";uint32_t splits=rows<=2560?16:1;
   if(splits>1){auto mark=g.checkpoint();auto partial=g.floats(size_t(rows)*n*splits);g.dispatch(matrix,{w.buffer,x,x,partial},{rows,cols,n,splits},(rows+63)/64,1,splits);g.dispatch("batch_ops",{partial,partial,partial,out},{19,rows,n*rows,splits},(rows+127)/128,n);g.rewind(mark);}
   else g.dispatch(matrix,{w.buffer,x,x,out},{rows,cols,n,1},(rows+63)/64,1);
  }else if(verification&&m.mtp_dense_ready&&n>=2&&!getenv("MILLIE_VULKAN_DISABLE_MTP_DENSE")&&(w.kind=="q4"||w.kind=="q4g16")){g.dispatch("mtp_q4_"+std::to_string(n)+"_"+std::to_string(cols)+"_"+std::to_string(w.kind=="q4g16"?4u:3u),{w.buffer,x,x,out},{rows,cols,n,w.kind=="q4g16"?4u:3u},(rows+3)/4);}else if(verification&&w.kind=="q4"&&rows>352){g.dispatch(m.decode_kernel(cols),{w.buffer,x,m.zero_id,out},{rows,cols,0,0,3,1},(rows+3)/4,1,n);}else if(g.matrix_cm2&&w.kind=="q4"&&n%128==0&&rows<=352&&rows%32==0&&cols>=4096&&cols%512==0){uint32_t splits=cols/512;auto partial=g.floats(size_t(rows)*n*splits);g.dispatch("matrix_split",{w.buffer,x,x,partial},{rows,cols,n,splits},rows/32,n/128,splits);g.dispatch("batch_ops",{partial,partial,partial,out},{19,rows,n*rows,splits},(rows+127)/128,n);}else if(g.matrix_cm2&&(w.kind=="q4"||w.kind=="q4g16")&&n>=128&&cols%16==0&&!getenv("MILLIE_VULKAN_DISABLE_DENSE_BF16")){auto mark=g.checkpoint();auto dense=g.floats(size_t(rows)*cols/2),input=g.floats(size_t(n)*cols/2);uint32_t groups=rows*cols/16,pairs=n*cols/2;g.dispatch("q4_bf16",{w.buffer,w.buffer,w.buffer,dense},{groups,w.kind=="q4g16"?4u:3u},(groups+127)/128);g.dispatch("bf16_input",{x,x,x,input},{pairs},(pairs+127)/128);bool wide=g.dense_wide&&n>=1024&&rows>=2560;uint32_t tile=wide?128:64;g.dispatch(wide?"bf16_matrix_wide":"bf16_matrix",{dense,input,input,out},{rows,cols,n},(rows+tile-1)/tile,(n+tile-1)/tile);g.rewind(mark);}else if(g.matrix_cm2&&w.kind=="q4g16"&&n%32==0)g.dispatch("matrix_g16",{w.buffer,x,x,out},{rows,cols,n,0},(rows+31)/32,n/32);else if(g.matrix_cm2&&w.kind=="q4"&&n%32==0&&rows%32==0&&cols%512==0)g.dispatch("matrix_cm2",{w.buffer,x,x,out},{rows,cols,n,0},rows/32,n/32);else if(g.matrix_cm2&&(w.kind=="raw"||w.kind=="raw_bf16")&&w.bf16&&n>=128&&cols%128==0)g.dispatch(w.kind=="raw_bf16"?"raw_bf16_matrix":"raw_matrix",{w.buffer,x,x,out},{rows,cols,n},(rows+31)/32,(n+31)/32);else if(w.kind=="raw"||w.kind=="raw_bf16")g.dispatch(w.kind=="raw_bf16"?"raw_bf16_mv":"raw_mv",{w.buffer,x,x,out},{rows,cols},rows,1,n);else g.dispatch("packed_mv",{w.buffer,x,m.zero_id,out},{rows,cols,0,0,w.kind=="q4g16"?4u:3u,1},(rows+3)/4,1,n);return out;}
 std::pair<Buffer,Buffer> hc(Buffer x,const std::string&p,Buffer normalized={}){auto output=g.floats(n*2560),injection=g.floats(n*4);auto temporary=g.checkpoint();uint32_t stride=m.weights.at(p+".combined_projection.weight").shape[0];if(!normalized.buffer)normalized=norm(x,10240,2560,p+".hc_norm");
  if(verification&&m.mtp_hc_weights.count(p)){
   const auto&weights=m.mtp_hc_weights.at(p);auto transposed=g.floats(size_t(n)*10240),projected=g.floats(size_t(n)*544);
   g.dispatch("mtp_hc_input",{normalized,normalized,normalized,transposed},{n,10240},n*80);
   g.dispatch("mtp_hc_down_"+std::to_string(n),{weights.first,transposed,m.zero_id,projected},{352,10240},352);
   g.dispatch("mtp_hc_up_"+std::to_string(n),{weights.second,projected,normalized,output,injection},{2560,320,0,544},2560);
   g.rewind(temporary);return {output,injection};
  }
  if(verification&&m.mtp_dense_ready&&!getenv("MILLIE_VULKAN_MTP_DISABLE_EXACT_HC")){
   auto projected=g.floats(size_t(n)*stride);auto&down=m.weights.at(p+".combined_projection.weight");auto&up=m.weights.at(p+".input_mix_weight_up.weight");
   g.dispatch("mtp_cache_hc_down",{down.buffer,normalized,m.zero_id,projected},{stride,10240,0,0,3,1},stride,n);
   g.dispatch("mtp_cache_hc_up",{up.buffer,projected,normalized,output,injection},{2560,320,up.kind=="q4g16"?4u:3u,stride},2560,n);g.rewind(temporary);return {output,injection};
  }
  auto projected=linear(normalized,p+".combined_projection");auto mix=op(2,320,0,0,projected,{},{},0,stride);mix=linear(mix,p+".input_mix_weight_up");g.dispatch("batch_ops",{mix,normalized,mix,output},{20,2560,0,4,0,0,m.position},20,n);g.dispatch("batch_ops",{projected,projected,projected,injection},{13,4,0,0,320,stride,m.position},1,n);g.rewind(temporary);return {output,injection};}

 VkFence submit_admission(Buffer prediction,uint32_t layer,bool local=false){
  auto dst=admission_host[layer%2];
  // The local router has a shared-expert column; preserve that stride for layer 0.
  g.copy_host(prediction,dst,size_t(n)*(local?513:512)*4);return g.flush_async();
 }
 bool split_expert_bank=false;
 Buffer expert_bank(uint32_t layer,bool down){
  auto bank=m.expert_buffer(layer,down,true);
  if(split_expert_bank){
   bank.size=uint64_t(m.split_slots)*m.target_experts.stride(down)+4;
   const auto alignment=g.properties.limits.minStorageBufferOffsetAlignment;
   if(layer%2)bank.offset+=(bank.size+alignment-1)/alignment*alignment;
  }
  return bank;
 }
 void prefetch(uint32_t layer,VkFence fence,bool local=false,VkFence reuse=VK_NULL_HANDLE){
  m.wait_admission(fence);auto route_start=std::chrono::steady_clock::now();auto&cache=m.expert_caches[layer];std::vector<float> admission(size_t(n)*(local?513:512));memcpy(admission.data(),admission_ptr[layer%2],admission.size()*4);std::array<bool,512>needed{};std::vector<uint32_t>maps;maps.reserve(size_t(n)*m.offload.hot);
  bool direct=verification&&m.offload.hot<512;
  const bool learn_backing=m.offload.expert_backing_slots&&n>=16;
  std::array<uint32_t,512> usage{};
  const auto& gpu_ids=m.gpu_cache_ids[layer];
  for(uint32_t t=0;t<n;t++){
   cache.admit(admission.data()+size_t(t)*(local?513:512),m.offload.bias);
   if(checkpoints)m.verified_experts.at(t).at(layer)=cache;
   direct=direct&&cache.physical==gpu_ids;
   for(auto e:cache.physical){needed[e]=true;maps.push_back(e);if(learn_backing)usage[e]++;}
  }
  direct_experts[layer]=direct;
  if(direct){
   m.cache_ready[layer]=m.transfers->upload({{resident_maps[layer%2],maps.data(),m.offload.hot*sizeof(uint32_t)}},layer);
   return;
  }
  std::array<uint32_t,512> slots;
  std::iota(slots.begin(),slots.end(),0);
  if(split_expert_bank){
   uint32_t slot=0;
   for(uint32_t e=0;e<512;e++)if(needed[e])slots[e]=slot++;
   if(slot>m.split_slots)throw std::logic_error("Expert union exceeds a split bank");
   maps.insert(maps.end(),slots.begin(),slots.end());
  }
  const std::array<Buffer,2> banks{expert_bank(layer,false),expert_bank(layer,true)};
  std::array<int,512>cached;cached.fill(-1);for(uint32_t slot=0;slot<m.gpu_cache_ids[layer].size();slot++)if(m.gpu_cache_ids[layer][slot]<512)cached[m.gpu_cache_ids[layer][slot]]=slot;
  std::vector<Compute::Upload>uploads;std::vector<AsyncTransfers::Copy>copies,restore;std::vector<Model::DiskCopy>requests;
  if(m.offload.hot<512)for(uint32_t e=0;e<512;e++)if(needed[e])for(bool down:{false,true}){
   size_t stride=m.target_experts.stride(down);auto dst=banks[down];dst.offset+=size_t(slots[e])*stride;dst.size=stride;
   if(cached[e]>=0){auto src=m.weights.at(m.expert_name(layer,down)).buffer;src.offset+=size_t(cached[e])*stride;src.size=stride;copies.push_back({src,dst,stride});}
   else if(auto backing=m.backing_expert(layer,e,down);backing.buffer)copies.push_back({backing,dst,stride});
   else{if(m.disk)requests.push_back({dst,m.expert_name(layer,down),e});else{auto src=m.host_experts.at(m.expert_name(layer,down)).pinned;src.offset=size_t(e)*stride;src.size=stride;copies.push_back({src,dst,stride});}m.expert_transfer_bytes+=stride;}
  }
  // The union bank includes every final resident. Restore hot slots by device
  // copy after populating that bank, so the next chunk/decode does not reload
  // those weights from RAM. Old hot slots remain untouched until bank reads finish.
  if(m.offload.hot<512)for(uint32_t slot=0;slot<cache.physical.size();slot++)if(m.gpu_cache_ids[layer][slot]!=cache.physical[slot])for(bool down:{false,true}){size_t stride=m.target_experts.stride(down);auto src=banks[down],dst=m.weights.at(m.expert_name(layer,down)).buffer;src.offset+=size_t(slots[cache.physical[slot]])*stride;dst.offset+=size_t(slot)*stride;src.size=dst.size=stride;restore.push_back({src,dst,stride});}
  if(learn_backing)m.refresh_expert_backing(layer,usage,n,restore,banks,slots);
  uploads.push_back({resident_maps[layer%2],maps.data(),maps.size()*4});
  m.prefetch_route_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-route_start).count();
  if(m.disk)m.cache_ready[layer]=m.disk_transfer(requests,uploads,layer,copies,restore,reuse);
  else{
   if(reuse)m.wait_admission(reuse);
   m.cache_ready[layer]=m.transfers->upload(uploads,layer,copies,restore);
  }
  m.gpu_cache_ids[layer]=cache.physical;
 }
 Buffer moe(Buffer x,uint32_t i,Buffer early={}){auto p=m.prefix+"layers."+std::to_string(i)+".mlp";auto logits=linear(x,p+".routing_projection"),ids=g.floats(n*10),weights=g.floats(n*10);if(g.is_async()){if(i==0){auto fence=submit_admission(logits,0,true);m.prefetch_tasks[0]=m.prefetch_worker->submit([this,fence]{prefetch(0,fence,true);});}m.acquire_prefetch(i);g.depend_async(m.cache_ready[i]);m.cache_ready[i]={};g.dispatch(direct_experts[i]?"route_hot_batch":"route_cached_batch",{logits,resident_maps[i%2],ids,weights},{m.offload.hot,10,513,split_expert_bank&&!direct_experts[i]?n*m.offload.hot:0u},n);}else if(m.host_routing())m.route_offloaded(logits,early,i,n,offload_selected,ids,weights,true,checkpoints!=nullptr);else g.dispatch("route",{logits,m.residents,ids,weights},{512,10,513},n);auto input=op(15,2560,0,0,x),sorted=ids,plan=ids;bool grouped=g.expert_cm2&&n>=16;bool tensor=expert_weight_temp.buffer&&n>=4096;bool compact=g.expert_compact&&n>=1024;bool wide=g.expert_wide&&n>=1024;uint32_t tile=(tensor||compact)?32:(wide?128:16);if(grouped){sorted=g.floats(512*(n+1));g.dispatch("expert_groups",{ids,ids,ids,sorted},{n,10},512);plan=g.floats(12+512*((n+tile-1)/tile)+n*10);g.dispatch(tensor?"expert_tensor_plan":"expert_plan",{sorted,sorted,sorted,plan},{n,10,1280,2560,tile},1);}const auto format=m.target_experts;auto project=[&](Buffer weights,Buffer in,Buffer out,uint32_t rows,uint32_t cols,uint32_t stride,uint32_t split){if(grouped){if(tensor){g.dispatch("expert_tensor_unpack",{weights,in,ids,expert_weight_temp,sorted,plan},{rows,cols,stride,split,n,10,tile,format.encoding},(rows*(cols/128)+31)/32,512);g.dispatch("expert_tensor_gather",{weights,in,ids,expert_input_temp,sorted,plan},{rows,cols,stride,split,n,10},0,0,0,plan,split?24:0);g.dispatch(m.expert_kernel(rows,cols),{expert_weight_temp,expert_input_temp,ids,out,sorted,plan},{rows,cols,stride,split,n,10},0,0,0,plan,split?24:0);}else g.dispatch(compact?"expert_compact":wide?"expert_wide":"expert_matrix",{weights,in,ids,out,sorted,plan},{rows,cols,stride,split,n,10,tile,format.encoding},0,0,0,plan,split?24:0);g.dispatch("expert_vector",{weights,in,ids,out,sorted,plan},{rows,cols,stride,split,n,10,tile,format.encoding},0,0,0,plan,split?36:12);}else g.dispatch("packed_mv",{weights,in,ids,out},{rows,cols,stride,split,format.encoding,10},rows/4,10,n);};
  // Keep the activation and reduced output below the temporary checkpoint.
  // Gate/up output dies after activation; down output dies after reduction.
  auto act=g.floats(size_t(n)*6400),routed=g.floats(size_t(n)*2560);auto temporary=g.checkpoint();
  if(verification&&!grouped&&g.properties.limits.maxComputeWorkGroupInvocations>=320&&g.properties.limits.maxComputeWorkGroupSize[0]>=320){
   g.dispatch("expert_gate_act",{(direct_experts[i]?m.expert_buffer(i,false):expert_bank(i,false)),input,ids,act},{1280,2560,format.up,0,format.encoding,10},320,10,n);
   g.dispatch("expert_down_mix",{(direct_experts[i]?m.expert_buffer(i,true):expert_bank(i,true)),act,ids,routed,weights},{2560,640,format.down,1,format.encoding,10},2560,n);
  }else{
  auto up=g.floats(size_t(n)*12800);project((direct_experts[i]?m.expert_buffer(i,false):expert_bank(i,false)),input,up,1280,2560,format.up,0);
  g.dispatch("batch_ops",{up,up,up,act},{6,6400,640,0,0,0,m.position},50,n);g.rewind(temporary);
  auto down=g.floats(size_t(n)*25600);project((direct_experts[i]?m.expert_buffer(i,true):expert_bank(i,true)),act,down,2560,640,format.down,1);
  g.dispatch("batch_ops",{down,weights,down,routed},{7,2560,0,10,0,0,m.position},20,n);g.rewind(temporary);
  }
  auto shared_projection=linear(x,p+".shared_projection"),shared_activation=op(18,640,0,0,shared_projection),shared=linear(shared_activation,p+".shared_expert.down_proj");
  if(getenv("MILLIE_VULKAN_TRACE"))for(auto&entry:std::vector<std::tuple<Buffer,std::string,size_t>>{{logits,"routing",513},{weights,"mixture",10},{routed,"routed",2560},{shared_projection,"shared_projection",1280},{shared_activation,"shared_activation",640},{shared,"shared",2560}})trace_first(std::get<0>(entry),std::get<1>(entry)+"_"+std::to_string(i),std::get<2>(entry));
  return op(9,2560,0,0,routed,shared,logits,512,513);}
 Buffer admission(Buffer residual,uint32_t layer){auto p=m.prefix+"layers."+std::to_string(layer)+".mlp";auto early=hc(residual,m.prefix+"layers."+std::to_string(layer)+".mlp_hyper_connection").first;auto base=linear(early,p+".routing_projection");const auto&a=m.weights.at(p+".skip_router_lora_A.weight"),&b=m.weights.at(p+".skip_router_lora_B.weight");auto hidden=g.floats(size_t(n)*a.shape[0]);auto out=early_buffers[layer%2];g.dispatch("admission_mv",{a.buffer,early,early,hidden},{a.shape[0],a.shape[1],0},a.shape[0],1,n);g.dispatch("admission_mv",{b.buffer,hidden,base,out},{512,b.shape[1],513},512,1,n);return out;}
 Buffer delta(Buffer x,uint32_t i){
  auto p=m.prefix+"layers."+std::to_string(i)+".linear_attn";
  auto combined=linear(x,p+".combined_projection"),conv=g.floats(n*10240),normalized=g.floats(n*4096),gb=g.floats(n*96);
  if(checkpoints&&m.mtp_fused_checkpoints){
   auto all=checkpoints->at(0).at(i).at("conv");size_t stride=all.size;
   for(uint32_t t=0;t<n;t++){const auto&part=checkpoints->at(t).at(i).at("conv");if(part.buffer!=all.buffer||part.offset!=all.offset+t*stride||part.size!=stride)throw std::runtime_error("Noncontiguous convolution checkpoints");}
   all.size*=n;g.dispatch("mtp_conv_checkpoints",{combined,m.state[i].at("conv"),combined,all},{n},80,n*3);
  }else if(checkpoints)for(uint32_t t=0;t<checkpoint_rows();t++)for(uint32_t j=0;j<3;j++){
   int token=int(t)+int(j)-2;auto dst=checkpoints->at(t).at(i).at("conv");
   if(token<0)g.copy(m.state[i].at("conv"),dst,10240*4,size_t(token+3)*10240*4,j*10240*4);
   else g.copy(combined,dst,10240*4,size_t(token)*16512*4,j*10240*4);
  }
  bool direct=n>=3&&!getenv("MILLIE_VULKAN_DISABLE_DIRECT_BATCH_CONV");Buffer z{};
  if(direct){
   auto history=m.state[i].at("conv"),weights=m.weight(p+".conv1d"),alog=m.weights.at(p+".A_log").buffer,bias=m.weights.at(p+".dt_bias").buffer;
   g.dispatch("batch_delta_direct",{combined,weights,history,conv,normalized,gb,alog,bias},{0,n},57,n);
   g.dispatch("batch_delta_direct",{combined,weights,history,history,normalized,gb,alog,bias},{1,n},80,3);
  }else{
   auto qkv=op(0,10240,10240,0,combined,{},{},0,16512);z=op(0,6144,6144,0,combined,{},{},10240,16512);
   auto a=op(0,48,48,0,combined,{},{},16384,16512),b=op(0,48,48,0,combined,{},{},16448,16512),sequence=g.floats((n+3)*10240);
   g.copy(m.state[i].at("conv"),sequence,3*10240*4);g.copy(qkv,sequence,n*10240*4,0,3*10240*4);
   g.dispatch("batch_delta_prepare",{sequence,m.weight(p+".conv1d"),sequence,conv},{0,10240},80,n);
   g.copy(sequence,m.state[i].at("conv"),3*10240*4,n*10240*4);
   g.dispatch("batch_delta_prepare",{conv,conv,conv,normalized},{1},8,n);
   g.dispatch("batch_delta_prepare",{a,b,b,gb,m.weights.at(p+".A_log").buffer,m.weights.at(p+".dt_bias").buffer},{2},1,n);
  }
  auto out=g.floats(n*6144);size_t chunk_workspace=size_t((n+15)/16)*48*8464*4;
  if(checkpoints&&m.mtp_fused_checkpoints){
   auto all=checkpoints->at(0).at(i).at("recurrent");size_t stride=all.size;
   for(uint32_t t=0;t<n;t++){const auto&part=checkpoints->at(t).at(i).at("recurrent");if(part.buffer!=all.buffer||part.offset!=all.offset+t*stride||part.size!=stride)throw std::runtime_error("Noncontiguous recurrent checkpoints");}
   all.size*=n;g.dispatch("mtp_delta_checkpoints",{normalized,conv,gb,out,m.state[i].at("recurrent"),all},{n},32,48);
  }else if(checkpoints){
   for(uint32_t t=0;t<n;t++){
    g.dispatch("delta",{view(normalized,t*4096,4096),view(conv,t*10240,10240),view(gb,t*96,96),view(out,t*6144,6144),m.state[i].at("recurrent")},{},32,48);
    if(t<checkpoint_rows())g.copy(m.state[i].at("recurrent"),checkpoints->at(t).at(i).at("recurrent"),m.state[i].at("recurrent").size);
   }
  }else if(n>=512&&g.delta_cm2&&g.scratch_remaining()>=chunk_workspace+255&&!getenv("MILLIE_VULKAN_DISABLE_CHUNKED_DELTA")){
   auto mark=g.checkpoint();auto prepared=g.floats(chunk_workspace/4);
   g.dispatch("batch_delta_chunk_prepare",{normalized,conv,gb,prepared},{n},(n+15)/16,48);
   g.dispatch("batch_delta_chunk_recurrent",{prepared,prepared,prepared,out,m.state[i].at("recurrent")},{n},4,48);
   g.rewind(mark);
  }else g.dispatch("batch_delta",{normalized,conv,gb,out,m.state[i].at("recurrent")},{n},32,48);
  auto y=g.floats(n*6144);g.dispatch("batch_delta_prepare",{out,m.weight(p+".norm"),direct?combined:z,y},{3,0,0,direct?16512u:0u},12,n);
  return linear(y,p+".out_proj");
 }

 Buffer full(Buffer x,uint32_t i){auto p=m.prefix+"layers."+std::to_string(i)+".self_attn";
  auto gate=g.floats(n*6144),output=g.floats(n*6144);
  const auto projection_scratch=g.checkpoint();
  auto qg=linear(x,p+".q_proj"),q=op(16,6144,256,0,qg);
  g.dispatch("batch_ops",{qg,qg,qg,gate},{16,6144,256,0,256,0,m.position},48,n);
  q=op(14,6144,256,0,norm(q,6144,256,p+".q_norm"));auto k=op(14,512,256,0,norm(linear(x,p+".k_proj"),512,256,p+".k_norm")),v=linear(x,p+".v_proj");q=m.rotate(q,n*6144,256);k=m.rotate(k,n*512,256);v=m.rotate(v,n*512,64);auto projection=linear(x,p+".indexer.index_qk_proj");uint32_t start=m.position;
  if(checkpoints)for(uint32_t t=0;t<checkpoint_rows();t++){
   auto dst=checkpoints->at(t).at(i).at("index_tail");g.copy(m.state[i].at("index_tail"),dst,dst.size);
   for(uint32_t j=0;j<=t;j++)g.copy(projection,dst,128*4,(size_t(j)*640+512)*4,((start+j)%4)*128*4);
  }
  g.dispatch("q8_pack",{k,k,k,m.state[i].at("k")},{m.context,start},n*2);g.dispatch("q8_pack",{v,v,v,m.state[i].at("v")},{m.context,start},n*2);
  AttentionPayload payload{m.state[i].at("k"),m.state[i].at("v"),m.context};
  const bool host=m.stage_host_kv(i);
  bool decoded=false,staged=false;
  // Stage a populated prefix once per layer when many prefill rows reuse it.
  if(g.attention_cm2&&n>=512&&!getenv("MILLIE_VULKAN_DISABLE_ATTENTION_HALF_CACHE")&&g.scratch_remaining()>=size_t(start+n)*2048+256ull*1024*1024){
   payload={unpack_attention_cache(g,payload.k,m.context,start+n),unpack_attention_cache(g,payload.v,m.context,start+n),start+n};
   decoded=true;
  }else if(host&&n>=16&&g.scratch_remaining()>=size_t(start+n)*1088+32ull*1024*1024){
   payload=stage_attention_payload(g,payload.k,payload.v,m.context,start+n);
   staged=true;
  }
  auto scratch_start=g.checkpoint();
  for(uint32_t first=0;first<n;){
   uint32_t count=std::min(128u,n-first),at=start+first;
   // Long prefills may have staged most of the host KV payload in scratch.
   // Score pairs and four temporary matrix products use up to 24 bytes per
   // pooled block per query. Attention outputs reuse the same scratch space.
   if(at+count>65536u){
    const size_t blocks=((size_t(at)+count)/4+1023)/1024*1024;
    const size_t bytes_per_query=std::max<size_t>(24*blocks+64*1024,768*1024);
    const size_t free=g.scratch_remaining();
    const size_t usable=free>4*1024*1024?free-4*1024*1024:0;
    count=std::min<size_t>(count,std::max<size_t>(1,usable/bytes_per_query));
   }
   // Verification must use the same attention path as decoding each position.
   if(verification&&g.attention_cm2&&at<511&&at+count>511)count=511-at;
   const bool streamed=m.use_rba(i)&&n<=5;
   auto choices=streamed?m.zero_id:g.floats(count*2051);auto temporary=g.checkpoint();
   auto selected=sparse_batch(g,view(projection,first*640,count*640),m.state[i].at("index_tail"),m.state[i].at("index_keys"),m.weight(p+".indexer.q_layernorm"),m.weight(p+".indexer.k_layernorm"),at,count,true,streamed);
   if(selected.buffer)g.copy(selected,choices,count*2051*4);else choices=m.zero_id;
   g.rewind(temporary);
   auto query=view(q,first*6144,count*6144),destination=view(output,first*6144,count*6144);
   const bool matrix=g.attention_cm2&&at+count>=512;
   auto rows=payload;
   if(decoded&&!matrix)rows={m.state[i].at("k"),m.state[i].at("v"),m.context};
   const bool gathered=host&&!staged&&(!decoded||!matrix)&&count<=8;
   if(streamed){if(first||count!=n||!gathered)throw std::runtime_error("Unsupported RBA batch");rows=m.rba_payload(i,projection,rows.k,rows.v,at,count);}else if(gathered)rows=gather_attention_payload(g,rows.k,rows.v,choices,at+1,rows.pitch,count);
   if(matrix)matrix_attention(g,query,rows.k,rows.v,choices,destination,at+1,rows.pitch,count,decoded,gathered);
   else{
    uint32_t parts=(std::min(at+count,2051u)+63)/64;
    auto partial=g.floats(size_t(count)*24*parts*257);
    g.dispatch("batch_attend",{query,rows.k,rows.v,partial,choices},{at+1,rows.pitch,0,parts,0,gathered?1u:0u},(parts+3)/4,24,count);
    g.dispatch("batch_merge",{partial,partial,partial,destination},{parts},2,24,count);
   }
   g.rewind(scratch_start);first+=count;
  }
  // The output projection only needs the attention result and its gate.
  g.rewind(projection_scratch);
  return linear(op(17,6144,0,0,m.rotate(output,n*6144,64),gate),p+".o_proj");}
 void prepare_rows(const std::vector<uint32_t>&tokens){if(m.host_embeddings){auto packet=m.host_rows.gather(m.host_row_requests(tokens));m.upload_host_rows(packet,host_packet,host_entries);return;}std::vector<std::vector<uint32_t>> grouped(m.shards.size());std::vector<uint32_t> pairs;for(uint32_t t=0;t<tokens.size();t++){pairs.push_back(tokens[t]);pairs.push_back(t*2560);m.history.push_back(tokens[t]);uint64_t ts[3]={tokens[t],248044,248044};for(int j=1;j<=2;j++){int at=int(m.history.size())-1-j;if(at>=0&&std::find(m.history.begin()+at,m.history.end()-1,248044)==m.history.end()-1)ts[j]=m.history[at];}uint32_t head=0;for(int order:{2,3}){uint64_t hash=ts[0]*m.multipliers[0];for(int j=1;j<order;j++)hash^=ts[j]*m.multipliers[j];for(int h=(order-2)*8;h<(order-1)*8;h++){uint64_t id=hash%m.vocab_sizes[h]+m.offsets[h];auto it=std::upper_bound(m.shards.begin(),m.shards.end(),std::make_pair(id,std::string(1,char(127))));if(it==m.shards.begin())throw std::runtime_error("PLE shard missing");--it;auto&rows=grouped[it-m.shards.begin()];rows.push_back(uint32_t(id-it->first));rows.push_back(t*2560+head++*160);}}}ple_gathers.clear();for(size_t shard=0;shard<grouped.size();shard++)if(!grouped[shard].empty()){ple_gathers.push_back({m.weights.at(m.shards[shard].second).buffer,uint32_t(pairs.size()/2),uint32_t(grouped[shard].size()/2),embedding_encoding(m.weights.at(m.shards[shard].second).kind)});pairs.insert(pairs.end(),grouped[shard].begin(),grouped[shard].end());}g.upload(row_pairs,pairs.data(),pairs.size()*4);}
 Buffer ple(Buffer x){auto p=m.prefix+"layers.1.ple";auto emb=m.host_embeddings?view(host_output,n*2560,n*2560):g.floats(n*2560);if(!m.host_embeddings)for(auto&gather:ple_gathers)g.dispatch("row_gather",{gather.weights,row_pairs,row_pairs,emb},{160,gather.first,gather.count,gather.kind},gather.count);
  auto out=g.floats(n*10240);
  auto layer_scratch=g.checkpoint();
  auto gv=g.floats(n*10240);
  auto gate_scratch=g.checkpoint();
  auto key=norm(linear(emb,p+".key_proj"),10240,2560,p+".norm_key");
  auto query=norm(x,10240,2560,p+".norm_query");
  auto value=linear(emb,p+".value_proj");
  g.dispatch("batch_ple",{key,query,value,gv},{0},1,n);
  g.rewind(gate_scratch);
  auto cv=norm(gv,10240,2560,p+".norm_conv");
  auto sequence=g.floats((n+9)*10240);
  g.copy(m.state[1].at("ple"),sequence,9*10240*4);
  g.copy(cv,sequence,n*10240*4,0,9*10240*4);
  g.dispatch("batch_ple",{x,gv,sequence,out,m.weight(p+".conv1d")},{1,10240},80,n);
  if(checkpoints)for(uint32_t t=0;t<checkpoint_rows();t++)g.copy(sequence,checkpoints->at(t).at(1).at("ple"),9*10240*4,(t+1)*10240*4);
  g.copy(sequence,m.state[1].at("ple"),9*10240*4,n*10240*4);
  g.rewind(layer_scratch);
  return out;}
public:
 Batch(Model&model,uint32_t capacity):m(model),g(model.g){g.begin();g.finish();g.release_temporaries();owned_start=g.buffers.size();if(m.async_offload())for(size_t i=0;i<2;i++){admission_host[i]=g.allocate(size_t(capacity)*513*4,g.readback_flags());check(vkMapMemory(g.device,admission_host[i].memory,0,admission_host[i].size,0,&admission_ptr[i]),"batch admission map");resident_maps[i]=g.allocate((size_t(capacity)*m.offload.hot+(m.offload.shared_expert_bank?512:0))*4);}residual=g.floats(size_t(capacity)*10240);row_pairs=g.floats(size_t(capacity)*17*2);if(m.offload.budget){offload_selected=g.allocate(size_t(capacity)*20*4);if(m.offload.early)for(auto&b:early_buffers)b=g.floats(size_t(capacity)*512);}if(m.host_embeddings){host_packet=g.allocate(size_t(capacity)*32768+4);host_entries=g.allocate(size_t(capacity)*17*5*4);host_output=g.floats(size_t(capacity)*5120);}if(capacity>=4096&&g.expert_cm2&&!getenv("MILLIE_VULKAN_DISABLE_EXPERT_TENSOR")){
   size_t weight_bytes=size_t(512)*1280*2560*2,input_bytes=size_t(512+(capacity*10)/32)*32*2560*2;
   // The packed path remains available when the extra layer scratch will not fit.
   if(weight_bytes<=g.properties.limits.maxStorageBufferRange&&input_bytes<=g.properties.limits.maxStorageBufferRange&&g.available_device_bytes()>=weight_bytes+input_bytes+512ull*1024*1024){
    expert_weight_temp=g.allocate(weight_bytes,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,0,true);
    if(expert_weight_temp.buffer){expert_input_temp=g.allocate(input_bytes,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,0,true);if(!expert_input_temp.buffer){g.release(expert_weight_temp);expert_weight_temp={};}}
   }
  }}

 ~Batch(){m.drain_prefetch();if(std::uncaught_exceptions())g.cancel_recording();for(size_t i=0;i<2;i++)if(admission_ptr[i])vkUnmapMemory(g.device,admission_host[i].memory);while(g.buffers.size()>owned_start)g.release_last();}
 std::vector<float> run(const std::vector<uint32_t>&tokens,bool logits_required,std::vector<float>* hidden=nullptr,std::vector<float>* all_logits=nullptr,const VerificationBuffers* states=nullptr,std::vector<uint32_t>*selections=nullptr){n=tokens.size();checkpoints=states;if(selections&&!m.mtp_dense_ready)throw std::runtime_error("Greedy verification requires MTP initialization");if(all_logits&&selections)throw std::runtime_error("Choose logits or greedy readback");if(checkpoints&&((!all_logits&&!selections)||n>checkpoints->size()))throw std::runtime_error("Invalid verification buffers");verification=(all_logits||selections)&&n<=8&&!getenv("MILLIE_VULKAN_DISABLE_MTP_VERIFY_KERNELS");if(n==0||n*10240*4>residual.size||m.position+n>m.context)throw std::runtime_error("Invalid prefill chunk");split_expert_bank=m.offload.shared_expert_bank&&m.offload.hot+10ull*(n-1)<=m.split_slots;if(!m.promoted_hot.empty()&&!split_expert_bank)throw std::logic_error("Batch too large for decode pool");
  const bool overlap_expert_transfers=!m.offload.shared_expert_bank||split_expert_bank;
  prepare_rows(tokens);if(m.async_offload()){m.transfers->begin();g.begin_async();}else g.begin();bool fused=n>=4096&&!getenv("MILLIE_VULKAN_DISABLE_BATCH_RESIDUAL_NORM");Buffer normalized=fused?g.floats(n*10240):Buffer{};auto scratch_base=g.checkpoint();auto embedded=m.host_embeddings?view(host_output,0,n*2560):g.floats(n*2560);if(m.host_embeddings)m.decode_host_rows(host_packet,host_entries,host_output,n*17);else{auto embedding=m.weights.at(m.prefix+"embed_tokens.weight");g.dispatch("row_gather",{embedding.buffer,row_pairs,row_pairs,embedded},{2560,0,n,embedding_encoding(embedding.kind)},n);}g.dispatch("batch_ops",{embedded,embedded,embedded,residual},{0,10240,2560},80,n);g.rewind(scratch_base);
  trace_first(residual,"embedding",10240);bool normalized_ready=false;Buffer early{};
  auto update_residual=[&](Buffer injection,Buffer update,const std::string&next){
   if(fused&&!next.empty()){
    const auto&w=m.weights.at(next+".hc_norm.weight");
    g.dispatch("batch_residual_norm",{residual,w.buffer,injection,update,residual,normalized},{n*4,2560,uint32_t(w.buffer.size/4),1},n*4);
    normalized_ready=true;
   }else{
    g.dispatch("batch_ops",{residual,injection,update,residual},{4,10240,2560},80,n);
    normalized_ready=false;
   }
   g.rewind(scratch_base);
  };
  for(uint32_t i=0;i<m.layers;i++){
   if(i%4==2&&m.use_rba(i+1)&&n<=5){
    auto mark=g.checkpoint();auto p=m.prefix+"layers."+std::to_string(i+1)+".";
    auto mixed=hc(residual,p+"attn_hyper_connection").first;
    auto forecast=linear(mixed,p+"self_attn.indexer.index_qk_proj");
    g.copy(forecast,m.rba_layers[i/4].early,size_t(n)*640*4);g.rewind(mark);
   }
   if(i==1){auto x=ple(residual);trace_first(x,"ple",10240);g.copy(x,residual,n*10240*4);g.rewind(scratch_base);normalized_ready=false;}
   auto p=m.prefix+"layers."+std::to_string(i)+".";
   auto h=hc(residual,p+"attn_hyper_connection",normalized_ready?normalized:Buffer{});
   trace_first(h.first,"attn_in_"+std::to_string(i),2560);auto attention=i%4==3?full(h.first,i):delta(h.first,i);trace_first(attention,"attn_out_"+std::to_string(i),2560);
   update_residual(h.second,attention,p+"mlp_hyper_connection");
   auto next_early=m.offload.early&&i+1<m.layers?admission(residual,i+1):Buffer{};
   VkFence next_admission=m.async_offload()&&next_early.buffer?submit_admission(next_early,i+1):VK_NULL_HANDLE;
   if(next_admission&&overlap_expert_transfers)m.prefetch_tasks[i+1]=m.prefetch_worker->submit([this,i,next_admission]{prefetch(i+1,next_admission);});
   h=hc(residual,p+"mlp_hyper_connection",normalized_ready?normalized:Buffer{});
   trace_first(h.first,"moe_in_"+std::to_string(i),2560);auto update=moe(h.first,i,early);trace_first(update,"moe_out_"+std::to_string(i),2560);early=next_early;
   auto next=i>0&&i+1<m.layers?m.prefix+"layers."+std::to_string(i+1)+".attn_hyper_connection":std::string{};
   update_residual(h.second,update,next);trace_first(residual,"residual_"+std::to_string(i),10240);
   if(next_admission){
    const auto finished_layer=g.flush_async();
    if(!overlap_expert_transfers)
     m.prefetch_tasks[i+1]=m.prefetch_worker->submit([this,i,next_admission,finished_layer]{
      prefetch(i+1,next_admission,false,finished_layer);
     });
   }
  }
  Buffer logits{},choices{};std::vector<Buffer> token_logits;if(all_logits||selections){
   auto sample_hidden=g.floats(size_t(n)*2560);for(uint32_t t=0;t<n;t++){auto h=m.hc(view(residual,t*10240,10240),m.prefix+"hyper_connection_mixer",false).first;g.copy(h,sample_hidden,2560*4,0,t*2560*4);}
   auto batch_logits=linear(sample_hidden,"lm_head");uint32_t rows=m.weights.at("lm_head.weight").shape[0];if(selections)choices=greedy_tokens(g,batch_logits,248077,rows,n);else for(uint32_t t=0;t<n;t++)token_logits.push_back(view(batch_logits,size_t(t)*rows,m.logit_width));
  }if(logits_required)logits=m.linear(m.hc(view(residual,(n-1)*10240,10240),m.prefix+"hyper_connection_mixer",false).first,"lm_head");std::vector<float> result;
  if(selections){
   size_t count=size_t(n)*4,hidden_count=hidden?size_t(n)*10240:0;auto packed=g.floats(count+hidden_count);std::vector<uint32_t>host(count+hidden_count);
   g.copy(choices,packed,count*4);if(hidden)g.copy(residual,packed,hidden_count*4,0,count*4);g.finish_readback(packed,host.data(),host.size()*4);
   selections->resize(n);for(uint32_t t=0;t<n;t++)selections->at(t)=greedy_id(host.data()+t*4,248077);
   if(hidden){hidden->resize(hidden_count);memcpy(hidden->data(),host.data()+count,hidden_count*4);}
   if(logits_required){result.resize(m.logit_width);g.download(logits,result.data(),result.size()*4);}
  }else if(all_logits){
   size_t count=size_t(n)*m.logit_width,hidden_count=hidden?size_t(n)*10240:0;auto packed=g.floats(count+hidden_count);std::vector<float>host(count+hidden_count);
   for(uint32_t t=0;t<n;t++)g.copy(token_logits[t],packed,m.logit_width*4,0,size_t(t)*m.logit_width*4);
   if(hidden)g.copy(residual,packed,hidden_count*4,0,count*4);
   g.finish_readback(packed,host.data(),host.size()*4);all_logits->assign(host.begin(),host.begin()+count);
   if(hidden)hidden->assign(host.begin()+count,host.end());
   if(logits_required){result.resize(m.logit_width);g.download(logits,result.data(),result.size()*4);}
  }else{
   g.finish();if(logits_required){result.resize(m.logit_width);g.download(logits,result.data(),result.size()*4);}
   if(hidden){hidden->resize(size_t(n)*10240);g.download(residual,hidden->data(),hidden->size()*4);}
  }if(m.transfers)m.transfers->retire();m.save_traces();g.release_temporaries();m.position+=n;return result;}
};
}
