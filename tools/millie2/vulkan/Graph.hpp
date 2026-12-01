#pragma once
#include "Compute.hpp"
#include <map>
#include <array>
#include <chrono>
#include <iostream>
#include <unordered_map>
namespace millie_vk {
struct Params {std::array<uint32_t,32> v{};Params(std::initializer_list<uint32_t> x){std::copy(x.begin(),x.end(),v.begin());}};
static_assert(sizeof(Params)==128);
class Graph:public Compute {
 std::map<std::string,VkPipeline> kernels;
 bool asynchronous=false;size_t submitted_operations=0,submitted_parameters=0;
 struct Flight {VkCommandBuffer command{};VkFence fence{};};std::vector<Flight> flights;std::vector<VkFence> async_fences;std::vector<VkSemaphore> segment_waits;
 bool recording=false,paused=false,profile_enabled=true,last_profile=false;
 double segment_record_seconds=0,segment_execute_seconds=0;
 VkCommandBuffer command{};VkQueryPool profile_queries{},async_queries{};
 std::vector<std::string> profile_names;
 std::chrono::steady_clock::time_point record_start;
 size_t temporary_start=0,scratch_at=0,scratch_peak=0;Buffer scratch{};
 Buffer graph_readback{};void* graph_readback_mapping=nullptr;
 struct Bindings {std::array<VkDescriptorBufferInfo,8> info{};bool operator==(const Bindings&b)const{for(size_t i=0;i<8;i++)if(info[i].buffer!=b.info[i].buffer||info[i].offset!=b.info[i].offset||info[i].range!=b.info[i].range)return false;return true;}};
 struct BindingsHash {size_t operator()(const Bindings&b)const{size_t h=0;for(auto&i:b.info)for(uint64_t v:{uint64_t((uintptr_t)i.buffer),uint64_t(i.offset),uint64_t(i.range)})h^=std::hash<uint64_t>{}(v)+size_t(0x9e3779b97f4a7c15ull)+(h<<6)+(h>>2);return h;}};
 struct Operation {
  bool copy=false,host_readback=false;VkPipeline pipeline{};VkDescriptorSet descriptors{};uint32_t parameter=0,x=0,y=0,z=0;
  VkBuffer indirect{},source{},destination{};VkDeviceSize indirect_offset=0,source_offset=0,destination_offset=0,bytes=0;
  bool operator==(const Operation&b)const{return copy==b.copy&&host_readback==b.host_readback&&pipeline==b.pipeline&&descriptors==b.descriptors&&parameter==b.parameter&&x==b.x&&y==b.y&&z==b.z&&indirect==b.indirect&&source==b.source&&destination==b.destination&&indirect_offset==b.indirect_offset&&source_offset==b.source_offset&&destination_offset==b.destination_offset&&bytes==b.bytes;}
 };
 struct Chunk {std::vector<Operation> operations;VkCommandBuffer command{};bool profiled=false;size_t first_query=0;};std::vector<std::vector<Chunk>> chunks;struct AsyncChunk {std::vector<Operation> operations;VkCommandBuffer command{};size_t first=0,last=0;};std::vector<std::vector<AsyncChunk>> async_chunks;
 std::vector<Operation> operations,cached_operations;std::vector<Params> parameters;
 std::unordered_map<Bindings,VkDescriptorSet,BindingsHash> binding_cache;
 std::vector<VkDescriptorPool> binding_pools;size_t binding_pool_index=0;uint32_t binding_pool_used=0;
 bool cache_descriptors=getenv("MILLIE_VULKAN_DISABLE_DESCRIPTOR_CACHE")==nullptr,bindings_invalid=false;
 bool cache_commands=getenv("MILLIE_VULKAN_DISABLE_COMMAND_CACHE")==nullptr;
 size_t command_cache_variants=8;
 void clear_command(bool deep=true){if(deep){for(auto&v:async_chunks)for(auto&c:v)vkFreeCommandBuffers(device,pool,1,&c.command);async_chunks.clear();}if(command){vkFreeCommandBuffers(device,pool,1,&command);command=VK_NULL_HANDLE;}cached_operations.clear();if(deep){for(auto&group:chunks)for(auto&c:group)if(c.command)vkFreeCommandBuffers(device,pool,1,&c.command);chunks.clear();}}
 VkDescriptorPool binding_pool(){if(binding_pool_used==32768){binding_pool_index++;binding_pool_used=0;}if(binding_pool_index==binding_pools.size()){VkDescriptorPoolSize size[2]={{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,262144},{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,32768}};VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};info.maxSets=32768;info.poolSizeCount=2;info.pPoolSizes=size;VkDescriptorPool value{};check(vkCreateDescriptorPool(device,&info,nullptr,&value),"graph descriptor pool");binding_pools.push_back(value);}binding_pool_used++;return binding_pools[binding_pool_index];}
 void record_operations(VkCommandBuffer target,const std::vector<Operation>&selected,bool profiled,size_t query){
  for(const auto&o:selected){
   if(o.copy){VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&b,0,nullptr,0,nullptr);VkBufferCopy region{o.source_offset,o.destination_offset,o.bytes};vkCmdCopyBuffer(target,o.source,o.destination,1,&region);b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;b.dstAccessMask=o.host_readback?VK_ACCESS_HOST_READ_BIT:VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_TRANSFER_BIT,o.host_readback?VK_PIPELINE_STAGE_HOST_BIT:VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,nullptr,0,nullptr);continue;}
   if(profiled)vkCmdWriteTimestamp(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,profile_queries,query*2);
   vkCmdBindPipeline(target,VK_PIPELINE_BIND_POINT_COMPUTE,o.pipeline);uint32_t parameter_offset=o.parameter*runtime_parameter_stride;vkCmdBindDescriptorSets(target,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&o.descriptors,1,&parameter_offset);
   if(o.indirect){VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_INDIRECT_COMMAND_READ_BIT;vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,0,1,&b,0,nullptr,0,nullptr);vkCmdDispatchIndirect(target,o.indirect,o.indirect_offset);}else vkCmdDispatch(target,o.x,o.y,o.z);
   if(profiled)vkCmdWriteTimestamp(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,profile_queries,query*2+1);query++;
   VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,nullptr,0,nullptr);
  }
 }
 void record(bool profiled){
  clear_command(false);VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};alloc.commandPool=pool;alloc.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;alloc.commandBufferCount=1;check(vkAllocateCommandBuffers(device,&alloc,&command),"allocate graph");VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};check(vkBeginCommandBuffer(command,&begin),"begin graph");
  if(!parameters.empty()){VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);VkBufferCopy region{0,0,parameters.size()*runtime_parameter_stride};vkCmdCopyBuffer(command,runtime_parameter_upload.buffer,runtime_parameter_device.buffer,1,&region);barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_UNIFORM_READ_BIT;vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);}
  if(profiled)vkCmdResetQueryPool(command,profile_queries,0,65536);
  size_t query=0;
  std::vector<VkCommandBuffer> execute;
  for(size_t first=0,index=0;first<operations.size();first+=64,index++){
   size_t last=std::min(first+64,operations.size());if(index==chunks.size())chunks.emplace_back();auto&variants=chunks[index];Chunk*selected=nullptr;
   if(cache_commands)for(auto&candidate:variants)if(candidate.command&&candidate.profiled==profiled&&(!profiled||candidate.first_query==query)&&candidate.operations.size()==last-first&&std::equal(candidate.operations.begin(),candidate.operations.end(),operations.begin()+first)){selected=&candidate;break;}
   if(!selected){if(variants.size()>=command_cache_variants){if(variants.front().command)vkFreeCommandBuffers(device,pool,1,&variants.front().command);variants.erase(variants.begin());}variants.emplace_back();selected=&variants.back();auto&chunk=*selected;VkCommandBufferAllocateInfo a{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};a.commandPool=pool;a.level=VK_COMMAND_BUFFER_LEVEL_SECONDARY;a.commandBufferCount=1;check(vkAllocateCommandBuffers(device,&a,&chunk.command),"allocate graph group");VkCommandBufferInheritanceInfo inheritance{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};begin.pInheritanceInfo=&inheritance;check(vkBeginCommandBuffer(chunk.command,&begin),"begin graph group");chunk.operations.assign(operations.begin()+first,operations.begin()+last);chunk.profiled=profiled;chunk.first_query=query;record_operations(chunk.command,chunk.operations,profiled,query);check(vkEndCommandBuffer(chunk.command),"end graph group");chunk_recordings++;}else chunk_replays++;
   execute.push_back(selected->command);for(size_t j=first;j<last;j++)if(!operations[j].copy)query++;

  }
  if(!execute.empty())vkCmdExecuteCommands(command,execute.size(),execute.data());
  check(vkEndCommandBuffer(command),"end graph");cached_operations=operations;last_profile=profiled;command_recordings++;
 }

public:
 explicit Graph(uint32_t index):Compute(index){
  if(const char*value=getenv("MILLIE_VULKAN_COMMAND_CACHE_VARIANTS")){size_t end=0;auto count=std::stoul(value,&end);if(value[end]||count<1||count>64)throw std::runtime_error("Command cache variants must be between 1 and 64");command_cache_variants=count;}
if(getenv("MILLIE_VULKAN_ASYNC_TRACE")){VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};q.queryType=VK_QUERY_TYPE_TIMESTAMP;q.queryCount=1024;check(vkCreateQueryPool(device,&q,nullptr,&async_queries),"async queries");}operations.reserve(8192);parameters.reserve(8192);if(getenv("MILLIE_VULKAN_PROFILE")){VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};q.queryType=VK_QUERY_TYPE_TIMESTAMP;q.queryCount=65536;check(vkCreateQueryPool(device,&q,nullptr,&profile_queries),"profile queries");}}
 ~Graph(){vkDeviceWaitIdle(device);for(auto f:async_fences)vkDestroyFence(device,f,nullptr);if(async_queries)vkDestroyQueryPool(device,async_queries,nullptr);clear_command();if(graph_readback.buffer){vkUnmapMemory(device,graph_readback.memory);vkDestroyBuffer(device,graph_readback.buffer,nullptr);vkFreeMemory(device,graph_readback.memory,nullptr);}for(auto p:binding_pools)vkDestroyDescriptorPool(device,p,nullptr);if(profile_queries)vkDestroyQueryPool(device,profile_queries,nullptr);}
 size_t scratch_mib=1024;
 uint64_t descriptor_allocations=0,descriptor_hits=0,command_recordings=0,command_replays=0,chunk_recordings=0,chunk_replays=0;
 double record_seconds=0,execute_seconds=0,readback_seconds=0,async_record_seconds=0,async_submit_seconds=0,async_wait_seconds=0;
 void enable_profile(bool enabled){if(recording)throw std::runtime_error("Cannot change profiling during recording");profile_enabled=enabled;}
 void kernel(const std::string&name,const std::string&path,const std::vector<uint32_t>&constants={}){if(recording)throw std::runtime_error("Cannot load a recording graph kernel");clear_command();load(path,constants);kernels[name]=pipeline;}
 Buffer floats(size_t n){size_t bytes=std::max<size_t>(n*4,4);if(!recording)return allocate(bytes);size_t alignment=std::max<size_t>(256,properties.limits.minStorageBufferOffsetAlignment);scratch_at=(scratch_at+alignment-1)/alignment*alignment;if(scratch_at+bytes>scratch.size)throw std::runtime_error("Graph scratch exhausted: need "+std::to_string(scratch_at+bytes)+" bytes, have "+std::to_string(scratch.size));Buffer b=scratch;b.offset=scratch_at;b.size=bytes;scratch_at+=bytes;scratch_peak=std::max(scratch_peak,scratch_at);return b;}
 void zero(Buffer b){if(recording)throw std::runtime_error("Cannot zero a recording graph");submit([&](auto c){vkCmdFillBuffer(c,b.buffer,b.offset,b.size,0);VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;vkCmdPipelineBarrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);});}
 // Every async segment owns its command bytes and unique parameter slots until
 // the forward pass completes. No mapped parameter or command buffer is reused
 // while a preceding segment can still be reading it.
 // Exception cleanup discards unsubmitted work and waits only for work already
 // submitted. Model state may be partial; callers must reset/recreate it.
 void cancel_recording()noexcept{vkDeviceWaitIdle(device);flights.clear();segment_waits.clear();recording=paused=asynchronous=false;operations.clear();parameters.clear();clear_command();}
 size_t scratch_high_water()const{return scratch_peak;}
 void begin_async(){begin();if(!async_fences.empty())check(vkResetFences(device,async_fences.size(),async_fences.data()),"reset async fences");asynchronous=true;submitted_operations=submitted_parameters=0;}
 bool is_async()const{return asynchronous;}
 VkFence flush_async(){
  if(!recording||!asynchronous)throw std::runtime_error("Async graph not recording");
  if(submitted_operations==operations.size()&&segment_waits.empty())return flights.empty()?VK_NULL_HANDLE:flights.back().fence;
  auto host_start=std::chrono::steady_clock::now();Flight f;size_t index=flights.size();if(index==async_chunks.size())async_chunks.emplace_back();auto&variants=async_chunks[index];AsyncChunk*cached=nullptr;
  std::vector<Operation> segment(operations.begin()+submitted_operations,operations.end());
  if(cache_commands)for(auto&v:variants)if(v.first==submitted_parameters&&v.last==parameters.size()&&v.operations==segment){cached=&v;break;}
  for(size_t i=submitted_parameters;i<parameters.size();i++)memcpy((char*)runtime_parameter_mapping+i*runtime_parameter_stride,&parameters[i],sizeof(Params));
  if(cached){f.command=cached->command;command_replays++;}
  else{
   if(variants.size()>=command_cache_variants){vkFreeCommandBuffers(device,pool,1,&variants.front().command);variants.erase(variants.begin());}
   VkCommandBufferAllocateInfo a{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};a.commandPool=pool;a.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;a.commandBufferCount=1;check(vkAllocateCommandBuffers(device,&a,&f.command),"async command");
   VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};check(vkBeginCommandBuffer(f.command,&b),"async begin");
   size_t aq=index*2;if(async_queries){if(aq+1>=1024)throw std::runtime_error("Async trace capacity exceeded");vkCmdResetQueryPool(f.command,async_queries,aq,2);vkCmdWriteTimestamp(f.command,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,async_queries,aq);}
   if(parameters.size()>submitted_parameters){
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;vkCmdPipelineBarrier(f.command,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
    VkBufferCopy region{submitted_parameters*runtime_parameter_stride,submitted_parameters*runtime_parameter_stride,(parameters.size()-submitted_parameters)*runtime_parameter_stride};vkCmdCopyBuffer(f.command,runtime_parameter_upload.buffer,runtime_parameter_device.buffer,1,&region);barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_UNIFORM_READ_BIT;vkCmdPipelineBarrier(f.command,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
   }
   record_operations(f.command,segment,false,0);if(async_queries)vkCmdWriteTimestamp(f.command,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,async_queries,aq+1);check(vkEndCommandBuffer(f.command),"async end");
   variants.push_back({std::move(segment),f.command,submitted_parameters,parameters.size()});command_recordings++;
  }
  if(index==async_fences.size()){VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VkFence fence{};check(vkCreateFence(device,&fc,nullptr,&fence),"async fence");async_fences.push_back(fence);}f.fence=async_fences[index];
  std::vector<VkPipelineStageFlags> stages(segment_waits.size(),VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&f.command;si.waitSemaphoreCount=segment_waits.size();si.pWaitSemaphores=segment_waits.data();si.pWaitDstStageMask=stages.data();auto submitting=std::chrono::steady_clock::now();async_record_seconds+=std::chrono::duration<double>(submitting-host_start).count();check(vkQueueSubmit(queue,1,&si,f.fence),"async submit");async_submit_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-submitting).count();
  flights.push_back(f);segment_waits.clear();submitted_operations=operations.size();submitted_parameters=parameters.size();return f.fence;
 }
 void wait_async(VkFence fence){auto start=std::chrono::steady_clock::now();if(fence)check(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX),"async wait");async_wait_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}
 void depend_async(VkSemaphore semaphore){flush_async();if(semaphore)segment_waits.push_back(semaphore);}
 void copy_host(Buffer src,Buffer dst,size_t bytes){copy(src,dst,bytes);operations.back().host_readback=true;}
 void begin(){if(recording||paused)throw std::runtime_error("Graph already recording");segment_record_seconds=segment_execute_seconds=0;record_start=std::chrono::steady_clock::now();profile_names.clear();parameters.clear();operations.clear();if(!scratch.buffer){uint64_t mib=scratch_mib;if(const char*v=getenv("MILLIE_VULKAN_SCRATCH_MIB")){size_t end=0;mib=std::stoull(v,&end);if(v[end]||mib<64||mib>properties.limits.maxStorageBufferRange/(1024ull*1024))throw std::runtime_error("Invalid Vulkan scratch size");}scratch=allocate(mib*1024*1024);}scratch_at=0;temporary_start=buffers.size();if(!cache_descriptors||bindings_invalid||binding_cache.size()>24576){clear_command();for(auto p:binding_pools)check(vkResetDescriptorPool(device,p,0),"reset graph descriptors");binding_pool_index=0;binding_pool_used=0;binding_cache.clear();bindings_invalid=false;}recording=true;}
 void dispatch(const std::string&name,const std::vector<Buffer>&bs,const Params&p,uint32_t x,uint32_t y=1,uint32_t z=1,Buffer indirect={},size_t indirect_offset=0){
  if(!recording||bs.empty())throw std::runtime_error("Invalid graph dispatch");if(parameters.size()>=65536)throw std::runtime_error("Graph parameter capacity exceeded");Bindings key;for(uint32_t i=0;i<8;i++){auto b=bs[std::min<size_t>(i,bs.size()-1)];key.info[i]={b.buffer,b.offset,b.size};}VkDescriptorSet set;auto cached=cache_descriptors?binding_cache.find(key):binding_cache.end();
  if(cached!=binding_cache.end()){set=cached->second;descriptor_hits++;}else{VkDescriptorSetAllocateInfo a{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};a.descriptorPool=binding_pool();a.descriptorSetCount=1;a.pSetLayouts=&descriptors;check(vkAllocateDescriptorSets(device,&a,&set),"graph descriptor");VkWriteDescriptorSet writes[9]{};VkDescriptorBufferInfo info[9]{};for(uint32_t i=0;i<9;i++){info[i]=i<8?key.info[i]:VkDescriptorBufferInfo{runtime_parameter_device.buffer,0,sizeof(Params)};writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[i].dstSet=set;writes[i].dstBinding=i;writes[i].descriptorCount=1;writes[i].descriptorType=i==8?VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[i].pBufferInfo=&info[i];}vkUpdateDescriptorSets(device,9,writes,0,nullptr);descriptor_allocations++;if(cache_descriptors)binding_cache.emplace(key,set);}
  Operation o;o.pipeline=kernels.at(name);o.descriptors=set;o.parameter=parameters.size();o.x=x;o.y=y;o.z=z;o.indirect=indirect.buffer;o.indirect_offset=indirect.offset+indirect_offset;parameters.push_back(p);operations.push_back(o);
  if(profile_queries&&profile_enabled){if(profile_names.size()>=32768)throw std::runtime_error("Profile query capacity exceeded");profile_names.push_back(name+":"+std::to_string(p.v[0])+":"+std::to_string(p.v[1]));}
 }
 // Host routing can inspect completed logits and replace cache slots between
 // submissions. Keep scratch views alive until the complete forward pass ends.
 void pause(){if(!recording||paused)throw std::runtime_error("Graph cannot pause");finish();segment_record_seconds=record_seconds;segment_execute_seconds=execute_seconds;paused=true;}
 void resume(){if(recording||!paused)throw std::runtime_error("Graph cannot resume");profile_names.clear();parameters.clear();operations.clear();record_start=std::chrono::steady_clock::now();recording=true;paused=false;}
 void copy(Buffer a,Buffer b,size_t n,size_t src=0,size_t dst=0){if(!recording)throw std::runtime_error("Graph not recording");if(src+n>a.size||dst+n>b.size)throw std::runtime_error("Graph copy exceeds buffer");Operation o;o.copy=true;o.source=a.buffer;o.destination=b.buffer;o.source_offset=a.offset+src;o.destination_offset=b.offset+dst;o.bytes=n;operations.push_back(o);}
 void finish(){if(asynchronous){
   auto start=std::chrono::steady_clock::now();wait_async(flush_async());execute_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();record_seconds=std::chrono::duration<double>(start-record_start).count();
   if(async_queries)for(size_t i=0;i<flights.size();i++){uint64_t ts[2];check(vkGetQueryPoolResults(device,async_queries,i*2,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT),"async times");std::cerr<<"async-gpu compute segment="<<i<<" start="<<ts[0]<<" end="<<ts[1]<<" period_ns="<<properties.limits.timestampPeriod<<"\n";}
   flights.clear();asynchronous=false;recording=false;return;
  }if(!recording)throw std::runtime_error("Graph not recording");bool profiled=profile_queries&&profile_enabled;for(size_t i=0;i<parameters.size();i++)memcpy((char*)runtime_parameter_mapping+i*runtime_parameter_stride,&parameters[i],sizeof(Params));if(!cache_commands||!command||last_profile!=profiled||operations!=cached_operations)record(profiled);else command_replays++;
  record_seconds=segment_record_seconds+std::chrono::duration<double>(std::chrono::steady_clock::now()-record_start).count();auto start=std::chrono::steady_clock::now();VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};s.commandBufferCount=1;s.pCommandBuffers=&command;check(vkQueueSubmit(queue,1,&s,VK_NULL_HANDLE),"submit graph");check(vkQueueWaitIdle(queue),"wait graph");execute_seconds=segment_execute_seconds+std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();recording=false;
  if(profiled&&!profile_names.empty()){std::vector<uint64_t> ticks(profile_names.size()*2);check(vkGetQueryPoolResults(device,profile_queries,0,ticks.size(),ticks.size()*8,ticks.data(),8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"profile results");std::map<std::string,std::pair<double,size_t>> totals;for(size_t i=0;i<profile_names.size();i++){auto&t=totals[profile_names[i]];t.first+=(ticks[i*2+1]-ticks[i*2])*properties.limits.timestampPeriod/1e6;t.second++;}std::cerr<<"graph-time record="<<record_seconds<<" execute="<<execute_seconds<<" descriptor_hits="<<descriptor_hits<<" descriptor_allocations="<<descriptor_allocations<<" command_replays="<<command_replays<<" command_recordings="<<command_recordings<<" chunk_replays="<<chunk_replays<<" chunk_recordings="<<chunk_recordings<<"\n";for(auto&[name,v]:totals)std::cerr<<"kernel-time "<<name<<" ms="<<v.first<<" count="<<v.second<<"\n";}
 }
 // Submit the result copy with compute, then expose it only after the queue wait.
 void finish_readback(Buffer src,void*data,size_t bytes){
  if(!recording||!data||bytes==0||bytes>src.size||bytes>256ull*1024*1024)throw std::runtime_error("Invalid graph readback");
  if(!graph_readback.buffer||graph_readback.size<bytes){if(asynchronous){if(graph_readback.buffer)wait_async(flush_async());bindings_invalid=true;}else clear_command();staging(graph_readback,graph_readback_mapping,bytes,true);}
  Operation o;o.copy=true;o.host_readback=true;o.source=src.buffer;o.destination=graph_readback.buffer;o.source_offset=src.offset;o.bytes=bytes;operations.push_back(o);
  finish();auto start=std::chrono::steady_clock::now();memcpy(data,graph_readback_mapping,bytes);readback_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
 }
 size_t scratch_remaining()const{if(!recording)throw std::runtime_error("Graph not recording");return scratch.size-scratch_at;}
 size_t checkpoint()const{if(!recording)throw std::runtime_error("Graph not recording");return scratch_at;}
 void rewind(size_t mark=0){if(!recording||mark>scratch_at)throw std::runtime_error("Invalid graph checkpoint");scratch_at=mark;}
 void release(Buffer b){if(recording)throw std::runtime_error("Cannot release a recording graph buffer");clear_command();bindings_invalid=true;Compute::release(b);}
 void release_last(){if(recording)throw std::runtime_error("Cannot release a recording graph buffer");clear_command();bindings_invalid=true;Compute::release_last();}
 void release_temporaries(){if(recording)throw std::runtime_error("Graph still recording");while(buffers.size()>temporary_start)release_last();}
};
}
