#pragma once
#include <map>
#include "Compute.hpp"
#include <array>
#include <iostream>
#include <chrono>
namespace millie_vk {
// Two host staging slots can be recycled after their transfer fences, without
// waiting for the compute queue. Semaphores survive until their GPU consumers
// have completed; destination cache slots must not have an outstanding reader.
class AsyncTransfers {
 Compute&g;VkCommandPool pool{};VkQueryPool queries{};VkSemaphore epoch_ready{};bool epoch_pending=false;
 struct Slot {Buffer buffer{};void*mapping=nullptr;VkFence fence{};bool submitted=false;};
 std::array<Slot,2> slots;size_t next=0;
 struct Flight {VkCommandBuffer command{};VkSemaphore ready{};uint32_t label=0;size_t bytes=0;};
 std::vector<Flight> flights;size_t active=0;bool in_epoch=false;
public:
 double pack_seconds=0,submit_seconds=0,wait_seconds=0;
 explicit AsyncTransfers(Compute&compute):g(compute){
  if(g.queue==g.transfer_queue)throw std::runtime_error("Asynchronous transfers require a separate queue");
  VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pc.queueFamilyIndex=g.transfer_family;pc.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;check(vkCreateCommandPool(g.device,&pc,nullptr,&pool),"transfer pool");
  if(getenv("MILLIE_VULKAN_ASYNC_TRACE")&&g.transfer_timestamp_bits){VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qp.queryType=VK_QUERY_TYPE_TIMESTAMP;qp.queryCount=8192;check(vkCreateQueryPool(g.device,&qp,nullptr,&queries),"transfer timestamps");}
  std::cerr<<"async-transfer compute_family="<<g.family<<" transfer_family="<<g.transfer_family<<" separate_queue="<<(g.queue!=g.transfer_queue)<<"\n";
 }
 ~AsyncTransfers(){vkDeviceWaitIdle(g.device);retire();for(auto&f:flights)if(f.ready)vkDestroySemaphore(g.device,f.ready,nullptr);if(epoch_ready)vkDestroySemaphore(g.device,epoch_ready,nullptr);for(auto&s:slots)if(s.buffer.buffer){vkUnmapMemory(g.device,s.buffer.memory);g.destroy_buffer(s.buffer);}for(auto&s:slots)if(s.fence)vkDestroyFence(g.device,s.fence,nullptr);if(queries)vkDestroyQueryPool(g.device,queries,nullptr);vkDestroyCommandPool(g.device,pool,nullptr);}
 // Make initialized/cache-reset device weights visible to transfer reads.
 // A host fence wait alone is not a cross-queue device memory dependency.
 void begin(){if(in_epoch||active)throw std::runtime_error("Transfer epoch still active");if(!epoch_ready){VkSemaphoreCreateInfo sc{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};check(vkCreateSemaphore(g.device,&sc,nullptr,&epoch_ready),"transfer epoch");}check(vkResetCommandPool(g.device,pool,0),"reset transfer commands");VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.signalSemaphoreCount=1;si.pSignalSemaphores=&epoch_ready;check(vkQueueSubmit(g.queue,1,&si,VK_NULL_HANDLE),"publish initialized weights");epoch_pending=true;in_epoch=true;}

 struct Copy {Buffer source,destination;size_t bytes;};
 VkSemaphore upload(const std::vector<Compute::Upload>&items,uint32_t label,const std::vector<Copy>&copies={},const std::vector<Copy>&after={},const std::function<void(void*)>&fill={},bool signal_ready=true){
  if(!in_epoch)throw std::runtime_error("No transfer epoch");auto host_start=std::chrono::steady_clock::now();size_t total=0;for(auto&i:items){if(i.size>i.destination.size||i.size%4||i.destination.offset%4||(!i.data&&!fill))throw std::runtime_error("Invalid asynchronous upload");total+=i.size;}for(auto&c:copies)if(c.bytes>c.source.size||c.bytes>c.destination.size||c.bytes%4||c.source.offset%4||c.destination.offset%4)throw std::runtime_error("Invalid asynchronous copy");for(auto&c:after)if(c.bytes>c.source.size||c.bytes>c.destination.size||c.bytes%4||c.source.offset%4||c.destination.offset%4)throw std::runtime_error("Invalid post-copy region");if(!total&&copies.empty()&&after.empty())return {};
  auto&s=slots[next++%slots.size()];
  if(!s.fence){
   VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   check(vkCreateFence(g.device,&fc,nullptr,&s.fence),"transfer staging fence");
  }
  if(s.submitted){
   check(vkWaitForFences(g.device,1,&s.fence,VK_TRUE,UINT64_MAX),"staging reuse fence");
   s.submitted=false;
  }
  check(vkResetFences(g.device,1,&s.fence),"reset staging fence");
  auto packing=std::chrono::steady_clock::now();wait_seconds+=std::chrono::duration<double>(packing-host_start).count();
  if(s.buffer.size<std::max<size_t>(total,4)){if(s.buffer.buffer){vkUnmapMemory(g.device,s.buffer.memory);g.destroy_buffer(s.buffer);}s.buffer=g.allocate((std::max<size_t>(total,4)+4095)/4096*4096,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);g.buffers.pop_back();check(vkMapMemory(g.device,s.buffer.memory,0,s.buffer.size,0,&s.mapping),"map async staging");}
  if(fill)fill(s.mapping);
  if(active==flights.size()){Flight f;VkCommandBufferAllocateInfo a{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};a.commandPool=pool;a.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;a.commandBufferCount=1;check(vkAllocateCommandBuffers(g.device,&a,&f.command),"transfer command");flights.push_back(f);}
  auto&f=flights[active];
  if(signal_ready&&!f.ready){
   VkSemaphoreCreateInfo sc{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
   check(vkCreateSemaphore(g.device,&sc,nullptr,&f.ready),"transfer semaphore");
  }
  f.label=label;f.bytes=total;for(auto&c:copies)if(!c.source.device_local)f.bytes+=c.bytes;VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};b.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;check(vkBeginCommandBuffer(f.command,&b),"transfer begin");
  size_t q=active*2;if(queries&&q+1>=8192)throw std::runtime_error("Transfer trace capacity exceeded");if(queries){vkCmdResetQueryPool(f.command,queries,q,2);vkCmdWriteTimestamp(f.command,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries,q);}
  using Regions=std::map<std::pair<VkBuffer,VkBuffer>,std::vector<VkBufferCopy>>;
  auto record_regions=[&](const Regions& groups){
   for(const auto& [buffers,regions]:groups)
    vkCmdCopyBuffer(f.command,buffers.first,buffers.second,uint32_t(regions.size()),regions.data());
  };
  Regions bank;
  size_t at=0;
  for(const auto& item:items){
   if(item.data)memcpy((char*)s.mapping+at,item.data,item.size);
   bank[{s.buffer.buffer,item.destination.buffer}].push_back({at,item.destination.offset,item.size});
   at+=item.size;
  }
  for(const auto& c:copies)
   bank[{c.source.buffer,c.destination.buffer}].push_back({c.source.offset,c.destination.offset,c.bytes});
  record_regions(bank);
  if(!after.empty()){
   VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
   barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT;
   barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
   vkCmdPipelineBarrier(f.command,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
   Regions restore;
   for(const auto& c:after)
    restore[{c.source.buffer,c.destination.buffer}].push_back({c.source.offset,c.destination.offset,c.bytes});
   record_regions(restore);
  }
  if(queries)vkCmdWriteTimestamp(f.command,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,q+1);check(vkEndCommandBuffer(f.command),"transfer end");
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&f.command;si.signalSemaphoreCount=signal_ready?1:0;si.pSignalSemaphores=signal_ready?&f.ready:nullptr;VkPipelineStageFlags stage=VK_PIPELINE_STAGE_TRANSFER_BIT;if(epoch_pending){si.waitSemaphoreCount=1;si.pWaitSemaphores=&epoch_ready;si.pWaitDstStageMask=&stage;}auto submitting=std::chrono::steady_clock::now();pack_seconds+=std::chrono::duration<double>(submitting-packing).count();check(vkQueueSubmit(g.transfer_queue,1,&si,s.fence),"transfer submit");submit_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-submitting).count();epoch_pending=false;s.submitted=true;active++;return signal_ready?f.ready:VK_NULL_HANDLE;
 }
 // Call only after the compute submissions consuming ready have finished.
 void retire(){
  // Every transfer runs on the same queue. The latest submission to each
  // staging slot covers all earlier submissions that used that slot.
  for(auto& s:slots)if(s.submitted){
   check(vkWaitForFences(g.device,1,&s.fence,VK_TRUE,UINT64_MAX),"transfer retire");
   s.submitted=false;
  }
  if(queries)for(size_t i=0;i<active;i++){
   const auto& f=flights[i];
   uint64_t ts[2];
   check(vkGetQueryPoolResults(g.device,queries,i*2,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"transfer times");
   std::cerr<<"async-gpu transfer layer="<<f.label<<" start="<<ts[0]<<" end="<<ts[1]<<" bytes="<<f.bytes<<" period_ns="<<g.properties.limits.timestampPeriod<<"\n";
  }
  active=0;in_epoch=false;epoch_pending=false;
 }
};
}
