#include "Compute.hpp"
#include <iostream>
int main(){try{millie_vk::Compute g(0);auto initial=g.buffers.size();
 auto unavailable=g.allocate(size_t(g.properties.limits.maxStorageBufferRange)+1,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,0,true);
 if(unavailable.buffer||g.buffers.size()!=initial)throw std::runtime_error("Oversized optional allocation was not rejected");
 auto b=g.allocate(4096,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,0,true);if(!b.buffer)throw std::runtime_error("Small optional allocation failed");
 std::vector<uint32_t> expected(1024),actual(1024);for(uint32_t i=0;i<1024;i++)expected[i]=i*17+3;
 g.upload(b,expected.data(),4096);g.download(b,actual.data(),4096);if(expected!=actual)throw std::runtime_error("Optional allocation transfer mismatch");
 g.release(b);if(g.buffers.size()!=initial)throw std::runtime_error("Optional allocation not released");
 std::cout<<"Optional allocation limits, transfer, and release passed; memory budget available="<<g.memory_budget_available<<" spare bytes="<<g.available_device_bytes()<<"\n";
 return 0;}catch(std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
