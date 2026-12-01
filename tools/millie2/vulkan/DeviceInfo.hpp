#pragma once
#include "Compute.hpp"
#include <iostream>
namespace millie_vk {
// Use the same unsorted physical-device order as Compute. Querying properties
// does not create a logical device, allocate model memory, or launch kernels.
inline void listDevices(){
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.pApplicationName="Millie Vulkan";app.apiVersion=VK_API_VERSION_1_0;
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};info.pApplicationInfo=&app;
    VkInstance instance{};check(vkCreateInstance(&info,nullptr,&instance),"device discovery");
    try{
        uint32_t count=0;check(vkEnumeratePhysicalDevices(instance,&count,nullptr),"device count");
        std::vector<VkPhysicalDevice> devices(count);check(vkEnumeratePhysicalDevices(instance,&count,devices.data()),"device enumeration");
        for(uint32_t i=0;i<count;i++){
            VkPhysicalDeviceProperties props{};VkPhysicalDeviceMemoryProperties memory{};
            vkGetPhysicalDeviceProperties(devices[i],&props);vkGetPhysicalDeviceMemoryProperties(devices[i],&memory);
            uint64_t bytes=0;for(uint32_t heap=0;heap<memory.memoryHeapCount;heap++)if(memory.memoryHeaps[heap].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)bytes+=memory.memoryHeaps[heap].size;
            std::cout<<"Vulkan"<<i<<": "<<props.deviceName<<" ("<<bytes/(1024*1024)<<" MiB)\n";
        }
    }catch(...){vkDestroyInstance(instance,nullptr);throw;}
    vkDestroyInstance(instance,nullptr);
}
}
