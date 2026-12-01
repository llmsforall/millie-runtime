#pragma once
// Staged transport primitive only. Not installed in any app or benchmark yet.
// Load into the SAME persistent copied expert slabs; no expanded weight bank.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace Q3NativeMetalIO {
struct Span {
 id<MTLBuffer> buffer;
 uint64_t destinationOffset, sourceOffset, bytes;
};
struct Context {
 id<MTLIOCommandQueue> queue;
 id<MTLIOFileHandle> file;
 uint64_t fileBytes;int commandLimit=8;std::string priorityName="normal";
 std::atomic<uint64_t>commands{0},logicalBytes{0},waitNanoseconds{0};
 std::atomic<unsigned>inflight{0},maxInflight{0};

 Context(id<MTLDevice>device,const std::string&path,uint64_t expectedBytes,
         MTLIOPriority priority=MTLIOPriorityNormal):fileBytes(expectedBytes){
  @autoreleasepool {
   if(!device||!expectedBytes)throw std::runtime_error("Native Metal IO missing device/file size");
   NSString*name=[[NSString alloc]initWithUTF8String:path.c_str()];
   NSError*error=nil;
   NSDictionary*attributes=[[NSFileManager defaultManager]attributesOfItemAtPath:name error:&error];
   if(!attributes||[attributes[NSFileSize]unsignedLongLongValue]!=expectedBytes)throw std::runtime_error("Native Metal IO file size mismatch");
   auto descriptor=[MTLIOCommandQueueDescriptor new];
   if(const char*v=getenv("Q3_NATIVE_IO_PRIORITY")){priorityName=v;if(priorityName=="low")priority=MTLIOPriorityLow;else if(priorityName=="high")priority=MTLIOPriorityHigh;else if(priorityName!="normal")throw std::runtime_error("Invalid native IO priority");}
   if(const char*v=getenv("Q3_NATIVE_IO_LIMIT")){commandLimit=atoi(v);if(commandLimit!=1&&commandLimit!=2&&commandLimit!=4&&commandLimit!=8)throw std::runtime_error("Invalid native IO concurrency");}
   descriptor.type=MTLIOCommandQueueTypeConcurrent;descriptor.priority=priority;
   descriptor.maxCommandBufferCount=8;descriptor.maxCommandsInFlight=commandLimit;
   queue=[device newIOCommandQueueWithDescriptor:descriptor error:&error];
   if(!queue)throw std::runtime_error("Native Metal IO queue unavailable: "+std::string([[error localizedDescription]UTF8String]?:"unknown"));
   error=nil;file=[device newIOFileHandleWithURL:[NSURL fileURLWithPath:name] error:&error];
   if(!file)throw std::runtime_error("Native Metal IO file handle unavailable: "+std::string([[error localizedDescription]UTF8String]?:"unknown"));
  }
 }
 void loadPair(const Span&up,const Span&down){
  @autoreleasepool {
   if(up.buffer.device!=down.buffer.device)throw std::runtime_error("Native Metal IO device mismatch");
   for(const auto*span:{&up,&down}){
    if(!span->buffer||span->buffer.storageMode!=MTLStorageModeShared||!span->bytes||
       span->destinationOffset>span->buffer.length||span->bytes>span->buffer.length-span->destinationOffset||
       span->sourceOffset>fileBytes||span->bytes>fileBytes-span->sourceOffset)
     throw std::runtime_error("Native Metal IO expert span bounds");
   }
   unsigned active=inflight.fetch_add(1)+1;
   if(active>8){inflight.fetch_sub(1);throw std::runtime_error("Native Metal IO worker bound exceeded");}
   struct Leave {std::atomic<unsigned>&count;~Leave(){count.fetch_sub(1);}}leave{inflight};
   unsigned old=maxInflight.load();while(old<active&&!maxInflight.compare_exchange_weak(old,active)){}
   // Retained-reference command buffer: both GPU buffers and the file remain
   // alive through IO completion. The existing worker future is not completed
   // until these two exact byte ranges are ready for the consuming GPU step.
   id<MTLIOCommandBuffer>command=[queue commandBuffer];
   if(!command)throw std::runtime_error("Native Metal IO command buffer unavailable");
   command.label=@"Q3 two-matrix expert read";
   for(const auto*span:{&up,&down})
    [command loadBuffer:span->buffer offset:span->destinationOffset size:span->bytes
             sourceHandle:file sourceHandleOffset:span->sourceOffset];
   auto start=std::chrono::steady_clock::now();
   [command commit];[command waitUntilCompleted];
   waitNanoseconds.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count());
   if(command.status!=MTLIOStatusComplete)
    throw std::runtime_error("Native Metal IO load failed: "+std::string([[command.error localizedDescription]UTF8String]?:"incomplete"));
   commands.fetch_add(1);logicalBytes.fetch_add(up.bytes+down.bytes);
  }
 }
};
}
