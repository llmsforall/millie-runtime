#pragma once
#include "NativeMetalIO.hpp"
#include "engine/NativeModel.hpp"
#include <array>
#include <memory>
namespace Q3NativeMetalIO {
struct Slabs {
 std::shared_ptr<Context>io;
 std::vector<nm::A>owners;
 std::array<Span,48>up,down;
};
inline std::shared_ptr<Slabs>install(nm::Model&m,const std::string&path){
 if(!m.q3Experts||m.hot!=32||!m.slab||!m.directSlabReads||m.mappedExperts||m.fixed||
    !m.decodeRouteMode.empty()||m.diagnosticFrozenExpertPool||m.nativeSlabPairRead||getenv("Q3_SPLIT_SLAB_READS"))
  throw std::runtime_error("Native IO requires ordinary streaming copied32 slabs");
 auto state=std::make_shared<Slabs>();state->owners.reserve(96);
 id<MTLDevice>device=nil;
 for(int layer=0;layer<48;layer++){
  const auto&cache=m.caches.at(layer);
  if(cache.slots.size()!=32||cache.queue.size()!=32||!cache.gpuUp||!cache.gpuDown)
   throw std::runtime_error("Native IO installation needs complete normal cache");
  for(bool down:{false,true}){
   const auto&a=down?*cache.gpuDown:*cache.gpuUp;
   auto bytes=uint64_t(down?m.expertDownBytes:m.expertUpBytes);
   if(a.dtype()!=nm::mx::uint8||a.nbytes()!=32*bytes||!a.is_available())
    throw std::runtime_error("Native IO slab dtype/shape/readiness");
   id<MTLBuffer>buffer=(__bridge id<MTLBuffer>)const_cast<void*>(a.buffer().ptr());
   if(!buffer||buffer.storageMode!=MTLStorageModeShared||!buffer.contents)
    throw std::runtime_error("Native IO requires shared native slabs");
   if(device&&device!=buffer.device)throw std::runtime_error("Native IO mixed devices");
   device=buffer.device;
   auto begin=reinterpret_cast<uintptr_t>(buffer.contents);
   auto data=reinterpret_cast<uintptr_t>(a.data<uint8_t>());
   if(data<begin||data-begin>buffer.length||a.nbytes()>buffer.length-(data-begin))
    throw std::runtime_error("Native IO native slab bounds");
   auto layout=m.w.layouts.at(m.expertName(layer,down));
   if(layout.at("nbytes").get<uint64_t>()!=512*bytes)
    throw std::runtime_error("Native IO expert file extent");
   Span span{buffer,uint64_t(data-begin),layout.at("offset").get<uint64_t>(),bytes};
   (down?state->down:state->up).at(layer)=span;
   state->owners.push_back(a); // Retain exact MLX allocations, no copies.
  }
 }
 state->io=std::make_shared<Context>(device,path,m.w.manifest.at("file_bytes").get<uint64_t>());
 m.nativeSlabPairRead=[&m,state](int layer,int expert,int slot){
  if(layer<0||layer>=48||expert<0||expert>=512||slot<0||slot>=32)
   throw std::runtime_error("Native IO expert/slot bounds");
  auto up=state->up.at(layer),down=state->down.at(layer);
  up.sourceOffset+=uint64_t(expert)*up.bytes;down.sourceOffset+=uint64_t(expert)*down.bytes;
  up.destinationOffset+=uint64_t(slot)*up.bytes;down.destinationOffset+=uint64_t(slot)*down.bytes;
  state->io->loadPair(up,down); // Complete before the existing future joins.
  m.w.bytes.fetch_add(up.bytes+down.bytes);
 };
 return state;
}
inline nm::J stats(const std::shared_ptr<Slabs>&s){
 if(!s)return {{"enabled",false}};
 return {{"enabled",true},{"commands",s->io->commands.load()},
  {"logical_bytes",s->io->logicalBytes.load()},{"summed_worker_wait_ns",s->io->waitNanoseconds.load()},
  {"max_inflight",s->io->maxInflight.load()},{"worker_limit",8},{"native_command_limit",s->io->commandLimit},{"native_priority",s->io->priorityName},
  {"persistent_slab_allocations_retained",s->owners.size()},
  {"extra_weight_copy_bytes",0},{"driver_scratch_bytes_measured",false},
  {"file_cache_policy","Metal-managed; not asserted F_NOCACHE"}};
}
}
