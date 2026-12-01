#pragma once
#include "NativeModel.hpp"

namespace millie2 {
// A checkpoint owns recurrent/KV state and logical residency, not another copy
// of all expert weights. Restoring reloads only experts absent from current slots.
struct Checkpoint {
    int position;
    std::vector<int> history;
    std::vector<std::map<std::string,nm::A>> states;
    std::vector<std::deque<int>> orders;
    std::optional<nm::A> logits;
    std::shared_ptr<void> external;
};
inline Checkpoint checkpoint(nm::Model& m, std::optional<nm::A> logits = {}) {
    nm::V values;
    for (auto& layer:m.states) for (auto& [_,v]:layer) values.push_back(v);
    if(logits) values.push_back(*logits);
    nm::mx::eval(values);
    Checkpoint s{m.pos,m.history,m.states,{},logits};
    for(auto& c:m.caches) s.orders.push_back(c.queue);
    return s;
}
inline void restore(nm::Model& m,const Checkpoint& s) {
    // Slabs are shared CPU/GPU allocations. Finish all users before replacing
    // missing experts in place, as the single-token decoder also does.
    m.coordinator.drain();m.w.io.drain();nm::mx::synchronize();
    for(int i=0;i<48;i++) {
        auto& c=m.caches[i];
        if(m.mappedExperts){m.buildMappedExpertCache(i,std::vector<int>(s.orders[i].begin(),s.orders[i].end()));continue;}
        if(!c.gpuUp||!c.gpuDown||!c.gpuIDs||c.gpuUp->size()!=size_t(m.hot)*m.expertUpBytes||c.slots.size()!=size_t(m.hot)){
            nm::V up,down;std::vector<int> ids; c.slots.clear();
            for(int e:s.orders[i]){auto bytes=m.readExpert(i,e);c.slots[e]=ids.size();ids.push_back(e);up.push_back(m.w.packed(bytes.first));down.push_back(m.w.packed(bytes.second));}
            c.gpuUp=nm::mx::concatenate(up);c.gpuDown=nm::mx::concatenate(down);c.gpuIDs=nm::A(ids.data(),{m.hot},nm::mx::int32);nm::mx::eval({*c.gpuUp,*c.gpuDown,*c.gpuIDs});c.queue=s.orders[i];c.freeSlots.clear();continue;
        }
        if(c.queue==s.orders[i]) continue;
        std::vector<bool> wanted(512),occupied(m.hot);
        for(int e:s.orders[i])wanted[e]=true;
        std::map<int,int> slots;
        for(auto [e,slot]:c.slots)if(wanted[e]){slots[e]=slot;occupied[slot]=true;}
        std::vector<int> free;
        for(int slot=0;slot<m.hot;slot++)if(!occupied[slot])free.push_back(slot);
        std::map<int,std::future<std::pair<std::vector<uint8_t>,std::vector<uint8_t>>>> reads;
        for(int e:s.orders[i])if(!slots.count(e))
            reads.emplace(e,m.w.io.submit([&m,i,e]{return m.readExpert(i,e);}));
        for(int e:s.orders[i]) {
            if(slots.count(e))continue;
            auto bytes=reads.at(e).get();int slot=free.back();free.pop_back();
            memcpy(c.gpuUp->data<uint8_t>()+size_t(slot)*m.expertUpBytes,bytes.first.data(),m.expertUpBytes);
            memcpy(c.gpuDown->data<uint8_t>()+size_t(slot)*m.expertDownBytes,bytes.second.data(),m.expertDownBytes);
            slots[e]=slot;
        }
        c.slots=std::move(slots);c.queue=s.orders[i];c.freeSlots.clear();
        std::vector<int> ids(m.hot);for(auto [e,slot]:c.slots)ids[slot]=e;
        c.gpuIDs=nm::A(ids.data(),{m.hot},nm::mx::int32);
    }
    m.pos=s.position;m.history=s.history;m.states=s.states;
}
}
