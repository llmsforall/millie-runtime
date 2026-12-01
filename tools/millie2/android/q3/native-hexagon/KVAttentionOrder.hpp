#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace millie_htp {
// Return physical-slot -> source-row indices. Keep canonical/gathered rows in
// their original sorted order; only the attention scratch upload is permuted.
inline std::vector<uint32_t> clustered_attention_order(
        const std::vector<uint32_t>&rows,const std::vector<uint32_t>&selected,
        size_t past,size_t tokens,std::vector<uint32_t>&slot_by_row) {
    if((tokens!=64&&tokens!=128)||past<=2048||selected.size()!=tokens*2051)
        throw std::runtime_error("Clustered attention selection extent");
    if(slot_by_row.size()<past+tokens)slot_by_row.resize(past+tokens,UINT32_MAX);
    for(size_t source=0;source<rows.size();source++){
        auto id=rows[source];
        if(id>=past+tokens||(source&&id<=rows[source-1]))
            throw std::runtime_error("Clustered attention row extent/order");
        slot_by_row[id]=source;
    }
    std::vector<uint8_t> membership(rows.size(),0);
    for(size_t query=0;query<tokens;query++){
        const uint8_t bit=uint8_t(1u<<(query/33));
        const size_t count=past+query+1;
        for(size_t j=0;j<2048+count%4;j++){
            auto id=selected[query*2051+j];
            if(id>=count)throw std::runtime_error("Clustered attention causal index");
            auto source=slot_by_row[id];
            if(source>=rows.size()||rows[source]!=id)
                throw std::runtime_error("Clustered attention missing selected row");
            membership[source]|=bit;
        }
    }
    // Stable counting sort: shared rows first, then each membership pattern.
    // This preserves the original 3,1,2 order for a 64-query batch and supports
    // four query blocks without scanning every source row for all 15 buckets.
    std::array<size_t,16> counts{},next{};
    for(auto kind:membership)counts[kind]++;
    if(counts[0])throw std::runtime_error("Clustered attention unused union row");
    std::vector<uint8_t> kinds;
    for(unsigned kind=1;kind<(1u<<((tokens+32)/33));kind++)kinds.push_back(kind);
    std::sort(kinds.begin(),kinds.end(),[](uint8_t a,uint8_t b){
        int ac=__builtin_popcount(unsigned(a)),bc=__builtin_popcount(unsigned(b));
        return ac==bc?a<b:ac>bc;
    });
    size_t end=0;for(auto kind:kinds){next[kind]=end;end+=counts[kind];}
    if(end!=rows.size())throw std::runtime_error("Clustered attention membership extent");
    std::vector<uint32_t> order(rows.size());
    for(size_t source=0;source<rows.size();source++)order[next[membership[source]]++]=source;
    for(size_t slot=0;slot<order.size();slot++)slot_by_row[rows[order[slot]]]=slot;
    return order;
}
}
