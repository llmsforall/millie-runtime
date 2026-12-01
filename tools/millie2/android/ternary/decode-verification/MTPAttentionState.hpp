#pragma once
#include <cstdint>
#include <utility>

namespace millie_htp {
// Every mutable attention cache, including the causal residency policy, belongs
// to one network. Draft reads must not change the target's later sparse routes.
template<class ModelType,class DraftType>
void swap_mtp_attention_state(ModelType&model,DraftType&draft){
 using std::swap;
 swap(model.gpu_index[47],draft.gpu_index);
 swap(model.packed_index_keys[47],draft.packed_index);
 swap(model.packed_index_active[47],draft.packed_active);
 swap(model.disk_kv[47],draft.disk);
 swap(model.key_state[47],draft.state.keys);
 swap(model.value_state[47],draft.state.values);
 swap(model.index_tail[47],draft.state.tail);
 swap(model.index_keys[47],draft.state.index);
 swap(model.resident_attention[47],draft.attention);
 swap(model.kv_logical[47],draft.logical_cache);
}

template<class ModelType,class DraftType,class Action>
void with_mtp_attention_state(ModelType&model,DraftType&draft,uint32_t position,Action action){
 auto prefix=model.prefix;auto previous_position=model.position;
 model.prefix="mtp.";model.position=position;swap_mtp_attention_state(model,draft);
 try{action();}catch(...){swap_mtp_attention_state(model,draft);model.prefix=prefix;model.position=previous_position;throw;}
 swap_mtp_attention_state(model,draft);model.prefix=prefix;model.position=previous_position;
}
}
