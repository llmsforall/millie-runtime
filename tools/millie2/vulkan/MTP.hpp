#pragma once
#include "Batch.hpp"
#include <set>
namespace millie_vk {
// Optional external draft head. Target embeddings/output weights are shared.
// This development interface deliberately leaves ordinary decoding unchanged.
class MTP {
 Model&m;Graph&g;Buffer input,draft_tail,ones;std::string head_identity;
 std::vector<ExpertCache> saved_experts;
 uint32_t saved_position=0;size_t saved_history=0;bool saved=false,copied=false;
 std::vector<std::pair<Buffer,Buffer>> target_copies;VerificationBuffers verified;
 static std::string digest(const std::vector<uint8_t>&bytes){unsigned char d[32];sha256_hash(d,bytes.data(),bytes.size());std::string s;const char*h="0123456789abcdef";for(auto b:d){s+=h[b>>4];s+=h[b&15];}return s;}
public:
 MTP(Model&model,const std::string&directory,const std::string&shaders,uint32_t verification_capacity,bool diagnostic_checkpoints=true):m(model),g(model.g){
  if(verification_capacity==0||verification_capacity>8)throw std::runtime_error("MTP verification capacity must be 1..8");
  std::ifstream json(directory+"/manifest.json"),file(directory+"/weights.bin",std::ios::binary);auto manifest=J::parse(json);
  if(!file||!manifest.is_object()||manifest.empty())throw std::runtime_error("Invalid MTP bundle");
  const auto file_bytes=std::filesystem::file_size(directory+"/weights.bin");
  if(!manifest.contains("version")){
   J tensors=J::object();
   for(const auto&[name,tensor]:manifest.items()){
    auto kind=tensor.at("kind").get<std::string>();
    tensors[name]={{"shape",tensor.at("logical_shape")},{"kind",kind},
                   {"dtype",kind=="raw"?tensor.at("ggml_type"):J("packed")},
                   {"offset",tensor.at("offset")},{"nbytes",tensor.at("nbytes")},
                   {"sha256",tensor.at("sha256")}};
   }
   manifest={{"version",1},{"file_bytes",file_bytes},{"tensors",std::move(tensors)}};
  }
  if(manifest.at("version")!=1||file_bytes!=manifest.at("file_bytes"))throw std::runtime_error("Invalid MTP bundle");
  auto serialized=manifest.dump();head_identity=digest({serialized.begin(),serialized.end()});
  for(auto&[original,d]:manifest.at("tensors").items()){
   if(original.rfind("mtp.",0)!=0)throw std::runtime_error("Invalid MTP tensor name");
   std::string name=original;if(name.rfind("mtp.layers.0.",0)==0)name=m.prefix+"layers.48."+name.substr(13);
   Weight w;w.shape=d.at("shape").get<std::vector<uint32_t>>();w.kind=d.at("kind");w.bf16=d.at("dtype")=="BF16";
   uint64_t offset=d.at("offset"),size=d.at("nbytes"),total=manifest.at("file_bytes");if(offset>total||size>total-offset)throw std::runtime_error("MTP tensor exceeds file");
   uint64_t elements=1;for(auto dimension:w.shape){if(!dimension||elements>UINT64_MAX/dimension)throw std::runtime_error("Invalid MTP shape");elements*=dimension;}
   uint64_t expected=0;if(w.kind=="raw"){if(d.at("dtype")!="BF16"&&d.at("dtype")!="F32")throw std::runtime_error("Invalid raw MTP dtype");expected=elements*(w.bf16?2:4);}else if(w.kind=="q4"||w.kind=="ternary"){uint32_t group=w.kind=="q4"?512:4096;if(elements%group||d.at("dtype")!="packed")throw std::runtime_error("Invalid MTP packing");expected=elements/group*(w.kind=="q4"?290:802);}else throw std::runtime_error("Unsupported MTP tensor kind");if(size!=expected)throw std::runtime_error("MTP tensor size does not match shape");
   std::vector<uint8_t>bytes(size);file.seekg(offset);if(!file.read((char*)bytes.data(),size)||digest(bytes)!=d.at("sha256"))throw std::runtime_error("MTP tensor checksum mismatch");
   if(w.kind=="raw"&&w.bf16&&w.shape.size()==2)w.kind="raw_bf16";
   if(w.kind=="raw"&&w.bf16){std::vector<float>raw(bytes.size()/2);for(size_t i=0;i<raw.size();i++){uint32_t bits=(uint32_t(bytes[2*i])|uint32_t(bytes[2*i+1])<<8)<<16;memcpy(&raw[i],&bits,4);}w.buffer=g.allocate(raw.size()*4);g.upload(w.buffer,raw.data(),raw.size()*4);}
   else{
    bytes.resize((bytes.size()+(w.kind=="q4"||w.kind=="ternary"?7:3))/4*4,0);
    const bool host=m.offload.host_draft_experts&&name.find(".mlp.experts.")!=std::string::npos;
    if(host){
     w.buffer=g.allocate(bytes.size(),VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0,false,true);
     void* mapping=nullptr;
     check(vkMapMemory(g.device,w.buffer.memory,0,bytes.size(),0,&mapping),"map draft expert weights");
     memcpy(mapping,bytes.data(),bytes.size());
     vkUnmapMemory(g.device,w.buffer.memory);
     m.host_draft_expert_bytes+=w.buffer.allocation_bytes;
    }else{
     w.buffer=g.allocate(bytes.size());
     g.upload(w.buffer,bytes.data(),bytes.size());
    }
   }
   if(!m.weights.emplace(name,w).second)throw std::runtime_error("Duplicate MTP tensor");
  }
  if(g.matrix_cm2&&g.mtp_matrix)for(uint32_t kind:{3u,4u})for(uint32_t stride:{128u,136u}){
   std::string name=kind==4?"mtp_q4g16_matrix":"mtp_q4_matrix";if(stride==136)name+="_padded";
   g.kernel(name,shaders+"/mtp_q4_matrix.spv",{4,128,kind,stride});
  }
  for(auto name:{"mtp_cache_hc_down","mtp_cache_hc_up","mtp_argmax"})g.kernel(name,shaders+"/"+name+".spv");
  for(auto name:{"mtp_cache_decode","mtp_cache_transpose"})g.kernel(name,shaders+"/"+name+".spv");
  g.kernel("mtp_cache_dense",shaders+"/mtp_cache_dense.spv",{16,2560,3});
  std::set<std::pair<uint32_t,uint32_t>> dense_shapes;
  for(auto&[name,w]:m.weights)if(w.shape.size()==2&&(w.kind=="q4"||w.kind=="q4g16"))dense_shapes.insert({w.shape[1],w.kind=="q4"?3u:4u});
  for(uint32_t n=2;n<=verification_capacity;n++)for(auto [cols,kind]:dense_shapes)g.kernel("mtp_q4_"+std::to_string(n)+"_"+std::to_string(cols)+"_"+std::to_string(kind),shaders+"/mtp_q4_batch.spv",{n,cols,kind});m.mtp_dense_ready=true;
  auto p=m.prefix+"layers.48.";
  for(auto part:{"attn_hyper_connection","mlp_hyper_connection"}){auto h=p+part;m.combine(h+".combined_projection",{h+".input_mix_weight_down",h+".block_inject_weight"},32);}
  if(const char* enabled=getenv("MILLIE_VULKAN_MTP_HC_CACHE");enabled&&std::string(enabled)=="1"){
   // Full-residency verification can reuse decoded weights without changing sums.
   g.kernel("mtp_hc_decode",shaders+"/mtp_hc_decode.spv");
   g.kernel("mtp_hc_input",shaders+"/mtp_hc_input.spv");
   for(uint32_t n=1;n<=verification_capacity;n++)for(auto part:{"down","up"})
    g.kernel("mtp_hc_"+std::string(part)+"_"+std::to_string(n),shaders+"/mtp_hc_"+part+".spv",{n});
   for(uint32_t layer=0;layer<48;layer++)for(auto part:{"attn_hyper_connection","mlp_hyper_connection"}){
    auto name=m.prefix+"layers."+std::to_string(layer)+"."+part;
    const auto&down=m.weights.at(name+".combined_projection.weight");const auto&up=m.weights.at(name+".input_mix_weight_up.weight");
    if(down.shape!=std::vector<uint32_t>{352,10240}||down.kind!="q4"||up.shape!=std::vector<uint32_t>{10240,320}||(up.kind!="q4"&&up.kind!="q4g16"))continue;
    auto d=g.allocate(352ull*10240*2),u=g.allocate(10240ull*512*2);
    g.begin();g.dispatch("mtp_hc_decode",{down.buffer,down.buffer,down.buffer,d},{352,10240,10240,128,3},352*10240/256);
    g.dispatch("mtp_hc_decode",{up.buffer,up.buffer,up.buffer,u},{10240,320,512,32,up.kind=="q4"?3u:4u},10240*512/256);g.finish();g.release_temporaries();
    m.mtp_hc_weights.emplace(name,std::make_pair(d,u));
   }
  }
  m.combine(p+"mlp.shared_projection",{p+"mlp.shared_expert.gate_proj",p+"mlp.shared_expert.up_proj"});
  m.combine(p+"mlp.routing_projection",{p+"mlp.gate",p+"mlp.shared_expert_gate"});
  m.state.resize(49);m.persistent(48,"k",2ull*m.context*272);m.persistent(48,"v",2ull*m.context*272);m.persistent(48,"index_tail",4*128*4);m.persistent(48,"index_keys",((m.context+3)/4)*128*2);
  ones=g.allocate(128*4*4);std::vector<float>one(128*4,1);g.upload(ones,one.data(),one.size()*4);input=g.allocate(10240*4);draft_tail=g.allocate(4*128*4);
  // Only mutable recurrent/tail state needs copying. KV writes beyond the
  // restored position are invisible and overwritten before being read again.
  if(const char*enabled=getenv("MILLIE_VULKAN_MTP_FUSED_CHECKPOINTS");enabled&&std::string(enabled)=="1"){
   g.kernel("mtp_delta_checkpoints",shaders+"/mtp_delta_checkpoints.spv");
   g.kernel("mtp_conv_checkpoints",shaders+"/mtp_conv_checkpoints.spv");m.mtp_fused_checkpoints=true;
  }
  m.mtp_sequence_checkpoints=!diagnostic_checkpoints && !m.mtp_fused_checkpoints;
  const uint32_t retained=verification_capacity-uint32_t(m.mtp_sequence_checkpoints);
  verified.resize(verification_capacity,std::vector<std::map<std::string,Buffer>>(48));
  if(m.host_routing())m.verified_experts.resize(verification_capacity,std::vector<ExpertCache>(m.layers));
  for(uint32_t layer=0;layer<48;layer++)for(auto&[name,b]:m.state[layer])if(name!="k"&&name!="v"&&name!="index_keys"){
   if(diagnostic_checkpoints)target_copies.push_back({b,g.allocate(b.size)});
   if((name=="recurrent"||name=="conv")&&m.mtp_fused_checkpoints){auto all=g.allocate(b.size*verification_capacity);
    for(uint32_t t=0;t<verification_capacity;t++){auto part=all;part.offset+=t*b.size;part.size=b.size;verified[t][layer][name]=part;}
   }else for(uint32_t t=0;t<retained;t++)verified[t][layer][name]=g.allocate(b.size);
  }
  if(const char*enabled=getenv("MILLIE_VULKAN_MTP_DENSE_CACHE");enabled&&std::string(enabled)=="1"){
   g.kernel("mtp_dense_repack",shaders+"/mtp_dense_repack.spv");g.kernel("mtp_dense_input",shaders+"/mtp_dense_input.spv");
   std::vector<std::string>names{"lm_head"};
   for(uint32_t layer=0;layer<48;layer++){
    auto base=m.prefix+"layers."+std::to_string(layer)+".";
    if(layer%4==3){names.push_back(base+"self_attn.q_proj");names.push_back(base+"self_attn.o_proj");}
    else{names.push_back(base+"linear_attn.combined_projection");names.push_back(base+"linear_attn.out_proj");}
   }
   std::set<std::pair<uint32_t,uint32_t>> cached_shapes;
   for(auto&name:names){const auto&w=m.weights.at(name+".weight");if(w.kind!="q4"&&w.kind!="q4g16")continue;
    uint32_t rows=w.shape[0],cols=w.shape[1],kind=w.kind=="q4g16"?4:3,width=kind==4?16:8,padded=(cols+32*width-1)/(32*width)*(32*width),words=kind==4?3:2;
    uint64_t bytes=uint64_t(rows)*padded/width*words*4,available=g.available_device_bytes();
    if(m.mtp_dense_cache_bytes+bytes>4ull*1024*1024*1024||available<bytes+512ull*1024*1024)continue;
    auto cached=g.allocate(bytes,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,0,true);if(!cached.buffer)continue;
    uint32_t groups=(uint64_t(rows)*padded/width+127)/128;
    g.begin();g.dispatch("mtp_dense_repack",{w.buffer,w.buffer,w.buffer,cached},{rows,cols,padded,kind},std::min(groups,65535u),(groups+65534)/65535);g.finish();g.release_temporaries();
    m.mtp_dense_weights.emplace(name,cached);m.mtp_dense_cache_bytes+=bytes;cached_shapes.insert({cols,kind});
   }
   for(auto[cols,kind]:cached_shapes)for(uint32_t n=1;n<=verification_capacity;n++)g.kernel("mtp_dense_cached_"+std::to_string(n)+"_"+std::to_string(cols)+"_"+std::to_string(kind),shaders+"/mtp_dense_cached.spv",{n,cols,kind});
  }

 }
 const std::string& identity()const{return head_identity;}
 const VerificationBuffers& verification_buffers()const{return verified;}
 void accept_verified(const std::vector<uint32_t>&tokens,uint32_t count){
  if(!saved||count==0||count>tokens.size()||count>verified.size())throw std::runtime_error("Invalid verified prefix");
  if(m.mtp_sequence_checkpoints && count==tokens.size()){
   if(m.position!=saved_position+count)throw std::logic_error("Full verification state is no longer live");
   return;
  }
  g.begin();for(uint32_t i=0;i<48;i++)for(auto&[name,src]:verified[count-1][i])g.copy(src,m.state[i].at(name),src.size);g.finish();g.release_temporaries();
  if(m.host_routing())for(uint32_t i=0;i<m.layers;i++)m.restore_expert_cache(i,m.verified_experts.at(count-1).at(i));
  m.position=saved_position+count;m.history.resize(saved_history);m.history.insert(m.history.end(),tokens.begin(),tokens.begin()+count);
 }
 void save_draft(){g.begin();g.copy(m.state[48].at("index_tail"),draft_tail,draft_tail.size);g.finish();g.release_temporaries();}
 void restore_draft(){g.begin();g.copy(draft_tail,m.state[48].at("index_tail"),draft_tail.size);g.finish();g.release_temporaries();}
 uint32_t position()const{return m.position;}
 void save_target(bool copy=true){if(copy){if(target_copies.empty())throw std::logic_error("Full target checkpoints are disabled");g.begin();for(auto&[src,dst]:target_copies)g.copy(src,dst,src.size);g.finish();g.release_temporaries();if(m.host_routing())saved_experts=m.expert_caches;}saved_position=m.position;saved_history=m.history.size();saved=true;copied=copy;}
 void restore_target(){if(!saved||!copied)throw std::runtime_error("No MTP target checkpoint");g.begin();for(auto&[dst,src]:target_copies)g.copy(src,dst,src.size);g.finish();g.release_temporaries();if(m.host_routing())for(uint32_t i=0;i<m.layers;i++)m.restore_expert_cache(i,saved_experts.at(i));m.position=saved_position;m.history.resize(saved_history);}
 // Fill only the draft attention cache. Each input hidden state belongs to
 // the preceding target token; no draft attention or expert output is needed.
 void prefill(const std::vector<uint32_t>&tokens,const std::vector<float>&hidden,uint32_t start=0,Batch*workspace=nullptr){
  if(hidden.size()!=tokens.size()*10240ull||start>m.context||tokens.size()>m.context-start||std::any_of(tokens.begin(),tokens.end(),[](uint32_t t){return t>=248077;}))throw std::runtime_error("Invalid MTP prefill input");
  uint32_t target_position=m.position;std::map<std::string,Buffer> decoded;
  try{
   std::unique_ptr<Batch> owned;if(!workspace){owned=std::make_unique<Batch>(m,128);workspace=owned.get();}auto&b=*workspace;uint32_t capacity=std::min<size_t>(128,b.residual.size/(10240*4));
   // Temporary projection layouts preserve scalar accumulation order.
   if(tokens.size()>=128&&getenv("MILLIE_VULKAN_MTP_CACHE_TRANSPOSED")){
    for(auto name:{"mtp.fc_embedding","mtp.fc_hidden"}){auto&w=m.weights.at(std::string(name)+".weight");
     if(w.kind!="q4"||w.shape!=std::vector<uint32_t>{2560,2560})continue;
     decoded[name]=g.allocate(2560ull*2560*4);
    }
    g.begin();for(auto&[name,out]:decoded){auto&w=m.weights.at(name+".weight");g.dispatch("mtp_cache_decode",{w.buffer,w.buffer,w.buffer,out},{2560,2560,0,3},2560*2560/128);}g.finish();g.release_temporaries();
   }
   // The default cache path keeps decode arithmetic while batching submission.
   auto dense=[&](Buffer x,const std::string&name){
    auto&w=m.weights.at(name+".weight");auto rows=w.shape[0],cols=w.shape[1];auto out=g.floats(size_t(b.n)*rows);
    if(decoded.count(name)&&b.n>=16){
     auto transposed=g.floats(size_t(b.n)*cols);g.dispatch("mtp_cache_transpose",{x,x,x,transposed},{b.n,cols},(b.n*cols+127)/128);
     uint32_t full=b.n/16*16;g.dispatch("mtp_cache_dense",{decoded.at(name),transposed,transposed,out},{rows,cols,full,3},(rows+3)/4,b.n/16);
     if(full<b.n){auto tail_input=x,tail_output=out;tail_input.offset+=size_t(full)*cols*4;tail_input.size-=size_t(full)*cols*4;tail_output.offset+=size_t(full)*rows*4;tail_output.size-=size_t(full)*rows*4;
      g.dispatch(m.decode_kernel(cols),{w.buffer,tail_input,m.zero_id,tail_output},{rows,cols,0,0,3,1},(rows+3)/4,1,b.n-full);}
    }
    else if(w.kind=="q4")g.dispatch(m.decode_kernel(cols),{w.buffer,x,m.zero_id,out},{rows,cols,0,0,3,1},(rows+3)/4,1,b.n);
    else if(w.kind=="raw_bf16")g.dispatch(cols%512==0?"raw_bf16_block":"raw_bf16_mv",{w.buffer,x,x,out},{rows,cols},rows,1,b.n);
    else throw std::runtime_error("Unsupported MTP cache projection");return out;
   };
   for(size_t first=0;first<tokens.size();first+=capacity){
    b.n=std::min<size_t>(capacity,tokens.size()-first);m.position=start+first;
    std::vector<uint32_t>pairs;for(uint32_t t=0;t<b.n;t++){pairs.push_back(tokens[first+t]);pairs.push_back(t*2560);}
    if(m.host_embeddings)m.prepare_draft_embeddings(tokens.data()+first,b.n,b.host_packet,b.host_entries);
    else g.upload(b.row_pairs,pairs.data(),pairs.size()*4);
    g.upload(b.residual,hidden.data()+first*10240,size_t(b.n)*10240*4);g.begin();
    Buffer embedded;
    if(m.host_embeddings){m.decode_host_rows(b.host_packet,b.host_entries,b.host_output,b.n);embedded=b.view(b.host_output,0,size_t(b.n)*2560);}
    else{auto&w=m.weights.at(m.prefix+"embed_tokens.weight");embedded=g.floats(size_t(b.n)*2560);
     g.dispatch("row_gather",{w.buffer,b.row_pairs,b.row_pairs,embedded},{2560,0,b.n,embedding_encoding(w.kind)},b.n);}
    auto embedding=dense(b.norm(embedded,2560,2560,"mtp.pre_fc_norm_embedding"),"mtp.fc_embedding");
    auto normalized=b.norm(b.residual,10240,10240,"mtp.pre_fc_norm_hidden");
    b.n*=4;auto projected=dense(normalized,"mtp.fc_hidden");b.n/=4;
    auto x=b.op(4,10240,2560,0,projected,ones,embedding);auto hp=m.prefix+"layers.48.attn_hyper_connection";
    auto hn=b.norm(x,10240,2560,hp+".hc_norm");auto&down=m.weights.at(hp+".combined_projection.weight");auto&up=m.weights.at(hp+".input_mix_weight_up.weight");
    auto hd=g.floats(size_t(b.n)*down.shape[0]),h=g.floats(size_t(b.n)*2560),injection=g.floats(size_t(b.n)*4);
    g.dispatch("mtp_cache_hc_down",{down.buffer,hn,m.zero_id,hd},{down.shape[0],10240,0,0,3,1},down.shape[0],b.n);
    g.dispatch("mtp_cache_hc_up",{up.buffer,hd,hn,h,injection},{2560,320,up.kind=="q4g16"?4u:3u,down.shape[0]},2560,b.n);
    auto p=m.prefix+"layers.48.self_attn";
    auto k=b.op(14,512,256,0,b.norm(dense(h,p+".k_proj"),512,256,p+".k_norm"));
    k=m.rotate(k,b.n*512,256);auto v=m.rotate(dense(h,p+".v_proj"),b.n*512,64);
    auto projection=dense(h,p+".indexer.index_qk_proj");
    g.dispatch("q8_pack",{k,k,k,m.state[48].at("k")},{m.context,m.position},b.n*2);
    g.dispatch("q8_pack",{v,v,v,m.state[48].at("v")},{m.context,m.position},b.n*2);
    uint32_t completed=(m.position+b.n)/4-m.position/4;
    if(completed)g.dispatch("batch_qsa_keys",{projection,m.state[48].at("index_tail"),m.weight(p+".indexer.k_layernorm"),m.state[48].at("index_keys")},{0,m.position,b.n},completed);
    g.dispatch("batch_qsa_keys",{projection,m.state[48].at("index_tail"),m.weight(p+".indexer.k_layernorm"),m.state[48].at("index_keys")},{1,m.position,b.n},2);
    g.finish();g.release_temporaries();
   }
   for(auto&[name,b]:decoded)g.release(b);decoded.clear();m.position=target_position;
  }catch(...){g.cancel_recording();for(auto&[name,b]:decoded)g.release(b);m.position=target_position;throw;}
 }
 std::vector<float> step(uint32_t token,const std::vector<float>&hidden,uint32_t position,std::vector<float>*next=nullptr,bool logits_required=true,uint32_t*selection=nullptr,float*margin=nullptr){
  if(token>=248077||hidden.size()!=10240||position>=m.context||(selection&&!logits_required)||(margin&&!selection))throw std::runtime_error("Invalid MTP input");
  const uint32_t target_position=m.position;m.position=position;
  try{
   g.upload(input,hidden.data(),hidden.size()*4);
   if(m.host_embeddings)m.prepare_draft_embeddings(&token,1,m.host_row_packet,m.host_row_entries);
   g.begin();
   Buffer row;
   if(m.host_embeddings){m.decode_host_rows(m.host_row_packet,m.host_row_entries,m.host_row_output,1);row=m.slice(m.host_row_output,0,2560);}
   else row=m.row(m.prefix+"embed_tokens.weight",token);
   auto embedding=m.linear(m.norm(row,2560,2560,"mtp.pre_fc_norm_embedding"),"mtp.fc_embedding");
   auto normalized=m.norm(input,10240,10240,"mtp.pre_fc_norm_hidden"),projected=g.floats(10240);
   for(uint32_t branch=0;branch<4;branch++){auto y=m.linear(m.slice(normalized,branch*2560,2560),"mtp.fc_hidden");g.copy(y,projected,2560*4,0,branch*2560*4);}
   auto x=m.op(4,10240,2560,0,projected,ones,embedding);auto p=m.prefix+"layers.48.";
   bool cache_only=!logits_required&&!next;
   auto h=m.hc(x,p+"attn_hyper_connection");
   if(cache_only&&getenv("MILLIE_VULKAN_MTP_REFERENCE_CACHE")){m.full_attention(h.first,48,true);g.finish();g.release_temporaries();m.position=target_position;return {};}
   if(cache_only){
    auto a=p+"self_attn";auto kp=m.linear(h.first,a+".k_proj"),k=g.floats(512),kw=m.weight(a+".k_norm");
    g.dispatch("attention_prepare",{kp,kw,kp,k,k},{position,0,uint32_t(kw.size/4)},2);
    auto v=m.rotate(m.linear(h.first,a+".v_proj"),512,64);
    g.dispatch("q8_pack",{k,k,k,m.state[48].at("k")},{m.context,position},2);
    g.dispatch("q8_pack",{v,v,v,m.state[48].at("v")},{m.context,position},2);
    auto projection=m.linear(h.first,a+".indexer.index_qk_proj");
    g.dispatch("qsa_prepare",{projection,m.state[48].at("index_tail"),m.weight(a+".indexer.k_layernorm"),m.state[48].at("index_keys")},{position},1);
    g.finish();g.release_temporaries();m.position=target_position;return {};
   }
   auto a=m.full_attention(h.first,48);

   auto r=m.residual_normalized(x,h.second,a,p+"mlp_hyper_connection");x=r.first;
   h=m.hc(x,p+"mlp_hyper_connection",true,r.second);auto y=m.moe(h.first,48);
   r=m.residual_normalized(x,h.second,y,"mtp.hyper_connection_mixer");x=r.first;
   std::vector<float>result;Buffer logits{};
   if(logits_required){
    logits=m.linear(m.hc(x,"mtp.hyper_connection_mixer",false,r.second).first,"lm_head");
    if(selection){
     auto chosen=greedy_tokens(g,logits,248077,m.weights.at("lm_head.weight").shape[0],1);auto packed=g.floats(4+(next?10240:0));std::vector<uint32_t>host(4+(next?10240:0));
     g.copy(chosen,packed,16);if(next)g.copy(x,packed,10240*4,0,16);g.finish_readback(packed,host.data(),host.size()*4);*selection=greedy_id(host.data(),248077);if(margin)*margin=greedy_margin(host.data());
     if(next){next->resize(10240);memcpy(next->data(),host.data()+4,10240*4);}
    }else{result.resize(248077);
    if(next){auto packed=g.floats(248077+10240);std::vector<float>host(248077+10240);g.copy(logits,packed,248077*4);g.copy(x,packed,10240*4,0,248077*4);g.finish_readback(packed,host.data(),host.size()*4);std::copy(host.begin(),host.begin()+248077,result.begin());next->assign(host.begin()+248077,host.end());}
    else g.finish_readback(logits,result.data(),result.size()*4);
    }
   }else{g.finish();if(next){next->resize(10240);g.download(x,next->data(),10240*4);}}
   g.release_temporaries();m.position=target_position;return result;
  }catch(...){g.cancel_recording();m.position=target_position;throw;}
 }
};
}
