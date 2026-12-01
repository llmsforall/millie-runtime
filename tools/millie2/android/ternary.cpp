#include "ternary/decode-verification/MTP.hpp"
#include "ternary/decode-verification/BoundedMTPState.hpp"
#include "sampling/Sampling.hpp"
using namespace millie_htp;
static void import_iphone(Model&m,const std::string&dir){
 std::ifstream f(dir+"/import.json");J j;f>>j;
 if(j.at("identity").at("model_sha256")!=m.runtime.manifest.at("model_sha256")||j.at("identity").at("hot")!=m.hot||j.at("identity").at("bias")!=m.bias||j.at("identity").value("rope",J::object()).value("factor",4.f)!=Model::yarn_factor()||!getenv("MILLIE_INDEX_Q8"))throw std::runtime_error("iPhone prefix identity mismatch");
 auto floats=[&](unsigned l,const char*key,Vec&out,size_t count){std::string name=std::to_string(l)+"-"+key+".bin";auto b=millie_state::read(dir+"/"+name,count*4);out.resize(count);memcpy(out.data(),b.data(),b.size());};
 unsigned position=j.at("position");
 for(unsigned l=0;l<48;l++){
  if(l%4==3){
   m.disk_kv[l]=std::make_unique<DiskKV>(getenv("MILLIE_HEXAGON_DISK_KV_DIR"));m.disk_kv[l]->attach_encoded_file(dir+"/layer-"+std::to_string(l)+".kv",position);
   auto bytes=millie_state::read(dir+"/"+std::to_string(l)+"-index.bin",size_t(position/4)*132);m.packed_index_keys[l].append_encoded_rows(bytes.data(),position/4,true);m.packed_index_active[l]=true;floats(l,"tail",m.index_tail[l],512);
  }else{floats(l,"conv",m.conv_state[l],3*10240);floats(l,"recurrent",m.recurrent_state[l],48*128*128);}
  if(l==1)floats(l,"ple",m.ple_state,9*10240);
  auto order=j.at("orders").at(l).get<std::vector<uint32_t>>();if(order.size()!=m.hot)throw std::runtime_error("Imported expert count");m.caches[l].reset(order,m.hot);m.caches[l].order.assign(order.begin(),order.end());
 }
 m.position=position;m.history=j.at("history").get<std::vector<uint32_t>>();if(m.history.size()!=position)throw std::runtime_error("Imported history extent");
 std::cerr<<"Imported matching iPhone ternary FDA state: "<<position<<" tokens"<<std::endl;
}

int main(int argc,char** argv){try{
 if(argc!=9)throw std::runtime_error("MODEL MANIFEST MTP_ASSETS SAMPLE BIAS MAX_TOKENS serial|mtp REPORT");
 if (access(argv[8], F_OK) == 0) throw std::runtime_error("Generation report exists");
 const std::string mode=argv[7];
 if(mode!="serial"&&mode!="mtp")throw std::runtime_error("Expected serial or mtp");
 const bool speculative=mode=="mtp";
 std::ifstream f(argv[4]);J sample;f>>sample;
 const auto prompt=sample.at("prompt_ids").get<std::vector<uint32_t>>();
 const auto requested = std::stoul(argv[6]);
 if (requested < 1 || requested > 512) throw std::runtime_error("Invalid generation length");
 const auto limit = static_cast<unsigned>(requested);
 const auto bias = std::stof(argv[5]);
 if (!std::isfinite(bias) || bias < 0) throw std::runtime_error("Invalid expert bias");
 Model model(argv[1],argv[2]);model.hot=48;model.bias=bias;model.reset();
 const auto& model_hash=model.runtime.manifest.at("model_sha256");
 if(model_hash!="b993535ab8606390a5947cfd91b8e65b6deac3c4aeab536affc3b4165ca6a622" &&
    model_hash!="1443c0b954df06e3ae77f13c38f34e32a7533448c1cfc7ee97ce63ee7d055377")
  throw std::runtime_error("Unexpected ternary weights");
 const auto context_limit=std::min(1000000u,uint32_t(262144*Model::yarn_factor()));
 if (prompt.empty() || prompt.size() > context_limit - limit ||
     std::any_of(prompt.begin(), prompt.end(), [](uint32_t token) { return token >= 248077; })) {
  throw std::runtime_error("Invalid prompt token IDs or context length");
 }
 if (const char *prefix = getenv("MILLIE_IPHONE_PREFIX")) {
  import_iphone(model, prefix);
  if (model.position >= prompt.size() ||
      !std::equal(model.history.begin(), model.history.end(), prompt.begin())) {
   throw std::runtime_error("Saved prefix does not match the prompt");
  }
 }
 model.enable_disk_kv();
 const unsigned prefix_position=model.position;
 std::unique_ptr<MTP> draft;
 if(speculative){draft=std::make_unique<MTP>(model,argv[3]);draft->enable_disk_kv();}
 auto hidden_row=[](const Vec&values,size_t index){
  if(index>=values.size()/10240)throw std::runtime_error("Ternary hidden row extent");
  return Vec(values.begin()+index*10240,values.begin()+(index+1)*10240);
 };
 auto is_eos=[](unsigned token){return token==248044||token==248046;};
 auto begin=Clock::now();
 Vec hidden;
 while(model.position<prompt.size()){
  if(draft&&model.position>prefix_position)draft->step(prompt[model.position],hidden,model.position-1-prefix_position,false);
  hidden=model.run({prompt[model.position]},48,true);
  if(hidden.size()!=10240)throw std::runtime_error("Unexpected hidden state shape");
 }
 if(draft&&(!draft->disk||draft->disk->size()+1+prefix_position!=model.position))throw std::runtime_error("Ternary draft prompt cache extent");
 double prefill=seconds(begin);
 model.trim_completed_kv_prefill_scratch();
 auto logits=model.runtime.last_logits(model.hc(hidden,model.prefix+"hyper_connection_mixer",false).first);
 if(const char*gate=getenv("MILLIE_BENCH_DECODE_GATE")){
  std::cerr<<"Decode ready; waiting for thermal gate"<<std::endl;
  auto ready=Clock::now();
  while(access(gate,F_OK)!=0){if(seconds(ready)>660)throw std::runtime_error("Decode cooling gate timed out");usleep(250000);}
 }
 auto phases=model.runtime.phases;
 auto measured_io=[&](){
  uint64_t bytes=0,spans=0,hits=0,aio=0;
  for(const auto&kv:model.disk_kv)if(kv){bytes+=kv->read_bytes;spans+=kv->read_calls;hits+=kv->cache_hits;aio+=kv->aio_regions_read;}
  J values{{"target_kv_aio_regions",aio},{"target_kv_logical_read_bytes",bytes},{"target_kv_logical_read_spans",spans},{"target_kv_cache_hits",hits},
   {"runtime_weight_logical_read_bytes",model.runtime.read_bytes.load()}};
  std::ifstream io("/proc/self/io");std::string key;uint64_t value;
  while(io>>key>>value){key.pop_back();values[key]=value;}
  return values;
 };
 auto before_io=measured_io();
 std::mt19937 rng(42);
 std::vector<uint32_t> output;
 J rounds=J::array();
 unsigned accepted=0,proposed=0;
 begin=Clock::now();
 auto pending=mtp_sampling::distribution(logits.data(),248077).draw(rng);
 while(output.size()<limit&&!is_eos(pending)){
  auto round=Clock::now();
  const unsigned relative=model.position-1-prefix_position;
  const unsigned drafts=speculative?std::min(3u,limit-unsigned(output.size())-1):0;
  std::vector<uint32_t> input{pending};
  unsigned keep=1;
  if(!drafts){
   if(draft)draft->step(pending,hidden,relative,false);
   hidden=model.run(input,48,true);
   logits=model.runtime.last_logits(model.hc(hidden,model.prefix+"hyper_connection_mixer",false).first);
   if(logits.size()!=248077&&logits.size()!=248320)throw std::runtime_error("Ternary serial logit width");
   pending=mtp_sampling::distribution(logits.data(),248077).draw(rng);
  }else{
   MTP::Checkpoint first;
   draft->begin_round();
   Vec current=hidden;
   std::vector<mtp_sampling::Distribution> distributions;
   for(unsigned j=0;j<drafts;j++){
    auto result=draft->step(input.back(),current,relative+j);
    distributions.push_back(mtp_sampling::distribution(result.first.data(),result.first.size()));
    input.push_back(distributions.back().draw(rng));
    current=std::move(result.second);
    if(!j)first=draft->checkpoint();
   }
   model.begin_verification(drafts+1);
   auto target=model.run(input,48,true);
   logits=model.runtime.last_logits(model.hc(target,model.prefix+"hyper_connection_mixer",false).first);
   const size_t stride=logits.size()/(drafts+1);
   if((stride!=248077&&stride!=248320)||logits.size()!=size_t(drafts+1)*stride)throw std::runtime_error("Ternary verify logit width");
   unsigned a=0;
   for(;a<drafts;a++){
    auto p=mtp_sampling::distribution(logits.data()+size_t(a)*stride,248077);
    if(!mtp_sampling::accept(p,distributions[a],input[a+1],rng)){
     pending=mtp_sampling::residual(p,distributions[a]).draw(rng);
     break;
    }
   }
   if(a==drafts)pending=mtp_sampling::distribution(logits.data()+size_t(a)*stride,248077).draw(rng);
   keep=a+1;
   for(unsigned j=0;j<keep;j++)if(is_eos(input[j])){keep=j+1;break;}
   model.finish_verification(keep);
   draft->restore(first);
   for(unsigned j=1;j<keep;j++)draft->step(input[j],hidden_row(target,j-1),relative+j,false);
   hidden=hidden_row(target,keep-1);
   accepted+=keep-1;
   proposed+=drafts;
  }
  output.insert(output.end(),input.begin(),input.begin()+keep);
  rounds.push_back({{"committed",keep},{"seconds",seconds(round)}});
  if(is_eos(output.back()))break;
 }
 const double elapsed=seconds(begin);
 auto decode_io=measured_io();
 for(auto item=decode_io.begin();item!=decode_io.end();++item)if(before_io.contains(item.key()))item.value()=item.value().get<uint64_t>()-before_io.at(item.key()).get<uint64_t>();
 auto history=prompt;history.insert(history.end(),output.begin(),output.end());
 bool exact=model.history==history&&model.position==history.size();
 for(unsigned l=3;l<48;l+=4)exact=exact&&model.disk_kv[l]&&model.disk_kv[l]->size()==model.position;
 if(draft)exact=exact&&draft->disk&&draft->disk->size()+1+prefix_position==model.position;
 if(!exact)throw std::runtime_error("Generation history or cache extent mismatch");
 J delta=J::object();for(auto&v:model.runtime.phases)delta[v.first]=v.second-phases[v.first];
 J report={{"diagnostic","Ternary weights with release sampling"},{"tokens",output.size()},{"output",output},
 {"yarn_factor",Model::yarn_factor()},{"context_limit",context_limit},{"model_sha256",model.runtime.manifest.at("model_sha256")},{"seconds",elapsed},{"tokens_per_second",output.size()/elapsed},{"prompt_tokens",prompt.size()},
 {"iphone_prefix_imported",prefix_position != 0},{"final_history_and_disk_extents_exact",exact},{"accepted_drafts",accepted},{"proposed_drafts",proposed},{"mode",mode},{"head_position_offset",prefix_position},{"decode_io",decode_io},
 {"prefill_seconds",prefill},{"finish_reason",output.size()==limit?"length":"stop"},{"phases",delta},{"rounds",rounds},{"sampling",{{"temperature",1.0},{"top_p",.95},{"top_k",20},{"seed",42}}}};
 std::ofstream out(argv[8]);out<<report.dump(2)<<std::endl;if(!out)throw std::runtime_error("Report write failed");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
