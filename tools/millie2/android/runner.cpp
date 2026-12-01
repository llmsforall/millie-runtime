#include "q3/decode-verification/MTP.hpp"
#include <sys/resource.h>
#include "q3/decode-verification/BoundedMTPState.hpp"
#include "q3/native-hexagon/Q3DiskPrefix.hpp"
#include <numeric>
#include <random>
using namespace millie_htp;
#include <dirent.h>
#include <cerrno>
#include <unistd.h>
static J thread_masks(){
 std::unique_ptr<DIR,decltype(&closedir)> dir(opendir("/proc/self/task"),closedir);if(!dir)throw std::runtime_error("Task directory read failed");J masks=J::object();
 while(auto*entry=readdir(dir.get())){char*end=nullptr;long tid=strtol(entry->d_name,&end,10);if(tid<=0||!end||*end)continue;cpu_set_t set;CPU_ZERO(&set);if(sched_getaffinity(tid,sizeof(set),&set)){if(errno==ESRCH)continue;throw std::runtime_error("Task affinity read failed");}uint64_t mask=0;for(unsigned cpu=0;cpu<8;cpu++)if(CPU_ISSET(cpu,&set))mask|=uint64_t(1)<<cpu;masks[std::to_string(tid)]=mask;}
 return masks;
}
static void check_worker_masks(const J&before,const J&after){
 std::string main=std::to_string(getpid());auto original=before.at(main);
 for(auto it=after.begin();it!=after.end();++it){if(it.key()==main)continue;if(before.contains(it.key())){if(it.value()!=before.at(it.key()))throw std::runtime_error("Existing worker affinity changed");}else if(it.value()!=original)throw std::runtime_error("New worker inherited restricted affinity");}
}


static constexpr size_t physical_vocab=248320,valid_vocab=248077;
static std::mt19937 sample_rng(42);
static std::vector<double> probabilities(const Vec&x,size_t row=0){
 if(x.size()%physical_vocab||row>=x.size()/physical_vocab)throw std::runtime_error("Sampling extent");
 const float*v=x.data()+row*physical_vocab;std::vector<uint32_t>ids(valid_vocab);std::iota(ids.begin(),ids.end(),0);
 std::partial_sort(ids.begin(),ids.begin()+20,ids.end(),[&](auto a,auto b){return v[a]==v[b]?a<b:v[a]>v[b];});
 std::vector<double>p(valid_vocab,0),w(20);double total=0;for(unsigned j=0;j<20;j++){w[j]=std::exp(double(v[ids[j]])-v[ids[0]]);total+=w[j];}
 if(!std::isfinite(total)||total<=0)throw std::runtime_error("Invalid sampling mass");double cum=0;unsigned keep=0;for(double a:w){cum+=a;keep++;if(cum>=.95*total)break;}
 for(unsigned j=0;j<keep;j++)p[ids[j]]=w[j]/cum;return p;
}
static uint32_t draw_sample(const std::vector<double>&p){return std::discrete_distribution<uint32_t>(p.begin(),p.end())(sample_rng);}
static uint32_t pick(const Vec&x,size_t row=0){return draw_sample(probabilities(x,row));}
static Vec hidden_row(const Vec&x,size_t row){if(x.size()%10240||row>=x.size()/10240)throw std::runtime_error("Hidden row extent");return {x.begin()+row*10240,x.begin()+(row+1)*10240};}
static long available(){std::ifstream f("/proc/meminfo");std::string line;while(std::getline(f,line))if(line.rfind("MemAvailable:",0)==0)return std::stol(line.substr(13));return 0;}
static bool eos(uint32_t token){return token==248044||token==248046;}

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
 std::cerr<<"Imported valid release Q3 iPhone prefix: "<<position<<" tokens"<<std::endl;
}

int main(int argc,char**argv){try{
 if(argc!=9)throw std::runtime_error("MODEL MANIFEST MTP_ASSETS SAMPLE BIAS MAX_TOKENS serial|mtp REPORT");
 if(access(argv[8],F_OK)==0)throw std::runtime_error("Generation report exists");
 std::ifstream file(argv[4]);J sample;file>>sample;auto prompt=sample.at("prompt_ids").get<std::vector<uint32_t>>();const auto requested=std::stoul(argv[6]);std::string mode=argv[7];bool speculative=mode=="mtp";
 if((mode!="serial"&&mode!="mtp")||requested<1||requested>8192)
  throw std::runtime_error("Invalid generation length or mode");
 const auto count=static_cast<unsigned>(requested);
 const auto context_limit=std::min(1000000u,uint32_t(262144*Model::yarn_factor()));
 if(prompt.empty()||prompt.size()>context_limit-count||
    std::any_of(prompt.begin(),prompt.end(),[](uint32_t token){return token>=valid_vocab;}))
  throw std::runtime_error("Invalid prompt token IDs or context length");
 const auto bias=std::stof(argv[5]);
 if(!std::isfinite(bias)||bias<0)throw std::runtime_error("Invalid expert bias");
 unsigned draft_depth=getenv("MILLIE_Q3_MTP_DRAFTS")?std::stoul(getenv("MILLIE_Q3_MTP_DRAFTS")):3;if(draft_depth<1||draft_depth>3)throw std::runtime_error("MTP depth must be1..3");
 const std::string profile=getenv("MILLIE_Q3_ATTENTION_PROFILE")?getenv("MILLIE_Q3_ATTENTION_PROFILE"):"no_streaming";
 if(profile!="no_streaming"&&profile!="native_prefill"&&profile!="streamed_prefill")throw std::runtime_error("Full-head attention profile");
 if(!getenv("MILLIE_Q3_DISK_KV")||!getenv("MILLIE_HEXAGON_PACKED_INDEX"))throw std::runtime_error("Full-head benchmark requires disk/packed KV");
 const char*full_load=getenv("MILLIE_Q3_FULL_PREFIX_LOAD"),*full_save=getenv("MILLIE_Q3_FULL_PREFIX_SAVE");
 if(full_load||full_save||getenv("MILLIE_Q3_FORCE_ACCEPT_FIRST"))throw std::runtime_error("Sampled serial driver requires fresh prompt and no forced tokens");
 if(full_save&&!speculative)throw std::runtime_error("Full target/head checkpoints require MTP mode");
 const char*target_load=getenv("MILLIE_Q3_DISK_PREFIX_LOAD");const char*target_save=getenv("MILLIE_Q3_DISK_PREFIX_SAVE");
 setenv("MILLIE_KV_RESIDENCY_BIAS",profile=="streamed_prefill"||(profile=="native_prefill"&&full_load)?"1":"0",1);
 Model model(argv[1],argv[2]);model.hot=32;model.bias=bias;model.reset();std::unique_ptr<MTP>draft;if(speculative||full_load)draft=std::make_unique<MTP>(model,argv[3]);
 if(!model.image_embeddings.empty())throw std::runtime_error("Text-only full-head benchmark");
 auto start=Clock::now();Vec hidden;uint32_t pending=0;std::mt19937 rng(0);double prefix_load_seconds=0,prefix_save_seconds=0;
 if(getenv("MILLIE_IPHONE_PREFIX")){
  if(full_load||target_load||full_save||target_save)throw std::runtime_error("Ambiguous imported cache source");import_iphone(model,getenv("MILLIE_IPHONE_PREFIX"));if(model.position>prompt.size()||!std::equal(model.history.begin(),model.history.end(),prompt.begin()))throw std::runtime_error("Imported prompt mismatch");prefix_load_seconds=seconds(start);if(draft)draft->enable_disk_kv();
 }else if(full_load){
  auto h=millie_state::header(full_load);
  if(h.at("q3_attention_profile")!=profile||h.at("q3_identity")!=q3_disk_prefix::identity(model))throw std::runtime_error("Full-head Q3 checkpoint policy mismatch");
  bounded_state::load(model,*draft,hidden,pending,rng,full_load);prefix_load_seconds=seconds(start);
  if(model.position!=prompt.size()||model.history!=prompt)throw std::runtime_error("Full-head checkpoint must match complete prompt");
 }else if(target_load){q3_disk_prefix::load(model,hidden,target_load,profile);prefix_load_seconds=seconds(start);if(model.position!=prompt.size()||model.history!=prompt)throw std::runtime_error("Sampled target checkpoint prompt mismatch");}else{model.enable_disk_kv();if(draft)draft->enable_disk_kv();}
 const uint32_t head_position_offset=getenv("MILLIE_IPHONE_PREFIX")?model.position:0;
 auto prefill_phase_base=model.runtime.phases;
 unsigned prefill_chunk=getenv("MILLIE_Q3_GREEDY_PREFILL_CHUNK")?std::stoul(getenv("MILLIE_Q3_GREEDY_PREFILL_CHUNK")):4096;
 if(!prefill_chunk||prefill_chunk>Model::maximum_prefill_rows()||!getenv("MILLIE_Q3_NATIVE_PREFILL"))throw std::runtime_error("Full-head benchmark requires native prefill within configured model limit");
 unsigned mtp_batch=getenv("MILLIE_Q3_MTP_CACHE_BATCH")?std::stoul(getenv("MILLIE_Q3_MTP_CACHE_BATCH")):32;
 if(!mtp_batch||mtp_batch>512)throw std::runtime_error("MTP cache batch1..512");
 auto release_prefill=[&](){for(unsigned l=0;l<48;l++)model.finish_kv_prefetch(l);if(model.resident_ready.valid())model.resident_ready.get();if(model.down_ready.valid())model.down_ready.get();model.runtime.q3_prefill_release();model.runtime.release_mtp_prefix_buffers();model.trim_completed_kv_prefill_scratch();model.shared_prefill_attention.reset();};
 start=Clock::now();J prefill_blocks=J::array();unsigned head_park_calls=0,head_keep_calls=0;bool keep_mtp_experts=getenv("MILLIE_Q3_KEEP_MTP_EXPERTS_DURING_PREFILL")!=nullptr;double prefill_target_seconds=0,head_boundary_seconds=0,head_park_seconds=0,head_cache_seconds=0,prefill_release_seconds=0,head_restore_seconds=0;
 for(size_t i=model.position;i<prompt.size();){
  size_t n=std::min(size_t(prefill_chunk),prompt.size()-i);if(getenv("MILLIE_Q3_STREAMED_BOOTSTRAP_4096")){if(profile!="streamed_prefill")throw std::runtime_error("Streamed bootstrap requires streamed policy");if(i<4096)n=std::min(n,size_t(4096-i));}auto block_phase_base=model.runtime.phases;auto tick=Clock::now();
  auto phase_tick=Clock::now();if(draft&&i>head_position_offset)draft->step(prompt[i],hidden,i-1-head_position_offset,false);double boundary_seconds=seconds(phase_tick);head_boundary_seconds+=boundary_seconds;
  phase_tick=Clock::now();if(draft&&n>=512){if(keep_mtp_experts)head_keep_calls++;else{draft->park_experts();head_park_calls++;}}double park_seconds=seconds(phase_tick);head_park_seconds+=park_seconds;
  phase_tick=Clock::now();auto block_hidden=model.run({prompt.begin()+i,prompt.begin()+i+n},48,true);double target_seconds=seconds(phase_tick);prefill_target_seconds+=target_seconds;
  if(block_hidden.size()!=n*10240)throw std::runtime_error("Full-head prefill hidden extent");
  phase_tick=Clock::now();release_prefill();double release_seconds=seconds(phase_tick);prefill_release_seconds+=release_seconds;
  phase_tick=Clock::now();if(draft)for(size_t row=0;row+1<n;row+=mtp_batch){size_t count=std::min(size_t(mtp_batch),n-1-row);draft->append_batch({prompt.begin()+i+row+1,prompt.begin()+i+row+count+1},Vec(block_hidden.begin()+row*10240,block_hidden.begin()+(row+count)*10240),i+row-head_position_offset);}
  double cache_seconds=seconds(phase_tick);head_cache_seconds+=cache_seconds;
  hidden=hidden_row(block_hidden,n-1);i+=n;
  if(draft&&(!draft->disk||draft->disk->size()+1+head_position_offset!=model.position))throw std::runtime_error("Full prompt head cache extent");
  J block_phases=J::object();for(auto&item:model.runtime.phases)block_phases[item.first]=item.second-block_phase_base[item.first];
  prefill_blocks.push_back({{"target_forward_seconds",target_seconds},{"head_boundary_seconds",boundary_seconds},{"head_park_seconds",park_seconds},{"head_cache_append_seconds",cache_seconds},{"scratch_release_seconds",release_seconds},{"runtime_phase_deltas",block_phases},{"first",i-n},{"tokens",n},{"seconds",seconds(tick)},{"available_kib",available()}});std::cerr<<"full-head-prefill "<<prefill_blocks.back().dump()<<std::endl;
 }
 {auto tick=Clock::now();release_prefill();prefill_release_seconds+=seconds(tick);tick=Clock::now();if(draft)draft->restore_experts();head_restore_seconds=seconds(tick);}
 if(profile=="native_prefill")setenv("MILLIE_KV_RESIDENCY_BIAS","1",1);
 auto logits=model.runtime.last_logits(model.hc(hidden,model.prefix+"hyper_connection_mixer",false).first);
 J prefill_thread_masks=thread_masks();double selector_transition_seconds=0;bool selector_transition_applied=false;
 const char*generation_selector_threads=getenv("MILLIE_Q3_GENERATION_SELECTOR_THREADS");
 const char*generation_selector_mask=getenv("MILLIE_Q3_GENERATION_SELECTOR_POOL_MASK");
 if(bool(generation_selector_threads)!=bool(generation_selector_mask))throw std::runtime_error("Generation selector requires both count and mask");
 if(generation_selector_threads){
  auto tick=Clock::now();const std::string threads_value=generation_selector_threads,mask_value=generation_selector_mask;size_t used=0;unsigned long threads=std::stoul(threads_value,&used);
  if(used!=threads_value.size()||threads<1||threads>8)throw std::runtime_error("Generation selector thread count");
  // Every lookahead consumer was joined by release_prefill(); no model/cache
  // state is replaced. Destroy the idle coordinator before its old CPU pool.
  for(const auto&pending:model.kv_pending)if(pending.valid())throw std::runtime_error("Selector transition has outstanding lookahead");
  {AdmissionAffinity validate_mask(mask_value.c_str());}
  model.kv_worker.reset();model.kv_selector_pool.reset();
  if(setenv("MILLIE_KV_SELECTOR_THREADS",threads_value.c_str(),1)||setenv("MILLIE_KV_SELECTOR_POOL_MASK",mask_value.c_str(),1))throw std::runtime_error("Generation selector environment update failed");
  selector_transition_applied=true;selector_transition_seconds=seconds(tick);
 }
 if(full_load&&pending!=pick(logits))throw std::runtime_error("Full checkpoint pending/logit mismatch");pending=0;double prefill=seconds(start);J prefill_runtime_phases=J::object();for(const auto&entry:model.runtime.phases)prefill_runtime_phases[entry.first]=entry.second-prefill_phase_base[entry.first];auto prefill_gpu_stats=model.gpu_selector_stats();
 if(full_save){
  auto tick=Clock::now();bounded_state::save(model,*draft,hidden,pending,rng,full_save);
  auto h=millie_state::header(full_save);h["q3_attention_profile"]=profile;h["q3_identity"]=q3_disk_prefix::identity(model);millie_state::commit(full_save,h);q3_disk_prefix::sync_files(full_save);prefix_save_seconds=seconds(tick);
 }
 if(target_save){auto tick=Clock::now();q3_disk_prefix::save(model,hidden,target_save,profile);prefix_save_seconds=seconds(tick);}
 if(!speculative)draft.reset();
 const char*forced_setting=getenv("MILLIE_Q3_FORCE_ACCEPT_FIRST");int forced_accept=forced_setting?std::stoi(forced_setting):-1;std::vector<uint32_t>expected;
 if(forced_setting){
  if(draft_depth!=3||!speculative||forced_accept<0||forced_accept>2||count<4||!getenv("MILLIE_Q3_GREEDY_BASELINE_REPORT"))throw std::runtime_error("Forced rejection settings");
  std::ifstream f(getenv("MILLIE_Q3_GREEDY_BASELINE_REPORT"));J baseline;f>>baseline;
  if(baseline.at("mode")!="serial"||baseline.at("model_sha256")!=model.runtime.manifest.at("model_sha256")||baseline.at("prompt_ids").get<std::vector<uint32_t>>()!=prompt||baseline.at("bias")!=model.bias)throw std::runtime_error("Forced rejection baseline identity");
  expected=baseline.at("output").get<std::vector<uint32_t>>();if(expected.size()<4||pending!=expected[0])throw std::runtime_error("Forced rejection baseline prefix");
 }
 if (const char* gate = getenv("MILLIE_BENCH_DECODE_GATE")) {
  std::cerr << "Decode ready; waiting for thermal gate" << std::endl;
  const auto ready = Clock::now();
  while (access(gate, F_OK) != 0) {
   if (errno != ENOENT && errno != EINTR)
    throw std::runtime_error("Cannot check decode gate file");
   if (seconds(ready) > 660)
    throw std::runtime_error("Decode cooling gate timed out");
   usleep(250000);
  }
 }
 unsigned generation_main_pin_rounds=0;J masks_before=J::object(),masks_active=J::object(),masks_after_first=J::object(),masks_final=J::object();std::vector<uint32_t>output;J rounds=J::array();unsigned accepted=0,proposed=0;auto phases_before=model.runtime.phases;std::map<std::string,double>warm_phases_before;bool warm_phase_started=false;size_t warm_phase_first_output=0,warm_phase_first_round=0;double warm_phase_capture_seconds=0;start=Clock::now();
 bool have_pending=false;uint32_t carried_pending=0;
 while(output.size()<count){
  pending=have_pending?carried_pending:pick(logits);have_pending=false;if(eos(pending))break;
  if(!warm_phase_started&&output.size()>=32){auto capture_start=Clock::now();warm_phases_before=model.runtime.phases;warm_phase_started=true;warm_phase_first_output=output.size();warm_phase_first_round=rounds.size();warm_phase_capture_seconds=seconds(capture_start);}
  
  if(rounds.size()==8)masks_before=thread_masks();
  unsigned k=speculative?std::min(draft_depth,count-unsigned(output.size())-1):0;auto round=Clock::now();auto tick=Clock::now();double draft_seconds=0;std::vector<uint32_t>input{pending};MTP::Checkpoint first;uint32_t position=model.position;
  std::unique_ptr<AdmissionAffinity> generation_main_pin;
  if(rounds.size()>=8&&getenv("MILLIE_Q3_GENERATION_MAIN_CPU_MASK")){generation_main_pin=std::make_unique<AdmissionAffinity>(getenv("MILLIE_Q3_GENERATION_MAIN_CPU_MASK"));++generation_main_pin_rounds;}
  if(rounds.size()==8){masks_active=thread_masks();check_worker_masks(masks_before,masks_active);}
  std::vector<std::vector<double>> draft_probabilities;
  if(k){Vec dh=hidden;draft->begin_round();for(unsigned j=0;j<k;j++){auto result=draft->step(input.back(),dh,position-1+j-head_position_offset);auto q=probabilities(result.first);uint32_t proposed_token=draw_sample(q);draft_probabilities.push_back(std::move(q));if(forced_setting&&output.empty()&&int(j)<=forced_accept)proposed_token=int(j)==forced_accept?(expected[j+1]+1)%valid_vocab:expected[j+1];input.push_back(proposed_token);dh=std::move(result.second);if(!j)first=draft->checkpoint();}draft_seconds=seconds(tick);}
  Vec previous_hidden;if(draft&&!k)previous_hidden=hidden;bool use_verification=k||!getenv("MILLIE_Q3_DIRECT_SERIAL");tick=Clock::now();if(use_verification)model.begin_verification(k+1);auto target=model.run(input,48,true);logits=model.runtime.last_logits(model.hc(target,model.prefix+"hyper_connection_mixer",false).first);double verify_seconds=seconds(tick);
  unsigned a=0;for(;a<k;a++){
   auto p=probabilities(logits,a);const auto&q=draft_probabilities[a];uint32_t token=input[a+1];
   if(std::uniform_real_distribution<double>(0,1)(sample_rng)<std::min(1.,p[token]/q[token]))continue;
   std::vector<double>residual(valid_vocab);double sum=0;for(size_t i=0;i<valid_vocab;i++){residual[i]=std::max(0.,p[i]-q[i]);sum+=residual[i];}if(sum<=0)throw std::runtime_error("Empty rejection residual");
   carried_pending=draw_sample(residual);have_pending=true;break;
  }if(forced_setting&&output.empty()&&a!=unsigned(forced_accept))throw std::runtime_error("Forced partial rejection depth not reached");unsigned keep=a+1;
  for(unsigned j=0;j<keep;j++)if(eos(input[j])){keep=j+1;break;}
  accepted+=std::min(a,keep-1);proposed+=k;tick=Clock::now();if(use_verification)model.finish_verification(keep);double rollback_seconds=seconds(tick);hidden=hidden_row(target,keep-1);logits=Vec(logits.begin()+(keep-1)*physical_vocab,logits.begin()+keep*physical_vocab);pending=0;output.insert(output.end(),input.begin(),input.begin()+keep);
  tick=Clock::now();if(k){draft->restore(first);for(unsigned j=1;j<keep;j++)draft->step(input[j],hidden_row(target,j-1),position-1+j-head_position_offset,false);}else if(draft){draft->step(input[0],previous_hidden,position-1-head_position_offset,false);}double extend_seconds=seconds(tick);
  generation_main_pin.reset();
  if(rounds.size()==8){masks_after_first=thread_masks();check_worker_masks(masks_before,masks_after_first);if(masks_after_first.at(std::to_string(getpid()))!=masks_before.at(std::to_string(getpid())))throw std::runtime_error("Generation main mask not restored");}
  rounds.push_back({{"drafts",k},{"accepted",std::min(a,keep-1)},{"committed",keep},{"seconds",seconds(round)},{"draft_seconds",draft_seconds},{"verification_seconds",verify_seconds},{"rollback_seconds",rollback_seconds},{"draft_extend_seconds",extend_seconds},{"available_kib",available()}});if(output.size()%32==0)std::cerr<<J{{"generated_tokens",output.size()},{"decode_seconds",seconds(start)}}.dump()<<std::endl;
  if(eos(output.back()))break;
 }
 double elapsed=seconds(start);
 J warm_phases=J::object();if(warm_phase_started)for(const auto&item:model.runtime.phases)warm_phases[item.first]=item.second-warm_phases_before[item.first];
 if(!masks_before.empty()){masks_final=thread_masks();check_worker_masks(masks_before,masks_final);if(masks_final.at(std::to_string(getpid()))!=masks_before.at(std::to_string(getpid())))throw std::runtime_error("Final generation main mask not restored");}
 model.sync_recurrent_state();
 J state_sections=J::array();size_t state_floats=hidden.size();
 for(unsigned layer=0;layer<48;layer++){state_floats+=model.recurrent_state[layer].size()+model.conv_state[layer].size()+model.index_tail[layer].size();state_sections.push_back({{"layer",layer},{"recurrent",model.recurrent_state[layer].size()},{"conv",model.conv_state[layer].size()},{"index_tail",model.index_tail[layer].size()}});}
 std::string state_path=std::string(argv[8])+".state.npy";int state_fd=open(state_path.c_str(),O_WRONLY|O_CREAT|O_EXCL,0600);if(state_fd<0)throw std::runtime_error("State image exists or open failed");
 auto state_write=[&](const void*data,size_t bytes){auto*p=(const uint8_t*)data;while(bytes){ssize_t got=write(state_fd,p,bytes);if(got<0&&errno==EINTR)continue;if(got<=0)throw std::runtime_error("State write failed");p+=got;bytes-=got;}};
 std::string state_header="{'descr': '<f4', 'fortran_order': False, 'shape': ("+std::to_string(state_floats)+",), }";state_header.append((64-(10+state_header.size()+1)%64)%64,' ');state_header+='\n';uint8_t state_magic[10]={0x93,'N','U','M','P','Y',1,0,uint8_t(state_header.size()),uint8_t(state_header.size()>>8)};state_write(state_magic,10);state_write(state_header.data(),state_header.size());
 for(unsigned layer=0;layer<48;layer++)for(const auto*values:{&model.recurrent_state[layer],&model.conv_state[layer],&model.index_tail[layer]})state_write(values->data(),values->size()*4);
 state_write(hidden.data(),hidden.size()*4);if(fsync(state_fd)||close(state_fd))throw std::runtime_error("State image flush");
 J routes=J::array();for(unsigned layer=0;layer<48;layer++)routes.push_back({{"expert_order",model.caches[layer].order},{"expert_physical",model.caches[layer].physical},{"expert_misses",model.caches[layer].misses},{"kv_order",model.kv_logical[layer].order}});

 auto expected_history=prompt;expected_history.insert(expected_history.end(),output.begin(),output.end());
 if(model.history!=expected_history||model.position!=expected_history.size())throw std::runtime_error("Cold-head target final history/position differs from committed output");
 for(unsigned layer=3;layer<48;layer+=4)if(!model.disk_kv[layer]||model.disk_kv[layer]->size()!=model.position)throw std::runtime_error("Cold-head target disk extent");
 if(draft&&(!draft->disk||draft->disk->size()+1+head_position_offset!=model.position))throw std::runtime_error("Full-head draft boundary mismatch");
 J phases=J::object();for(auto&item:model.runtime.phases)phases[item.first]=item.second-phases_before[item.first];struct rusage usage{};getrusage(RUSAGE_SELF,&usage);
 J prefill_breakdown={{"head_park_calls",head_park_calls},{"head_keep_calls",head_keep_calls},{"keep_mtp_experts",keep_mtp_experts},{"selector_transition_seconds",selector_transition_seconds},{"target_forward_seconds",prefill_target_seconds},{"head_boundary_seconds",head_boundary_seconds},{"head_park_seconds",head_park_seconds},{"head_cache_append_seconds",head_cache_seconds},{"scratch_release_seconds",prefill_release_seconds},{"head_restore_seconds",head_restore_seconds},{"scope","Nonoverlapping outer wall intervals within prefill_seconds; excludes initial Model/head construction, includes actual prompt cache append. Remaining prefill time includes last-logit computation and driver bookkeeping."}};
 J report={{"selector_transition_applied",selector_transition_applied},{"prefill_thread_masks",prefill_thread_masks},{"prefill_breakdown",prefill_breakdown},{"generation_main_pin_rounds",generation_main_pin_rounds},{"generation_pin_warmup_rounds",8},{"main_tid",getpid()},{"thread_masks_before",masks_before},{"thread_masks_active",masks_active},{"thread_masks_after_first",masks_after_first},{"thread_masks_final",masks_final},{"streamed_bootstrap_4096",getenv("MILLIE_Q3_STREAMED_BOOTSTRAP_4096")!=nullptr},{"direct_serial",getenv("MILLIE_Q3_DIRECT_SERIAL")!=nullptr},{"state_sections",state_sections},{"state_float_count",state_floats},{"state_image",state_path},{"final_routes",routes},{"source_score_copy",model.runtime.source_score_copy},{"cold_mtp_head",false},{"final_history_and_disk_extents_exact",true},{"head_position_offset",head_position_offset},{"head_prompt_cache_tokens",speculative?prompt.size()-1-head_position_offset:0},{"head_final_cache_tokens",draft?draft->disk->size():0},{"mtp_cache_batch",mtp_batch},{"prefill_blocks",prefill_blocks},{"prefix_save_seconds",prefix_save_seconds},{"prefix_load_seconds",prefix_load_seconds},{"attention_profile",profile},{"yarn_factor",Model::yarn_factor()},{"context_limit",context_limit},{"configured_draft_depth",draft_depth},{"model_sha256",model.runtime.manifest.at("model_sha256")},{"prompt_ids",prompt},{"bias",model.bias},{"synthetic_first_rejection",forced_setting!=nullptr},{"forced_first_accepted_drafts",forced_accept},{"mode",mode},{"sampling",J{{"temperature",1.0},{"top_p",.95},{"top_k",20},{"min_p",0},{"seed",42},{"presence_penalty",0},{"repetition_penalty",1}}},{"tokens",output.size()},{"seconds",elapsed},{"tokens_per_second",output.size()/elapsed},{"prefill_runtime_phases",prefill_runtime_phases},{"prefill_gpu_selector_stats",prefill_gpu_stats},{"prefill_seconds",prefill},{"prefill_chunk",prefill_chunk},{"prompt_tokens",prompt.size()},{"output",output},{"accepted_drafts",accepted},{"proposed_drafts",proposed},{"rounds",rounds},{"phases",phases},{"final_position",model.position},{"max_rss_kib",usage.ru_maxrss},{"scope","Release-policy sampled generation; MTP uses probability-ratio acceptance and residual correction, with exact imported iPhone target cache and a suffix-only draft cache when importing; target probabilities use the full history. Includes sampling and forward passes; excludes prompt prefill."}};
 report["lookahead_bfdot_calls"]=model.lookahead_bfdot_calls;
 report["iphone_prefix_imported"]=getenv("MILLIE_IPHONE_PREFIX")!=nullptr;report["target_prefix_loaded"]=bool(target_load);report["target_prefix_saved"]=bool(target_save);report["warm_phases"]=warm_phases;report["warm_phase_first_output"]=warm_phase_first_output;report["warm_phase_first_round"]=warm_phase_first_round;report["warm_phase_capture_seconds"]=warm_phase_capture_seconds;report["warm_phase_scope"]="Shared target and MTP runtime counters after32 committed outputs; phase timers can overlap and must not be summed. Snapshot overhead excluded from round timings.";
 auto text=report.dump(2)+"\n";int fd=open(argv[8],O_WRONLY|O_CREAT|O_EXCL,0600);if(fd<0)throw std::runtime_error("Exclusive generation report create");size_t offset=0;while(offset<text.size()){ssize_t n=write(fd,text.data()+offset,text.size()-offset);if(n<=0)throw std::runtime_error("Generation report write");offset+=n;}if(fsync(fd))throw std::runtime_error("Generation report sync");close(fd);return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
