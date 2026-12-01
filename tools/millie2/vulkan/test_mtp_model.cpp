#include "Batch.hpp"
#include "MTP.hpp"
#include "MTPSequence.hpp"
#include "../ReleaseSampler.hpp"
#include <optional>
#include <chrono>
using namespace millie_vk;
uint32_t greedy(const std::vector<float>&v){if(v.size()!=248077||!std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);}))throw std::runtime_error("Invalid logits");return std::max_element(v.begin(),v.end())-v.begin();}
J decision(const std::vector<float>&v){uint32_t first=greedy(v),second=first==0?1:0;for(uint32_t i=0;i<v.size();i++)if(i!=first&&v[i]>v[second])second=i;return J::array({first,v[first],second,v[second]});}
std::vector<float> hidden_at(const std::vector<float>&v,size_t t){return {v.begin()+t*10240,v.begin()+(t+1)*10240};}
J run(Model&model,MTP&mtp,const std::vector<uint32_t>&tokens,uint32_t count,const std::string&mode,uint32_t draft_tokens,const std::vector<uint32_t>&stop_tokens={},const J&policy={},uint32_t seed=42){
 if(draft_tokens>4)throw std::runtime_error("Harness draft count must be 0..4");
 auto is_stop=[&](uint32_t token){return std::find(stop_tokens.begin(),stop_tokens.end(),token)!=stop_tokens.end();};bool stopped=false;
 const bool speculative=mode=="sample-mtp";
 const bool sampled=mode=="sample-serial"||speculative;
 std::optional<ReleaseSamplerCore<J>> sampler;
 if(sampled){
  if(policy.is_null())throw std::runtime_error("Sampled mode requires a release sampling policy");
  sampler.emplace(policy,seed);
 }
 model.use_release_logits(sampled);
 bool log_decisions=getenv("MILLIE_VULKAN_MTP_LOG_DECISIONS")!=nullptr;
 bool compact=!log_decisions&&!getenv("MILLIE_VULKAN_MTP_CPU_SELECTION");
 model.reset();
 auto prefill_start=std::chrono::steady_clock::now();
 std::vector<float>logits,hidden,allhidden;
 const bool needs_hidden=mode!="sample-serial";
 {size_t chunk=tokens.size();if(const char* value=getenv("MILLIE_VULKAN_MTP_TEST_PREFILL_CHUNK"))chunk=std::stoul(value);if(!chunk)throw std::runtime_error("Invalid prefill chunk");
  Batch b(model,std::max<size_t>(std::min(tokens.size(),chunk),5));for(size_t first=0;first<tokens.size();first+=chunk){size_t end=std::min(tokens.size(),first+chunk);std::vector<float>part;logits=b.run({tokens.begin()+first,tokens.begin()+end},end==tokens.size(),needs_hidden?&part:nullptr);allhidden.insert(allhidden.end(),part.begin(),part.end());}}

 if(needs_hidden)hidden=hidden_at(allhidden,tokens.size()-1);
 double target_prefill=std::chrono::duration<double>(std::chrono::steady_clock::now()-prefill_start).count();auto head_start=std::chrono::steady_clock::now();
 if(mode!="ordinary"&&mode!="ordinary-gpu"&&mode!="sample-serial"){
  if(getenv("MILLIE_VULKAN_SERIAL_MTP_PREFILL"))for(size_t i=0;i+1<tokens.size();i++)mtp.step(tokens[i+1],hidden_at(allhidden,i),i,nullptr,false);
  else mtp.prefill({tokens.begin()+1,tokens.end()},{allhidden.begin(),allhidden.end()-10240});
 }
 double head_prefill=std::chrono::duration<double>(std::chrono::steady_clock::now()-head_start).count();
 auto start=std::chrono::steady_clock::now();J generated=J::array(),rounds=J::array(),decisions=J::array();
 if(sampled){
  std::unique_ptr<MTPSequence> sequence;
  if(speculative){
   float margin=0;
   if(const char*value=getenv("MILLIE_VULKAN_MTP_MIN_MARGIN"))margin=std::stof(value);
   sequence=std::make_unique<MTPSequence>(model,mtp,draft_tokens,margin);
   sequence->reset(hidden);
  }
  double sampling_seconds=0;
  auto decode_start=std::chrono::steady_clock::now();
  for(uint32_t i=0;i<count;i++){
   auto sampling_start=std::chrono::steady_clock::now();
   const uint32_t token=sampler->draw(logits.data(),logits.size());
   sampling_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-sampling_start).count();
   if(is_stop(token)||token==248044||token==248046){stopped=true;break;}
   if(token>=248077)throw std::runtime_error("Release sampler drew a token outside the tokenizer vocabulary");
   generated.push_back(token);
   logits=speculative?sequence->step(token):model.step(token);
  }
  if(sequence)sequence->flush();
  return J{{"target_prefill_seconds",target_prefill},{"head_prefill_seconds",head_prefill},
   {"generated",generated},{"stopped",stopped},{"sampling_seed",seed},{"sampling_seconds",sampling_seconds},
   {"mtp_metrics",sequence?sequence->metrics():J::object()},
   {"seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-decode_start).count()},
   {"memory",model.memory_stats()}};
 }
 if(mode=="head-cache"){
  auto token=greedy(logits);auto batched=mtp.step(token,hidden,tokens.size()-1);
  for(size_t i=0;i+1<tokens.size();i++)mtp.step(tokens[i+1],hidden_at(allhidden,i),i,nullptr,false);
  auto serial=mtp.step(token,hidden,tokens.size()-1);
  setenv("MILLIE_VULKAN_MTP_REFERENCE_CACHE","1",1);
  for(size_t i=0;i+1<tokens.size();i++)mtp.step(tokens[i+1],hidden_at(allhidden,i),i,nullptr,false);
  auto reference=mtp.step(token,hidden,tokens.size()-1);unsetenv("MILLIE_VULKAN_MTP_REFERENCE_CACHE");
  auto compare=[&](const std::vector<float>&candidate){double square=0,energy=0;float maximum=0,scale=0;
   for(size_t i=0;i<reference.size();i++){auto d=candidate[i]-reference[i];square+=double(d)*d;energy+=double(reference[i])*reference[i];maximum=std::max(maximum,std::abs(d));scale=std::max(scale,std::abs(reference[i]));}
   double relative=std::sqrt(square/std::max(energy,1e-20));bool same=greedy(candidate)==greedy(reference);
   return J{{"greedy_match",same},{"max_logit_error",maximum},{"reference_scale",scale},{"relative_rms",relative},{"valid",same&&relative<=.003&&maximum<=scale*.02+1e-4},{"candidate_top",decision(candidate)},{"reference_top",decision(reference)}};
  };
  auto a=compare(batched),b=compare(serial);
  if((!a["valid"].get<bool>()||!b["valid"].get<bool>())&&!getenv("MILLIE_VULKAN_MTP_DIAGNOSTIC"))throw std::runtime_error("Head cache mismatch: batch="+a.dump()+" serial="+b.dump());
  return J{{"batch",a},{"serial",b},{"head_prefill_seconds",head_prefill}};
 }
 if(mode=="profile"){
  std::vector<float> vh,vl;Batch b(model,5);model.profile(true);b.run({greedy(logits),1,2,3,4},false,&vh,&vl,&mtp.verification_buffers());model.profile(false);return J{{"profiled",true}};
 }
 if(mode=="state"){
  mtp.save_target();std::vector<uint32_t>proposal{greedy(logits),1,2,3,4};std::vector<float>vh,vl;
  {Batch b(model,5);b.run(proposal,false,&vh,&vl,&mtp.verification_buffers());}
  std::vector<float>eh,ah;auto expected=model.step(5,&eh);mtp.accept_verified(proposal,5);auto actual=model.step(5,&ah);
  if(expected!=actual||eh!=ah)throw std::runtime_error("Verified state checkpoint changed continuation");return J{{"verified_state_exact",true}};
 }
 if(mode=="prefix-state"){
  Batch verifier(model,5);mtp.save_target();std::vector<uint32_t>a{greedy(logits),1,2,3,4};
  for(uint32_t accepted=1;accepted<5;accepted++){
   std::vector<float>vh,vl,expected_hidden,actual_hidden;mtp.restore_target();verifier.run(a,false,&vh,&vl,&mtp.verification_buffers());mtp.accept_verified(a,accepted);auto expected=model.step(17,&expected_hidden);
   auto changed=a;for(uint32_t i=accepted;i<5;i++)changed[i]+=100;mtp.restore_target();verifier.run(changed,false,&vh,&vl,&mtp.verification_buffers());mtp.accept_verified(changed,accepted);auto actual=model.step(17,&actual_hidden);
   if(actual!=expected||actual_hidden!=expected_hidden)throw std::runtime_error("Rejected suffix changed accepted-prefix continuation");
  }
  mtp.restore_target();return J{{"prefix_state_exact",true}};
 }
 if(mode=="refresh-cache"){
  Batch verifier(model,5);mtp.save_target();mtp.save_draft();uint32_t at=mtp.position();std::vector<uint32_t>proposed{greedy(logits),1,2,3,4};std::vector<float>vh,vl;
  verifier.run(proposed,false,&vh,&vl,&mtp.verification_buffers());std::vector<float>inputs=hidden;inputs.insert(inputs.end(),vh.begin(),vh.end()-10240);
  for(uint32_t count=1;count<=5;count++){
   mtp.restore_draft();mtp.prefill({proposed.begin(),proposed.begin()+count},{inputs.begin(),inputs.begin()+count*10240},at-1,&verifier);auto batched=mtp.step(17,hidden_at(vh,count-1),at+count-1);
   mtp.restore_draft();for(uint32_t i=0;i<count;i++)mtp.step(proposed[i],hidden_at(inputs,i),at+i-1,nullptr,false);auto serial=mtp.step(17,hidden_at(vh,count-1),at+count-1);
   if(batched!=serial)throw std::runtime_error("Batched cache refresh changed head logits");
  }
  mtp.restore_target();return J{{"cache_refresh_exact",true}};
 }
 if(mode=="rollback"){
  mtp.save_target();std::vector<float>expected_hidden;auto expected=model.step(greedy(logits),&expected_hidden);mtp.restore_target();
  {Batch b(model,5);b.run({1,2,3,4,5},true);}mtp.restore_target();std::vector<float>actual_hidden;auto actual=model.step(greedy(logits),&actual_hidden);
  bool exact=actual==expected&&actual_hidden==expected_hidden;if(!exact)throw std::runtime_error("Target rollback changed continuation");return J{{"rollback_exact",true}};
 }
 if(mode=="sequence-state"){
  mtp.save_target();std::vector<uint32_t>inputs;auto expected=logits;std::vector<float>expected_hidden;
  for(uint32_t i=0;i<24;i++){auto token=greedy(expected);if(i%7==3)token=(token+1)%248077;inputs.push_back(token);expected=model.step(token,&expected_hidden);}
  mtp.restore_target();MTPSequence sequence(model,mtp,draft_tokens,0);sequence.reset(hidden);std::vector<float>actual;
  for(auto token:inputs)actual=sequence.step(token);sequence.flush();
  auto compare=[](const std::vector<float>&a,const std::vector<float>&b){double error=0,energy=0;float maximum=0,scale=0;if(a.size()!=b.size())throw std::runtime_error("Sequence state shape mismatch");for(size_t i=0;i<a.size();i++){if(!std::isfinite(b[i]))throw std::runtime_error("Nonfinite sequence output");double d=double(a[i])-b[i];error+=d*d;energy+=double(a[i])*a[i];maximum=std::max(maximum,float(std::abs(d)));scale=std::max(scale,std::abs(a[i]));}double relative=std::sqrt(error/std::max(energy,1e-20));bool valid=relative<=.003&&maximum<=scale*.02+1e-4;if(!valid&&!getenv("MILLIE_VULKAN_MTP_DIAGNOSTIC"))throw std::runtime_error("Sequence state mismatch "+std::to_string(relative));return J{{"relative_rms",relative},{"maximum",maximum},{"exact",a==b},{"valid",valid}};};
  return J{{"logits",compare(expected,actual)},{"hidden",compare(expected_hidden,sequence.last_hidden())},{"reused_tokens",sequence.reused_tokens()},{"rejected_predictions",sequence.rejected_predictions()}};
 }
 if(mode=="sequence"||mode=="sequence-reject"||mode=="sequence-cancel"){
  float margin=0;if(const char*v=getenv("MILLIE_VULKAN_MTP_MIN_MARGIN"))margin=std::stof(v);
  bool injected=false;unsigned cancel_checks=0;
  auto cancel=[&](){if(mode=="sequence-cancel"&&!injected&&++cancel_checks==3){injected=true;throw std::runtime_error("Injected sequence cancellation");}};
  MTPSequence sequence(model,mtp,draft_tokens,mode=="sequence-cancel"?0:margin,cancel);sequence.reset(hidden);
  for(uint32_t i=0;i<count;i++){auto token=greedy(logits);if(is_stop(token)){stopped=true;break;}
   if(mode=="sequence-reject"&&i%7==3)token=(token+1)%248077;
   auto before=sequence.position();
   try{logits=sequence.step(token);}catch(const std::runtime_error&e){
    if(mode!="sequence-cancel"||std::string(e.what())!="Injected sequence cancellation")throw;
    if(sequence.position()!=before)throw std::runtime_error("Draft cancellation changed committed position");
    logits=sequence.step(token);
   }
   generated.push_back(token);
   if(sequence.position()!=tokens.size()+generated.size())throw std::runtime_error("Sequence advanced beyond caller tokens");
  }
  sequence.flush();if(mtp.position()!=tokens.size()+generated.size())throw std::runtime_error("Flushed sequence position mismatch");
  if(mode=="sequence-cancel"&&!injected)throw std::runtime_error("Cancellation was not exercised");
  return J{{"target_prefill_seconds",target_prefill},{"head_prefill_seconds",head_prefill},{"generated",generated},{"stopped",stopped},{"mtp_metrics",sequence.metrics()},{"cancellation_injected",injected},{"reused_tokens",sequence.reused_tokens()},{"rejected_predictions",sequence.rejected_predictions()},{"seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()},{"memory",model.memory_stats()}};
 }
 if(mode=="ordinary-gpu"){
  uint32_t token=greedy(logits);for(uint32_t i=0;i<count;i++){if(is_stop(token)){stopped=true;break;}generated.push_back(token);model.step(token,nullptr,&token);}
  return J{{"target_prefill_seconds",target_prefill},{"stopped",stopped},{"generated",generated},{"seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()}};
 }
 if(mode=="ordinary"||mode=="teacher"||mode=="ordinary-reject"){
  unsigned matches=0;for(uint32_t i=0;i<count;i++){auto token=greedy(logits);if(is_stop(token)){stopped=true;break;}if(mode=="ordinary-reject"&&i%7==3)token=(token+1)%248077;generated.push_back(token);if(log_decisions)decisions.push_back(decision(logits));std::vector<float>draft;if(mode=="teacher")draft=mtp.step(token,hidden,mtp.position()-1);logits=model.step(token,&hidden);if(!draft.empty()&&greedy(draft)==greedy(logits))matches++;}
  return J{{"target_prefill_seconds",target_prefill},{"head_prefill_seconds",head_prefill},{"decisions",decisions},{"stopped",stopped},{"generated",generated},{"draft_matches",matches},{"count",count},{"seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()}};
 }
 if(mode!="batch"&&mode!="reject")throw std::runtime_error("Unknown mode");
 double draft_seconds=0,verify_seconds=0,refresh_seconds=0,restore_seconds=0;
 float minimum_margin=0;if(const char*value=getenv("MILLIE_VULKAN_MTP_MIN_MARGIN"))minimum_margin=std::stof(value);
 uint32_t next_token=greedy(logits);
 Batch verifier(model,draft_tokens+1);
 while(generated.size()<count){
  if(is_stop(next_token)){stopped=true;break;}
  auto first_decision=log_decisions?decision(logits):J{};auto at=mtp.position();uint32_t limit=std::min<uint32_t>(draft_tokens+1,count-generated.size());std::vector<uint32_t>proposed{next_token};std::vector<float>dh=hidden;
  auto phase_start=std::chrono::steady_clock::now();
  mtp.save_draft();mtp.save_target(mode=="reject"||getenv("MILLIE_VULKAN_MTP_COPY_TARGET"));
  J margins=J::array();
  for(uint32_t i=1;i<limit;i++){uint32_t selected=0;float margin=0;auto next=mtp.step(proposed.back(),dh,at+i-2,&dh,true,compact?&selected:nullptr,compact?&margin:nullptr);
   if(!compact){auto top=decision(next);margin=top[1].get<float>()-top[3].get<float>();selected=top[0].get<uint32_t>();}
   margins.push_back(margin);if(minimum_margin>0&&margin<minimum_margin)break;proposed.push_back(selected);
  }
  limit=proposed.size();
  draft_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-phase_start).count();
  if(mode=="reject"&&limit>1){auto expected=model.step(proposed[0]);mtp.restore_target();proposed[1]=(greedy(expected)+1)%248077;}
  std::vector<float>verify_hidden,verify_logits;std::vector<uint32_t>verify_choices;
  phase_start=std::chrono::steady_clock::now();
  if(limit==1&&minimum_margin>0){uint32_t choice=0;auto next=model.step(proposed[0],&verify_hidden,compact?&choice:nullptr);if(compact)verify_choices.push_back(choice);else verify_logits=std::move(next);}
  else verifier.run(proposed,false,&verify_hidden,compact?nullptr:&verify_logits,&mtp.verification_buffers(),compact?&verify_choices:nullptr);
  verify_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-phase_start).count();phase_start=std::chrono::steady_clock::now();
  uint32_t accepted=1;for(;accepted<limit;accepted++){if(compact){if(verify_choices[accepted-1]!=proposed[accepted])break;}else{std::vector<float>v(verify_logits.begin()+size_t(accepted-1)*248077,verify_logits.begin()+size_t(accepted)*248077);if(greedy(v)!=proposed[accepted])break;}}
  for(uint32_t i=0;i<accepted;i++)if(is_stop(proposed[i])){accepted=i;stopped=true;break;}
  if(mode=="reject"&&limit>1&&accepted!=1)throw std::runtime_error("Forced rejection was accepted");
  if(log_decisions){decisions.push_back(first_decision);for(uint32_t i=1;i<accepted;i++){std::vector<float>v(verify_logits.begin()+size_t(i-1)*248077,verify_logits.begin()+size_t(i)*248077);decisions.push_back(decision(v));}}
  if(accepted<limit)mtp.accept_verified(proposed,accepted);
  if(compact)next_token=verify_choices[accepted-1];else{logits.assign(verify_logits.begin()+size_t(accepted-1)*248077,verify_logits.begin()+size_t(accepted)*248077);next_token=greedy(logits);}
  mtp.restore_draft();
  restore_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-phase_start).count();phase_start=std::chrono::steady_clock::now();
  if(getenv("MILLIE_VULKAN_MTP_BATCH_REFRESH")){
   std::vector<float>refresh_hidden=hidden;refresh_hidden.insert(refresh_hidden.end(),verify_hidden.begin(),verify_hidden.begin()+size_t(accepted-1)*10240);
   mtp.prefill({proposed.begin(),proposed.begin()+accepted},refresh_hidden,at-1,&verifier);
  }else for(uint32_t i=0;i<accepted;i++)mtp.step(proposed[i],i==0?hidden:hidden_at(verify_hidden,i-1),at+i-1,nullptr,false);
  for(uint32_t i=0;i<accepted;i++)generated.push_back(proposed[i]);
  refresh_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-phase_start).count();
  hidden=hidden_at(verify_hidden,accepted-1);rounds.push_back(J{{"proposed",limit-1},{"accepted",accepted-1},{"draft_margins",margins}});if(stopped)break;
 }
 return J{{"target_prefill_seconds",target_prefill},{"head_prefill_seconds",head_prefill},{"decisions",decisions},{"stopped",stopped},{"generated",generated},{"rounds",rounds},{"draft_seconds",draft_seconds},{"verify_seconds",verify_seconds},{"refresh_seconds",refresh_seconds},{"restore_seconds",restore_seconds},{"seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()},{"memory",model.memory_stats()}};
}
int main(int argc,char**argv){try{
 if(argc!=10&&argc!=11)throw std::runtime_error("Usage: test-mtp-model DEVICE MODEL ASSETS SHADERS CONTEXT TOKENS_JSON GENERATE HEAD MODE [RELEASE_SAMPLING_POLICY]");
 J policy;
 if(argc==11){
  std::ifstream file(argv[10]),assets(std::string(argv[3])+"/manifest.json");
  policy=J::parse(file);
  if(policy.at("model_sha256")!=J::parse(assets).at("model_sha256"))
   throw std::runtime_error("Release sampling policy and model manifest differ");
 }
 uint32_t context=std::stoul(argv[5]),count=std::stoul(argv[7]);
 Model model(std::stoul(argv[1]),argv[2],argv[3],argv[4],context);model.profile(false);
 std::ifstream f(argv[6]);auto input=J::parse(f);auto cases=input.is_array()?J::array({J{{"tokens",input},{"name","default"}}}):input.at("cases");
 bool diagnostic_checkpoints=false;
 uint32_t max_drafts=0;
 for(const auto& test:cases)for(auto& mode:test.value("modes",std::vector<std::string>{argv[9]})){
  if(mode=="sample-mtp")max_drafts=std::max(max_drafts,test.value("draft_tokens",4u));
  else if(mode!="sample-serial")diagnostic_checkpoints=true;
 }
 if(max_drafts>4)throw std::runtime_error("MTP draft count must be 0..4");
 MTP mtp(model,argv[8],argv[4],diagnostic_checkpoints?5:max_drafts+1,diagnostic_checkpoints);
 for(auto&test:cases){auto tokens=test.at("tokens").get<std::vector<uint32_t>>();auto case_count=test.value("generate",count);if(tokens.empty()||tokens.size()+case_count+5>context||std::any_of(tokens.begin(),tokens.end(),[](auto t){return t>=248077;}))throw std::runtime_error("Invalid test input");
  std::vector<std::string>modes=std::string(argv[9])=="suite"?std::vector<std::string>{"rollback","ordinary","teacher","batch","reject"}:std::vector<std::string>{argv[9]};
  if(test.contains("modes"))modes=test.at("modes").get<std::vector<std::string>>();
  for(auto&mode:modes){
   if(test.contains("trace_path")){setenv("MILLIE_VULKAN_TRACE",test.at("trace_path").get<std::string>().c_str(),1);setenv("MILLIE_VULKAN_TRACE_POSITION",std::to_string(tokens.size()).c_str(),1);}else{unsetenv("MILLIE_VULKAN_TRACE");unsetenv("MILLIE_VULKAN_TRACE_POSITION");}
   if(test.contains("minimum_margin"))setenv("MILLIE_VULKAN_MTP_MIN_MARGIN",std::to_string(test.at("minimum_margin").get<float>()).c_str(),1);else unsetenv("MILLIE_VULKAN_MTP_MIN_MARGIN");
   if(test.contains("prefill_chunk"))setenv("MILLIE_VULKAN_MTP_TEST_PREFILL_CHUNK",std::to_string(test.at("prefill_chunk").get<uint32_t>()).c_str(),1);else unsetenv("MILLIE_VULKAN_MTP_TEST_PREFILL_CHUNK");
   for(auto option:{"MILLIE_VULKAN_MTP_EXACT_PROJECTIONS","MILLIE_VULKAN_MTP_MATRIX","MILLIE_VULKAN_MTP_EXACT_HC","MILLIE_VULKAN_MTP_DISABLE_EXACT_HC","MILLIE_VULKAN_MTP_PADDED","MILLIE_VULKAN_MTP_CPU_SELECTION","MILLIE_VULKAN_MTP_MATRIX_SMALL","MILLIE_VULKAN_MTP_MATRIX_G16","MILLIE_VULKAN_MTP_COPY_TARGET","MILLIE_VULKAN_MTP_BATCH_REFRESH"})if(test.contains(option)){if(test.at(option).get<bool>())setenv(option,"1",1);else unsetenv(option);}
   auto result=run(model,mtp,tokens,case_count,mode,test.value("draft_tokens",4u),test.value("stop_tokens",std::vector<uint32_t>{}),policy,test.value("sampling_seed",policy.is_object()?policy.value("default_seed",42u):42u));if(result.contains("generated")&&mtp.position()!=tokens.size()+result.at("generated").size())throw std::runtime_error("Generated tokens and target position disagree");result["position"]=mtp.position();result["mode"]=mode;result["name"]=test.value("name","default");std::cout<<result<<std::endl;}
 }
 return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}

