#include "PromptPrefill.hpp"
#include "../apple/ios/FixedKVProfile.hpp"
#include "../ReleaseSampler.hpp"
#include <optional>
#include <chrono>
static void set_flag(const char *name, bool enabled) {
#ifdef _WIN32
    if (_putenv_s(name, enabled ? "1" : "") != 0)
#else
    if ((enabled ? setenv(name, "1", 1) : unsetenv(name)) != 0)
#endif
        throw std::runtime_error(std::string("Cannot update ") + name);
}
static std::optional<FixedKVProfile> attention_profile(const nlohmann::json& request) {
 const auto mode=request.value("attention",std::string("native"));
 if(mode=="native") {
  if(request.contains("resident_tokens")||request.contains("bias_std"))throw std::invalid_argument("A residency profile requires streamed attention");
  return {};
 }
 if(mode!="streamed")throw std::invalid_argument("Attention must be native or streamed");
 FixedKVProfile profile{request.value("resident_tokens",4096),request.value("bias_std",2.0)};
 profile.validate();return profile;
}
int main(int argc,char**argv){try{
 if(argc<8||argc>10)throw std::runtime_error("Usage: run-model DEVICE MODEL ASSETS SHADERS CONTEXT TOKENS_JSON GENERATE [SAMPLING_POLICY [MTP_ASSETS]]");
 using Clock=std::chrono::steady_clock;using J=millie_vk::J;
 J policy;
 if(argc>=9){
  std::ifstream policy_file(argv[8]),manifest_file(std::string(argv[3])+"/manifest.json");
  policy=J::parse(policy_file);
  if(policy.at("model_sha256")!=J::parse(manifest_file).at("model_sha256"))
   throw std::runtime_error("Release sampling policy and model manifest differ");
 }
 const bool sampled=!policy.is_null();
 std::ifstream file(argv[6]);
 J input=J::parse(file);
 const bool multiple=input.is_object() && input.contains("cases");
 J cases;
 if(multiple){
  cases=input.at("cases");
 }else{
  J request;
  if(input.is_array()){
   request={{"tokens",std::move(input)}};
  }else{
   request=std::move(input);
   request["tokens"]=request.at("prompt_ids");
   request.erase("prompt_ids");
  }
  cases=J::array({std::move(request)});
 }
 J results=J::array();

 auto start=Clock::now();millie_vk::Model model(std::stoul(argv[1]),argv[2],argv[3],argv[4],std::stoul(argv[5]));
 model.use_release_logits(sampled);
 std::unique_ptr<millie_vk::MTP> mtp;
 if(argc==10){
  uint32_t max_drafts=0;
  for(const auto& test:cases)max_drafts=std::max(max_drafts,test.value("draft_tokens",2u));
  if(max_drafts>4)throw std::runtime_error("MTP draft count must be 0..4");
  mtp=std::make_unique<millie_vk::MTP>(model,argv[9],argv[4],max_drafts+1,false);
 }
 double load_seconds=std::chrono::duration<double>(Clock::now()-start).count();std::cerr<<"Loaded in "<<load_seconds<<"s\n";

 uint32_t largest_bank=0;
 for(const auto& test:cases)if(auto profile=attention_profile(test))
  largest_bank=std::max(largest_bank,uint32_t(profile->blocks()));
 if(largest_bank)model.configure_rba(largest_bank,0,true,0);
 bool original_attention_disabled=getenv("MILLIE_VULKAN_DISABLE_ATTENTION_HALF_CACHE")!=nullptr;
 bool original_tensor_disabled=getenv("MILLIE_VULKAN_DISABLE_EXPERT_TENSOR")!=nullptr;
 for(auto&test:cases){bool attention_disabled=test.value("disable_attention_half_cache",original_attention_disabled);set_flag("MILLIE_VULKAN_DISABLE_ATTENTION_HALF_CACHE",attention_disabled);bool tensor_disabled=test.value("disable_expert_tensor",original_tensor_disabled);set_flag("MILLIE_VULKAN_DISABLE_EXPERT_TENSOR",tensor_disabled);model.profile(test.value("profile",getenv("MILLIE_VULKAN_PROFILE")!=nullptr));auto tokens=test.at("tokens").get<std::vector<uint32_t>>();int generate=test.value("generate",std::stoi(argv[7]));if(tokens.empty()||generate<0||tokens.size()+generate>std::stoul(argv[5]))throw std::runtime_error("Invalid prompt/output length");for(auto token:tokens)if(token>=248077)throw std::runtime_error("Token outside model vocabulary");model.configure_rba(0,0,false,0);model.reset();model.storage_case(test.value("disk_cache_cold",false));
  std::optional<ReleaseSamplerCore<J>> sampler;
  uint32_t sampling_seed=0;
  if(sampled){
   sampling_seed=test.value("sampling_seed",policy.at("default_seed").get<uint32_t>());
   sampler.emplace(policy,sampling_seed);
  }
  auto prefill_start=Clock::now();
  double prefill_setup_seconds=0,head_prefill_seconds=0;
  std::vector<float> logits,last_hidden;
  J times=J::array();
  uint32_t batch=test.value("prefill_batch",getenv("MILLIE_VULKAN_PREFILL_BATCH")?
   uint32_t(std::stoul(getenv("MILLIE_VULKAN_PREFILL_BATCH"))):1u);
  if(batch==0||batch>8192)throw std::runtime_error("Prefill batch must be 1..8192");
  if(batch==1&&!mtp){
   for(auto token:tokens){
    auto t=Clock::now();logits=model.step(token);
    times.push_back(std::chrono::duration<double>(Clock::now()-t).count());
   }
  }else{
   auto setup_start=Clock::now();
   millie_vk::Batch prefill(model,std::min<size_t>(batch,tokens.size()));
   prefill_setup_seconds=std::chrono::duration<double>(Clock::now()-setup_start).count();
   for(size_t first=0;first<tokens.size();first+=batch){
    const auto end=std::min(tokens.size(),first+batch);
    auto t=Clock::now();
    std::vector<uint32_t> chunk(tokens.begin()+first,tokens.begin()+end);
    const double previous_head_seconds=head_prefill_seconds;
    logits=millie_vk::prefill_chunk(prefill,mtp.get(),chunk,first,end==tokens.size(),
                                   last_hidden,head_prefill_seconds);
    double seconds=std::chrono::duration<double>(Clock::now()-t).count()-(head_prefill_seconds-previous_head_seconds);
    if(tokens.size()>2048&&end%1024==0)std::cerr<<"Prefill "<<end<<"/"<<tokens.size()<<"\n";
    for(size_t j=first;j<end;j++)times.push_back(seconds/(end-first));
   }
  }
  double first_logits_seconds=std::chrono::duration<double>(Clock::now()-prefill_start).count();auto prefill_memory=model.memory_stats();
  if(auto profile=attention_profile(test))
   model.configure_rba(profile->blocks(),float(profile->bias),true,tokens.size());
  if(mtp)model.start_decode_pool(test.value("draft_tokens",2u));
  std::unique_ptr<millie_vk::MTPSequence> sequence;
  if(mtp){
   sequence=std::make_unique<millie_vk::MTPSequence>(model,*mtp,test.value("draft_tokens",2u),test.value("minimum_margin",1.f));
   sequence->reset(last_hidden);
  }
  J generated=J::array();
  bool stopped=false;
  auto decode_start=Clock::now();
  for(int i=0;i<generate;i++){
   auto t=Clock::now();
   uint32_t token;
   if(sampled){
    token=sampler->draw(logits.data(),logits.size());
    if(token==248044||token==248046){stopped=true;break;}
    if(token>=248077)throw std::runtime_error("Release sampler drew a token outside the tokenizer vocabulary");
   }else{
    if(!std::all_of(logits.begin(),logits.end(),[](float x){return std::isfinite(x);}))throw std::runtime_error("Nonfinite model logits");
    token=std::max_element(logits.begin(),logits.end())-logits.begin();
    t=Clock::now();
   }
   generated.push_back(token);
   logits=sequence?sequence->step(token):model.step(token);
   times.push_back(std::chrono::duration<double>(Clock::now()-t).count());
  }
  if(sequence)sequence->flush();
  const auto decode_seconds=std::chrono::duration<double>(Clock::now()-decode_start).count();
  std::vector<uint32_t> order(logits.size());std::iota(order.begin(),order.end(),0);std::partial_sort(order.begin(),order.begin()+20,order.end(),[&](auto a,auto b){return logits[a]>logits[b];});J top=J::array();for(int i=0;i<20;i++)top.push_back({order[i],logits[order[i]]});J result={{"name",test.value("name","default")},{"load_seconds",load_seconds},{"first_logits_seconds",first_logits_seconds},{"prefill_setup_seconds",prefill_setup_seconds},{"prompt_tokens",tokens.size()},{"prefill_batch",batch},{"expert_tensor_disabled",tensor_disabled},{"attention_half_cache_disabled",attention_disabled},{"prefill_timing",batch==1?"per-token":"amortized-by-chunk"},{"generated",generated},{"step_seconds",times},{"top_logits",top}};if(sampled){
   result["sampling_seed"]=sampling_seed;result["stopped"]=stopped;
   result["decode_seconds"]=decode_seconds;result["head_prefill_seconds"]=head_prefill_seconds;
   if(sequence)result["mtp_metrics"]=sequence->metrics();
  }
  result["prefill_memory"]=prefill_memory;result["disk_cache_cold"]=test.value("disk_cache_cold",false);result["memory"]=model.memory_stats();sequence.reset();model.finish_decode_pool();results.push_back(result);std::cerr<<"Completed "<<result["name"]<<"\n";std::cout<<(multiple?J{{"case",result}}:result).dump()<<std::endl;if(test.value("profile_after",false)){if(tokens.size()+generate+1>std::stoul(argv[5]))throw std::runtime_error("No context space for diagnostic step");std::cerr<<"Diagnostic decode after "<<result["name"]<<"\n";model.profile(true);model.step(order[0]);model.profile(false);}
 }
 return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
