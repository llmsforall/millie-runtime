#include "engine/NativeModel.hpp"
#include "ios/engine/ModelIdentity.hpp"
#include "ExpertDecodeLanes.hpp"
#include "ExpertCoefficientLUT.hpp"
#include "ExpertDecodeMMA.hpp"
#include "CudaOrderGDN.hpp"
#include "ChunkGDNPrefill.hpp"
#include "NativeMetalIOBinding.hpp"
#include "MacPrefillTensor.hpp"
#include "ReleaseSampling.hpp"
#include "SweepKL.hpp"
#include "SweepMemory.hpp"
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <filesystem>
#include <iostream>
using namespace nm;
using Clock=std::chrono::steady_clock;
static std::string hardwareModel() {
 char name[128] = {};
 size_t size = sizeof(name);
 if (sysctlbyname("hw.model", name, &size, nullptr, 0) != 0) return "Apple Silicon";
 return name;
}
static double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
static uint64_t footprint(){task_vm_info_data_t v{};mach_msg_type_number_t n=TASK_VM_INFO_COUNT;task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&v,&n);return v.phys_footprint;}
int main(int argc,char**argv){try{
 if(argc<6)throw std::runtime_error("bench MODEL ASSETS FIXTURE OUTPUT STEM_STEPS [CHUNK=64] [HOT=32] [BIAS=1.5] [sampled|forced] [POLICY] [SEED]");
 std::string assets=argv[2],output=argv[4];int steps=atoi(argv[5]),chunk=argc>6?atoi(argv[6]):64,hot=argc>7?atoi(argv[7]):32;float bias=argc>8?atof(argv[8]):1.5f;std::string mode=argc>9?argv[9]:"sampled";if(mode!="sampled"&&mode!="forced")throw std::runtime_error("Use release sampled generation or explicit forced-history replay");bool sampled=mode=="sampled";auto policyPath=argc>10?std::filesystem::path(argv[10]):std::filesystem::path(assets).parent_path()/"release-sampling-policy.json";auto policy=sampled?json(policyPath.string()):J::object();uint32_t seed=argc>11?uint32_t(std::stoul(argv[11])):42;std::optional<ReleaseSampler> sampler;if(sampled)sampler.emplace(policy,seed);
 if(steps<1||steps>4096||chunk<1||chunk>4096)throw std::runtime_error("Invalid benchmark dimensions");
 auto fixture=json(argv[3]);auto prompt=fixture.at("prompt_ids").get<std::vector<int>>();auto continuation=fixture.value("continuation_ids",std::vector<int>{});
 if(prompt.empty() || prompt.size()+steps>1000000 ||
    std::any_of(prompt.begin(),prompt.end(),[](int id){return id<0||id>=248077;}))
  throw std::runtime_error("Invalid prompt token IDs or context length");
 millie2::validateHeader(argv[1],json(assets+"/manifest.json"));
 if(!sampled&&int(continuation.size())<steps)throw std::runtime_error("Insufficient forced inputs");
 if(getenv("MAC_QOS_INITIATED"))pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
 mx::set_default_device(mx::Device::gpu);mx::set_cache_limit(64*1024*1024);
 uint64_t wiredBudget=0;if(const char*option=getenv("MAC_GPU_WIRED_LIMIT")){const auto&info=mx::device_info(mx::Device::gpu);wiredBudget=std::string(option)=="auto"?std::get<size_t>(info.at("max_recommended_working_set_size")):std::stoull(option);mx::set_wired_limit(wiredBudget);}

 auto hostBeforeLoad=sweepHostVM();FootprintSampler memorySampler;auto start=Clock::now();Model m(argv[1],assets,hot,bias,true,false,getenv("Q3_BUFFERED_WEIGHTS")!=nullptr);m.decodeReuseIDs=true;if(sampled&&m.w.manifest.at("model_sha256")!=policy.at("model_sha256"))throw std::runtime_error("Sampling policy/model identity mismatch");
 if(getenv("Q3_EXPERT_COEFFICIENT_LUT")&&!getenv("Q3_EXPERT_UP_LANES"))installExpertCoefficientLUT(m,assets,getenv("Q3_EXPERT_COEFFICIENT_LUT"));
 if(getenv("Q3_EXPERT_COEFFICIENT_LUT_PREFILL"))installExpertCoefficientLUTPrefill(m,assets,getenv("Q3_EXPERT_COEFFICIENT_LUT_PREFILL"));
 if(getenv("Q3_EXPERT_UP_LANES"))installQ3ExpertDecodeLanes(m,assets,atoi(getenv("Q3_EXPERT_UP_LANES")),atoi(getenv("Q3_EXPERT_DOWN_LANES")));
 J expertKernel={{"kind","vector"},{"up_lanes",getenv("Q3_EXPERT_UP_LANES")?atoi(getenv("Q3_EXPERT_UP_LANES")):32},{"down_lanes",getenv("Q3_EXPERT_DOWN_LANES")?atoi(getenv("Q3_EXPERT_DOWN_LANES")):32},{"packed_u16",getenv("Q3_EXPERT_U16_DECODE")!=nullptr},{"coefficient_lookup",getenv("Q3_EXPERT_COEFFICIENT_LUT")?getenv("Q3_EXPERT_COEFFICIENT_LUT"):"off"}};
 if(getenv("Q3_EXPERT_MMA_DECODE")){
  if(getenv("Q3_EXPERT_COEFFICIENT_LUT"))throw std::runtime_error("MMA and vector coefficient lookup are separate experiments");
  installExpertDecodeMMA(m,assets,atoi(getenv("Q3_EXPERT_MMA_DECODE")));
  expertKernel={{"kind","one_token_mma"},{"rows",atoi(getenv("Q3_EXPERT_MMA_DECODE"))},{"packed_u16",getenv("Q3_EXPERT_U16_DECODE")!=nullptr}};
 }
 if(getenv("Q3_CUDA_ORDER_GDN"))installCudaOrderGDN(m);
 if(getenv("Q3_CHUNK_GDN_PREFILL"))installChunkGDNPrefill(m,assets);
 if(getenv("MAC_Q3_PREFILL_TENSOR"))installMacQ3PrefillTensor(m,assets);
 if(getenv("Q3_GPU_PLE"))m.diagnosticGPUPLE=2;
 if(getenv("Q3_FP32_ATTN_GATE"))m.diagnosticFP32AttentionGate=true;
 double loadSeconds=elapsed(start);std::cerr<<"loaded "<<loadSeconds<<"s, "<<footprint()/1e9<<"GB\n";
 m.prefillProgress=[](int done,int total){std::cerr<<"prefill "<<done<<"/"<<total<<"\n";};
 auto hostBeforePrefill=sweepHostVM();auto memoryAfterLoad=sweepTaskJSON();memorySampler.phase=1;auto prefillStart=Clock::now();auto logits=getenv("MAC_LAYER_PREFILL")?m.prefillLayerMajor(prompt,chunk):m.prefill(prompt,chunk);mx::eval(logits);double prefillSeconds=elapsed(prefillStart);uint64_t peak=std::max(footprint(),memorySampler.peak.load()),prefillPeak=memorySampler.phasePeak[1].load();
 std::cerr<<"prefill "<<prefillSeconds<<"s "<<prompt.size()/prefillSeconds<<"tps\n";
 auto memoryAfterPrefill=sweepTaskJSON();auto hostAfterPrefill=sweepHostVM();
 auto nativeIO=getenv("Q3_NATIVE_METAL_IO")?Q3NativeMetalIO::install(m,argv[1]):std::shared_ptr<Q3NativeMetalIO::Slabs>{};
 std::ofstream capture;if(getenv("MAC_CAPTURE"))capture.open(output+".f32",std::ios::binary);
 J report={{"gpu_wired_limit_bytes",wiredBudget},{"model_sha256",m.w.manifest.at("model_sha256")},{"hardware",hardwareModel()},{"model_path",argv[1]},{"fixture",argv[3]},{"mode",sampled?"release-sampled":"fixed-history"},{"requested_decode_steps",steps},{"hot",hot},{"bias",bias},{"prefill_chunk",chunk},{"prompt_tokens",prompt.size()},{"load_seconds",loadSeconds},{"prefill_seconds",prefillSeconds},{"prefill_tps",prompt.size()/prefillSeconds},{"capture",capture.is_open()},{"timing_excludes_capture_write",true},{"timing_includes_argmax",false},{"timing_includes_sampling",sampled},{"timing_includes_disk_reads_and_GPU_sync",true},{"tokens",J::array()},{"step_seconds",J::array()},{"runtime_flags",J::object()}};
 const char* names[]={"MAC_GPU_WIRED_LIMIT","MAC_OVERLAP_MOE_WORK","MAC_OVERLAP_DOWN_READS","Q3_SPLIT_SLAB_READS","BENCH_TERN_UP_GROUP","BENCH_TERN_DOWN_GROUP","BENCH_PROFILE_DECODE","BENCH_ROUTE_POLL_US","MAC_PREFILL_DIRECT","MAC_LAYER_PREFILL","MAC_Q3_PREFILL_TENSOR","MAC_Q3_TENSOR_BK","MAC_Q3_TENSOR_BN","MAC_Q3_TENSOR_RM","SWE_PREFILL_PROFILE","SWE_PREFILL_DETAIL","LAYER_PROFILE","Q3_GPU_HC","Q3_GPU_PLE_COMPILED","Q3_GPU_FUSED_OPS","Q3_GPU_CONV_ROUNDED","Q3_GPU_RESIDUAL_FMA","Q3_GPU_ROPE","Q3_CHUNK_GDN_PREFILL","MAC_COMPILE_GPU_HC","MAC_ALIGNED_SLAB_READS","MAC_QOS_INITIATED","BENCH_WORKER_QOS","MAC_Q3_PREFILL_ROWS","SWE_EXPERT_TILE","Q3_NATIVE_METAL_IO","Q3_NATIVE_IO_LIMIT","Q3_NATIVE_IO_PRIORITY","BENCH_DIRECT_SLAB","BENCH_READERS","BENCH_COALESCE_EVAL","BENCH_TIGHT_ROUTER","BENCH_PARALLEL_PLE","BENCH_Q4_TUNING","BENCH_Q4_GROUP","BENCH_ALIGNED_READS","Q3_EXPERT_U16_DECODE","Q3_EXPERT_U16_PREFILL","Q3_EXPERT_COEFFICIENT_LUT","Q3_EXPERT_COEFFICIENT_LUT_PREFILL","Q3_EXPERT_UP_LANES","Q3_EXPERT_DOWN_LANES","Q3_EXPERT_MMA_DECODE","Q3_BUFFERED_WEIGHTS","SWE_MOE_BN","SWE_MOE_RM","SWE_PREFILL_TENSOR","SWE_PREFILL_EXACT","MLX_MAX_OPS_PER_BUFFER","MLX_MAX_MB_PER_BUFFER"};for(auto n:names)if(getenv(n))report["runtime_flags"][n]=getenv(n);
 if(capture.is_open()){auto a=mx::contiguous(fp(logits));mx::eval(a);capture.write((char*)a.data<float>(),a.nbytes());}
 report["expert_decode_implementation"]=expertKernel;report["thermal_state_before_decode"]=int([[NSProcessInfo processInfo] thermalState]);
 if(sampled){report["max_output_tokens"]=steps;report["sampling_policy"]=policy;report["sampling_seed"]=seed;report["finish_reason"]="length";}
 std::optional<SweepKL> teacherKL;if(getenv("MAC_TEACHER_LOGITS")){if(sampled)throw std::runtime_error("Teacher KL requires exact fixed-history replay");teacherKL.emplace(getenv("MAC_TEACHER_LOGITS"));}
 double teacherKLSeconds=0;memorySampler.phase=2;auto hostBeforeDecode=sweepHostVM();uint64_t reads=m.w.bytes.load();double decodeSeconds=0,terminalSamplingSeconds=0,samplingSeconds=0;int completed=0;
 auto decodeWallStart=Clock::now();
 for(int j=0;j<steps;j++){
  if(teacherKL){auto begin=Clock::now();teacherKL->add(logits,continuation[j]);teacherKLSeconds+=elapsed(begin);}
  auto tick=Clock::now();int token=sampled?sampler->next(logits):continuation[j];if(sampled)samplingSeconds+=elapsed(tick);
  if(sampled&&(token==248044||token==248046)){terminalSamplingSeconds=elapsed(tick);decodeSeconds+=terminalSamplingSeconds;report["finish_reason"]="stop";report["terminal_token_id"]=token;break;}
  report["tokens"].push_back(token);
  logits=m.step(token);mx::eval(logits);double seconds=elapsed(tick);decodeSeconds+=seconds;completed++;report["step_seconds"].push_back(seconds);peak=std::max(peak,footprint());
  if(capture.is_open()&&j+1<steps){auto a=mx::contiguous(fp(logits));mx::eval(a);capture.write((char*)a.data<float>(),a.nbytes());}
  if((j+1)%16==0)std::cerr<<"decode "<<j+1<<"/"<<steps<<" "<<(j+1)/decodeSeconds<<"tps\n";
 }
 double decodeLoopWallSeconds=elapsed(decodeWallStart);report["decode_loop_wall_seconds"]=decodeLoopWallSeconds;report["decode_loop_wall_tps"]=completed/decodeLoopWallSeconds;
 report["host_vm_before_load"]=hostBeforeLoad;report["host_vm_before_prefill"]=hostBeforePrefill;report["host_vm_after_prefill"]=hostAfterPrefill;report["host_vm_before_decode"]=hostBeforeDecode;report["host_vm_after_decode"]=sweepHostVM();report["memory_after_load"]=memoryAfterLoad;report["memory_after_prefill"]=memoryAfterPrefill;report["memory_after_decode"]=sweepTaskJSON();report["memory_sampling"]=memorySampler.result();report["mlx_active_bytes_after_decode"]=mx::get_active_memory();report["mlx_cache_bytes_after_decode"]=mx::get_cache_memory();report["logical_resident_expert_bytes"]=uint64_t(48)*hot*(m.expertUpBytes+m.expertDownBytes);if(teacherKL){report["teacher_kl"]=teacherKL->result();report["teacher_kl_seconds_excluded_from_model_timing"]=teacherKLSeconds;report["not_a_speed_measurement"]=true;}
 report["thermal_state_after_decode"]=int([[NSProcessInfo processInfo] thermalState]);report["completed_decode_tokens"]=completed;report["decode_seconds"]=decodeSeconds;report["decode_tps"]=completed/decodeSeconds;
 report["sampling_seconds"]=samplingSeconds;report["terminal_sampling_seconds"]=terminalSamplingSeconds;double warmSeconds=terminalSamplingSeconds;auto times=report["step_seconds"].get<std::vector<double>>();int warm=std::min(8,completed);for(int j=warm;j<completed;j++)warmSeconds+=times[j];if(completed>warm)report["warm_decode_tps"]=(completed-warm)/warmSeconds;
 report["peak_sampled_footprint_bytes"]=std::max(peak,memorySampler.peak.load());report["prefill_peak_sampled_footprint_bytes"]=prefillPeak;report["footprint_sample_interval_ms"]=10;report["decode_weight_read_bytes"]=m.w.bytes.load()-reads;report["MLX_peak_allocated_bytes"]=mx::get_peak_memory();report["final_position"]=m.pos;
 if(getenv("MAC_STATE_HASH")){
  J hashes=J::object();for(int i=0;i<48;i++)for(auto&[key,value]:m.states[i]){auto v=mx::contiguous(value);mx::eval(v);uint64_t hash=14695981039346656037ULL;auto p=(const uint8_t*)v.data<void>();for(size_t j=0;j<v.nbytes();j++){hash^=p[j];hash*=1099511628211ULL;}hashes[std::to_string(i)+"_"+key]=hash;}report["state_hashes"]=hashes;J queues=J::array();for(auto&c:m.caches)queues.push_back(c.queue);report["cache_queues"]=queues;
 }
 if(m.profileDecode)report["step_profiles"]=m.stepProfile;
 report["aligned_slab_extra_bytes"]=m.w.alignedSlabExtraBytes.load();report["native_metal_io"]=Q3NativeMetalIO::stats(nativeIO);report["complete"]=true;std::ofstream(output+".json")<<report.dump(2)<<"\n";std::cout<<report.dump()<<"\n";
 return 0;
}catch(const std::exception&e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}}
