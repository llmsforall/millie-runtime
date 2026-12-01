#pragma once
#include "engine/NativeModel.hpp"
#include <mach/mach.h>
#include <sys/sysctl.h>
inline task_vm_info_data_t sweepTask(){task_vm_info_data_t v{};mach_msg_type_number_t n=TASK_VM_INFO_COUNT;if(task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&v,&n)!=KERN_SUCCESS)throw std::runtime_error("task_vm_info failed");return v;}
inline nm::J sweepTaskJSON(){auto v=sweepTask();return {{"physical_footprint_bytes",v.phys_footprint},{"resident_bytes",v.resident_size},{"internal_bytes",v.internal},{"external_bytes",v.external},{"compressed_bytes",v.compressed},{"virtual_bytes",v.virtual_size},{"kernel_ledger_high_water_footprint_bytes",v.ledger_phys_footprint_peak}};}
inline nm::J sweepHostVM(){vm_statistics64_data_t v{};mach_msg_type_number_t n=HOST_VM_INFO64_COUNT;if(host_statistics64(mach_host_self(),HOST_VM_INFO64,(host_info64_t)&v,&n)!=KERN_SUCCESS)throw std::runtime_error("host_statistics64 failed");xsw_usage swap{};size_t bytes=sizeof(swap);bool ok=sysctlbyname("vm.swapusage",&swap,&bytes,nullptr,0)==0;uint64_t page=uint64_t(getpagesize());return {{"page_size",page},{"free_bytes",uint64_t(v.free_count)*page},{"wired_bytes",uint64_t(v.wire_count)*page},{"compressor_physical_bytes",uint64_t(v.compressor_page_count)*page},{"uncompressed_pages_in_compressor_bytes",uint64_t(v.total_uncompressed_pages_in_compressor)*page},{"pageins",v.pageins},{"pageouts",v.pageouts},{"swapins",v.swapins},{"swapouts",v.swapouts},{"swap_usage_valid",ok},{"swap_used_bytes",ok?uint64_t(swap.xsu_used):0}};}
struct FootprintSampler{
 std::atomic<bool>stop{false};std::atomic<int>phase{0};std::atomic<uint64_t>peak{0},compressedPeak{0},residentPeak{0};std::array<std::atomic<uint64_t>,3>phasePeak{},phaseCompressed{};std::thread thread;
 static void raise(std::atomic<uint64_t>&counter,uint64_t value){auto old=counter.load();while(old<value&&!counter.compare_exchange_weak(old,value)){}}
 void sample(){auto v=sweepTask();int p=phase.load();raise(peak,v.phys_footprint);raise(compressedPeak,v.compressed);raise(residentPeak,v.resident_size);raise(phasePeak[p],v.phys_footprint);raise(phaseCompressed[p],v.compressed);}
 FootprintSampler(){sample();thread=std::thread([this]{while(!stop.load()){sample();std::this_thread::sleep_for(std::chrono::milliseconds(10));}});}
 ~FootprintSampler(){stop=true;if(thread.joinable())thread.join();}
 nm::J result(){sample();return {{"sample_interval_ms",10},{"overall_peak_footprint_bytes",peak.load()},{"overall_peak_resident_bytes",residentPeak.load()},{"overall_peak_compressed_bytes",compressedPeak.load()},{"load_peak_footprint_bytes",phasePeak[0].load()},{"prefill_peak_footprint_bytes",phasePeak[1].load()},{"decode_peak_footprint_bytes",phasePeak[2].load()},{"decode_peak_compressed_bytes",phaseCompressed[2].load()}};}
};
