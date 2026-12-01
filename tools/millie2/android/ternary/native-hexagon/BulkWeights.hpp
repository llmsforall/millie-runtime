#pragma once
#include "../native-opencl/src/DiskWeights.hpp"
namespace millie_htp {
// Streaming expert reads use four persistent, aligned staging buffers. Cold
// experts have no reuse within a layer, so avoid constructing a page cache for
// them. Copies into FastRPC mappings remain necessary: O_DIRECT rejects those
// mappings as read destinations on this phone.
class BulkWeights {
 static constexpr size_t block=8*1024*1024;
 struct Slot {void*buffer=nullptr;std::unique_ptr<millie_vk::PrefetchWorker>worker;Slot(){if(posix_memalign(&buffer,4096,block))throw std::runtime_error("Bulk staging allocation failed");try{worker=std::make_unique<millie_vk::PrefetchWorker>();}catch(...){free(buffer);throw;}}~Slot(){worker.reset();free(buffer);}};
 std::mutex stats_mutex;
 int fd=-1;uint64_t length=0;std::vector<std::unique_ptr<Slot>>slots;
public:
 uint64_t read_bytes=0;double read_seconds=0;
 explicit BulkWeights(const std::string&path){unsigned workers=getenv("MILLIE_EXPERT_READ_WORKERS")?std::stoul(getenv("MILLIE_EXPERT_READ_WORKERS")):4;if(workers<1||workers>8)throw std::runtime_error("Expert read workers must be 1..8");for(unsigned i=0;i<workers;i++)slots.push_back(std::make_unique<Slot>());fd=open(path.c_str(),O_RDONLY|O_CLOEXEC|(getenv("MILLIE_HEXAGON_BUFFERED_EXPERT_READ")?0:O_DIRECT));if(fd<0)throw std::runtime_error("Bulk expert file open failed");struct stat st{};if(fstat(fd,&st)||st.st_size<=0){close(fd);fd=-1;throw std::runtime_error("Bulk file must have a positive length");}length=st.st_size;}
 ~BulkWeights(){for(auto&s:slots)s->worker.reset();if(fd>=0)close(fd);}
 void reset_stats(){std::lock_guard<std::mutex> lock(stats_mutex);read_bytes=0;read_seconds=0;}
 void read_many(std::vector<millie_vk::DiskWeights::Range>ranges){
  if(ranges.empty())return;std::sort(ranges.begin(),ranges.end(),[](auto&a,auto&b){return a.offset<b.offset;});
  struct Piece{void*destination;size_t offset,bytes;};struct Job{uint64_t offset;size_t bytes;std::vector<Piece>pieces;};std::vector<std::pair<uint64_t,uint64_t>>spans;
  for(auto&r:ranges){if(r.offset>length||r.bytes>length-r.offset)throw std::runtime_error("Bulk read outside file");if(!r.bytes)continue;uint64_t first=r.offset/4096*4096,last=(r.offset+r.bytes+4095)/4096*4096;if(!spans.empty()&&first<=spans.back().second)spans.back().second=std::max(spans.back().second,last);else spans.emplace_back(first,last);}
  std::vector<Job>jobs;size_t cursor=0;
  for(auto span:spans)for(uint64_t first=span.first;first<span.second;first+=block){uint64_t last=std::min<uint64_t>(span.second,first+block);Job job{first,size_t(last-first),{}};while(cursor<ranges.size()&&ranges[cursor].offset+ranges[cursor].bytes<=first)cursor++;for(size_t i=cursor;i<ranges.size()&&ranges[i].offset<last;i++){auto&r=ranges[i];uint64_t begin=std::max(first,r.offset),end=std::min(last,r.offset+r.bytes);if(end>begin)job.pieces.push_back({(uint8_t*)r.destination+begin-r.offset,size_t(begin-first),size_t(end-begin)});}jobs.push_back(std::move(job));}
  uint64_t local_bytes=0;auto started=std::chrono::steady_clock::now();std::vector<std::future<void>>pending;pending.reserve(jobs.size());std::exception_ptr failure;
  try{for(size_t i=0;i<jobs.size();i++){auto*slot=slots[i%slots.size()].get();local_bytes+=jobs[i].bytes;pending.push_back(slot->worker->submit([this,slot,job=std::move(jobs[i])]{size_t done=0;size_t expected=std::min<uint64_t>(job.bytes,length-job.offset);while(done<expected){auto count=pread(fd,(uint8_t*)slot->buffer+done,job.bytes-done,job.offset+done);if(count<0&&errno==EINTR)continue;if(count<=0)throw std::runtime_error(std::string("Bulk expert read failed: ")+strerror(errno));done+=count;}for(auto&p:job.pieces)memcpy(p.destination,(uint8_t*)slot->buffer+p.offset,p.bytes);}));}}catch(...){failure=std::current_exception();}
  for(auto&task:pending)try{task.get();}catch(...){if(!failure)failure=std::current_exception();}{std::lock_guard<std::mutex> lock(stats_mutex);read_bytes+=local_bytes;read_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();}if(failure)std::rethrow_exception(failure);
 }
};
}
