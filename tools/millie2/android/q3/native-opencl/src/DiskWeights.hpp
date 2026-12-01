#pragma once
#include "PrefetchWorker.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <sched.h>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sys/uio.h>
namespace millie_vk {
// Bounded, shared cache for packed GGUF ranges. Direct I/O keeps the OS page
// cache outside the storage path. Reads run on persistent workers while the
// caller's prefetch coordinator overlaps them with GPU computation.
class DiskWeights {
 const bool trace_cpu=getenv("MILLIE_OPENCL_DISK_CPU_PROFILE")!=nullptr;
 std::array<std::atomic<uint64_t>,8> cpu_read_jobs{},cpu_read_ns{};
 void trace_read(int core,std::chrono::steady_clock::time_point started){if(core<0||core>=8)return;cpu_read_jobs[core].fetch_add(1,std::memory_order_relaxed);cpu_read_ns[core].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count(),std::memory_order_relaxed);}
 const size_t page_bytes;
 size_t batch_pages=128;
 struct Page {void*data;explicit Page(void*p):data(p){}Page(const Page&)=delete;};
 struct Entry {std::unique_ptr<Page> page;std::list<uint64_t>::iterator age;};
 int fd=-1;uint64_t file_bytes=0;size_t capacity;void*arena=MAP_FAILED;size_t next_page=0;std::vector<void*>free_pages;std::mutex mutex;
 std::list<uint64_t> ages;std::unordered_map<uint64_t,Entry> pages;
 std::array<std::unique_ptr<PrefetchWorker>,4> readers;
 uint64_t hits=0,misses=0,read_bytes=0,peak=0;double read_seconds=0;
 void read_page(uint64_t index,Page&out){
  int core=-1;std::chrono::steady_clock::time_point started{};if(trace_cpu){core=sched_getcpu();started=std::chrono::steady_clock::now();}
  uint64_t offset=index*page_bytes;ssize_t got;
  do{got=pread(fd,out.data,page_bytes,offset);}while(got<0&&errno==EINTR);
  if(got<0)throw std::runtime_error("Direct model read failed: "+std::string(strerror(errno)));
  if(uint64_t(got)<std::min<uint64_t>(page_bytes,file_bytes-offset))throw std::runtime_error("Short model read (file changed or truncated)");
  if(trace_cpu)trace_read(core,started);
 }
 void read_pages(const std::vector<std::pair<uint64_t,Page*>>&group){
  int core=-1;std::chrono::steady_clock::time_point started{};if(trace_cpu){core=sched_getcpu();started=std::chrono::steady_clock::now();}
  std::vector<iovec>iov;for(auto [index,page]:group)iov.push_back({page->data,page_bytes});uint64_t offset=group.front().first*page_bytes;ssize_t got;
  do{got=preadv(fd,iov.data(),int(iov.size()),offset);}while(got<0&&errno==EINTR);
  if(got<0)throw std::runtime_error("Direct model vector read failed: "+std::string(strerror(errno)));
  if(uint64_t(got)<std::min<uint64_t>(page_bytes*group.size(),file_bytes-offset))throw std::runtime_error("Short model vector read");
  if(trace_cpu)trace_read(core,started);
 }
public:
 struct Range {uint64_t offset;void*destination;size_t bytes;};
 struct Stats {uint64_t resident,peak,capacity,hits,misses,read_bytes;double read_seconds;};
 DiskWeights(const std::string&path,uint64_t bytes,size_t block=256*1024):page_bytes(block),capacity(block?bytes/block:0){
  if(block<4096||block>4*1024*1024||block%4096)throw std::runtime_error("Invalid direct storage block size");
  if(!capacity)throw std::runtime_error("Disk cache is too small");
  if(const char*v=getenv("MILLIE_DISK_BATCH_PAGES")){char*end=nullptr;unsigned long n=strtoul(v,&end,10);if(!*v||*end||n<16||n>4096)throw std::runtime_error("Disk batch pages must be16..4096");batch_pages=n;}
#ifdef __linux__
  fd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_DIRECT);
#else
  throw std::runtime_error("Direct model storage currently requires Linux");
#endif
  if(fd<0)throw std::runtime_error("Cannot open direct model storage: "+std::string(strerror(errno)));
  try{struct stat st{};if(fstat(fd,&st)||!S_ISREG(st.st_mode))throw std::runtime_error("Model storage must be a regular file");file_bytes=st.st_size;arena=mmap(nullptr,capacity*page_bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);if(arena==MAP_FAILED)throw std::runtime_error("Cannot reserve disk cache");for(auto&r:readers)r=std::make_unique<PrefetchWorker>();}catch(...){if(arena!=MAP_FAILED)munmap(arena,capacity*page_bytes);close(fd);fd=-1;throw;}
 }
 ~DiskWeights(){for(auto&r:readers)r.reset();if(fd>=0)close(fd);if(arena!=MAP_FAILED)munmap(arena,capacity*page_bytes);}
 DiskWeights(const DiskWeights&)=delete;
 void reset_stats(){std::lock_guard<std::mutex>lock(mutex);hits=misses=read_bytes=0;read_seconds=0;for(size_t i=0;i<8;i++){cpu_read_jobs[i]=0;cpu_read_ns[i]=0;}peak=pages.size()*page_bytes;}
 void clear(){std::lock_guard<std::mutex>lock(mutex);pages.clear();ages.clear();free_pages.clear();next_page=0;if(madvise(arena,capacity*page_bytes,MADV_DONTNEED))throw std::runtime_error("Cannot discard disk cache pages");}
 Stats stats(){std::lock_guard<std::mutex>lock(mutex);if(trace_cpu){for(size_t i=0;i<8;i++)std::cerr<<"DiskCPU-profile core="<<i<<" jobs="<<cpu_read_jobs[i].load()<<" summed_read_ms="<<cpu_read_ns[i].load()/1e6<<"\n";}return {pages.size()*page_bytes,peak,capacity*page_bytes,hits,misses,read_bytes,read_seconds};}
 void read_many(const std::vector<Range>&ranges){
  std::lock_guard<std::mutex>lock(mutex);
  struct Piece {uint8_t*destination;size_t first,bytes;};std::map<uint64_t,std::vector<Piece>>needed;
  for(auto&r:ranges){if(r.offset>file_bytes||r.bytes>file_bytes-r.offset)throw std::runtime_error("Model read outside file");size_t done=0;while(done<r.bytes){uint64_t at=r.offset+done;size_t first=at%page_bytes,n=std::min(r.bytes-done,page_bytes-first);needed[at/page_bytes].push_back({(uint8_t*)r.destination+done,first,n});done+=n;}}
  auto it=needed.begin();
  while(it!=needed.end()){
   // Drain each group before reusing its pages, including on read failure.
   std::vector<std::pair<uint64_t,std::vector<Piece>*>>group;std::vector<std::future<void>>pending;std::vector<uint64_t>fresh;std::vector<std::pair<uint64_t,Page*>>read_jobs;bool coalesce=getenv("MILLIE_DISK_COALESCE_READS")!=nullptr;
   auto start=std::chrono::steady_clock::now();size_t count=std::min<size_t>(capacity,batch_pages);
   std::exception_ptr failure;
   try{for(size_t i=0;i<count&&it!=needed.end();i++,it++){
    uint64_t index=it->first;auto found=pages.find(index);
    if(found==pages.end()){
     std::unique_ptr<Page>page;while(pages.size()>=capacity){auto victim=ages.back();page=std::move(pages.at(victim).page);ages.pop_back();pages.erase(victim);}
     if(!page){void*address;if(!free_pages.empty()){address=free_pages.back();free_pages.pop_back();}else{if(next_page>=capacity)throw std::runtime_error("Disk cache slot accounting failed");address=(uint8_t*)arena+(next_page++)*page_bytes;}page=std::make_unique<Page>(address);}auto raw=page.get();ages.push_front(index);pages.emplace(index,Entry{std::move(page),ages.begin()});fresh.push_back(index);misses++;
     if(coalesce)read_jobs.push_back({index,raw});else pending.push_back(readers[pending.size()%readers.size()]->submit([this,index,raw]{read_page(index,*raw);}));read_bytes+=std::min<uint64_t>(page_bytes,file_bytes-index*page_bytes);peak=std::max<uint64_t>(peak,pages.size()*page_bytes);
    }else{hits++;ages.splice(ages.begin(),ages,found->second.age);}
    group.push_back({index,&it->second});
   }
    for(size_t at=0;at<read_jobs.size();){size_t end=at+1;size_t max_pages=std::max<size_t>(1,1024*1024/page_bytes);while(end<read_jobs.size()&&end-at<max_pages&&read_jobs[end].first==read_jobs[end-1].first+1)end++;std::vector<std::pair<uint64_t,Page*>>job(read_jobs.begin()+at,read_jobs.begin()+end);pending.push_back(readers[pending.size()%readers.size()]->submit([this,job=std::move(job)]{read_pages(job);}));at=end;}
   }catch(...){failure=std::current_exception();}
   for(auto&f:pending)try{f.get();}catch(...){if(!failure)failure=std::current_exception();}
   read_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
   if(failure){for(auto index:fresh){auto found=pages.find(index);if(found!=pages.end()){free_pages.push_back(found->second.page->data);ages.erase(found->second.age);pages.erase(found);}}std::rethrow_exception(failure);}
   for(auto&[index,pieces]:group){auto src=(const uint8_t*)pages.at(index).page->data;for(auto&p:*pieces)memcpy(p.destination,src+p.first,p.bytes);}
  }
 }
};
}
