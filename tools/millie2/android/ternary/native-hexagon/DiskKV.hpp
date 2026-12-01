#include "AsyncKVReader.hpp"
#pragma once
#include "Runtime.hpp"
#include <cerrno>
#include <unordered_map>
#include <list>
#include <sys/stat.h>
namespace millie_htp {
// Packed Q8 canonical KV backing: FP16 scale plus32 signed values per group.
// Existing dequantized cache values are re-encoded only if decoding is exact.
class DiskKV {
 std::unique_ptr<millie_kv_aio::AsyncReader> aio_reader;
 int aio_fd=-1,aio_base_fd=-1;
 int direct_descriptor(int source){int&result=source==base_fd?aio_base_fd:aio_fd;if(result<0){std::string path="/proc/self/fd/"+std::to_string(source);result=open(path.c_str(),O_RDONLY|O_DIRECT|O_CLOEXEC);if(result<0)throw std::runtime_error("Experimental KV direct descriptor: "+std::string(strerror(errno)));}return result;}

 const bool reference_bf16=(reference_attention_mode()&2)!=0;
 int fd=-1,base_fd=-1;size_t rows_=0,base_rows=0;
 std::function<void(const std::vector<uint32_t>&,std::vector<uint8_t>&)>virtual_prefix_reader;
 void read_virtual(const std::vector<uint32_t>&ids,std::vector<uint8_t>&out){if(!virtual_prefix_reader)throw std::runtime_error("Missing canonical prefix reader");virtual_prefix_reader(ids,out);if(out.size()!=ids.size()*row_bytes)throw std::runtime_error("Canonical prefix encoded extent mismatch");}
 static constexpr size_t row_bytes=1088;
 static void encode_group(const _Float16*values,uint8_t*out){
  float maximum=0;for(unsigned j=0;j<32;j++)maximum=std::max(maximum,std::abs(float(values[j])));
  if(!maximum){memset(out,0,34);return;}
  _Float16 estimate=(_Float16)(maximum/127.f);uint16_t bits;memcpy(&bits,&estimate,2);
  for(int offset:{0,-1,1,-2,2}){int candidate=int(bits)+offset;if(candidate<=0||candidate>=0x7c00)continue;uint16_t code=candidate;_Float16 scale;memcpy(&scale,&code,2);bool exact=true;int8_t quantized[32];
   for(unsigned j=0;j<32;j++){float value=float(values[j]),ratio=value/float(scale);int q=int(std::copysign(std::floor(std::abs(ratio)+.5f),ratio));if(q<-127||q>127||(_Float16)(float(q)*float(scale))!=values[j]){exact=false;break;}quantized[j]=int8_t(q);}
   if(exact){memcpy(out,&code,2);memcpy(out+2,quantized,32);return;}
  }
  throw std::runtime_error("Canonical KV cannot be reconstructed exactly as Q8");
 }
 void decode_row(const uint8_t*bytes,_Float16*out)const{for(unsigned group=0;group<32;group++){_Float16 scale;memcpy(&scale,bytes+group*34,2);for(unsigned j=0;j<32;j++)out[group*32+j]=(_Float16)(reference_bf16?reference_q8_decoded(float(scale),int8_t(bytes[group*34+2+j])):float(int8_t(bytes[group*34+2+j]))*float(scale));}}

 size_t cache_capacity=getenv("MILLIE_DISK_KV_CACHE_ROWS")?std::stoul(getenv("MILLIE_DISK_KV_CACHE_ROWS")):4096,cache_next=0;
 std::vector<_Float16>cache;std::vector<uint32_t>cache_ids;std::unordered_map<uint32_t,size_t>cache_slots;bool lru_enabled=getenv("MILLIE_DISK_KV_LRU")!=nullptr;std::list<size_t>lru_slots;std::vector<std::list<size_t>::iterator>lru_position;
 void touch(size_t slot){if(lru_enabled)lru_slots.splice(lru_slots.end(),lru_slots,lru_position[slot]);}

 void remember(uint32_t id,const _Float16*row){
  if(!cache_capacity)return;auto it=cache_slots.find(id);size_t slot;
  if(it!=cache_slots.end())slot=it->second;
  else{slot=lru_enabled?lru_slots.front():cache_next++%cache_capacity;auto old=cache_ids[slot];if(old!=UINT32_MAX)cache_slots.erase(old);cache_ids[slot]=id;cache_slots[id]=slot;}
  touch(slot);std::copy_n(row,1024,cache.data()+slot*1024);
 }

 void io(bool write,void*data,size_t bytes,size_t offset){
  auto*p=static_cast<char*>(data);
  while(bytes){
   if(!write&&virtual_prefix_reader&&offset<base_rows*row_bytes){
    size_t span=std::min({bytes,base_rows*row_bytes-offset,size_t(8192)*row_bytes});if(offset%row_bytes||span%row_bytes)throw std::runtime_error("Canonical prefix IO must be row-aligned");
    std::vector<uint32_t>ids(span/row_bytes);std::iota(ids.begin(),ids.end(),uint32_t(offset/row_bytes));std::vector<uint8_t>encoded;read_virtual(ids,encoded);memcpy(p,encoded.data(),span);bytes-=span;offset+=span;p+=span;continue;
   }
   size_t span=bytes;int source=fd;if(offset<base_rows*row_bytes){if(write)throw std::runtime_error("Cannot overwrite immutable KV prefix");source=base_fd;span=std::min(span,base_rows*row_bytes-offset);}ssize_t n=write?pwrite(fd,p,span,offset):pread(source,p,span,offset);
   if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("Disk KV IO failed: "+std::string(strerror(errno)));
   bytes-=n;offset+=n;p+=n;
  }
 }
public:
 uint64_t aio_regions_read=0;
 uint64_t read_bytes=0,read_calls=0,write_bytes=0,cache_hits=0,virtual_canonical_read_bytes=0;
 size_t physical_cache_capacity()const{return cache_capacity;}
 // Caller must have joined prefetch readers and consumed all borrowed views.
 // Preserve newest rows in FIFO/LRU order while changing only physical storage.
 void resize_physical_cache(size_t capacity){
  if(capacity>65536)throw std::runtime_error("Disk KV cache capacity too large");
  if(capacity==cache_capacity)return;
  std::vector<size_t>ordered;ordered.reserve(cache_slots.size());
  if(lru_enabled){for(auto slot:lru_slots)if(cache_ids[slot]!=UINT32_MAX)ordered.push_back(slot);}
  else for(size_t i=0;i<cache_capacity;i++){size_t slot=(cache_next+i)%cache_capacity;if(cache_ids[slot]!=UINT32_MAX)ordered.push_back(slot);}
  if(ordered.size()>capacity)ordered.erase(ordered.begin(),ordered.end()-capacity);
  std::vector<_Float16>replacement(capacity*1024);
  std::vector<uint32_t>replacement_ids(capacity,UINT32_MAX);
  std::unordered_map<uint32_t,size_t>replacement_slots;replacement_slots.reserve(ordered.size());
  for(size_t i=0;i<ordered.size();i++){
   size_t old=ordered[i];uint32_t id=cache_ids[old];
   std::copy_n(cache.data()+old*1024,1024,replacement.data()+i*1024);
   replacement_ids[i]=id;replacement_slots.emplace(id,i);
  }
  cache.swap(replacement);cache_ids.swap(replacement_ids);cache_slots.swap(replacement_slots);
  cache_capacity=capacity;cache_next=ordered.size();
  if(lru_enabled){
   lru_slots.clear();lru_position.resize(capacity);
   auto append_slot=[&](size_t slot){lru_slots.push_back(slot);lru_position[slot]=std::prev(lru_slots.end());};
   for(size_t i=ordered.size();i<capacity;i++)append_slot(i);
   for(size_t i=0;i<ordered.size();i++)append_slot(i);
  }
 }
 // Borrow only when the entire set is present: a miss could evict a previously
 // returned pointer. Caller must finish reading before any cache mutation.
 // Failed lookup has no LRU/counter effects; successful lookup matches gather.
 bool borrow_cached_rows(const std::vector<uint32_t>&ids,std::vector<const _Float16*>&views){
  views.clear();
  for(auto id:ids)if(id>=rows_)throw std::runtime_error("Borrowed KV gather extent");
  std::vector<size_t>slots;slots.reserve(ids.size());
  for(auto id:ids){auto it=cache_slots.find(id);if(it==cache_slots.end())return false;slots.push_back(it->second);}
  views.reserve(ids.size());
  for(auto slot:slots){views.push_back(cache.data()+slot*1024);touch(slot);cache_hits++;}
  return true;
 }
 void replace_cache_views(const std::vector<uint32_t>&ids,const std::vector<const _Float16*>&views){
  if(ids.size()!=views.size()||ids.size()>cache_capacity)throw std::runtime_error("Physical KV cache replacement extent");
  cache_slots.clear();std::fill(cache_ids.begin(),cache_ids.end(),UINT32_MAX);cache_next=0;
  if(lru_enabled){lru_slots.clear();for(size_t i=0;i<cache_capacity;i++){lru_slots.push_back(i);lru_position[i]=std::prev(lru_slots.end());}}
  for(size_t i=0;i<ids.size();i++){if(ids[i]>=rows_)throw std::runtime_error("Physical KV cache row outside history");remember(ids[i],views[i]);}
 }

 explicit DiskKV(const std::string&directory){
  std::string name=directory+"/millie-kv-XXXXXX";std::vector<char>path(name.begin(),name.end());path.push_back(0);
  if(cache_capacity>65536)throw std::runtime_error("Disk KV cache capacity too large");cache.resize(cache_capacity*1024);cache_ids.assign(cache_capacity,UINT32_MAX);if(lru_enabled){lru_position.resize(cache_capacity);for(size_t i=0;i<cache_capacity;i++){lru_slots.push_back(i);lru_position[i]=std::prev(lru_slots.end());}}
  fd=mkstemp(path.data());if(fd<0)throw std::runtime_error("Disk KV temporary file creation failed");
  if(unlink(path.data())){close(fd);fd=-1;throw std::runtime_error("Disk KV temporary unlink failed");}
 }
 ~DiskKV(){aio_reader.reset();if(aio_fd>=0)close(aio_fd);if(aio_base_fd>=0)close(aio_base_fd);if(fd>=0)close(fd);if(base_fd>=0)close(base_fd);}
 void attach_virtual_prefix(size_t rows,std::function<void(const std::vector<uint32_t>&,std::vector<uint8_t>&)>reader){
  if(rows_||base_fd>=0||virtual_prefix_reader||!reader||rows>1048576)throw std::runtime_error("Invalid virtual canonical prefix attachment");
  virtual_prefix_reader=std::move(reader);base_rows=rows;rows_=rows;
 }
 void attach_encoded_file(const std::string&path,size_t rows){
  if(rows_||base_fd>=0||virtual_prefix_reader||rows>SIZE_MAX/row_bytes)throw std::runtime_error("KV immutable attachment extent");
  int source=open(path.c_str(),O_RDONLY|O_CLOEXEC);if(source<0)throw std::runtime_error("KV immutable prefix open");struct stat st{};
  if(fstat(source,&st)||st.st_size!=off_t(rows*row_bytes)){close(source);throw std::runtime_error("KV immutable prefix file extent");}
  base_fd=source;base_rows=rows;rows_=rows;
 }
 size_t size()const{return rows_;}
 void sync_and_drop(){if(fdatasync(fd))throw std::runtime_error("KV backing sync failed");int error=posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);if(error)throw std::runtime_error("KV backing cache discard failed");}
 void truncate(size_t rows){if(rows>rows_||rows<base_rows)throw std::runtime_error("Disk KV rollback outside mutable history");rows_=rows;
  for(auto it=cache_slots.begin();it!=cache_slots.end();){if(it->first>=rows){cache_ids[it->second]=UINT32_MAX;if(lru_enabled)lru_slots.splice(lru_slots.begin(),lru_slots,lru_position[it->second]);it=cache_slots.erase(it);}else ++it;}
 }
 void read_encoded(size_t first,size_t count,std::vector<uint8_t>&encoded){
  if(first>rows_||count>rows_-first)throw std::runtime_error("Encoded KV read extent");
  encoded.resize(count*row_bytes);if(count)io(false,encoded.data(),encoded.size(),first*row_bytes);
 }
 void append_encoded(const std::vector<uint8_t>&encoded){
  if(encoded.size()%row_bytes)throw std::runtime_error("Packed KV row extent");size_t n=encoded.size()/row_bytes;
  io(true,const_cast<uint8_t*>(encoded.data()),encoded.size(),rows_*row_bytes);write_bytes+=encoded.size();std::array<_Float16,1024>decoded;
  for(size_t t=0;t<n;t++){if(cache_capacity){decode_row(encoded.data()+t*row_bytes,decoded.data());remember(rows_+t,decoded.data());}}rows_+=n;
 }
 void append_raw(const Vec&k,const Vec&v){
  if(k.size()!=v.size()||k.size()%512)throw std::runtime_error("Raw KV extent");size_t n=k.size()/512;std::vector<uint8_t>encoded(n*row_bytes);
  for(size_t t=0;t<n;t++)for(unsigned group=0;group<32;group++){
   const float*values=(group<16?k.data():v.data())+t*512+(group%16)*32;float maximum=0;for(unsigned j=0;j<32;j++)maximum=std::max(maximum,std::abs(values[j]));float scale=maximum/127,inv=scale?1/scale:0;_Float16 rounded=(_Float16)scale;auto*out=encoded.data()+t*row_bytes+group*34;memcpy(out,&rounded,2);
   for(unsigned j=0;j<32;j++)out[2+j]=uint8_t(int8_t(int(std::copysign(std::floor(std::abs(values[j]*inv)+.5f),values[j]))));
  }append_encoded(encoded);
 }
 void append_checkpoint(const std::vector<uint8_t>&k,const std::vector<uint8_t>&v){
  if(k.size()!=v.size()||k.size()%544)throw std::runtime_error("Checkpoint KV extent");size_t n=k.size()/544;std::vector<uint8_t>encoded(n*row_bytes);
  for(size_t t=0;t<n;t++)for(unsigned h=0;h<2;h++){memcpy(encoded.data()+t*row_bytes+h*272,k.data()+(h*n+t)*272,272);memcpy(encoded.data()+t*row_bytes+544+h*272,v.data()+(h*n+t)*272,272);}append_encoded(encoded);
 }
 void append(const Vec&k,const Vec&v){
  if(reference_bf16&&(!k.empty()||!v.empty()))throw std::runtime_error("BF16 KV import requires original encoded checkpoint bytes");
  if(k.size()!=v.size()||k.size()%512)throw std::runtime_error("Disk KV append extent");
  size_t n=k.size()/512;std::vector<_Float16>packed(n*1024);
  for(size_t t=0;t<n;t++)for(size_t j=0;j<512;j++){packed[t*1024+j]=(_Float16)k[t*512+j];packed[t*1024+512+j]=(_Float16)v[t*512+j];}
  std::vector<uint8_t>encoded(n*row_bytes);for(size_t t=0;t<n;t++)for(unsigned g=0;g<32;g++)encode_group(packed.data()+t*1024+g*32,encoded.data()+t*row_bytes+g*34);
  io(true,encoded.data(),n*row_bytes,rows_*row_bytes);write_bytes+=n*row_bytes;for(size_t t=0;t<n;t++)remember(rows_+t,packed.data()+t*1024);rows_+=n;
 }
 void gather_half(const std::vector<uint32_t>&ids,std::vector<_Float16>&out,size_t max_span_rows=0,bool remember_misses=true){
  out.resize(ids.size()*1024);std::vector<size_t>misses;std::vector<uint8_t>encoded;std::array<_Float16,1024>packed;
  auto unpack=[&](size_t i,const _Float16*p){std::copy_n(p,1024,out.data()+i*1024);};
  // Consume all hits before filling misses, so eviction cannot discard a later hit.
  if(const char*threads=getenv("MILLIE_DISK_KV_HIT_THREADS")){
   std::vector<std::pair<size_t,size_t>>hits;hits.reserve(ids.size());
   for(size_t i=0;i<ids.size();i++){if(ids[i]>=rows_)throw std::runtime_error("Disk KV gather extent");auto it=cache_slots.find(ids[i]);if(it==cache_slots.end())misses.push_back(i);else hits.emplace_back(i,it->second);}
   if(hits.size()>=128){
    static Pool hit_workers(std::stoul(threads));static std::mutex hit_workers_mutex;std::lock_guard<std::mutex>lock(hit_workers_mutex);
    hit_workers.run(hits.size(),[&](size_t j){auto [i,slot]=hits[j];unpack(i,cache.data()+slot*1024);});
   }else for(auto [i,slot]:hits)unpack(i,cache.data()+slot*1024);
   // Preserve the original touch order; all hits are consumed before misses can evict them.
   for(auto [i,slot]:hits){touch(slot);cache_hits++;}
  }else{
  for(size_t i=0;i<ids.size();i++){
   if(ids[i]>=rows_)throw std::runtime_error("Disk KV gather extent");auto it=cache_slots.find(ids[i]);
   if(it==cache_slots.end())misses.push_back(i);else{unpack(i,cache.data()+it->second*1024);touch(it->second);cache_hits++;}
  }
  }
  if(virtual_prefix_reader&&!misses.empty()){
   std::vector<size_t>historical,tail;for(auto i:misses)(ids[i]<base_rows?historical:tail).push_back(i);
   for(size_t first=0;first<historical.size();first+=8192){size_t count=std::min(size_t(8192),historical.size()-first);std::vector<uint32_t>requested;requested.reserve(count);for(size_t j=0;j<count;j++)requested.push_back(ids[historical[first+j]]);std::vector<uint8_t>bytes;read_virtual(requested,bytes);
    read_bytes+=count*row_bytes;virtual_canonical_read_bytes+=count*1568;read_calls++;
    for(size_t j=0;j<count;j++){size_t i=historical[first+j];decode_row(bytes.data()+j*row_bytes,out.data()+i*1024);if(remember_misses)remember(ids[i],out.data()+i*1024);}
   }misses=std::move(tail);if(misses.empty())return;
  }
  if(getenv("MILLIE_DISK_KV_IO_THREADS")&&!misses.empty()){
   // Shared across layers. Cache mutation stays serial, after all independent reads finish.
   static Pool readers(std::stoul(getenv("MILLIE_DISK_KV_IO_THREADS")));static std::mutex readers_mutex;
   std::vector<std::pair<size_t,size_t>> spans;
   for(size_t begin=0;begin<misses.size();){size_t end=begin+1;while(end<misses.size()&&ids[misses[end]]==ids[misses[end-1]]+1&&(!max_span_rows||end-begin<max_span_rows))end++;spans.emplace_back(begin,end);begin=end;}
   if(const char*depth=getenv("MILLIE_KV_AIO_DEPTH");depth&&ids.size()<=16384&&!max_span_rows){
    if(!aio_reader)aio_reader=std::make_unique<millie_kv_aio::AsyncReader>(std::stoul(depth));
    encoded.resize(misses.size()*row_bytes);
    std::vector<millie_kv_aio::Region> base_regions,tail_regions;
    for(auto [begin,end]:spans){size_t offset=size_t(ids[misses[begin]])*row_bytes,length=(end-begin)*row_bytes;auto*output=encoded.data()+begin*row_bytes;
     if(base_fd>=0&&offset<base_rows*row_bytes){size_t n=std::min(length,base_rows*row_bytes-offset);base_regions.push_back({offset,n,output});offset+=n;output+=n;length-=n;}
     if(length)tail_regions.push_back({offset,length,output});
    }
    if(!base_regions.empty()){aio_reader->read(direct_descriptor(base_fd),base_regions);aio_regions_read+=base_regions.size();}
    if(!tail_regions.empty()){aio_reader->read(direct_descriptor(fd),tail_regions);aio_regions_read+=tail_regions.size();}
    {std::lock_guard<std::mutex>lock(readers_mutex);readers.run(spans.size(),[&](size_t task){auto [begin,end]=spans[task];for(size_t t=begin;t<end;t++)decode_row(encoded.data()+t*row_bytes,out.data()+misses[t]*1024);});}
   }else {std::lock_guard<std::mutex> lock(readers_mutex);readers.run(spans.size(),[&](size_t task){auto [begin,end]=spans[task];std::vector<uint8_t> bytes((end-begin)*row_bytes);io(false,bytes.data(),bytes.size(),size_t(ids[misses[begin]])*row_bytes);for(size_t t=begin;t<end;t++)decode_row(bytes.data()+(t-begin)*row_bytes,out.data()+misses[t]*1024);});}
   read_bytes+=misses.size()*row_bytes;read_calls+=spans.size();if(remember_misses)for(size_t i:misses)remember(ids[i],out.data()+i*1024);return;
  }
  for(size_t begin=0;begin<misses.size();){
   size_t end=begin+1;while(end<misses.size()&&ids[misses[end]]==ids[misses[end-1]]+1&&(!max_span_rows||end-begin<max_span_rows))end++;
   size_t n=end-begin;encoded.resize(n*row_bytes);io(false,encoded.data(),n*row_bytes,size_t(ids[misses[begin]])*row_bytes);read_bytes+=n*row_bytes;read_calls++;
   for(size_t t=0;t<n;t++){size_t i=misses[begin+t];decode_row(encoded.data()+t*row_bytes,packed.data());unpack(i,packed.data());if(remember_misses)remember(ids[i],packed.data());}begin=end;
  }
 }
 // Decode prefetch can leave cache hits in their existing storage. No borrowed
 // pointers escape this method; miss fills may evict earlier hits safely.
 void prefetch_uncached_half(const std::vector<uint32_t>&ids,std::vector<uint32_t>&miss_ids,std::vector<_Float16>&out){
  miss_ids.clear();for(auto id:ids){if(id>=rows_)throw std::runtime_error("Prefetch-only KV extent");auto it=cache_slots.find(id);if(it==cache_slots.end())miss_ids.push_back(id);else{touch(it->second);cache_hits++;}}
  gather_half(miss_ids,out,0,true);
 }
 // Cache storage must remain immutable until the caller consumes these views.
 // Miss reads do not populate the cache; the caller commits them after upload.
 void gather_partial_views(const std::vector<uint32_t>&ids,std::vector<_Float16>&backing,std::vector<const _Float16*>&views,std::vector<uint32_t>&miss_ids){
  views.resize(ids.size());miss_ids.clear();std::vector<size_t>positions;
  for(size_t i=0;i<ids.size();i++){auto id=ids[i];if(id>=rows_)throw std::runtime_error("Partial borrowed KV extent");auto it=cache_slots.find(id);if(it==cache_slots.end()){miss_ids.push_back(id);positions.push_back(i);}else{views[i]=cache.data()+it->second*1024;touch(it->second);cache_hits++;}}
  gather_half(miss_ids,backing,0,false);for(size_t i=0;i<positions.size();i++)views[positions[i]]=backing.data()+i*1024;
 }
 void commit_borrowed_misses(const std::vector<uint32_t>&ids,const std::vector<_Float16>&backing){
  if(backing.size()!=ids.size()*1024)throw std::runtime_error("Borrowed miss backing extent");for(size_t i=0;i<ids.size();i++){if(ids[i]>=rows_)throw std::runtime_error("Borrowed miss history extent");remember(ids[i],backing.data()+i*1024);}
 }
 void gather(const std::vector<uint32_t>&ids,Vec&k,Vec&v){std::vector<_Float16>packed;gather_half(ids,packed);k.resize(ids.size()*512);v.resize(k.size());for(size_t i=0;i<ids.size();i++)for(size_t j=0;j<512;j++){k[i*512+j]=float(packed[i*1024+j]);v[i*512+j]=float(packed[i*1024+512+j]);}}

};
}
