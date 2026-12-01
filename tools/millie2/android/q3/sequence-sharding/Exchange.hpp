#pragma once
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <cerrno>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <iostream>
#include <exception>
namespace millie_shard {
// Single producer/consumer per state. All slots have fixed, checked extents.
// Release/acquire publication on shared mmap; no fsync or serialization on the
// compute path. Separate processes isolate the two runtimes' library symbols.
class Exchange {
 struct Slot { uint64_t offset,bytes; uint32_t ready; uint32_t reserved[3]; };
 struct Header {uint32_t ready,abort,prefix,total;uint64_t bytes;uint32_t peers[2],prefix_done;Slot slots[48][7];};
 Header*h=nullptr;int fd=-1;size_t mapped=0;bool producer=false;
 static void wake(uint32_t*p){syscall(SYS_futex,p,FUTEX_WAKE,1,nullptr,nullptr,0);}
 void wait_ready(uint32_t*p,std::chrono::steady_clock::time_point start){while(!__atomic_load_n(p,__ATOMIC_ACQUIRE)){if(__atomic_load_n(&h->abort,__ATOMIC_ACQUIRE)||elapsed(start)>180)throw std::runtime_error("Exchange peer failed or timed out");if(getenv("MILLIE_SHARD_POLL_WAIT")){usleep(100);continue;}timespec timeout{1,0};long rc=syscall(SYS_futex,p,FUTEX_WAIT,0,&timeout,nullptr,0);if(rc<0&&errno!=EAGAIN&&errno!=EINTR&&errno!=ETIMEDOUT)throw std::runtime_error("Exchange futex wait failed");}}
 static size_t aligned(size_t n){return (n+63)&~size_t(63);}
 static double elapsed(std::chrono::steady_clock::time_point t){return std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();}
public:
 enum Kind {Conv,Recurrent,Key,Value,IndexTail,IndexKeys,Ple};
 uint32_t prefix=0,total=0;double wait_seconds=0,copy_seconds=0;uint64_t transfer_bytes=0;
 static const char*required(const char*name){auto v=getenv(name);if(!v||!*v)throw std::runtime_error(std::string("Missing shard setting ")+name);return v;}
 Exchange(){const char*path=getenv("MILLIE_SHARD_EXCHANGE");if(!path)return;prefix=std::stoul(required("MILLIE_SHARD_PREFIX"));total=std::stoul(required("MILLIE_SHARD_TOTAL"));std::string role=required("MILLIE_SHARD_ROLE");if(role!="prefix"&&role!="suffix")throw std::runtime_error("Shard role must be prefix or suffix");producer=role=="prefix";if(prefix<128||prefix>=total||total>8192||prefix%128||total%128)throw std::runtime_error("Invalid shard extents");
  auto start=std::chrono::steady_clock::now();
  if(producer){fd=open(path,O_CREAT|O_EXCL|O_RDWR,0600);if(fd<0)throw std::runtime_error("Exchange must use a fresh path");Header layout{};layout.prefix=prefix;layout.total=total;size_t at=aligned(sizeof(Header));for(unsigned l=0;l<48;l++)for(unsigned k=0;k<7;k++){size_t bytes=0;if(l%4==3){if(k==Key||k==Value)bytes=size_t(prefix)*544;if(k==IndexTail)bytes=2048;if(k==IndexKeys)bytes=size_t(prefix/4)*512;}else{if(k==Conv)bytes=3*10240*4;if(k==Recurrent)bytes=48*128*128*4;}if(l==1&&k==Ple)bytes=9*10240*4;layout.slots[l][k]={at,bytes,0,{}};at+=aligned(bytes);}mapped=at;layout.bytes=at;if(ftruncate(fd,mapped))throw std::runtime_error("Exchange truncate failed");h=(Header*)mmap(nullptr,mapped,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);if(h==MAP_FAILED)throw std::runtime_error("Exchange mmap failed");memcpy(h,&layout,sizeof(layout));__atomic_store_n(&h->ready,1,__ATOMIC_RELEASE);
  }else{for(;;){fd=open(path,O_RDWR);struct stat s{};if(fd>=0&&!fstat(fd,&s)&&s.st_size>=off_t(sizeof(Header))){mapped=s.st_size;break;}if(fd>=0)close(fd);if(elapsed(start)>120)throw std::runtime_error("Exchange initialization timeout");usleep(1000);}h=(Header*)mmap(nullptr,mapped,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);if(h==MAP_FAILED)throw std::runtime_error("Exchange mmap failed");while(!__atomic_load_n(&h->ready,__ATOMIC_ACQUIRE)){if(elapsed(start)>120)throw std::runtime_error("Exchange header timeout");usleep(1000);}if(h->prefix!=prefix||h->total!=total||h->bytes!=mapped)throw std::runtime_error("Exchange configuration mismatch");}
 }
 ~Exchange(){if(h&&h!=MAP_FAILED){if(std::uncaught_exceptions()){__atomic_store_n(&h->abort,1,__ATOMIC_RELEASE);for(auto&layer:h->slots)for(auto&slot:layer)wake(&slot.ready);}std::cerr<<"shard-exchange role="<<(producer?"prefix":"suffix")<<" wait_seconds="<<wait_seconds<<" copy_seconds="<<copy_seconds<<" bytes="<<transfer_bytes<<"\n";munmap(h,mapped);}if(fd>=0)close(fd);}
 void mark_done(){if(sending()){__atomic_store_n(&h->prefix_done,1,__ATOMIC_RELEASE);wake(&h->prefix_done);}}
 void synchronize(){if(!h||getenv("MILLIE_SHARD_SERIAL"))return;auto t=std::chrono::steady_clock::now();__atomic_store_n(&h->peers[producer?0:1],1,__ATOMIC_RELEASE);while(!__atomic_load_n(&h->peers[producer?1:0],__ATOMIC_ACQUIRE)){if(elapsed(t)>180)throw std::runtime_error("Shard start barrier timeout");usleep(1000);}if(receiving()&&getenv("MILLIE_SHARD_SERIAL_LOADED")){auto idle=std::chrono::steady_clock::now();wait_ready(&h->prefix_done,idle);std::cerr<<"shard-idle-session wait_seconds="<<elapsed(idle)<<"\n";}}
 bool active()const{return h;}bool sending()const{return h&&producer;}bool receiving()const{return h&&!producer;}
 void*data(unsigned l,Kind k,size_t bytes){if(!h||l>=48||h->slots[l][k].bytes!=bytes)throw std::runtime_error("Exchange state extent mismatch");return (char*)h+h->slots[l][k].offset;}
 void publish(unsigned l,Kind k,const void*p,size_t bytes){auto t=std::chrono::steady_clock::now();if(!sending())throw std::runtime_error("Exchange publish role");auto&s=h->slots[l][k];if(__atomic_load_n(&s.ready,__ATOMIC_ACQUIRE))throw std::runtime_error("Duplicate exchange publication");memcpy(data(l,k,bytes),p,bytes);__atomic_store_n(&s.ready,1,__ATOMIC_RELEASE);wake(&s.ready);transfer_bytes+=bytes;copy_seconds+=elapsed(t);std::cerr<<"shard-publish layer="<<l<<" kind="<<k<<" bytes="<<bytes<<"\n";}
 void receive(unsigned l,Kind k,void*p,size_t bytes){auto t=std::chrono::steady_clock::now();if(!receiving())throw std::runtime_error("Exchange receive role");void*src=data(l,k,bytes);wait_ready(&h->slots[l][k].ready,t);double waited=elapsed(t);wait_seconds+=waited;auto copy=std::chrono::steady_clock::now();memcpy(p,src,bytes);transfer_bytes+=bytes;copy_seconds+=elapsed(copy);std::cerr<<"shard-receive layer="<<l<<" kind="<<k<<" wait="<<waited<<" bytes="<<bytes<<"\n";}
 void receive(unsigned l,Kind k,std::vector<float>&v,size_t n){v.resize(n);receive(l,k,v.data(),n*4);}
 void publish(unsigned l,Kind k,const std::vector<float>&v){publish(l,k,v.data(),v.size()*4);}
};
// Canonical KV is compact head-major Q8_0, exactly the persistent GPU format.
inline std::vector<uint8_t> pack_kv(const std::vector<float>&x){size_t n=x.size()/512;std::vector<uint8_t>b(n*544);for(size_t t=0;t<n;t++)for(unsigned h=0;h<2;h++)for(unsigned g=0;g<8;g++){const float*p=x.data()+t*512+h*256+g*32;float a=0;for(unsigned j=0;j<32;j++)a=std::max(a,std::abs(p[j]));float d=a/127,inv=d?1/d:0;_Float16 half=(_Float16)d;auto*dst=b.data()+(h*n+t)*272+g*34;memcpy(dst,&half,2);for(unsigned j=0;j<32;j++){int q=int(std::copysign(std::floor(std::abs(p[j]*inv)+.5f),p[j]));dst[2+j]=uint8_t(q);}}return b;}
inline std::vector<float> unpack_kv(const std::vector<uint8_t>&b){size_t n=b.size()/544;std::vector<float>x(n*512);for(size_t t=0;t<n;t++)for(unsigned h=0;h<2;h++)for(unsigned g=0;g<8;g++){auto*p=b.data()+(h*n+t)*272+g*34;_Float16 d;memcpy(&d,p,2);for(unsigned j=0;j<32;j++)x[t*512+h*256+g*32+j]=float(int8_t(p[2+j]))*float(d);}return x;}
}
