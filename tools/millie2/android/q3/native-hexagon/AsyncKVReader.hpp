#pragma once
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <string>
#include <algorithm>
namespace millie_kv_aio {
inline bool rolling_enabled(){const char*setting=getenv("MILLIE_KV_AIO_STRATEGY");if(!setting||!strcmp(setting,"batch"))return false;if(!strcmp(setting,"rolling"))return true;throw std::runtime_error("KV AIO strategy must be batch or rolling");}
// An isolated direct-reader experiment. Caller keeps source files immutable
// until every submitted request completes. No quantization or output conversion.
struct Region {size_t offset, bytes;uint8_t* output;};
class AsyncReader {
    aio_context_t context=0;
    size_t depth;
    struct Slot {
        void* bytes=nullptr;size_t capacity=0;
        iocb request{};
        ~Slot(){free(bytes);}
    };
    std::vector<Slot>slots;
public:
    uint64_t aligned_requested_bytes=0, aligned_requested_calls=0, unique_aligned_bytes=0;
    explicit AsyncReader(size_t n=32):depth(n),slots(n){
        if(!n||n>128)throw std::runtime_error("AIO depth outside1..128");
        if(syscall(__NR_io_setup,n,&context))throw std::runtime_error("AIO setup: "+std::string(strerror(errno)));
    }
    ~AsyncReader(){if(context)syscall(__NR_io_destroy,context);}
    AsyncReader(const AsyncReader&)=delete;

    // Slots are reused only after their own completion; other reads remain live.
    void read_rolling(int fd,const std::vector<Region>&regions){
        if(!context)throw std::runtime_error("AIO context unavailable after prior failure");
        std::vector<std::pair<size_t,size_t>>spans;
        for(const auto&r:regions){
            if(!r.output||!r.bytes||r.offset>SIZE_MAX-r.bytes||r.offset+r.bytes>SIZE_MAX-4095)
                throw std::runtime_error("Rolling AIO region extent");
            spans.emplace_back(r.offset/4096*4096,(r.offset+r.bytes+4095)/4096*4096);
        }
        std::sort(spans.begin(),spans.end());size_t end=0;
        for(auto span:spans){if(span.second>end)unique_aligned_bytes+=span.second-std::max(end,span.first);end=std::max(end,span.second);}
        std::vector<io_event>events(depth);std::vector<iocb*>requests;requests.reserve(depth);
        std::vector<size_t>region_index(depth,SIZE_MAX);
        size_t next=0,active=0;
        auto prepare=[&](size_t slot){
            const auto&r=regions[next];auto&s=slots[slot];
            size_t offset=r.offset/4096*4096,length=(r.offset+r.bytes+4095)/4096*4096-offset;
            if(length>s.capacity){free(s.bytes);s.bytes=nullptr;s.capacity=0;
                if(posix_memalign(&s.bytes,4096,length))throw std::bad_alloc();s.capacity=length;}
            s.request={};s.request.aio_data=slot;s.request.aio_lio_opcode=IOCB_CMD_PREAD;
            s.request.aio_fildes=fd;s.request.aio_buf=reinterpret_cast<uintptr_t>(s.bytes);
            s.request.aio_nbytes=length;s.request.aio_offset=offset;
            region_index[slot]=next++;requests.push_back(&s.request);
        };
        auto submit=[&](){
            size_t submitted=0;
            while(submitted<requests.size()){
                long n=syscall(__NR_io_submit,context,requests.size()-submitted,requests.data()+submitted);
                if(n<0&&errno==EINTR)continue;
                if(n<=0)throw std::runtime_error("Rolling AIO submit: "+std::string(strerror(errno)));
                for(size_t k=submitted;k<submitted+size_t(n);k++){
                    aligned_requested_bytes+=requests[k]->aio_nbytes;++aligned_requested_calls;
                }
                submitted+=size_t(n);active+=size_t(n);
            }
            requests.clear();
        };
        try{
            for(size_t slot=0;slot<depth&&next<regions.size();slot++)prepare(slot);
            submit();
            while(active){
                timespec timeout{5,0};long n=syscall(__NR_io_getevents,context,1,active,events.data(),&timeout);
                if(n<0&&errno==EINTR)continue;
                if(n<=0)throw std::runtime_error("Rolling AIO completion failed or timed out");
                for(long e=0;e<n;e++){
                    const auto&event=events[e];size_t slot=event.data;
                    if(slot>=depth||region_index[slot]==SIZE_MAX||event.obj!=reinterpret_cast<uintptr_t>(&slots[slot].request))
                        throw std::runtime_error("Rolling AIO completion ID");
                    const auto&r=regions[region_index[slot]];size_t within=r.offset%4096;
                    if(event.res<0||uint64_t(event.res)<within+r.bytes||event.res2)
                        throw std::runtime_error("Rolling AIO read failed or short");
                    memcpy(r.output,static_cast<uint8_t*>(slots[slot].bytes)+within,r.bytes);
                    region_index[slot]=SIZE_MAX;--active;
                    if(next<regions.size())prepare(slot);
                }
                submit();
            }
        }catch(...){
            // io_destroy waits for every admitted operation before buffers can
            // be freed, reallocated, or returned to the caller after failure.
            if(context)syscall(__NR_io_destroy,context);context=0;throw;
        }
    }

    void read(int fd,const std::vector<Region>&regions){
        if(rolling_enabled()){read_rolling(fd,regions);return;}
        std::vector<iocb*>requests(depth);std::vector<io_event>events(depth);
        std::vector<std::pair<size_t,size_t>>spans;
        for(const auto&r:regions){
            if(!r.bytes||r.offset>SIZE_MAX-r.bytes||r.offset+r.bytes>SIZE_MAX-4095)throw std::runtime_error("AIO accounting region extent");
            spans.emplace_back(r.offset/4096*4096,(r.offset+r.bytes+4095)/4096*4096);
        }
        std::sort(spans.begin(),spans.end());size_t end=0;
        for(auto span:spans){if(span.second>end)unique_aligned_bytes+=span.second-std::max(end,span.first);end=std::max(end,span.second);}
        for(size_t first=0;first<regions.size();first+=depth){
            const size_t count=std::min(depth,regions.size()-first);
            for(size_t j=0;j<count;j++){
                const auto&r=regions[first+j];auto&s=slots[j];
                if(!r.bytes||r.offset>SIZE_MAX-r.bytes||r.offset+r.bytes>SIZE_MAX-4095)
                    throw std::runtime_error("AIO region extent");
                size_t offset=r.offset/4096*4096;
                size_t length=(r.offset+r.bytes+4095)/4096*4096-offset;
                if(length>s.capacity){free(s.bytes);s.bytes=nullptr;s.capacity=0;
                    if(posix_memalign(&s.bytes,4096,length))throw std::bad_alloc();s.capacity=length;}
                s.request={};s.request.aio_data=j;s.request.aio_lio_opcode=IOCB_CMD_PREAD;
                s.request.aio_fildes=fd;s.request.aio_buf=reinterpret_cast<uintptr_t>(s.bytes);
                s.request.aio_nbytes=length;s.request.aio_offset=offset;
                requests[j]=&s.request;
            }
            size_t submitted=0,finished=0;
            std::string failure;
            while(submitted<count){
                long n=syscall(__NR_io_submit,context,count-submitted,requests.data()+submitted);
                if(n<0&&errno==EINTR)continue;
                if(n<=0){failure="AIO submit: "+std::string(strerror(errno));break;}
                for(size_t k=submitted;k<submitted+size_t(n);k++){aligned_requested_bytes+=requests[k]->aio_nbytes;aligned_requested_calls++;}submitted+=size_t(n);
            }
            // Drain every admitted request even if a later submission or read
            // failed. The caller's output and staging buffers must remain alive.
            while(finished<submitted){
                timespec timeout{5,0};long n=syscall(__NR_io_getevents,context,1,submitted-finished,events.data(),&timeout);
                if(n<0&&errno==EINTR)continue;
                if(n<=0){
                    // Destroy waits for outstanding operations before any buffers
                    // are released. This path does not retry a request.
                    syscall(__NR_io_destroy,context);context=0;
                    throw std::runtime_error("AIO completion failed or timed out");
                }
                for(long e=0;e<n;e++){
                    const auto&event=events[e];size_t j=event.data;
                    if(j>=submitted){failure="AIO completion ID";continue;}
                    const auto&r=regions[first+j];size_t within=r.offset%4096;
                    if(event.res<0||uint64_t(event.res)<within+r.bytes||event.res2){failure="AIO read failed or short";continue;}
                    memcpy(r.output,static_cast<uint8_t*>(slots[j].bytes)+within,r.bytes);
                }
                finished+=size_t(n);
            }
            if(!failure.empty())throw std::runtime_error(failure);
        }
    }
};
}
