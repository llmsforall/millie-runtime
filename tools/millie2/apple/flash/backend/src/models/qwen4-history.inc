#include <fcntl.h>
#include <dirent.h>
#include <dispatch/dispatch.h>
#include <sys/statvfs.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <CommonCrypto/CommonDigest.h>
#include <sys/mman.h>
#ifdef __APPLE__
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif
#include <unistd.h>
#include <cerrno>
#include <stdexcept>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <memory>
#include <map>
#include <list>
#include <future>
#include <numeric>
#include "ggml-phone-stream.h"

extern "C" bool phone_metal_shared_buffer(ggml_backend_buffer_t buffer);
namespace flash_history {
static bool host_readable(const ggml_tensor *tensor) {
    return tensor->buffer && (ggml_backend_buffer_is_host(tensor->buffer) ||
                              phone_metal_shared_buffer(tensor->buffer));
}
struct cache_set {
    std::mutex lock;
    struct entry {
        int id=-1;
        uint64_t used=0;
        std::vector<uint8_t> data;
    };
    std::array<entry,4> entries;
    uint64_t age=0;
};
using archive_read_ranges=std::vector<std::pair<size_t,size_t>>;

// The forecast starts archive reads. Once the current query selects its rows,
// readers can service those ranges first and let other forecast reads finish later.
class selected_archive_reads {
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<int> ids;
    std::vector<size_t> selected;
    std::vector<uint8_t> ready,issued;
    size_t next_range=0,next_selected=0;
    bool finished=false,waiting=false;

public:
    // The prior fetch has joined before this batch is reused.
    void reset(const std::vector<std::pair<int,uint8_t *>> &reads) {
        ids.clear();
        for(const auto &read:reads)ids.push_back(read.first);
        selected.clear();
        ready.assign(ids.size(),false);
        issued.clear();
        next_range=next_selected=0;
        finished=waiting=false;
    }

    void prioritize(const int *active,int count,const std::vector<int16_t> &bank_slots) {
        std::lock_guard<std::mutex> lock(mutex);
        for(size_t i=0;i<ids.size();++i){
            const int id=ids[i];
            if(ready[i] || (size_t(id)<bank_slots.size() && bank_slots[id]>=0))continue;
            if(std::binary_search(active,active+count,id))selected.push_back(i);
        }
    }

    size_t take(const archive_read_ranges &ranges) {
        std::lock_guard<std::mutex> lock(mutex);
        if(issued.empty())issued.resize(ranges.size());
        while(next_selected<selected.size()){
            const size_t record=selected[next_selected++];
            const auto range=std::upper_bound(ranges.begin(),ranges.end(),record,
                    [](size_t row,const auto &range){return row<range.second;});
            const size_t index=range-ranges.begin();
            if(index<issued.size() && !issued[index]){
                issued[index]=true;
                return index;
            }
        }
        while(next_range<issued.size() && issued[next_range])++next_range;
        if(next_range==issued.size())return next_range;
        issued[next_range]=true;
        return next_range++;
    }

    void complete(size_t first,size_t end) {
        std::lock_guard<std::mutex> lock(mutex);
        std::fill(ready.begin()+first,ready.begin()+end,true);
        if(waiting)changed.notify_one();
    }

    void finish() {
        std::lock_guard<std::mutex> lock(mutex);
        finished=true;
        if(waiting)changed.notify_one();
    }

    bool wait_for_selection() {
        std::unique_lock<std::mutex> lock(mutex);
        auto all_ready=[&]{
            return std::all_of(selected.begin(),selected.end(),[&](size_t i){return ready[i];});
        };
        waiting=true;
        changed.wait(lock,[&]{return finished || all_ready();});
        waiting=false;
        return all_ready();
    }
};
struct rba_pool {
    struct record { std::list<int>::iterator age; std::vector<uint8_t> bytes; uint8_t *payload=nullptr; };
    uint8_t *bank=nullptr;
    size_t bank_bytes=0,bank_used=0;
    std::vector<uint8_t*> free_records;
    std::vector<int> physical_slots;
    dispatch_queue_t read_queue=nullptr;
    CC_SHA256_CTX admitted_trace,active_trace;
    rba_pool(){CC_SHA256_Init(&admitted_trace);CC_SHA256_Init(&active_trace);}
    std::list<int> ages;
    std::unordered_map<int,record> resident;
    std::future<void> fetch;
    std::unique_ptr<selected_archive_reads> selected_reads;
    ggml_context *mask_ctx=nullptr;
    ggml_backend_buffer_t mask_buffer=nullptr;
    ggml_tensor *mask=nullptr,*device_bank=nullptr;
    ggml_context *bank_ctx=nullptr;
    ggml_backend_buffer_t bank_buffer=nullptr;
    ~rba_pool(){
        if(fetch.valid())fetch.wait();
        if(read_queue)dispatch_release(read_queue);
        if(bank_buffer)ggml_backend_buffer_free(bank_buffer);
        if(bank_ctx)ggml_free(bank_ctx);
        if(bank)munmap(bank,bank_bytes);
        if(mask_buffer)ggml_backend_buffer_free(mask_buffer);
        if(mask_ctx)ggml_free(mask_ctx);
    }

    uint64_t queries=0,nominated=0,loads=0,used=0,admission_us=0,ranking_us=0,exposed_us=0;
    uint64_t evictions=0;
    std::atomic<uint64_t> file_calls{0},file_bytes{0};
    uint64_t verified_admissions=0,verified_reranks=0,verified_payloads=0;
    std::vector<int> oracle_order;
    int position=-1,archive_count=0;
    bool lazy_restore=false;
};
// The admission bias depends on the resident block IDs and their eviction order.
struct rba_checkpoint {
    int position=-1;
    std::vector<int> ages;
};
struct layer {
    rba_checkpoint saved_rba;
    std::vector<rba_checkpoint> provisional_rba;
    int provisional_rba_count=0;
    std::unique_ptr<rba_pool> rba;
    const ggml_tensor *k=nullptr,*v=nullptr,*idx=nullptr;
    ggml_tensor *pooled=nullptr,*gpu_kv=nullptr;
    ggml_context *gpu_ctx=nullptr;
    ggml_backend_buffer_t gpu_buffer=nullptr;
    void *mapped_kv=MAP_FAILED;
    size_t kv_bytes=0;
    void *mapped_index=MAP_FAILED;
    size_t mapped_bytes=0;
    ggml_context *storage=nullptr;
    ggml_backend_buffer_t buffer=nullptr;
    int index_fd=-1;
    int fd=-1;
    void *io_file=nullptr;
    bool io_unavailable=false;
    int physical_pools=0,metal_prefix_pools=0;
    std::unique_ptr<cache_set[]> cache;
    unsigned sets=0;
    bool decoded_cache=false,retain_hot=false;
    size_t row_bytes=0;
    size_t disk_record_bytes=0;
    // Selected archive records persist across calls to this layer only.
    std::vector<int16_t> selected_slots;
    std::vector<int> selected_ids;
    std::vector<uint8_t> selected_records;
    int selected_limit=512,selected_next=0;
    ggml_context *bank_context=nullptr;
    ggml_tensor *decode_bank=nullptr;
    ggml_backend_buffer_t bank_buffer=nullptr;
    std::vector<int16_t> bank_slot;
    std::vector<int> bank_owner;
    int bank_clock=0;
    void *bank_address=nullptr;
};
static std::array<layer,40> layers;
static int pools=0;
static std::string session_dir;
static int session_end=0,committed_pools=0;
static size_t metal_archive_bytes=0;
static void *archive_io_queue=nullptr;
static std::atomic<uint64_t> metal_io_bytes{0};
static unsigned metal_archive_layers=0;
static std::string backing_name(const layer &l,const char *kind){
    return session_dir+"/"+kind+"-"+std::to_string(&l-layers.data());
}
static int open_backing(const layer &l,const char *kind){
    if(!session_dir.empty()){
        const bool restoring=committed_pools>0;
        int flags=getenv("PHONE_ROLL_PROBE")?O_RDONLY:(O_RDWR|(restoring?0:O_CREAT));
        int fd=open(backing_name(l,kind).c_str(),flags|O_NOFOLLOW,0600);
        if(fd<0)throw std::runtime_error("cannot open rolling session backing");
        return fd;
    }
    std::string path=std::string(getenv("TMPDIR"))+"/flash-roll-XXXXXX";
    int fd=mkstemp(&path[0]);
    if(fd<0)throw std::runtime_error("cannot create rolling scratch");
    unlink(path.c_str());return fd;
}
static std::array<std::atomic<uint64_t>,4> quartiles{};
static int archive_address(int logical){return logical;}
static std::atomic<uint64_t> read_bytes{0},read_calls{0},hits{0},mapped_reads{0},prefix_gpu_reads{0},gather_us{0};
static std::array<std::atomic<uint64_t>,2> phase_calls{},phase_gather_us{};
static std::array<std::atomic<uint64_t>,2> phase_source_bytes{},phase_records_reused{};
static std::atomic<uint64_t> bank_reuses{0},selected_reuses{0};
static std::atomic<int> first_pool{INT_MAX},last_pool{-1};

static void transfer(int fd,void *data,size_t size,off_t offset,bool write){
    auto *bytes=static_cast<char *>(data);
    while(size){
        ssize_t done=write?pwrite(fd,bytes,size,offset):pread(fd,bytes,size,offset);
        if(done<0 && errno==EINTR)continue;
        if(done<=0)throw std::runtime_error(std::string("history I/O failed: ")+strerror(errno));
        bytes+=done;offset+=done;size-=done;
    }
}
// The released iOS reader bridges gaps of at most three unselected records.
template<class PhysicalId,class ContiguousDestination,class Store>
static std::pair<size_t,size_t> read_grouped_kv(int fd,size_t n,size_t record_bytes,
        PhysicalId id,ContiguousDestination direct,Store store,selected_archive_reads *selection=nullptr,
        bool balance=false){
    archive_read_ranges runs;
    size_t transferred=0;
    for(size_t first=0;first<n;){
        size_t end=first+1;
        while(end<n && id(end)-id(end-1)<=4){GGML_ASSERT(id(end)>id(end-1));++end;}
        runs.emplace_back(first,end);
        transferred+=size_t(id(end-1)-id(first)+1)*record_bytes;
        first=end;
    }
    const char *worker_setting=getenv("PHONE_RBA_READ_WORKERS");
    const int worker_limit=worker_setting?std::clamp(atoi(worker_setting),1,12):4;
    const size_t workers=std::min<size_t>(worker_limit,runs.size());
    std::atomic<size_t> next_run{0};
    auto read=[&](size_t worker){
        thread_local std::vector<uint8_t> scratch;
        auto take=[&](size_t fallback){
            if(selection)return selection->take(runs);
            if(balance)return next_run.fetch_add(1,std::memory_order_relaxed);
            return fallback;
        };
        for(size_t j=take(worker);j<runs.size();j=take(j+workers)){
            const auto [begin,end]=runs[j];
            const int first=id(begin);
            const size_t length=size_t(id(end-1)-first+1)*record_bytes;
            uint8_t *dst=end==begin+1?direct(begin):nullptr;
            if(dst)transfer(fd,dst,length,off_t(first)*record_bytes,false);
            else{
                scratch.resize(length);
                transfer(fd,scratch.data(),length,off_t(first)*record_bytes,false);
                for(size_t i=begin;i<end;++i)store(i,scratch.data()+size_t(id(i)-first)*record_bytes);
            }
            if(selection)selection->complete(begin,end);
        }
    };
    dispatch_apply_f(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&read,
            [](void *fn,size_t i){(*static_cast<decltype(read)*>(fn))(i);});
    return {runs.size(),transferred};
}
static bool size_backing(int fd,size_t length){
    if(committed_pools==0 && !getenv("PHONE_ROLL_PROBE"))return ftruncate(fd,length)==0;
    struct stat st{};
    return fstat(fd,&st)==0 && S_ISREG(st.st_mode) && uint64_t(st.st_size)==length;
}
static void map_kv(layer &l,size_t length,bool growing){
    if(!getenv("PHONE_HISTORY_MMAP_KV"))return;
    if(getenv("PHONE_HISTORY_UNCACHED_RECORDS")){
        if(fcntl(l.fd,F_NOCACHE,1)<0 || fcntl(l.fd,F_RDAHEAD,0)<0)throw std::runtime_error("cannot configure uncached archive reads");
    }else if(getenv("PHONE_HISTORY_READV")){
        if(fcntl(l.fd,F_NOCACHE,0)<0 || fcntl(l.fd,F_RDAHEAD,0)<0)
            throw std::runtime_error("cannot configure buffered archive reads");
    }
    if(growing && !size_backing(l.fd,length))throw std::runtime_error("cannot size paged KV mapping");
    l.mapped_kv=mmap(nullptr,length,PROT_READ,MAP_SHARED,l.fd,0);
    if(l.mapped_kv==MAP_FAILED)throw std::runtime_error("cannot map historical KV");
    l.kv_bytes=length;
    madvise(l.mapped_kv,length,MADV_RANDOM);
}
static void read_span(layer &l,void *out,size_t size,off_t offset){
    if(l.mapped_kv!=MAP_FAILED){
        GGML_ASSERT(offset>=0 && uint64_t(offset)+size<=l.kv_bytes);
        memcpy(out,(const uint8_t*)l.mapped_kv+offset,size);mapped_reads+=size;
    }else{
        transfer(l.fd,out,size,offset,false);
        read_bytes+=size;++read_calls;
    }
}
static void pack_index_rows(std::vector<uint8_t> &rows){
    if(!getenv("PHONE_PACKED_Q8_INDEX"))return;
    GGML_ASSERT(rows.size()%256==0);
    for(size_t r=0;r<rows.size()/256;++r){
        ggml_fp16_t bits[128];memcpy(bits,rows.data()+256*r,256);
        float values[128],peak=0;
        ggml_fp16_to_fp32_row(bits,values,128);
        for(float v:values)peak=std::max(peak,std::abs(v));
        ggml_fp16_t hs=ggml_fp32_to_fp16(peak?std::max(peak/127.f,0x1p-24f):1.f);
        const float scale=ggml_fp16_to_fp32(hs);
        uint8_t *out=rows.data()+132*r;
        for(int j=0;j<128;++j)out[j]=uint8_t(int8_t(std::clamp(std::nearbyint(values[j]/scale),-127.f,127.f)));
        memcpy(out+128,&hs,2);out[130]=out[131]=0;
    }
    rows.resize(rows.size()/256*132);
}
static void allocate_index(layer &l,int count){
    l.storage=ggml_init({4*ggml_tensor_overhead(),nullptr,true});
    int accessible=count;
    if(!session_dir.empty() && getenv("PHONE_HISTORY_ACTIVE_INDEX")){
        if(getenv("PHONE_ROLL_PROBE")){
            accessible=committed_pools;
        }else{
            // Return after the first complete spill beyond the segment length.
            // The last segment can also append the requested generated tokens.
            const char *intervals=getenv("PHONE_INTERVALS");
            const int64_t stop=int64_t(session_end)+atoi(getenv("PHONE_ROLL_SEGMENT"))+
                atoi(getenv("PHONE_HISTORY_WINDOW"))+(intervals?atoi(intervals):96)+8;
            accessible=std::min<int64_t>(count,(stop+3)/4);
        }
        GGML_ASSERT(accessible>0 && accessible<=count);
        printf("archive_index_accessible_pools=%d backing_pools=%d layer=%td\n",accessible,count,&l-layers.data());
    }
    const bool packed=getenv("PHONE_PACKED_Q8_INDEX")!=nullptr;
    l.pooled=ggml_new_tensor_3d(l.storage,packed?GGML_TYPE_I8:GGML_TYPE_F16,packed?132:128,1,accessible);
    auto *gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    const bool resident=packed && getenv("PHONE_RESIDENT_ARCHIVE_INDEX") && session_dir.empty();
    if(resident && &l==&*std::find_if(layers.begin(),layers.end(),[](const layer &v){return v.k!=nullptr;}))
        printf("archive_selector_storage=metal_buffer bytes_per_layer=%zu\n",ggml_nbytes(l.pooled));
    if(getenv("PHONE_HISTORY_MMAP_INDEX") && !resident){
        size_t page=getpagesize();l.mapped_bytes=(ggml_nbytes(l.pooled)+page-1)/page*page;
        int fd=open_backing(l,"index");
        const size_t backing=(size_t(count)*l.pooled->nb[2]+page-1)/page*page;
        if(!size_backing(fd,backing)){close(fd);throw std::runtime_error("cannot size index backing");}
        l.index_fd=fd;
        // Restored Q8 rows are immutable. Back them with the existing index so
        // Metal can read them without charging a second copy to the process.
        // Later spills write the snapshot file and update their private rows.
        const size_t used=size_t(committed_pools)*l.pooled->nb[2];
        if(used>l.mapped_bytes)throw std::runtime_error("invalid saved attention index size");
        if(packed && !session_dir.empty() && committed_pools>=16384){
            l.mapped_index=mmap(nullptr,l.mapped_bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,0);
            if(l.mapped_index!=MAP_FAILED){
                l.buffer=ggml_backend_dev_buffer_from_host_ptr(gpu,l.mapped_index,l.mapped_bytes,l.mapped_bytes);
                if(!l.buffer){munmap(l.mapped_index,l.mapped_bytes);l.mapped_index=MAP_FAILED;}
            }
        }
        if(!l.buffer){
            l.mapped_index=mmap(nullptr,l.mapped_bytes,PROT_READ|PROT_WRITE,MAP_ANON|MAP_PRIVATE,-1,0);
            if(l.mapped_index==MAP_FAILED)throw std::runtime_error("cannot allocate attention index");
            if(used)transfer(fd,l.mapped_index,used,0,false);
            l.buffer=ggml_backend_dev_buffer_from_host_ptr(gpu,l.mapped_index,l.mapped_bytes,l.mapped_bytes);
        }
        if(l.buffer && ggml_backend_tensor_alloc(l.buffer,l.pooled,l.mapped_index)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("cannot bind attention index to Metal");
    }else l.buffer=ggml_backend_alloc_ctx_tensors_from_buft(l.storage,ggml_backend_dev_buffer_type(gpu));
    if(!l.buffer)throw std::runtime_error("historical index allocation failed");
}
static bool use_selected_cache(int queries){
    if(getenv("PHONE_HISTORY_SELECTED_CACHE"))return true;
    return queries==1 && pools<=4096 && getenv("PHONE_CACHE_SHORT_ARCHIVE");
}
static void prepare_cache(layer &l){
    if(const char *entries=getenv("PHONE_HISTORY_SELECTED_LIMIT"))l.selected_limit=std::clamp(atoi(entries),512,2048);
    const char *setting=getenv("PHONE_HISTORY_CACHE");
    if(const char *q6=getenv("PHONE_HISTORY_Q6_HOT")){setting=q6;l.decoded_cache=true;}
    l.retain_hot=getenv("PHONE_HISTORY_RETAIN_HOT")!=nullptr;
    if(!setting)return;
    unsigned entries=std::clamp(atoi(setting),0,8192);
    l.sets=entries/4;
    if(l.sets)l.cache=std::make_unique<cache_set[]>(l.sets);
}
static void read_pool(layer &l,int id,std::vector<uint8_t> &block){
    auto read=[&](uint8_t *out){
        read_span(l,out,block.size(),off_t(l.physical_pools?id%l.physical_pools:id)*block.size());
    };
    if(!l.sets){read(block.data());return;}
    uint32_t hash=uint32_t(id)*2654435761u;
    auto &set=l.cache[(uint64_t(hash)*l.sets)>>32];
    std::lock_guard<std::mutex> guard(set.lock);
    auto *victim=&set.entries.front();
    for(auto &e:set.entries){
        if(e.id==id){e.used=++set.age;memcpy(block.data(),e.data.data(),block.size());++hits;return;}
        if(e.used<victim->used)victim=&e;
    }
    victim->data.resize(block.size());
    read(victim->data.data());
    victim->id=id;victim->used=++set.age;
    memcpy(block.data(),victim->data.data(),block.size());
}
static bool has_q8_prefix(const layer &l){
    return l.k->type==GGML_TYPE_Q8_0 && !l.disk_record_bytes && getenv("PHONE_HISTORY_Q8_PREFIX");
}
static void register_archive(layer &l,int available_pools){
    const bool gpu_archive=l.disk_record_bytes?getenv("PHONE_HISTORY_MAPPED_Q6")!=nullptr:getenv("PHONE_HISTORY_GPU_KV")!=nullptr;
    // A read-only checkpoint can expose its complete immutable prefix without
    // registering the sparse file space reserved for future input tokens.
    const char *prefix=getenv("PHONE_HISTORY_METAL_PREFIX");
    // Expose the first spill through a bounded Metal mapping. Longer restored
    // histories continue to stream their selected records from disk.
    const bool q8_prefix=has_q8_prefix(l) && committed_pools<=2048;
    int gpu_pools=q8_prefix?std::min(2048,available_pools):available_pools;
    if(q8_prefix){
        // Metal pins complete pages. Map only written records so that a future
        // append cannot share a page already pinned from a sparse file hole.
        const size_t record_bytes=8*l.row_bytes;
        const int granularity=int(getpagesize()/std::gcd(size_t(getpagesize()),record_bytes));
        gpu_pools-=gpu_pools%granularity;
    }
    if(prefix && l.disk_record_bytes){
        const int limit=std::min<int>(atoi(prefix),12ULL*1024*1024/l.disk_record_bytes);
        gpu_pools=std::min(gpu_pools,limit);
    }
    const size_t gpu_bytes=size_t(gpu_pools)*(l.disk_record_bytes?l.disk_record_bytes:8*l.row_bytes);
    // Each mapped layer can become GPU-resident in the same command buffer.
    // Keep all of the mapped layer prefixes within the same budget.
    constexpr size_t budget=128ULL*1024*1024;
    size_t remaining=(q8_prefix || l.disk_record_bytes)?budget-std::min(budget,metal_archive_bytes):budget;
    if((q8_prefix || gpu_archive || (prefix && l.disk_record_bytes)) && l.mapped_kv!=MAP_FAILED && gpu_pools>0 && gpu_bytes<=remaining){
        l.gpu_ctx=ggml_init({4*ggml_tensor_overhead(),nullptr,true});
        if(q8_prefix || l.disk_record_bytes){
            const size_t record_bytes=q8_prefix?8*l.row_bytes:l.disk_record_bytes;
            l.gpu_kv=ggml_new_tensor_2d(l.gpu_ctx,GGML_TYPE_I8,record_bytes,gpu_pools);
        }else{
            l.gpu_kv=ggml_new_tensor_2d(l.gpu_ctx,GGML_TYPE_F16,l.row_bytes/2,8LL*gpu_pools);
        }
        auto *gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        l.gpu_buffer=ggml_backend_dev_buffer_from_host_ptr(gpu,l.mapped_kv,gpu_bytes,gpu_bytes);
        if(l.gpu_buffer && ggml_backend_tensor_alloc(l.gpu_buffer,l.gpu_kv,l.mapped_kv)==GGML_STATUS_SUCCESS){
            metal_archive_bytes+=gpu_bytes;++metal_archive_layers;
            if(prefix || q8_prefix)l.metal_prefix_pools=gpu_pools;
        }else{
            if(l.gpu_buffer)ggml_backend_buffer_free(l.gpu_buffer);
            ggml_free(l.gpu_ctx);l.gpu_ctx=nullptr;l.gpu_buffer=nullptr;l.gpu_kv=nullptr;
        }
    }
}
static void open_rolling_layer(layer &l,int capacity){
    if(l.fd>=0)return;
    l.fd=open_backing(l,"kv");
    prepare_cache(l);
    l.row_bytes=l.k->nb[1];
    if(getenv("PHONE_HISTORY_KV_Q6")){
        GGML_ASSERT(l.row_bytes/2%256==0);
        l.disk_record_bytes=ggml_row_size(GGML_TYPE_Q6_K,4*l.row_bytes);
    }
    allocate_index(l,capacity);
    map_kv(l,size_t(capacity)*(l.disk_record_bytes?l.disk_record_bytes:8*l.row_bytes),true);
    const int existing=(getenv("PHONE_ROLL_PROBE") || has_q8_prefix(l))?committed_pools:capacity;
    if(existing>0)register_archive(l,existing);
}
// Spill complete pools and keep the last pool live for recurrence and token history.
static void advance(llama_context *ctx,int end){
    const char *setting=getenv("PHONE_HISTORY_WINDOW");
    if(!setting)return;
    const int window=atoi(setting),first=4*pools;
    const int boundary=end-end%4;
    if(boundary-first<window || (boundary!=end && !getenv("PHONE_PREFILL_LAYER_ARCHIVE")))return;
    const auto spill_start=ggml_time_us();
    llama_synchronize(ctx);
    const int stop=boundary-4,add=(stop-first)/4;
    auto *mem=static_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
    const auto &cells=mem->get_mem_attn()->get_cells(0);
    std::vector<int> mapping(stop-first,-1);
    for(auto [pos,cell]:cells.seq_pos_get(0))
        if(pos>=first && pos<stop)mapping[pos-first]=cell;
    if(std::find(mapping.begin(),mapping.end(),-1)!=mapping.end())throw std::runtime_error("missing live KV before archive");
    int capacity=(atoi(getenv("PHONE_HISTORY_LIMIT"))+3)/4;
    if(capacity<pools+add)throw std::runtime_error("history outgrew the configured index");
    {
        uint64_t estimate=0;
        for(const auto &l:layers)if(l.k){
            const size_t bytes=l.k->nb[1];
            size_t record=getenv("PHONE_HISTORY_KV_Q6")?ggml_row_size(GGML_TYPE_Q6_K,4*bytes):8*bytes;
            estimate+=uint64_t(add)*record;
            if(getenv("PHONE_HISTORY_MMAP_INDEX")){
                const size_t stride=getenv("PHONE_PACKED_Q8_INDEX")?132:256;
                const size_t page=getpagesize();
                estimate+=(uint64_t(add)*stride+page-1)/page*page;
            }
        }
        struct statvfs space{};const char *tmp=session_dir.empty()?getenv("TMPDIR"):session_dir.c_str();
        if(!tmp || statvfs(tmp,&space) || uint64_t(space.f_bavail)*space.f_frsize<estimate+512ULL*1024*1024)
            throw std::runtime_error("insufficient temporary storage for the requested rolling history");
    }
    for(auto &l:layers)if(l.k){
        if(!l.v || !l.idx || l.k->type!=(getenv("PHONE_PACKED_Q8_KV")?GGML_TYPE_Q8_0:GGML_TYPE_F16) || l.v->type!=l.k->type ||
           l.idx->type!=GGML_TYPE_F16 || l.idx->ne[0]!=256 || l.k->nb[1]!=l.v->nb[1])
            throw std::runtime_error("unsupported paged KV layout");
        open_rolling_layer(l,capacity);
        const size_t b=l.row_bytes,record=8*b;
        const bool compact_source=l.disk_record_bytes && getenv("PHONE_HISTORY_COMPACT_SPILL") &&
            host_readable(l.k) && host_readable(l.v) &&
            host_readable(l.idx);
        std::vector<uint8_t> bytes(compact_source?0:add*record),index(add*256);
        auto read_block=[&](int j,uint8_t *block){
            const int *ids=mapping.data()+4*j;
            const bool contiguous=ids[0]+1==ids[1] && ids[0]+2==ids[2] && ids[0]+3==ids[3];
            auto read=[&](const ggml_tensor *src,void *dst,size_t offset,size_t size){
                if(compact_source)memcpy(dst,(const uint8_t*)src->data+offset,size);
                else ggml_backend_tensor_get(src,dst,offset,size);
            };
            const size_t length=contiguous?4*b:b;
            const int rows=contiguous?1:4;
            for(int k=0;k<rows;++k){
                read(l.k,block+k*b,size_t(ids[k])*b,length);
                read(l.v,block+(k+4)*b,size_t(ids[k])*b,length);
            }
            read(l.idx,index.data()+256*j,size_t(ids[3])*l.idx->nb[1]+256,256);
        };
        if(!compact_source)for(int j=0;j<add;++j)read_block(j,bytes.data()+j*record);
        if(l.disk_record_bytes){
            const auto *traits=ggml_get_type_traits(GGML_TYPE_Q6_K);
            std::vector<uint8_t> compressed(size_t(add)*l.disk_record_bytes);
            std::atomic<int> next{0};
            auto encode=[&](size_t){
                std::vector<float> values(record/2);
                std::vector<uint8_t> local(compact_source?record:0);
                for(int first=next.fetch_add(8);first<add;first=next.fetch_add(8)){
                    for(int i=first;i<std::min(add,first+8);++i){
                        if(compact_source)read_block(i,local.data());
                        const uint8_t *source=compact_source?local.data():bytes.data()+i*record;
                        ggml_fp16_to_fp32_row((const ggml_fp16_t *)source,values.data(),values.size());
                        traits->from_float_ref(values.data(),compressed.data()+i*l.disk_record_bytes,values.size());
                    }
                }
            };
            dispatch_apply_f(std::min(4,add),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&encode,
                [](void *fn,size_t i){(*static_cast<decltype(encode)*>(fn))(i);});
            transfer(l.fd,compressed.data(),compressed.size(),off_t(pools)*l.disk_record_bytes,true);
            if(compact_source){static bool used=false;if(!used){used=true;puts("compact_archive_spill=1");}}
        }else transfer(l.fd,bytes.data(),bytes.size(),off_t(pools)*record,true);
        if(!pools && has_q8_prefix(l) && !l.gpu_ctx)register_archive(l,add);
        if(pools+add>l.pooled->ne[2])throw std::runtime_error("spill exceeds this segment's attention index");
        pack_index_rows(index);
        const size_t offset=size_t(pools)*l.pooled->nb[2];
        // APFS clones use allocated file extents. Write selector rows through
        // the file descriptor as well as updating the active Metal buffer.
        if(l.index_fd>=0)transfer(l.index_fd,index.data(),index.size(),offset,true);
        ggml_backend_tensor_set(l.pooled,index.data(),offset,index.size());
    }
    if(!llama_memory_seq_rm(llama_get_memory(ctx),0,first,stop))
        throw std::runtime_error("cannot retire archived KV cells");
    pools+=add;
    if(getenv("PHONE_CACHE_SHORT_ARCHIVE") && !use_selected_cache(1)){
        for(auto &l:layers){
            decltype(l.selected_records){}.swap(l.selected_records);
            decltype(l.selected_ids){}.swap(l.selected_ids);
            decltype(l.selected_slots){}.swap(l.selected_slots);
            l.selected_next=0;
        }
    }
    printf("history_spill real_archived=%d live=%d absolute_end=%d spill_ms=%.3f\n",4*pools,end-4*pools,end,(ggml_time_us()-spill_start)*1e-3);
}
struct request { int physical,logical,slot; };
static void gather_sorted(ggml_tensor *dst,layer &l){
    const auto *top=dst->src[0],*k=dst->src[1],*v=dst->src[2],*members=dst->src[3],*tails=dst->src[4],*visible=dst->src[5];
    const int rows=dst->ne[1],nt=top->ne[1],budget=top->ne[0];
    const size_t b=l.row_bytes,record=8*b;
    std::vector<request> requests;
    requests.reserve(nt*budget);
    auto copy_live=[&](uint8_t *out,ggml_fp16_t *mask,int row,int cell){
        if(cell>=0 && cell<k->ne[2]){
            memcpy(out+row*b,(const char *)k->data+cell*k->nb[2],b);
            memcpy(out+dst->nb[2]+row*b,(const char *)v->data+cell*v->nb[2],b);
            mask[row]=0;
        }else{
            memset(out+row*b,0,b);memset(out+dst->nb[2]+row*b,0,b);
            mask[row]=ggml_fp32_to_fp16(-INFINITY);
        }
    };
    uint64_t counts[4]={};int minimum=INT_MAX,maximum=-1;
    for(int t=0;t<nt;++t){
        auto *out=(uint8_t*)dst->data+t*dst->nb[3];
        auto *mask=(ggml_fp16_t *)(out+2*dst->nb[2]);
        for(int j=0;j<budget;++j){
            int p=((const int*)((const char*)top->data+t*top->nb[1]))[j];
            if(p<pools){
                p=archive_address(p);
                minimum=std::min(minimum,p);maximum=std::max(maximum,p);++counts[int(int64_t(p)*4/pools)];
                requests.push_back({l.physical_pools?p%l.physical_pools:p,p,t*rows+4*j});
                std::fill_n(mask+4*j,4,ggml_fp16_t(0));
            }else{
                p-=pools;
                GGML_ASSERT(p>=0 && p<members->ne[1]);
                const bool valid=((ggml_fp16_t *)((char*)visible->data+t*visible->nb[1]))[p]==0;
                for(int i=0;i<4;++i)copy_live(out,mask,4*j+i,valid?((int*)members->data)[4*p+i]:-1);
            }
        }
        for(int j=4*budget;j<rows;++j){
            int i=j-4*budget;
            copy_live(out,mask,j,i<tails->ne[0]?((int*)((char*)tails->data+t*tails->nb[1]))[i]:-1);
        }
    }
    for(int i=0;i<4;++i)quartiles[i]+=counts[i];
    first_pool=std::min(first_pool.load(),minimum);last_pool=std::max(last_pool.load(),maximum);
    std::sort(requests.begin(),requests.end(),[](const request &a,const request &b){
        return a.physical!=b.physical?a.physical<b.physical:a.logical<b.logical;
    });
    struct span {int from,end;};
    std::vector<span> work;
    int gap=getenv("PHONE_HISTORY_GAP")?std::clamp(atoi(getenv("PHONE_HISTORY_GAP")),0,4):0;
    for(int i=0;i<int(requests.size());){
        int end=i+1;
        while(end<int(requests.size()) && requests[end].physical-requests[i].physical<8 &&
              requests[end].physical-requests[end-1].physical<=1+gap)++end;
        work.push_back({i,end});i=end;
    }
    auto process=[&](size_t start){
        const auto task=work[start];
        const int first=requests[task.from].physical,last=requests[task.end-1].physical;
        thread_local std::vector<uint8_t> slab,one;
        slab.resize((last-first+1)*record);
        if(!l.sets){
            read_span(l,slab.data(),slab.size(),off_t(first)*record);
        }
        int previous=-1;
        for(int i=task.from;i<task.end;++i){
            const auto &r=requests[i];
            const uint8_t *block=slab.data()+(r.physical-first)*record;
            if(l.sets){
                if(r.logical!=previous){one.resize(record);read_pool(l,r.logical,one);previous=r.logical;}
                block=one.data();
            }
            int t=r.slot/rows,j=r.slot%rows;
            auto *out=(uint8_t*)dst->data+t*dst->nb[3];
            memcpy(out+j*b,block,4*b);
            memcpy(out+dst->nb[2]+j*b,block+4*b,4*b);
        }
    };
    size_t workers=std::min(work.size(),size_t(std::clamp(atoi(getenv("PHONE_HISTORY_SORTED")),1,32)));
    std::atomic<size_t> next{0};
    auto consume=[&](size_t){for(size_t i=next++;i<work.size();i=next++)process(i);};
    dispatch_apply_f(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&consume,
        [](void *fn,size_t i){(*static_cast<decltype(consume)*>(fn))(i);});
}
#if defined(__aarch64__)
// Decode GGML Q6_K's 256-element blocks straight into the FP16 KV plane.
static void unpack_q6_half(const uint8_t *source,ggml_fp16_t *out,size_t elements){
    GGML_ASSERT(elements%256==0 && ggml_type_size(GGML_TYPE_Q6_K)==210);
    auto store8=[](ggml_fp16_t *dst,int16x8_t q,float scale){
        auto lo=vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q))),scale);
        auto hi=vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(q)),scale);
        vst1q_u16(dst,vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(lo),vcvt_f16_f32(hi))));
    };
    for(size_t i=0;i<elements;i+=256,source+=210){
        ggml_fp16_t d;memcpy(&d,source+208,sizeof(d));
        float common=ggml_fp16_to_fp32(d);
        for(int n=0;n<2;++n)for(int piece=0;piece<2;++piece){
            const int offset=16*piece;
            auto a=vld1q_u8(source+64*n+offset),b=vld1q_u8(source+64*n+offset+32);
            auto h=vld1q_u8(source+128+32*n+offset);
            uint8x16_t chunks[]={vorrq_u8(vandq_u8(a,vdupq_n_u8(15)),vshlq_n_u8(vandq_u8(h,vdupq_n_u8(3)),4)),
                vorrq_u8(vandq_u8(b,vdupq_n_u8(15)),vshlq_n_u8(vandq_u8(h,vdupq_n_u8(12)),2)),
                vorrq_u8(vshrq_n_u8(a,4),vandq_u8(h,vdupq_n_u8(48))),
                vorrq_u8(vshrq_n_u8(b,4),vshrq_n_u8(vandq_u8(h,vdupq_n_u8(192)),2))};
            for(int band=0;band<4;++band){
                float scale=common*((const int8_t*)source)[192+8*n+2*band+piece];
                auto q=vreinterpretq_s8_u8(vsubq_u8(chunks[band],vdupq_n_u8(32)));
                auto *dst=out+i+128*n+32*band+offset;
                store8(dst,vmovl_s8(vget_low_s8(q)),scale);store8(dst+8,vmovl_high_s8(q),scale);
            }
        }
    }
}
#endif
// Cache by immutable physical record number within this layer. A later spill
// appends records and never changes the value associated with an existing key.
static bool copy_cached_q6(layer &l,int physical,uint8_t *keys,uint8_t *values){
    const size_t b=l.row_bytes;
    const uint32_t hash=uint32_t(physical)*2654435761u;
    auto &set=l.cache[(uint64_t(hash)*l.sets)>>32];
    std::unique_lock<std::mutex> guard(set.lock);
    auto *entry=&set.entries[0];
    for(auto &candidate:set.entries){
        if(candidate.id==physical){entry=&candidate;break;}
        if(candidate.used<entry->used)entry=&candidate;
    }
    const uint64_t tick=++set.age;
    const bool hit=entry->id==physical;
    if(!hit){
        const size_t offset=size_t(physical)*l.disk_record_bytes;
        GGML_ASSERT(l.mapped_kv!=MAP_FAILED && offset+l.disk_record_bytes<=l.kv_bytes);
        const uint8_t *src=(const uint8_t*)l.mapped_kv+offset;
        // A sorted scan over more than four records per set would evict
        // every useful record before the next token revisits that set.
        const bool bypass=l.retain_hot && entry->id>=0 && tick-entry->used<32 &&
                          ((tick*0x9e3779b9u+hash)>>8 & 15)!=0;
        if(bypass)guard.unlock();
        else entry->data.resize(8*b);
        auto *k=bypass?keys:entry->data.data(),*v=bypass?values:entry->data.data()+4*b;
#if defined(__aarch64__)
        unpack_q6_half(src,(ggml_fp16_t*)k,2*b);
        unpack_q6_half(src+l.disk_record_bytes/2,(ggml_fp16_t*)v,2*b);
#else
        thread_local std::vector<float> decoded;decoded.resize(4*b);
        ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(src,decoded.data(),decoded.size());
        ggml_fp32_to_fp16_row(decoded.data(),(ggml_fp16_t*)k,2*b);
        ggml_fp32_to_fp16_row(decoded.data()+2*b,(ggml_fp16_t*)v,2*b);
#endif
        if(bypass)return false;
        entry->id=physical;
    }
    entry->used=tick;
    memcpy(keys,entry->data.data(),4*b);memcpy(values,entry->data.data()+4*b,4*b);
    return hit;
}
static ggml_tensor *decode_rows(layer &l,int features,int storage_rows){
    if(!l.decode_bank){
        l.bank_context=ggml_init({4*ggml_tensor_overhead(),nullptr,true});
        l.decode_bank=ggml_new_tensor_2d(l.bank_context,l.k->type,features,storage_rows);
        auto *gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        l.bank_buffer=ggml_backend_alloc_ctx_tensors_from_buft(l.bank_context,ggml_backend_dev_buffer_type(gpu));
        if(!l.bank_buffer || !host_readable(l.decode_bank))throw std::runtime_error("cannot allocate streaming decode KV slots");
        ggml_backend_buffer_clear(l.bank_buffer,0);
    }
    GGML_ASSERT(l.decode_bank->ne[0]==features && l.decode_bank->ne[1]==storage_rows);
    return l.decode_bank;
}
// Millie 2 iOS Streaming.hpp admits early nominations in ID order, refreshing
// existing entries before it appends misses. Current-query ranking leaves LRU alone.
static void rba_top(std::vector<int> &ids,const float *scores){
    GGML_ASSERT(ids.size()>=512);
    auto better=[scores](int a,int b){return scores[a]==scores[b]?a<b:scores[a]>scores[b];};
    if(ids.size()>512)std::nth_element(ids.begin(),ids.begin()+512,ids.end(),better);
    ids.resize(512);
    std::sort(ids.begin(),ids.end());
}
// Independently mirror the released masked full-score selection for on-device checks.
static std::vector<int> rba_oracle_top(const float *score,int n,const std::vector<uint8_t> &eligible){
    std::vector<int> ids;
    for(int i=0;i<n;++i)if(eligible.empty() || eligible[i])ids.push_back(i);
    GGML_ASSERT(ids.size()>=512);
    std::partial_sort(ids.begin(),ids.begin()+512,ids.end(),[score](int a,int b){
        return score[a]>score[b] || (score[a]==score[b] && a<b);
    });
    ids.resize(512);std::sort(ids.begin(),ids.end());
    return ids;
}
// Four consecutive key rows followed by their four value rows in each slot.
static int rba_capacity_blocks(){
    const char *setting=getenv("PHONE_RBA_BLOCKS");
    if(!setting || !*setting)return 16384;
    return std::clamp(atoi(setting),512,65536);
}
static float rba_bias_sigma(){
    const char *setting=getenv("PHONE_RBA_BIAS");
    if(!setting || !*setting)return 0.5f;
    char *end=nullptr;
    const float v=strtof(setting,&end);
    return (end!=setting && std::isfinite(v) && v>=0.f && v<=8.f)?v:0.5f;
}
static int resident_view_rows(){
    return 8*(rba_capacity_blocks()+544);
}
static rba_pool &restore_rba_pool(layer &l){
    if(!l.rba)l.rba=std::make_unique<rba_pool>();
    auto &state=*l.rba;
    if(l.saved_rba.position>=0){
        GGML_ASSERT(state.ages.empty() && state.position<0);
        state.position=l.saved_rba.position;
        const size_t cap=size_t(rba_capacity_blocks());
        if(l.saved_rba.ages.size()>cap){
            l.saved_rba.ages.erase(l.saved_rba.ages.begin(),l.saved_rba.ages.end()-cap);
        }
        if(getenv("PHONE_RBA_COALESCED_READS")){
            // A restored ID affects the very first ranking. Its archived KV
            // payload is needed only if that ranking selects it for attention.
            state.archive_count=pools;
            state.lazy_restore=true;
        }

        for(int id:l.saved_rba.ages){
            state.ages.push_back(id);
            state.resident[id].age=std::prev(state.ages.end());
        }
        if(getenv("PHONE_CHECK_RBA"))state.oracle_order=l.saved_rba.ages;
        l.saved_rba={};
    }
    return state;
}
static ggml_tensor *rba_device_bank(layer &l,int features){
    auto &state=restore_rba_pool(l);
    if(state.device_bank)return state.device_bank;
    GGML_ASSERT(!state.bank && l.row_bytes==ggml_row_size(GGML_TYPE_Q8_0,features));
    state.bank_ctx=ggml_init({4*ggml_tensor_overhead(),nullptr,true});
    state.device_bank=ggml_new_tensor_2d(state.bank_ctx,GGML_TYPE_Q8_0,features,resident_view_rows()+4);
    const size_t page=getpagesize();
    state.bank_bytes=(ggml_nbytes(state.device_bank)+page-1)/page*page;
    void *bytes=mmap(nullptr,state.bank_bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    if(bytes==MAP_FAILED)throw std::runtime_error("cannot reserve packed GPU KV pool");
    state.bank=static_cast<uint8_t*>(bytes);
    auto *gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    state.bank_buffer=ggml_backend_dev_buffer_from_host_ptr(gpu,bytes,state.bank_bytes,state.bank_bytes);
    if(!state.bank_buffer)throw std::runtime_error("cannot register packed GPU KV pool");
    ggml_backend_tensor_alloc(state.bank_buffer,state.device_bank,bytes);
    return state.device_bank;
}
static ggml_tensor *rba_mask(layer &l){
    auto &state=restore_rba_pool(l);
    if(!state.mask){
        GGML_ASSERT(pools<=262144);
        state.mask_ctx=ggml_init({2*ggml_tensor_overhead(),nullptr,true});
        state.mask=ggml_new_tensor_1d(state.mask_ctx,GGML_TYPE_I32,8192);
        auto *gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        state.mask_buffer=ggml_backend_alloc_ctx_tensors_from_buft(state.mask_ctx,ggml_backend_dev_buffer_type(gpu));
        GGML_ASSERT(state.mask_buffer && host_readable(state.mask));
        ggml_backend_buffer_clear(state.mask_buffer,0);
        auto *bits=static_cast<uint32_t *>(state.mask->data);
        for(int id:state.ages)bits[id/32]|=uint32_t(1)<<(id%32);

    }
    return state.mask;
}
static void assign_rba_payload(rba_pool &state,rba_pool::record &entry,int id,size_t bytes){
    GGML_ASSERT(!entry.payload);
    if(getenv("PHONE_RBA_RECORD_BANK")){
        if(!state.bank){
            state.bank_bytes=size_t(rba_capacity_blocks())*bytes;
            void *bank=mmap(nullptr,state.bank_bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
            if(bank==MAP_FAILED)throw std::runtime_error("cannot reserve the RBA KV pool");
            state.bank=(uint8_t*)bank;
        }
        if(state.free_records.empty()){
            GGML_ASSERT(state.bank_used+bytes<=state.bank_bytes);
            entry.payload=state.bank+state.bank_used;state.bank_used+=bytes;
        }else{
            entry.payload=state.free_records.back();state.free_records.pop_back();
        }
    }else{
        entry.bytes.resize(bytes);entry.payload=entry.bytes.data();
    }
    if(state.device_bank)state.physical_slots[id]=int((entry.payload-state.bank)/bytes);
}
static void rba_admit(ggml_tensor *out,int ith,int,void *ctx){
    if(ith)return;
    auto &l=*static_cast<layer*>(ctx);
    auto &state=restore_rba_pool(l);
    const int64_t start=ggml_time_us();
    if(state.position<0 && !l.selected_ids.empty()){
        decltype(l.selected_slots){}.swap(l.selected_slots);
        decltype(l.selected_ids){}.swap(l.selected_ids);
        decltype(l.selected_records){}.swap(l.selected_records);
        l.selected_next=0;
    }
    if(state.fetch.valid())state.fetch.get();
    const int pos=*(const int*)out->src[1]->data,blocks=pos/4;
    GGML_ASSERT(blocks>=pools && blocks<=out->src[0]->ne[0] && !l.disk_record_bytes);
    GGML_ASSERT(state.position<pos);
    const float *raw=(const float*)out->src[0]->data;
    thread_local std::vector<float> adjusted;
    thread_local std::vector<int> ids;
    const size_t rba_cap=size_t(rba_capacity_blocks());
    const float rba_bias=rba_bias_sigma();
    float bonus=0;
    if(!out->src[2] || getenv("PHONE_CHECK_RBA")){
        adjusted.assign(raw,raw+blocks);
        double mean=std::accumulate(raw,raw+blocks,0.)/blocks,var=0;
        for(float x:adjusted){double delta=x-mean;var+=delta*delta;}
        bonus=rba_bias*sqrt(var/blocks);
        GGML_ASSERT(std::isfinite(bonus));
    }
    if(out->src[2]){
        const int *gpu=(const int*)out->src[2]->data;
        ids.assign(gpu,gpu+512);std::sort(ids.begin(),ids.end());
        GGML_ASSERT(ids.front()>=0 && ids.back()<blocks && std::adjacent_find(ids.begin(),ids.end())==ids.end());
    }else{
        for(const auto &entry:state.resident)adjusted[entry.first]+=bonus;
        ids.resize(blocks);std::iota(ids.begin(),ids.end(),0);
        rba_top(ids,adjusted.data());
    }
    if(getenv("PHONE_CHECK_RBA")){
        std::vector<float> reference(raw,raw+blocks);
        for(int id:state.oracle_order)reference[id]+=bonus;
        auto selected=rba_oracle_top(reference.data(),blocks,{});
        GGML_ASSERT(ids==selected);
        std::vector<uint8_t> nominated(blocks),prior(blocks);
        for(int id:ids)nominated[id]=1;
        for(int id:state.oracle_order)prior[id]=1;
        auto &order=state.oracle_order;
        order.erase(std::remove_if(order.begin(),order.end(),[&](int id){return nominated[id];}),order.end());
        for(int id:ids)if(prior[id])order.push_back(id);
        for(int id:ids)if(!prior[id])order.push_back(id);
        if(order.size()>rba_cap)order.erase(order.begin(),order.end()-rba_cap);
        ++state.verified_admissions;
    }
    CC_SHA256_Update(&state.admitted_trace,ids.data(),512*sizeof(int));
    std::vector<int> missing;
    for(int id:ids){
        auto it=state.resident.find(id);
        if(it==state.resident.end())missing.push_back(id);
        else state.ages.splice(state.ages.end(),state.ages,it->second.age);
    }
    std::vector<std::pair<int,uint8_t*>> reads;
    const size_t bytes=8*l.row_bytes;
    if(state.device_bank && state.physical_slots.size()<size_t(pools))state.physical_slots.resize(pools,-1);
    auto prepare=[&](int id,rba_pool::record &entry){
        assign_rba_payload(state,entry,id,bytes);
        reads.emplace_back(id,entry.payload);
    };
    for(int id:missing){
        if(state.ages.size()>=rba_cap){
            int evicted=state.ages.front();
            if(state.mask)((uint32_t*)state.mask->data)[evicted/32]&=~(1u<<(evicted%32));
            if(state.bank){
                auto *payload=state.resident.at(evicted).payload;
                if(payload)state.free_records.push_back(payload);
            }
            if(evicted<int(state.physical_slots.size()))state.physical_slots[evicted]=-1;
            state.resident.erase(evicted);state.ages.pop_front();++state.evictions;
        }
        if(state.mask)((uint32_t*)state.mask->data)[id/32]|=1u<<(id%32);
        state.ages.push_back(id);
        auto &entry=state.resident[id];
        entry.age=std::prev(state.ages.end());
        if(id<pools)prepare(id,entry);
    }
    // A roll can move previously live resident blocks into the archive.
    if(state.archive_count!=pools){
        for(auto &entry:state.resident)if(entry.first<pools && (!state.lazy_restore || entry.first>=state.archive_count) && !entry.second.payload)prepare(entry.first,entry.second);
        state.archive_count=pools;
    }
    if(getenv("PHONE_CHECK_RBA"))GGML_ASSERT(std::equal(state.ages.begin(),state.ages.end(),state.oracle_order.begin(),state.oracle_order.end()));
    phase_source_bytes[1]+=reads.size()*bytes;
    state.position=pos;++state.queries;state.nominated+=512;state.loads+=reads.size();
    if(!reads.empty()){
        GGML_ASSERT(l.mapped_kv!=MAP_FAILED && size_t(pools)*bytes<=l.kv_bytes);
        auto *mapping=(const uint8_t*)l.mapped_kv;
        selected_archive_reads *selection=nullptr;
        auto by_id=[](const auto &a,const auto &b){return a.first<b.first;};
        if(getenv("PHONE_RBA_PRIORITY_READS") && getenv("PHONE_RBA_COALESCED_READS")){
            if(!state.selected_reads)state.selected_reads=std::make_unique<selected_archive_reads>();
            std::sort(reads.begin(),reads.end(),by_id);
            selection=state.selected_reads.get();
            selection->reset(reads);
        }
        auto fetch=[reads=std::move(reads),bytes,mapping,fd=l.fd,&state,by_id,selection]() mutable {
            if(getenv("PHONE_HISTORY_UNCACHED_RECORDS") && !getenv("PHONE_RBA_COALESCED_READS")){
                auto copy=[&](size_t i){transfer(fd,reads[i].second,bytes,off_t(reads[i].first)*bytes,false);};
                dispatch_apply_f(reads.size(),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&copy,
                    [](void *fn,size_t i){(*static_cast<decltype(copy)*>(fn))(i);});
                state.file_calls+=reads.size();state.file_bytes+=reads.size()*bytes;
                read_calls+=reads.size();read_bytes+=reads.size()*bytes;
            }else if(getenv("PHONE_RBA_COALESCED_READS")){
                // Same gap-three run plan and four I/O workers as the iOS streaming reader.
                if(!selection)std::sort(reads.begin(),reads.end(),by_id);
                std::pair<size_t,size_t> stats;
                try{
                    stats=read_grouped_kv(fd,reads.size(),bytes,[&](size_t i){return reads[i].first;},
                            [&](size_t i){return reads[i].second;},
                            [&](size_t i,const uint8_t *src){memcpy(reads[i].second,src,bytes);},selection);
                }catch(...){
                    if(selection)selection->finish();
                    throw;
                }
                if(selection)selection->finish();
                state.file_calls+=stats.first;state.file_bytes+=stats.second;
                read_calls+=stats.first;read_bytes+=stats.second;
            }else{
                auto copy=[&](size_t i){memcpy(reads[i].second,mapping+size_t(reads[i].first)*bytes,bytes);};
                dispatch_apply_f(reads.size(),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&copy,
                    [](void *fn,size_t i){(*static_cast<decltype(copy)*>(fn))(i);});
                mapped_reads+=reads.size()*bytes;
            }
        };
        if(!state.read_queue){
            auto attr=dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INITIATED,0);
            state.read_queue=dispatch_queue_create("millie.flash.rba.fetch",attr);
        }
        auto task=std::make_unique<std::packaged_task<void()>>(std::move(fetch));
        state.fetch=task->get_future();
        dispatch_async_f(state.read_queue,task.release(),[](void *p){
            std::unique_ptr<std::packaged_task<void()>> task(static_cast<std::packaged_task<void()>*>(p));(*task)();
        });
    }
    state.admission_us+=ggml_time_us()-start;
    auto *result=(int*)out->data;
    result[0]=pos;
    if(out->ne[0]>1){
        int count=0;
        if(getenv("PHONE_RBA_DEVICE_RERANK") && state.mask){
            // Enumerating the admission bitmap gives ties chronological priority.
            const auto *words=(const uint32_t*)state.mask->data;
            for(int w=0;w<(blocks+31)/32;++w){
                for(uint32_t bits=words[w];bits;bits&=bits-1)
                    result[2+count++]=32*w+__builtin_ctz(bits);
            }
            GGML_ASSERT(size_t(count)==state.resident.size());
        }else{
            for(const auto &entry:state.resident)result[2+count++]=entry.first;
            if(getenv("PHONE_RBA_DEVICE_RERANK"))std::sort(result+2,result+2+count);
        }
        if(pos%4==3)result[2+count++]=pos/4;
        result[1]=count;
    }
}
// Keep the real eviction order untouched until the verifier knows how many
// rows survive. A nonresident outside the unbiased top 512 cannot enter the
// biased top 512, since the bias can only increase resident scores.
static void rba_batch_admit(ggml_tensor *out,int ith,int,void *ctx) {
    if(ith)return;
    auto &l=*static_cast<layer *>(ctx);
    // The provisional plan reads only eviction order. After a batch commit
    // that order is already available without rebuilding resident payload state.
    thread_local std::vector<int> order;
    if(l.rba){
        auto &state=*l.rba;
        if(state.fetch.valid())state.fetch.get();
        order.assign(state.ages.begin(),state.ages.end());
    }else order=l.saved_rba.ages;
    const size_t rba_cap=size_t(rba_capacity_blocks());
    const float rba_bias=rba_bias_sigma();
    if(order.size()>rba_cap)order.erase(order.begin(),order.end()-rba_cap);
    const size_t n_rows=size_t(out->ne[1]);
    if(l.provisional_rba.size()<n_rows)l.provisional_rba.resize(n_rows);
    l.provisional_rba_count=0;
    const auto *positions=static_cast<const int *>(out->src[1]->data);
    const auto *unbiased=static_cast<const char *>(out->src[2]->data);
    struct Candidate { int id; float score; };
    thread_local std::vector<Candidate> candidates;
    if(candidates.capacity()<rba_cap+512)candidates.reserve(rba_cap+512);
    constexpr uint8_t resident=1,nominated=2;
    thread_local std::vector<uint8_t> membership;
    thread_local std::vector<uint64_t> resident_bits;
    // Archive admission IDs are dense. Keep membership in a byte per key plus a
    // 64-bit word bitset for O(N/64) sorted plan emission without std::sort,
    // and retain the chronological eviction vector for exact LRU order.
    const size_t required=std::max(size_t(out->src[0]->ne[0]),size_t(order.empty()?0:
        *std::max_element(order.begin(),order.end())+1));
    membership.assign(required,0);
    resident_bits.assign((required+63)/64,0ULL);
    for(int id:order){
        membership[id]=resident;
        resident_bits[size_t(id)>>6]|=1ULL<<(id&63);
    }
    for(int row=0;row<out->ne[1];++row){
        const int pos=positions[row],blocks=pos/4;
        GGML_ASSERT(blocks>=pools && blocks<=out->src[0]->ne[0]);
        const auto *raw=reinterpret_cast<const float *>(static_cast<const char *>(out->src[0]->data)+row*out->src[0]->nb[1]);
        float bonus;
        if(out->src[3]){
            const auto *moments=reinterpret_cast<const float *>(static_cast<const char *>(out->src[3]->data)+row*out->src[3]->nb[1]);
            const float mean=moments[0]/blocks;
            const float variance=std::max(0.f,moments[1]/blocks-mean*mean);
            bonus=rba_bias*std::sqrt(variance);
        }else{
            const double mean=std::accumulate(raw,raw+blocks,0.)/blocks;
            double variance=0;
            for(int key=0;key<blocks;++key){
                const double difference=raw[key]-mean;
                variance+=difference*difference;
            }
            bonus=rba_bias*std::sqrt(variance/blocks);
        }
        bool clipped=false;
        float min_top_unbiased=INFINITY;
        const auto *top=reinterpret_cast<const int *>(unbiased+row*out->src[2]->nb[1]);
        for(int k=0;k<512;++k){
            const int id=top[k];
            if(id<0 || id>=blocks){clipped=true;continue;}
            const float s=raw[id];
            if(s<min_top_unbiased)min_top_unbiased=s;
        }
        candidates.clear();
        if(!clipped && std::isfinite(min_top_unbiased) && bonus>=0.f){
            // Every one of the 512 distinct top[k] blocks has biased score >= min_top_unbiased,
            // so no block with biased score < min_top_unbiased can enter the top 512.
            const float min_res_raw=min_top_unbiased-bonus;
            const size_t n_words=std::min(resident_bits.size(),size_t(blocks+63)/64);
            for(size_t w_idx=0;w_idx<n_words;++w_idx){
                uint64_t w=resident_bits[w_idx];
                while(w){
                    const int bit=__builtin_ctzll(w);
                    w&=w-1;
                    const int id=int((w_idx<<6)+size_t(bit));
                    if(id>=blocks)break;
                    const float r=raw[id];
                    if(r>=min_res_raw){
                        const float bs=r+bonus;
                        if(bs>=min_top_unbiased)candidates.push_back({id,bs});
                    }
                }
            }
            for(int k=0;k<512;++k){
                const int id=top[k];
                if(!(membership[id]&resident))candidates.push_back({id,raw[id]});
            }
            if(candidates.size()<512){
                candidates.clear();
                for(int id:order)if(id<blocks)candidates.push_back({id,raw[id]+bonus});
                for(int k=0;k<512;++k){
                    const int id=top[k];
                    if(!(membership[id]&resident))candidates.push_back({id,raw[id]});
                }
            }
        }else if(clipped){
            // The current row can complete one live pool. It contributes to
            // attention, but cannot participate in the earlier admission.
            for(int id=0;id<blocks;++id)candidates.push_back({id,raw[id]+((membership[id]&resident)?bonus:0.f)});
        }else{
            for(int id:order)if(id<blocks)candidates.push_back({id,raw[id]+bonus});
            for(int k=0;k<512;++k){
                const int id=top[k];
                if(!(membership[id]&resident))candidates.push_back({id,raw[id]});
            }
        }
        GGML_ASSERT(candidates.size()>=512);
        const auto better=[](const Candidate &a,const Candidate &b){
            return a.score==b.score?a.id<b.id:a.score>b.score;
        };
        if(candidates.size()>512)std::nth_element(candidates.begin(),candidates.begin()+512,candidates.end(),better);
        candidates.resize(512);
        std::sort(candidates.begin(),candidates.end(),[](const Candidate &a,const Candidate &b){return a.id<b.id;});
        if(getenv("MILLIE_MTP_BATCH_RBA_AUDIT")){
            std::vector<float> reference(raw,raw+blocks);
            for(int id:order)if(id<blocks)reference[id]+=bonus;
            const auto expected=rba_oracle_top(reference.data(),blocks,{});
            for(int k=0;k<512;++k)GGML_ASSERT(expected[k]==candidates[k].id);
        }
        for(const auto &candidate:candidates)membership[candidate.id]|=nominated;
        order.erase(std::remove_if(order.begin(),order.end(),[&](int id){return membership[id]&nominated;}),order.end());
        for(const auto &candidate:candidates){
            if(membership[candidate.id]&resident){
                order.push_back(candidate.id);
                membership[candidate.id]=resident;
            }
        }
        for(const auto &candidate:candidates){
            if(membership[candidate.id]&nominated){
                order.push_back(candidate.id);
                membership[candidate.id]=resident;
                resident_bits[size_t(candidate.id)>>6]|=1ULL<<(candidate.id&63);
            }
        }
        if(order.size()>rba_cap){
            const auto displaced=order.end()-rba_cap;
            for(auto it=order.begin();it!=displaced;++it){
                const int old=*it;
                membership[old]=0;
                resident_bits[size_t(old)>>6]&=~(1ULL<<(old&63));
            }
            order.erase(order.begin(),displaced);
        }
        auto *plan=reinterpret_cast<int *>(static_cast<char *>(out->data)+row*out->nb[1]);
        plan[0]=pos;
        int out_n=0;
        for(size_t w_idx=0;w_idx<resident_bits.size();++w_idx){
            uint64_t w=resident_bits[w_idx];
            while(w){
                const int bit=__builtin_ctzll(w);
                plan[2+out_n++]=int((w_idx<<6)+size_t(bit));
                w&=w-1;
            }
        }
        GGML_ASSERT(out_n==int(order.size()));
        plan[1]=out_n;
        if(pos%4==3)plan[2+plan[1]++]=pos/4;
        auto &prov=l.provisional_rba[size_t(row)];
        prov.position=pos;
        prov.ages.assign(order.begin(),order.end());
        l.provisional_rba_count=row+1;
    }
}
static void rba_active(ggml_tensor *out,int ith,int,void *ctx){
    if(ith)return;
    auto &l=*static_cast<layer*>(ctx);
    auto &state=*l.rba;
    const int64_t start=ggml_time_us();
    const int pos=*(const int*)out->src[1]->data;
    GGML_ASSERT(pos==state.position && *(const int*)out->src[2]->data==pos);
    const float *scores=(const float*)out->src[0]->data;
    thread_local std::vector<int> ids;ids.clear();
    if(out->src[2]->ne[0]>1){
        const auto *plan=(const int*)out->src[2]->data;
        const int count=plan[1];
        GGML_ASSERT(count>=512 && count<=rba_capacity_blocks()+1);
        ids.resize(count);std::iota(ids.begin(),ids.end(),0);
        auto better=[&](int a,int b){return scores[a]==scores[b]?plan[2+a]<plan[2+b]:scores[a]>scores[b];};
        if(count>512)std::nth_element(ids.begin(),ids.begin()+512,ids.end(),better);
        ids.resize(512);for(int &id:ids)id=plan[2+id];
        std::sort(ids.begin(),ids.end());
        if(out->src[3]){
            const auto *full=(const float*)out->src[3]->data;
            const int completed=(pos+1)/4;
            std::vector<uint8_t> eligible(completed);
            for(int id:state.oracle_order)eligible[id]=1;
            if(pos%4==3)eligible.back()=1;
            const auto expected=rba_oracle_top(full,completed,eligible);
            if(ids!=expected){
                for(int j=0;j<count;++j){
                    const int id=plan[2+j];
                    if(scores[j]!=full[id]){printf("rba_score_mismatch pos=%d layer=%td id=%d compact=%.9g full=%.9g\n",pos,&l-layers.data(),id,scores[j],full[id]);break;}
                }
                throw std::runtime_error("resident top 512 diverged from full masked scores");
            }
            ++state.verified_reranks;
        }
    }else{
    for(const auto &entry:state.resident)ids.push_back(entry.first);
    if(pos%4==3)ids.push_back(pos/4);
    rba_top(ids,scores);
    if(getenv("PHONE_CHECK_RBA")){
        const int completed=(pos+1)/4;
        std::vector<uint8_t> eligible(completed);
        for(int id:state.oracle_order)eligible[id]=1;
        if(pos%4==3)eligible.back()=1;
        GGML_ASSERT(ids==rba_oracle_top(scores,completed,eligible));
        ++state.verified_reranks;
    }
    }
    CC_SHA256_Update(&state.active_trace,ids.data(),512*sizeof(int));
    const int64_t ranked=ggml_time_us();
    state.ranking_us+=ranked-start;
    memcpy(out->data,ids.data(),512*sizeof(int));
    if(state.fetch.valid())state.fetch.get();
    state.exposed_us+=ggml_time_us()-ranked;
}
static void select_resident_rows(ggml_tensor *dst,layer &l){
    auto &state=*l.rba;
    const int cap=dst->op_params[8],stride=dst->op_params[10];
    auto *mask=(ggml_fp16_t*)dst->data;
    auto *active=(int32_t*)(mask+cap);
    const bool list_only=dst->op_params[12]==3;
    if(!list_only)std::fill_n(mask,cap,ggml_fp32_to_fp16(-INFINITY));
    std::fill_n(active,stride,-1);
    const auto *top=(const int*)dst->src[0]->data;
    const auto *k=dst->src[1],*v=dst->src[2],*members=dst->src[3],*tail=dst->src[4],*visible=dst->src[5];
    GGML_ASSERT(dst->src[0]->ne[0]==512 && dst->src[0]->ne[1]==1 && stride>=2051);
    int count=0,local=0,historical=0;
    unsigned bins[4]={};
    auto append=[&](int row){GGML_ASSERT(row>=0 && row<cap);if(!list_only)mask[row]=0;active[count++]=row;};
    const size_t b=l.row_bytes;
    auto copy_live=[&](int cell,int row){
        GGML_ASSERT(cell>=0 && cell<k->ne[2]);
        memcpy(state.bank+row*b,(const uint8_t*)k->data+cell*k->nb[2],b);
        memcpy(state.bank+(row+4)*b,(const uint8_t*)v->data+cell*v->nb[2],b);
        append(row);
    };
    const int rba_cap=rba_capacity_blocks();
    for(int j=0;j<512;++j){
        const int id=top[j];
        GGML_ASSERT(id>=0 && (!j || id>top[j-1]));
        if(id<pools){
            const int slot=state.physical_slots.at(id);
            GGML_ASSERT(slot>=0 && slot<rba_cap);
            for(int r=0;r<4;++r)append(8*slot+r);
            ++bins[int(int64_t(id)*4/pools)];++historical;
        }else{
            const int block=id-pools;
            GGML_ASSERT(block<members->ne[1] && ((const ggml_fp16_t*)visible->data)[block]==0);
            int row=8*(rba_cap+local++);
            for(int r=0;r<4;++r)copy_live(((const int*)members->data)[4*block+r],row+r);
        }
    }
    const int newest=8*(rba_cap+local);
    const int *cells=(const int*)tail->data;
    for(int j=int(tail->ne[0])-1,r=0;j>=0;--j){
        if(cells[j]>=0 && cells[j]<k->ne[2])copy_live(cells[j],newest+r++);
    }
    GGML_ASSERT(count>=2048 && count<=2051);
    if(historical){first_pool=std::min(first_pool.load(),top[0]);last_pool=std::max(last_pool.load(),top[historical-1]);}
    for(int i=0;i<4;++i)quartiles[i]+=bins[i];
    state.used+=historical;
}
static void load_restored_rba_records(layer &l,const int *active,int budget,bool stable,bool overlap){
    auto &state=*l.rba;
    if(!overlap && state.fetch.valid())state.fetch.get();
    std::vector<std::pair<int,uint8_t *>> missing;
    const size_t bytes=8*l.row_bytes;
    for(int i=0;i<budget;++i){
        const int id=active[i];
        if(id>=pools)continue;
        if(stable && size_t(id)<l.bank_slot.size() && l.bank_slot[id]>=0)continue;
        auto &item=state.resident.at(id);
        if(item.payload)continue;
        assign_rba_payload(state,item,id,bytes);missing.emplace_back(id,item.payload);
    }
    if(!missing.empty()){
        std::sort(missing.begin(),missing.end(),[](const auto &a,const auto &b){return a.first<b.first;});
        const auto stats=read_grouped_kv(l.fd,missing.size(),bytes,[&](size_t i){return missing[i].first;},
            [&](size_t i){return missing[i].second;},
            [&](size_t i,const uint8_t *src){memcpy(missing[i].second,src,bytes);});
        state.loads+=missing.size();state.file_calls+=stats.first;state.file_bytes+=stats.second;
        phase_source_bytes[1]+=missing.size()*bytes;read_calls+=stats.first;read_bytes+=stats.second;
    }
}
struct prefill_layer_archive {
    ggml_context *ctx=nullptr;
    ggml_backend_buffer_t buffer=nullptr;
    ggml_tensor *tensor=nullptr;
    std::unique_ptr<uint8_t[]> prefetch_buf;
    size_t prefetch_cap=0;
    size_t prefetch_bytes=0;
    int prefetch_fd=-1;
    dispatch_group_t prefetch_group=nullptr;
    struct read_lane { int fd; uint8_t *dst; size_t bytes; int lane; int n_lanes; };
    std::array<read_lane,6> lanes{};

    void wait_prefetch(){
        if(prefetch_group && prefetch_fd>=0){
            dispatch_group_wait(prefetch_group,DISPATCH_TIME_FOREVER);
        }
    }
    void cancel_prefetch(){
        wait_prefetch();
        prefetch_fd=-1;
        prefetch_bytes=0;
    }
    void start_prefetch(int fd,size_t bytes){
        cancel_prefetch();
        if(fd<0 || !bytes || bytes>384ULL*1024*1024)return;
        if(bytes>prefetch_cap){
#if TARGET_OS_IPHONE
            const size_t extra=bytes-prefetch_cap;
            if(os_proc_available_memory()<extra+(960ULL<<20))return;
#endif
            prefetch_buf.reset();
            prefetch_cap=0;
            prefetch_buf.reset(new(std::nothrow) uint8_t[bytes]);
            if(!prefetch_buf)return;
            prefetch_cap=bytes;
        }
        if(!prefetch_group)prefetch_group=dispatch_group_create();
        prefetch_fd=fd;
        prefetch_bytes=bytes;
        constexpr size_t chunk=4*1024*1024;
        const int total_chunks=int((bytes+chunk-1)/chunk);
        const int n_lanes=std::min(4,std::max(1,total_chunks));
        for(int i=0;i<n_lanes;++i){
            lanes[i]={fd,prefetch_buf.get(),bytes,i,n_lanes};
            dispatch_group_async_f(prefetch_group,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&lanes[i],[](void *arg){
                const auto &w=*static_cast<read_lane *>(arg);
                constexpr size_t c=4*1024*1024;
                const size_t n_chunks=(w.bytes+c-1)/c;
                for(size_t idx=size_t(w.lane);idx<n_chunks;idx+=size_t(w.n_lanes)){
                    const size_t off=idx*c;
                    transfer(w.fd,w.dst+off,std::min(c,w.bytes-off),off_t(off),false);
                    ++read_calls;
                }
            });
        }
    }
    bool consume_prefetch(int fd,uint8_t *dst,size_t bytes){
        if(prefetch_fd!=fd || prefetch_bytes!=bytes)return false;
        wait_prefetch();
        prefetch_fd=-1;
        prefetch_bytes=0;
        constexpr size_t copy_chunk=16*1024*1024;
        const size_t n_chunks=(bytes+copy_chunk-1)/copy_chunk;
        if(n_chunks<=1){
            memcpy(dst,prefetch_buf.get(),bytes);
        }else{
            struct copy_ctx { const uint8_t *src; uint8_t *dst; size_t bytes; };
            copy_ctx cc{prefetch_buf.get(),dst,bytes};
            dispatch_apply_f(n_chunks,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&cc,[](void *arg,size_t idx){
                const auto &c=*static_cast<copy_ctx *>(arg);
                const size_t off=idx*(16*1024*1024);
                memcpy(c.dst+off,c.src+off,std::min<size_t>(16*1024*1024,c.bytes-off));
            });
        }
        return true;
    }
    void release(){
        cancel_prefetch();
        if(prefetch_group){dispatch_release(prefetch_group);prefetch_group=nullptr;}
        prefetch_buf.reset();
        prefetch_cap=0;
        if(buffer)ggml_backend_buffer_free(buffer);
        if(ctx)ggml_free(ctx);
        *this={};
    }
};
static prefill_layer_archive prefill_archive;
static uint64_t prefill_archive_loads=0;

static ggml_tensor *prefill_archive_bank(int features,int rows){
    if(prefill_archive.tensor){
        GGML_ASSERT(prefill_archive.tensor->ne[0]==features && prefill_archive.tensor->ne[1]>=rows+4);
        return prefill_archive.tensor;
    }
    auto *gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    prefill_archive.ctx=ggml_init({4*ggml_tensor_overhead(),nullptr,true});
    prefill_archive.tensor=ggml_new_tensor_2d(prefill_archive.ctx,GGML_TYPE_Q8_0,features,rows+4);
    prefill_archive.buffer=ggml_backend_alloc_ctx_tensors_from_buft(prefill_archive.ctx,ggml_backend_dev_buffer_type(gpu));
    if(!prefill_archive.buffer || !host_readable(prefill_archive.tensor)){
        prefill_archive.release();
        throw std::runtime_error("Cannot allocate the packed prefill archive");
    }
    return prefill_archive.tensor;
}

static void prepare_prefill_layer_archive(ggml_tensor *dst,int ith,int nth,void *userdata){
    GGML_ASSERT(ith==0 && nth==1);
    const auto &l=*static_cast<layer *>(userdata);
    const auto *top=dst->src[0],*k=dst->src[1],*v=dst->src[2],*members=dst->src[3],*tail=dst->src[4],*visible=dst->src[5];
    const int queries=top->ne[1],budget=top->ne[0],chunk=dst->op_params[8],stride=dst->op_params[10];
    const int mask_rows=dst->op_params[7],nk=k->ne[2];
    const size_t row_bytes=l.row_bytes,record_bytes=8*row_bytes;
    auto *bank=static_cast<uint8_t *>(prefill_archive.tensor->data);
    GGML_ASSERT(chunk>0 && stride>=4*budget+tail->ne[0] && record_bytes*size_t(pools)<=l.kv_bytes);
    const auto start=ggml_time_us();
    const auto tops=[&](size_t t){return reinterpret_cast<const int *>(static_cast<const char *>(top->data)+t*top->nb[1]);};
    // Keep the disk order in the final Metal buffer. A layer uses the same
    // packed K/V until all of its query tiles have finished.
    const size_t bytes=size_t(pools)*record_bytes;
    if(!prefill_archive.consume_prefetch(l.fd,bank,bytes) && bytes>0){
        constexpr size_t read_chunk=4*1024*1024;
        const size_t n_chunks=(bytes+read_chunk-1)/read_chunk;
        const size_t n_lanes=std::min<size_t>(6,n_chunks);
        if(n_lanes<=1){
            transfer(l.fd,bank,bytes,0,false);
            ++read_calls;
        }else{
            struct direct_read_ctx { int fd; uint8_t *dst; size_t bytes; size_t n_chunks; size_t n_lanes; };
            direct_read_ctx rc{l.fd,bank,bytes,n_chunks,n_lanes};
            dispatch_apply_f(n_lanes,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&rc,[](void *arg,size_t lane){
                const auto &r=*static_cast<direct_read_ctx *>(arg);
                constexpr size_t c=4*1024*1024;
                for(size_t idx=lane;idx<r.n_chunks;idx+=r.n_lanes){
                    const size_t off=idx*c;
                    transfer(r.fd,r.dst+off,std::min(c,r.bytes-off),off_t(off),false);
                    ++read_calls;
                }
            });
        }
    }
    ++prefill_archive_loads;
    read_bytes+=bytes;
    phase_source_bytes[0]+=bytes;
    const auto *map=static_cast<const int *>(members->data);
    const int member_rows=4*members->ne[1];
    std::vector<int> local_cells(map,map+member_rows);
    std::vector<int> rank(nk,-1);
    for(int i=0;i<member_rows;++i)if(map[i]>=0 && map[i]<nk)rank[map[i]]=i;
    auto tails=[&](size_t t){return reinterpret_cast<const int *>(static_cast<const char *>(tail->data)+t*tail->nb[1]);};
    for(int t=0;t<queries;++t)for(int j=int(tail->ne[0])-1;j>=0;--j){
        const int cell=tails(t)[j];
        if(cell>=0 && cell<nk && rank[cell]<0){
            rank[cell]=local_cells.size();
            local_cells.push_back(cell);
        }
    }
    auto local_row=[&](int rank){return 8*(pools+rank/4)+rank%4;};
    GGML_ASSERT(local_cells.empty() || local_row(local_cells.size()-1)+4<prefill_archive.tensor->ne[1]);
    for(size_t i=0;i<local_cells.size();++i){
        const int cell=local_cells[i],row=local_row(i);
        auto *key=bank+row*row_bytes;
        auto *value=key+4*row_bytes;
        if(cell>=0 && cell<nk){
            memcpy(key,static_cast<const char *>(k->data)+cell*k->nb[2],row_bytes);
            memcpy(value,static_cast<const char *>(v->data)+cell*v->nb[2],row_bytes);
        }else{
            memset(key,0,row_bytes);
            memset(value,0,row_bytes);
        }
    }
    auto *side=static_cast<ggml_fp16_t *>(dst->data);
    auto prepare_tile=[&](size_t tile){
        const int first=tile*chunk,nt=std::min(chunk,queries-first);
        auto *mask=side+size_t(first)*(mask_rows+2*stride);
        auto *indices=reinterpret_cast<int *>(mask+nt*mask_rows);
        std::fill_n(indices,nt*stride,-1);
        for(int t=0;t<nt;++t){
            const auto *seen=reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(visible->data)+(first+t)*visible->nb[1]);
            auto *rows=indices+t*stride;
            int count=0;
            for(int j=0;j<budget;++j){
                const int id=tops(first+t)[j];
                GGML_ASSERT(id>=0);
                if(id<pools){
                    const int file_id=archive_address(id);
                    for(int a=0;a<4;++a)rows[count++]=8*file_id+a;
                }else if(id-pools<members->ne[1] && seen[id-pools]==0){
                    for(int a=0;a<4;++a)rows[count++]=local_row(4*(id-pools)+a);
                }
            }
            for(int j=0;j<tail->ne[0];++j){
                const int cell=tails(first+t)[j];
                if(cell>=0 && cell<nk)rows[count++]=local_row(rank[cell]);
            }
            GGML_ASSERT(count<=stride);
            if(!std::is_sorted(rows,rows+count))std::sort(rows,rows+count);
            std::fill(std::unique(rows,rows+count),rows+count,-1);
        }
    };
    dispatch_apply_f((queries+chunk-1)/chunk,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&prepare_tile,
        [](void *fn,size_t i){(*static_cast<decltype(prepare_tile)*>(fn))(i);});
    const ptrdiff_t cur_idx=&l-layers.data();
    if(cur_idx>=0 && size_t(cur_idx)<layers.size()){
        for(size_t next_idx=size_t(cur_idx)+1;next_idx<layers.size();++next_idx){
            const auto &nl=layers[next_idx];
            if(nl.fd>=0 && !nl.disk_record_bytes &&
               (!nl.physical_pools || nl.physical_pools==pools) &&
               nl.row_bytes==row_bytes && bytes<=nl.kv_bytes){
                prefill_archive.start_prefetch(nl.fd,bytes);
                break;
            }
        }
    }
    const auto elapsed=ggml_time_us()-start;
    gather_us+=elapsed;
    phase_gather_us[0]+=elapsed;
    ++phase_calls[0];
}

static void gather_union(ggml_tensor *dst,layer &l){
    const int stable=dst->op_params[13];
    const bool interleaved=dst->op_params[14]!=0;
    const auto *const *sources=dst->src+stable;
    const auto *top=sources[0],*k=sources[1],*v=sources[2],*members=sources[3],*tail=sources[4],*visible=sources[5];
    const int nt=top->ne[1],cap=dst->op_params[8],nk=k->ne[2],budget=top->ne[0];
    selected_archive_reads *selection=nullptr;
    if(nt==1 && l.rba && getenv("PHONE_GENERATING_RBA") && getenv("PHONE_RBA_DEVICE_RERANK")){
        GGML_ASSERT(budget==512 && top->type==GGML_TYPE_I32);
        CC_SHA256_Update(&l.rba->active_trace,top->data,budget*sizeof(int));
        const int64_t start=ggml_time_us();
        if(l.rba->fetch.valid()){
            if(stable && getenv("PHONE_RBA_PRIORITY_READS") && l.rba->selected_reads){
                selection=l.rba->selected_reads.get();
                selection->prioritize(static_cast<const int *>(top->data),budget,l.bank_slot);
            }else l.rba->fetch.get();
        }
        l.rba->exposed_us+=ggml_time_us()-start;
    }
    if(nt==1 && l.rba && l.rba->lazy_restore && getenv("PHONE_GENERATING_RBA"))
        load_restored_rba_records(l,static_cast<const int *>(top->data),budget,stable,selection!=nullptr);
    if(dst->op_params[9]==-1 && getenv("PHONE_RBA_FLAT_ROWS")){
        select_resident_rows(dst,l);
        return;
    }
    const size_t plane_bytes=cap*dst->nb[1];
    const int *map=(const int*)members->data;
    struct entry {uint64_t mask[4]={};int cell[4]={-1,-1,-1,-1};size_t offset=0;};
    const size_t words=(size_t(nt)+63)/64;
    thread_local std::vector<uint64_t> extra_masks;
    extra_masks.clear();
    auto word=[&](entry &group,int lane,size_t index)->uint64_t & {
        if(index==0)return group.mask[lane];
        return extra_masks[group.offset+4*(index-1)+lane];
    };
    // Reuse the lookup across layers. Reset only touched IDs, so a million
    // token history costs one lookup per selected pool and no full-table clear.
    thread_local std::vector<int> slots;
    thread_local std::vector<std::pair<int,entry>> groups;
    const size_t max_groups=size_t(pools)+members->ne[1]+2;
    if(slots.size()<max_groups)slots.resize(max_groups,-1);
    groups.clear();
    auto select=[&](int id)->entry &{
        GGML_ASSERT(id>=0 && size_t(id)<max_groups);
        int &slot=slots[id];
        if(slot<0){
            slot=int(groups.size());groups.emplace_back(id,entry{});
            groups.back().second.offset=extra_masks.size();
            if(words>1)extra_masks.resize(extra_masks.size()+4*(words-1),0);
        }
        return groups[slot].second;
    };
    thread_local std::vector<int> rank;rank.assign(nk,-1);int next=0;
    for(int i=0;i<members->ne[1]*4;++i)if(map[i]>=0 && map[i]<nk){rank[map[i]]=i;next=i+1;}
    uint64_t searched[4]={};
    for(int t=0;t<nt;++t){
        const uint64_t bit=UINT64_C(1)<<(t%64);
        for(int j=0;j<budget;++j){
            int id=((int*)((char*)top->data+t*top->nb[1]))[j];
            if(id<pools){
                id=archive_address(id);++searched[int(int64_t(id)*4/pools)];
                auto &g=select(id);
                for(int a=0;a<4;++a)word(g,a,t/64)|=bit;
            }else{
                int p=id-pools;if(p>=members->ne[1])continue;GGML_ASSERT(p>=0);
                if(((const ggml_fp16_t *)((char*)visible->data+t*visible->nb[1]))[p]!=0)continue;
                auto &g=select(id);
                for(int a=0;a<4;++a){word(g,a,t/64)|=bit;g.cell[a]=map[4*p+a];}
            }
        }
        const int *tail_ids=(const int*)((char*)tail->data+t*tail->nb[1]);
        for(int j=int(tail->ne[0])-1;j>=0;--j){
            int cell=tail_ids[j];if(cell<0 || cell>=nk)continue;
            if(rank[cell]<0)rank[cell]=next++;
            int pos=rank[cell];auto &g=select(pools+pos/4);
            word(g,pos%4,t/64)|=bit;g.cell[pos%4]=cell;
        }
    }
    for(int i=0;i<4;++i)quartiles[i]+=searched[i];
    const size_t b=l.row_bytes,record=8*b;
    const int mask_rows=interleaved?2*cap:cap;
    const bool resident_view=dst->op_params[9]==-1;
    auto *out=resident_view?l.rba->bank:(uint8_t*)dst->data;
    auto *m=resident_view?(ggml_fp16_t*)dst->data:(ggml_fp16_t*)(out+2*plane_bytes+(interleaved?4*b:0));
    const bool list_only=dst->op_params[12]==3;
    if(!list_only)std::fill_n(m,nt*mask_rows,ggml_fp32_to_fp16(-INFINITY));
    int list_stride=dst->op_params[10];
    auto *indices=reinterpret_cast<int *>(m+nt*mask_rows);
    thread_local std::vector<int> counts;
    counts.assign(nt,0);
    if(list_stride)std::fill_n(indices,list_stride*nt,-1);
    struct io_request {int id,slot;int saved=-1;bool hit=false,last_query=false;};
    thread_local std::vector<io_request> request_storage;
    // Dispatch workers must see the submitting thread's selected records.
    // Capturing a reference also keeps reusable storage local to each caller.
    auto &io=request_storage;
    io.clear();io.reserve(groups.size());
    bool absolute=dst->op_params[9]>0;
    const bool compact_writes=getenv("PHONE_HISTORY_SKIP_OVERWRITE")!=nullptr;
    auto clear_rows=[&](int from,int to){
        if(to>from){
            memset(out+from*b,0,(to-from)*b);
            memset(out+plane_bytes+from*b,0,(to-from)*b);
        }
    };
    // A precomputed row list addresses only initialized KV. The poison mode
    // exercises this same contract with NaNs in every omitted location.
    const int sparse_padding=dst->op_params[12];
    if(absolute && sparse_padding==2)memset(out,0xff,2*plane_bytes);
    else if(absolute && !sparse_padding && !compact_writes)memset(out,0,2*plane_bytes);
    // For a dense selection the existing slot table already indexes chronological
    // order. Keep the sparse path proportional to the selection at long context.
    const bool dense=nt>1 && groups.size()*8>=max_groups;
    thread_local std::vector<int> ordered_slots;
    if(dense){
        ordered_slots.clear();
        ordered_slots.reserve(groups.size());
        for(size_t id=0;id<max_groups;++id){
            if(slots[id]<0)continue;
            ordered_slots.push_back(slots[id]);
            slots[id]=-1;
        }
        GGML_ASSERT(ordered_slots.size()==groups.size());
    }else{
        for(const auto &g:groups)slots[g.first]=-1;
        std::sort(groups.begin(),groups.end(),[](const auto &a,const auto &b){return a.first<b.first;});
    }
    thread_local std::vector<uint8_t> claimed,rba_protected;
    const int grouped_width=getenv("PHONE_BATCH_RBA_WIDTH_FIVE")?5:4;
    const bool grouped_verification=nt>=2 && nt<=grouped_width && getenv("PHONE_BATCH_RBA_GROUPED_KV");
    if(stable){
        GGML_ASSERT(!absolute && (nt==1 || nt==4 || grouped_verification) && list_stride && cap/4>=budget*nt+nt);
        claimed.assign(cap/4,0);
        rba_protected.assign(cap/4,0);
        if(l.bank_address && l.bank_address!=out)throw std::runtime_error("streaming decode KV buffer moved");
        l.bank_address=out;
        if(l.bank_owner.empty())l.bank_owner.assign(claimed.size(),-1);
        GGML_ASSERT(l.bank_owner.size()==claimed.size());
        if(l.bank_slot.size()<size_t(pools))l.bank_slot.resize(pools,-1);
        for(const auto &g:groups)if(g.first<pools && l.bank_slot[g.first]>=0)claimed[l.bank_slot[g.first]]=1;
        if(l.provisional_rba_count>0){
            for(int id:l.provisional_rba[size_t(l.provisional_rba_count-1)].ages)
                if(id>=0 && size_t(id)<l.bank_slot.size() && l.bank_slot[id]>=0)
                    rba_protected[l.bank_slot[id]]=1;
        }else if(l.rba){
            for(int id:l.rba->ages)
                if(id>=0 && size_t(id)<l.bank_slot.size() && l.bank_slot[id]>=0)
                    rba_protected[l.bank_slot[id]]=1;
        }
    }
    uint64_t bank_hits=0;
    const int rba_cap=rba_capacity_blocks();
    int cursor=0,local_slots=0;
    int scan_unprot_rem=stable?int(claimed.size()):0;
    int scan_any_rem=stable?int(claimed.size()):0;
    for(size_t i=0;i<groups.size();++i){
        auto &g=groups[dense?ordered_slots[i]:i];
        if(absolute){
            if(compact_writes && !sparse_padding)clear_rows(cursor,4*g.first);
            cursor=4*g.first;
        }
        bool already_loaded=false;
        if(resident_view){
            if(g.first<pools){
                const uint8_t *payload=l.rba->resident.at(g.first).payload;
                GGML_ASSERT(payload && payload>=out && payload<out+size_t(rba_cap)*record);
                cursor=int((payload-out)/b);
                GGML_ASSERT(cursor%8==0);
                ++l.rba->used;already_loaded=true;
                first_pool=std::min(first_pool.load(),g.first);last_pool=std::max(last_pool.load(),g.first);
            }else cursor=8*(rba_cap+local_slots++);
        }
        if(stable){
            const bool archived=g.first<pools;
            int slot=archived?l.bank_slot[g.first]:-1;
            if(slot>=0){already_loaded=true;++bank_hits;}
            else{
                const int n_slots=int(claimed.size());
                while(scan_unprot_rem>0 && (claimed[l.bank_clock] || rba_protected[l.bank_clock])){
                    l.bank_clock=(l.bank_clock+1==n_slots)?0:(l.bank_clock+1);
                    --scan_unprot_rem;
                }
                if(scan_unprot_rem>0){
                    --scan_unprot_rem;
                }else{
                    while(scan_any_rem>0 && claimed[l.bank_clock]){
                        l.bank_clock=(l.bank_clock+1==n_slots)?0:(l.bank_clock+1);
                        --scan_any_rem;
                    }
                    GGML_ASSERT(scan_any_rem>0);
                    --scan_any_rem;
                }
                slot=l.bank_clock;
                l.bank_clock=(slot+1==n_slots)?0:(slot+1);
                claimed[slot]=1;
                if(l.bank_owner[slot]>=0)l.bank_slot[l.bank_owner[slot]]=-1;
                l.bank_owner[slot]=archived?g.first:-1;
                if(archived)l.bank_slot[g.first]=slot;
            }
            cursor=4*slot;
        }
        GGML_ASSERT(cursor+4<=cap);
        if(g.first<pools && !already_loaded){
            io.push_back({g.first,cursor,-1,false,(word(g.second,0,(nt-1)/64) & (UINT64_C(1)<<((nt-1)%64)))!=0});
        }
        for(int a=0;a<4;++a){
            int row=(interleaved?2*cursor:cursor)+a;
            if(g.first>=pools){
                int cell=g.second.cell[a];
                auto *value_row=out+row*b+((interleaved || resident_view)?4*b:plane_bytes);
                if(cell>=0){
                    memcpy(out+row*b,(char*)k->data+cell*k->nb[2],b);
                    memcpy(value_row,(char*)v->data+cell*v->nb[2],b);
                }else{
                    memset(out+row*b,0,b);memset(value_row,0,b);
                }
            }
            for(size_t wi=0;wi<words;++wi){
                for(uint64_t bits=word(g.second,a,wi);bits;bits&=bits-1){
                    const size_t t=wi*64+__builtin_ctzll(bits);
                    if(!list_only)m[t*mask_rows+row]=0;
                    if(list_stride){
                        GGML_ASSERT(counts[t]<4*budget+3);
                        indices[t*list_stride+counts[t]++]=row;
                    }
                }
            }
        }
        cursor+=4;
    }
    if(resident_view){
        GGML_ASSERT(io.empty() && local_slots<=513 && counts[0]>=2048 && counts[0]<=2051);
        return;
    }
    if(!io.empty()){
        first_pool=std::min(first_pool.load(),io.front().id);
        last_pool=std::max(last_pool.load(),io.back().id);
    }
    if(bank_hits){hits+=bank_hits;bank_reuses+=bank_hits;phase_records_reused[nt==1]+=bank_hits;}
    if(interleaved){
        if(!stable && (!sparse_padding || sparse_padding==2)){
            const size_t unused_rows=2*(cap-cursor)+4;
            memset(out+2*cursor*b,sparse_padding==2?0xff:0,unused_rows*b);
        }
        static bool shown=false;if(!shown){shown=true;puts(k->type==GGML_TYPE_Q8_0?"archive_interleaved_q8=1":"archive_interleaved_fp16=1");}
    }else if(!stable && !sparse_padding && (compact_writes || !absolute))clear_rows(cursor,cap);
    if(!interleaved && !stable && !absolute && sparse_padding==2){
        memset(out+cursor*b,0xff,(cap-cursor)*b);memset(out+plane_bytes+cursor*b,0xff,(cap-cursor)*b);
    }
    if(sparse_padding){static bool seen=false;if(!seen){seen=true;printf("archive_sparse_padding_mode=%d\n",sparse_padding);}}
    int *gpu_flags=dst->op_params[11]?reinterpret_cast<int*>(out+dst->op_params[11]):nullptr;
    if(gpu_flags){
        std::fill_n(gpu_flags,cap/4,0);
        size_t prefix_records=0;
        for(const auto &r:io){
            const int physical=l.physical_pools?r.id%l.physical_pools:r.id;
            if(!l.metal_prefix_pools)gpu_flags[r.slot/4]=1;
            else if(physical<l.metal_prefix_pools){gpu_flags[r.slot/4]=physical+1;++prefix_records;}
        }
        if(prefix_records)prefix_gpu_reads+=prefix_records*(l.disk_record_bytes?l.disk_record_bytes:record);
        if(!l.disk_record_bytes && prefix_records==io.size())return;
    }
#if defined(__aarch64__)
    const bool reuse_selection=use_selected_cache(nt) && !(nt==1 && l.rba && getenv("PHONE_GENERATING_RBA")) && !l.sets && (!gpu_flags || l.metal_prefix_pools) &&
                              l.mapped_kv!=MAP_FAILED && (!l.physical_pools || l.physical_pools==pools);
    if(reuse_selection){
        const int prefix_pools=gpu_flags?l.metal_prefix_pools:0;
        const int limit=l.selected_limit;
        if(l.selected_slots.size()<size_t(pools))l.selected_slots.resize(pools,-1);
        if(l.selected_ids.empty()){
            l.selected_ids.assign(limit,-1);
            l.selected_records.resize(limit*record);
        }
        thread_local std::vector<uint8_t> retained;
        retained.assign(limit,0);
        for(auto &r:io){
            if(r.id<prefix_pools)continue;
            r.saved=l.selected_slots[r.id];
            if(r.saved>=0){r.hit=true;retained[r.saved]=true;}
        }
        // No worker can overwrite a current hit. Only the last query admits
        // new records, since its selection is closest to the next token.
        int free_slot=limit==512?0:l.selected_next;
        int remaining=limit;
        for(auto &r:io)if(r.id>=prefix_pools && r.saved<0 && r.last_query){
            while(remaining && retained[free_slot]){
                if(++free_slot==limit)free_slot=0;
                --remaining;
            }
            if(!remaining)break;
            int old=l.selected_ids[free_slot];
            if(old>=0)l.selected_slots[old]=-1;
            r.saved=free_slot;l.selected_slots[r.id]=free_slot;
            l.selected_ids[free_slot]=r.id;
            if(++free_slot==limit)free_slot=0;
            --remaining;
        }
        l.selected_next=free_slot;
    }
#endif
    if(nt==1 && l.rba && getenv("PHONE_GENERATING_RBA") && getenv("PHONE_PAPER_RBA")){
        if(selection){
            const int64_t start=ggml_time_us();
            if(!selection->wait_for_selection())l.rba->fetch.get();
            l.rba->exposed_us+=ggml_time_us()-start;
        }
        for(const auto &r:io){
            const auto *bytes=l.rba->resident.at(r.id).payload;
            GGML_ASSERT(bytes);
            if(getenv("PHONE_CHECK_RBA") && (r.slot%127)==0){
                GGML_ASSERT(!memcmp(bytes,(const char*)l.mapped_kv+size_t(r.id)*record,record));
                ++l.rba->verified_payloads;
            }
            if(interleaved)memcpy(out+2*r.slot*b,bytes,record);
            else{
                memcpy(out+r.slot*b,bytes,4*b);
                memcpy(out+plane_bytes+r.slot*b,bytes+4*b,4*b);
            }
        }
        l.rba->used+=io.size()+bank_hits;
        return;
    }
    const bool buffered_prefill=nt>1 && getenv("PHONE_BUFFERED_ARCHIVE_PREFILL");
    if((nt==1 || grouped_verification || buffered_prefill || getenv("PHONE_GROUP_ARCHIVE_PREFILL")) &&
       getenv("PHONE_RBA_COALESCED_READS") &&
       (getenv("PHONE_HISTORY_UNCACHED_RECORDS") || grouped_verification) && !io.empty()){
        GGML_ASSERT(!l.disk_record_bytes && !l.sets && !gpu_flags);
        auto fill_rows=[&](const io_request &r,const uint8_t *src){
            if(interleaved)memcpy(out+2*r.slot*b,src,record);
            else{
                memcpy(out+r.slot*b,src,4*b);
                memcpy(out+plane_bytes+r.slot*b,src+4*b,4*b);
            }
        };
        // Compact cold requests in place, retaining physical order for the reader.
        size_t missing=0,retained=0;
        for(const auto &r:io){
            if(r.hit){fill_rows(r,l.selected_records.data()+r.saved*record);++retained;}
            else io[missing++]=r;
        }
        io.resize(missing);
        if(!io.empty()){
            if(!getenv("PHONE_HISTORY_UNCACHED_RECORDS") && l.mapped_kv!=MAP_FAILED){
                const auto *mapped=static_cast<const uint8_t *>(l.mapped_kv);
                auto copy_one=[&](size_t i){
                    const auto &r=io[i];
                    const size_t address=size_t(l.physical_pools?r.id%l.physical_pools:r.id)*record;
                    GGML_ASSERT(address+record<=l.kv_bytes);
                    const uint8_t *src=mapped+address;
                    fill_rows(r,src);
                    if(r.saved>=0)memcpy(l.selected_records.data()+r.saved*record,src,record);
                };
                if(io.size()<=16){
                    for(size_t i=0;i<io.size();++i)copy_one(i);
                }else{
                    dispatch_apply_f(io.size(),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&copy_one,
                        [](void *fn,size_t i){(*static_cast<decltype(copy_one)*>(fn))(i);});
                }
                mapped_reads+=io.size()*record;
            }else{
                // Verification ranges vary in size. A worker can claim another as soon as its read finishes.
                auto stats=read_grouped_kv(l.fd,io.size(),record,[&](size_t i){return io[i].id;},
                        [&](size_t i)->uint8_t*{
                            const auto &r=io[i];
                            return (interleaved && r.saved<0)?(out+2*size_t(r.slot)*b):nullptr;
                        },
                        [&](size_t i,const uint8_t *src){
                            const auto &r=io[i];
                            fill_rows(r,src);
                            if(r.saved>=0)memcpy(l.selected_records.data()+r.saved*record,src,record);
                        },nullptr,grouped_verification || buffered_prefill);
                read_calls+=stats.first;read_bytes+=stats.second;
            }
        }
        hits+=retained;selected_reuses+=retained;
        phase_records_reused[nt==1]+=retained;phase_source_bytes[nt==1]+=missing*record;
        return;
    }
    const bool metal_phase=nt>1 || !getenv("PHONE_HISTORY_METAL_PREFILL_ONLY");
    if(metal_phase && getenv("PHONE_HISTORY_METAL_IO") && !l.io_unavailable && !l.disk_record_bytes && !gpu_flags &&
       !l.sets && !use_selected_cache(nt) && !io.empty()){
        thread_local std::vector<phone_archive_io_record> records;
        records.clear();records.reserve(io.size());
        for(const auto &r:io)records.push_back({l.physical_pools?r.id%l.physical_pools:r.id,r.slot});
        if(phone_archive_io_load(&archive_io_queue,&l.io_file,l.fd,records.data(),records.size(),b,plane_bytes,interleaved)){
            const size_t total=records.size()*record;
            metal_io_bytes+=total;phase_source_bytes[nt==1]+=total;
            return;
        }
        l.io_unavailable=true;
    }
    std::atomic<size_t> next_io{0},completed_io{0};
    int workers=getenv("PHONE_HISTORY_SORTED")?std::clamp(atoi(getenv("PHONE_HISTORY_SORTED")),1,32):8;
    const bool direct=l.mapped_kv!=MAP_FAILED && (!l.sets || l.decoded_cache) && !getenv("PHONE_HISTORY_STAGED_COPY");
    const bool vector_q6=l.disk_record_bytes && getenv("PHONE_HISTORY_VECTOR_Q6");
    const bool readv_records=direct && !l.disk_record_bytes && (getenv("PHONE_HISTORY_READV") || getenv("PHONE_HISTORY_UNCACHED_RECORDS"));
    const size_t stored=l.disk_record_bytes?l.disk_record_bytes:record;
    const bool advise=direct && workers>1 && io.size()>=64 && (!l.physical_pools || l.physical_pools==pools) &&
                      !l.disk_record_bytes && getenv("PHONE_HISTORY_ADVISE_PAGES");
    auto consume=[&](size_t worker){
        if(advise && worker==0){
            // IDs are sorted by disk offset. Combine adjacent VM pages and
            // let the other workers gather while the kernel starts page-ins.
            const size_t page=getpagesize();
#ifdef F_RDADVISEV
            std::array<radvisory,READ_ADVISE_RANGES_MAX> ranges;
            unsigned nranges=0;
            const bool vectored=getenv("PHONE_HISTORY_ADVISE_VECTOR")!=nullptr;
            auto submit=[&]{
                radvisoryv request{0,nranges,ranges.data()};
                if(fcntl(l.fd,F_RDADVISEV,&request)==0){
                    static std::once_flag reported;
                    std::call_once(reported,[]{puts("archive_vector_advice_active=1");});
                }else{
                    static std::once_flag reported;
                    const int error=errno;
                    std::call_once(reported,[error]{printf("archive_vector_advice_fallback=%d\n",error);});
                    for(unsigned j=0;j<nranges;++j)
                        madvise((char*)l.mapped_kv+ranges[j].ra_offset,ranges[j].ra_count,MADV_WILLNEED);
                }
                nranges=0;
            };
#endif
            for(size_t i=0;i<io.size();){
                size_t first=size_t(io[i].id)*stored/page*page;
                size_t end=(size_t(io[i].id+1)*stored+page-1)/page*page;
                ++i;
                while(i<io.size() && size_t(io[i].id)*stored/page*page<=end){
                    end=std::max(end,(size_t(io[i].id+1)*stored+page-1)/page*page);
                    ++i;
                }
                if(next_io.load(std::memory_order_relaxed)>=i)continue;
#ifdef F_RDADVISEV
                if(vectored){
                    ranges[nranges++]={off_t(first),int(std::min(l.kv_bytes,end)-first)};
                    if(nranges==ranges.size())submit();
                    continue;
                }
#endif
                if(!madvise((char*)l.mapped_kv+first,std::min(l.kv_bytes,end)-first,MADV_WILLNEED)){
                    static std::once_flag marked;
                    std::call_once(marked,[]{puts("archive_page_advice_active=1");});
                }
            }
#ifdef F_RDADVISEV
            if(nranges)submit();
#endif
        }
        thread_local std::vector<uint8_t> staging;
        if(!direct)staging.resize(record);
        thread_local std::vector<float> decoded;
        if(l.disk_record_bytes){GGML_ASSERT(direct);decoded.resize(record/2);}
        uint64_t touched=0,cached_here=0,vector_reads=0;
        size_t completed=0;
        // Each worker owns consecutive output groups. Paired K/V come from one
        // archived record and can be copied straight into their Metal planes.
        constexpr size_t chunk=8;
        for(size_t start=next_io.fetch_add(chunk);start<io.size();start=next_io.fetch_add(chunk)){
            completed+=std::min(chunk,io.size()-start);
            for(size_t i=start;i<std::min(start+chunk,io.size());++i){
                const auto &r=io[i];
                const uint8_t *src;
                if(direct){
                    const int physical=l.physical_pools?r.id%l.physical_pools:r.id;
#if defined(__aarch64__)
                    if(gpu_flags && l.metal_prefix_pools && physical<l.metal_prefix_pools)continue;
                    if(r.saved>=0){
                        auto *saved=l.selected_records.data()+r.saved*record;
                        if(r.hit)++cached_here;
                        else{
                            const size_t address=size_t(physical)*stored;
                            GGML_ASSERT(address+stored<=l.kv_bytes);
                            const auto *source=(const uint8_t*)l.mapped_kv+address;
                            if(l.disk_record_bytes)unpack_q6_half(source,(ggml_fp16_t*)saved,record/2);
                            else memcpy(saved,source,record);
                            touched+=stored;
                        }
                        memcpy(out+r.slot*b,saved,4*b);memcpy(out+plane_bytes+r.slot*b,saved+4*b,4*b);
                        continue;
                    }
#endif
                    if(l.decoded_cache){
                        if(copy_cached_q6(l,physical,out+r.slot*b,out+plane_bytes+r.slot*b))++cached_here;
                        else touched+=stored;
                        continue;
                    }
                    size_t address=size_t(physical)*stored;
                    GGML_ASSERT(address+stored<=l.kv_bytes);
                    if(interleaved){
                        auto *target=out+2*r.slot*b;
                        if(readv_records){transfer(l.fd,target,record,address,false);++vector_reads;}
                        else{memcpy(target,(const uint8_t*)l.mapped_kv+address,record);touched+=record;}
                        continue;
                    }
                    if(readv_records){
                        // The file interleaves each pool's K and V. Scatter
                        // one buffered read directly into both attention planes.
                        auto *keys=out+r.slot*b,*values=out+plane_bytes+r.slot*b;
                        iovec parts[]={{keys,4*b},{values,4*b}};
                        ssize_t done;
                        do{done=preadv(l.fd,parts,2,off_t(address));}while(done<0 && errno==EINTR);
                        if(done<=0)throw std::runtime_error("cannot read packed attention records");
                        if(size_t(done)<4*b)transfer(l.fd,keys+done,4*b-done,address+done,false);
                        const size_t vdone=size_t(done)>4*b?size_t(done)-4*b:0;
                        if(vdone<4*b)transfer(l.fd,values+vdone,4*b-vdone,address+4*b+vdone,false);
                        ++vector_reads;
                        continue;
                    }
                    src=(const uint8_t*)l.mapped_kv+address;touched+=stored;
                    if(gpu_flags && !l.metal_prefix_pools){
                        const size_t row=l.disk_record_bytes/8;
                        for(int j=0;j<4;++j){
                            memcpy(out+(r.slot+j)*b,src+j*row,row);
                            memcpy(out+plane_bytes+(r.slot+j)*b,src+(4+j)*row,row);
                        }
                        continue;
                    }
                    if(l.disk_record_bytes){
#if defined(__aarch64__)
                        if(vector_q6){
                            auto *kp=(ggml_fp16_t*)(out+r.slot*b),*vp=(ggml_fp16_t*)(out+plane_bytes+r.slot*b);
                            unpack_q6_half(src,kp,2*b);
                            unpack_q6_half(src+l.disk_record_bytes/2,vp,2*b);
                            static std::once_flag checked;
                            std::call_once(checked,[&]{
                                std::vector<ggml_fp16_t> ref(decoded.size());
                                ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(src,decoded.data(),decoded.size());
                                ggml_fp32_to_fp16_row(decoded.data(),ref.data(),ref.size());
                                GGML_ASSERT(!memcmp(ref.data(),kp,4*b) && !memcmp(ref.data()+2*b,vp,4*b));
                                puts("archive_vector_q6_verified=1");
                            });
                            continue;
                        }
#endif
                        ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(src,decoded.data(),decoded.size());
                        ggml_fp32_to_fp16_row(decoded.data(),(ggml_fp16_t *)(out+r.slot*b),2*b);
                        ggml_fp32_to_fp16_row(decoded.data()+2*b,(ggml_fp16_t *)(out+plane_bytes+r.slot*b),2*b);
                        continue;
                    }
                }else{
                    read_pool(l,r.id,staging);src=staging.data();
                }
                memcpy(out+r.slot*b,src,4*b);
                memcpy(out+plane_bytes+r.slot*b,src+4*b,4*b);
            }
        }
        if(touched){mapped_reads+=touched;phase_source_bytes[nt==1]+=touched;}
        completed_io.fetch_add(completed,std::memory_order_relaxed);
        if(vector_reads){read_calls+=vector_reads;read_bytes+=vector_reads*record;phase_source_bytes[nt==1]+=vector_reads*record;}
        if(cached_here){
            hits+=cached_here;
            phase_records_reused[nt==1]+=cached_here;
#if defined(__aarch64__)
            if(reuse_selection)selected_reuses+=cached_here;
#endif
        }
    };
    dispatch_apply_f(std::min(size_t(workers),io.size()),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&consume,
        [](void *fn,size_t i){(*static_cast<decltype(consume)*>(fn))(i);});
    GGML_ASSERT(completed_io.load(std::memory_order_relaxed)==io.size());
}
static void gather(ggml_tensor *dst,int ith,int nth,void *userdata){
    struct timer {
        int thread,phase;int64_t start;
        ~timer(){
            if(thread==0){
                const auto elapsed=ggml_time_us()-start;
                gather_us+=elapsed;phase_gather_us[phase]+=elapsed;++phase_calls[phase];
            }
        }
    } scope{ith,dst->src[dst->op_params[13]]->ne[1]==1?1:0,ggml_time_us()};
    auto &l=*static_cast<layer *>(userdata);
    if(getenv("PHONE_HISTORY_UNION")){if(ith==0)gather_union(dst,l);return;}
    if(getenv("PHONE_HISTORY_SORTED")){if(ith==0)gather_sorted(dst,l);return;}
    const auto *top=dst->src[0],*k=dst->src[1],*v=dst->src[2],*members=dst->src[3],*tails=dst->src[4],*visible=dst->src[5];
    const int rows=dst->ne[1],nt=top->ne[1],width=k->ne[0]*k->ne[1],budget=top->ne[0];
    const size_t rowbytes=2*width;
    GGML_ASSERT(k->nb[2]==rowbytes && v->nb[2]==rowbytes && k->type==GGML_TYPE_F16 && v->type==GGML_TYPE_F16);
    std::vector<uint8_t> block(rowbytes*8);
    for(int t=0;t<nt;++t){
        auto *out=(uint8_t *)dst->data+t*dst->nb[3];
        auto *mask=(ggml_fp16_t *)(out+2*dst->nb[2]);
        auto live=[&](int slot,int cell){
            if(cell<0 || cell>=k->ne[2])return;
            memcpy(out+slot*rowbytes,(const char *)k->data+cell*k->nb[2],rowbytes);
            memcpy(out+dst->nb[2]+slot*rowbytes,(const char *)v->data+cell*v->nb[2],rowbytes);
            mask[slot]=0;
        };
        auto blank=[&](int slot){
            memset(out+slot*rowbytes,0,rowbytes);
            memset(out+dst->nb[2]+slot*rowbytes,0,rowbytes);
            mask[slot]=ggml_fp32_to_fp16(-INFINITY);
        };
        for(int j=ith;j<rows-4*budget;j+=nth)blank(4*budget+j);
        // Each thread owns whole pools and their mask slots.
        for(int p=ith;p<budget;p+=nth){
            int selected=((int32_t *)((char *)top->data+t*top->nb[1]))[p];
            if(selected<pools){
                selected=archive_address(selected);
                ++quartiles[std::min(3,int(int64_t(selected)*4/pools))];
                read_pool(l,selected,block);
                memcpy(out+(4*p)*rowbytes,block.data(),4*rowbytes);
                memcpy(out+dst->nb[2]+(4*p)*rowbytes,block.data()+4*rowbytes,4*rowbytes);
                for(int j=0;j<4;++j)mask[4*p+j]=0;
                int lo=first_pool.load(),hi=last_pool.load();
                while(selected<lo && !first_pool.compare_exchange_weak(lo,selected)){}
                while(selected>hi && !last_pool.compare_exchange_weak(hi,selected)){}
            }else{
                int i=selected-pools;
                GGML_ASSERT(i>=0 && i<members->ne[1]);
                if(((ggml_fp16_t *)((char *)visible->data+t*visible->nb[1]))[i]!=0){for(int j=0;j<4;++j)blank(4*p+j);continue;}
                for(int j=0;j<4;++j)live(4*p+j,((int32_t *)members->data)[4*i+j]);
            }
        }
        for(int j=ith;j<tails->ne[0];j+=nth)live(4*budget+j,((int32_t *)((char *)tails->data+t*tails->nb[1]))[j]);
    }
}
}
#include "qwen4-history-session.inc"
extern "C" uint64_t phone_release_prefill_layer_archive(){
    flash_history::prefill_archive.release();
    const uint64_t loads=flash_history::prefill_archive_loads;
    flash_history::prefill_archive_loads=0;
    return loads;
}
extern "C" void phone_history_reset(){
    phone_release_prefill_layer_archive();
    using namespace flash_history;
    for(auto &l:layers){
        if(l.rba && l.rba->fetch.valid())l.rba->fetch.get();
        if(l.io_file)phone_archive_io_release(l.io_file);
        if(l.bank_buffer)ggml_backend_buffer_free(l.bank_buffer);
        if(l.bank_context)ggml_free(l.bank_context);
        if(l.gpu_buffer)ggml_backend_buffer_free(l.gpu_buffer);
        if(l.gpu_ctx)ggml_free(l.gpu_ctx);
        if(l.mapped_kv!=MAP_FAILED)munmap(l.mapped_kv,l.kv_bytes);
        if(l.fd>=0)close(l.fd);
        if(l.index_fd>=0)close(l.index_fd);
        if(l.buffer)ggml_backend_buffer_free(l.buffer);
        if(l.storage)ggml_free(l.storage);
        if(l.mapped_index!=MAP_FAILED)munmap(l.mapped_index,l.mapped_bytes);
        l=layer{};
    }
    if(archive_io_queue)phone_archive_io_release(archive_io_queue);
    archive_io_queue=nullptr;metal_io_bytes=0;
    session_dir.clear();session_end=committed_pools=0;metal_archive_bytes=0;metal_archive_layers=0;
    for(auto &n:phase_calls)n=0;for(auto &t:phase_gather_us)t=0;
    for(auto &b:phase_source_bytes)b=0;for(auto &h:phase_records_reused)h=0;
    bank_reuses=0;selected_reuses=0;
    pools=0;for(auto &q:quartiles)q=0;read_bytes=0;read_calls=0;hits=0;mapped_reads=0;prefix_gpu_reads=0;gather_us=0;first_pool=INT_MAX;last_pool=-1;
}
extern "C" void phone_history_commit_rba_batch(int used){
    for(auto &layer:flash_history::layers){
        if(layer.provisional_rba_count<=0)continue;
        GGML_ASSERT(used>0 && used<=layer.provisional_rba_count);
        const auto &src=layer.provisional_rba[size_t(used-1)];
        layer.saved_rba.position=src.position;
        layer.saved_rba.ages.assign(src.ages.begin(),src.ages.end());
        layer.provisional_rba_count=0;
        layer.rba.reset();
    }
}
extern "C" void phone_history_advance(llama_context *ctx,int end){flash_history::advance(ctx,end);}
extern "C" bool phone_history_set_buffered_reads(bool buffered){
    bool configured=true;
    for(auto &layer:flash_history::layers){
        if(layer.fd>=0 && fcntl(layer.fd,F_NOCACHE,buffered?0:1)!=0)configured=false;
    }
    return configured;
}
extern "C" bool phone_history_enable_buffered_reads(){return phone_history_set_buffered_reads(true);}

// Called after sampling has synchronized the logits for this interval.
extern "C" void phone_history_span(uint64_t *fills,uint64_t *evictions,uint64_t *wait_us,uint64_t *bytes){
    *fills=*evictions=*wait_us=*bytes=0;
    for(const auto &layer:flash_history::layers)if(layer.rba){
        const auto &r=*layer.rba;
        *fills+=r.loads;
        *evictions+=r.evictions;
        *wait_us+=r.exposed_us;
        *bytes+=r.file_bytes.load();
    }
}
extern "C" void phone_history_stats(){
    using namespace flash_history;
#if defined(__APPLE__) && TARGET_OS_IPHONE
    printf("history_available_memory=%zu\n",os_proc_available_memory());
#endif
    const int rba_cap=rba_capacity_blocks();
    const float rba_bias=rba_bias_sigma();
    uint64_t rq=0,loads=0,used=0;unsigned active_layers=0;
    size_t min_res=size_t(rba_cap),max_res=0;
    for(const auto &l:layers)if(l.rba){
        ++active_layers;rq+=l.rba->queries;loads+=l.rba->loads;used+=l.rba->used;
        min_res=std::min(min_res,l.rba->resident.size());max_res=std::max(max_res,l.rba->resident.size());
    }
    if(rq){
        uint64_t admission=0,ranking=0,wait=0,checked_admit=0,checked_rank=0,checked_bytes=0;
        for(const auto &l:layers)if(l.rba){
            admission+=l.rba->admission_us;ranking+=l.rba->ranking_us;wait+=l.rba->exposed_us;
            checked_admit+=l.rba->verified_admissions;checked_rank+=l.rba->verified_reranks;checked_bytes+=l.rba->verified_payloads;
        }
        printf("attention_rba_profile admission_us=%llu rerank_us=%llu exposed_fetch_us=%llu checked_admissions=%llu checked_reranks=%llu checked_records=%llu\n",
               (unsigned long long)admission,(unsigned long long)ranking,(unsigned long long)wait,
               (unsigned long long)checked_admit,(unsigned long long)checked_rank,(unsigned long long)checked_bytes);
    }
    if(rq){
        CC_SHA256_CTX all_admits,all_active;
        CC_SHA256_Init(&all_admits);CC_SHA256_Init(&all_active);
        unsigned char a[CC_SHA256_DIGEST_LENGTH],b[CC_SHA256_DIGEST_LENGTH];
        for(const auto &l:layers)if(l.rba && l.rba->queries){
            auto x=l.rba->admitted_trace,y=l.rba->active_trace;
            CC_SHA256_Final(a,&x);CC_SHA256_Final(b,&y);
            CC_SHA256_Update(&all_admits,a,sizeof(a));CC_SHA256_Update(&all_active,b,sizeof(b));
        }
        CC_SHA256_Final(a,&all_admits);CC_SHA256_Final(b,&all_active);
        printf("attention_rba_ids admitted_sha256=");for(auto v:a)printf("%02x",v);
        printf(" active_sha256=");for(auto v:b)printf("%02x",v);puts("");
    }
    if(rq && (getenv("PHONE_RBA_COALESCED_READS") || getenv("PHONE_HISTORY_UNCACHED_RECORDS"))){
        uint64_t calls=0,bytes=0;
        for(const auto &l:layers)if(l.rba){calls+=l.rba->file_calls;bytes+=l.rba->file_bytes;}
        printf("attention_rba_io mode=%s file_reads=%llu bytes_requested=%llu\n",getenv("PHONE_RBA_COALESCED_READS")?(getenv("PHONE_HISTORY_UNCACHED_RECORDS")?"uncached_gap_three":"gap_three"):"uncached_records",(unsigned long long)calls,(unsigned long long)bytes);
    }
    if(rq && getenv("PHONE_RBA_RECORD_BANK"))puts("attention_rba_record_bank=1");
    if(rq)printf("attention_rba layers=%u capacity_blocks=%d positions=%d bias_sigma=%.2f lookahead=1 active_limit=512 queries=%llu archive_fills=%llu archived_active_hits=%llu min_resident=%zu max_resident=%zu\n",
        active_layers,rba_cap,4*rba_cap,rba_bias,(unsigned long long)rq,(unsigned long long)loads,(unsigned long long)used,min_res,max_res);
    if(metal_archive_layers)printf("history_metal_layers=%u mapped_bytes=%zu prefix_bytes_requested=%llu\n",metal_archive_layers,metal_archive_bytes,
                                  (unsigned long long)prefix_gpu_reads.load());
    struct rusage usage{};getrusage(RUSAGE_SELF,&usage);
    printf("history_io pread_bytes=%llu mapped_bytes_touched=%llu host_gather_us=%llu major_faults=%ld minor_faults=%ld\n",
        (unsigned long long)read_bytes.load(),(unsigned long long)mapped_reads.load(),(unsigned long long)gather_us.load(),usage.ru_majflt,usage.ru_minflt);
    printf("history_host_phase multi_row_calls=%llu multi_row_us=%llu single_row_calls=%llu single_row_us=%llu\n",
           (unsigned long long)phase_calls[0].load(),(unsigned long long)phase_gather_us[0].load(),
           (unsigned long long)phase_calls[1].load(),(unsigned long long)phase_gather_us[1].load());
    if(bank_reuses || selected_reuses)printf("history_reused_records stable_slots=%llu decoded_cache=%llu\n",
        (unsigned long long)bank_reuses.load(),(unsigned long long)selected_reuses.load());
    if(metal_io_bytes)printf("archive_metal_io_bytes=%llu\n",(unsigned long long)metal_io_bytes.load());
    printf("history_phase_io prefill_source_bytes=%llu prefill_hits=%llu decode_source_bytes=%llu decode_hits=%llu\n",
        (unsigned long long)phase_source_bytes[0].load(),(unsigned long long)phase_records_reused[0].load(),
        (unsigned long long)phase_source_bytes[1].load(),(unsigned long long)phase_records_reused[1].load());
    printf("history_pool_quartiles=%llu,%llu,%llu,%llu\n",(unsigned long long)quartiles[0].load(),
        (unsigned long long)quartiles[1].load(),(unsigned long long)quartiles[2].load(),(unsigned long long)quartiles[3].load());
    printf("history_stream archived_tokens=%d disk_bytes_read=%llu read_calls=%llu cache_hits=%llu min_pool=%d max_pool=%d\n",4*pools,
           (unsigned long long)read_bytes.load(),(unsigned long long)read_calls.load(),(unsigned long long)hits.load(),last_pool<0?-1:first_pool.load(),last_pool.load());
}
