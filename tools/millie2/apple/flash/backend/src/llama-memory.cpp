#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-io.h"

#include <set>
#ifdef __APPLE__
#include "ggml-alloc.h"
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <cstring>
#endif
#include <stdexcept>
#include <string>
#include <vector>

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// llama_memory_bufs
//

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_buffer_ptr buf;
#ifdef __APPLE__
    auto *dev=ggml_backend_buft_get_device(buft);
    if(!no_alloc && getenv("PHONE_FILE_KV") && !strcmp(name,"kv cache") &&
       dev && ggml_backend_dev_type(dev)==GGML_BACKEND_DEVICE_TYPE_GPU){
        size_t largest=0,bytes=0;
        const size_t align=ggml_backend_buft_get_alignment(buft);
        for(auto *t=ggml_get_first_tensor(ctx.get());t;t=ggml_get_next_tensor(ctx.get(),t)){
            if(t->data || t->view_src)continue;
            auto n=ggml_backend_buft_get_alloc_size(buft,t);
            largest=std::max(largest,n);
            bytes+=(n+align-1)/align*align;
        }
        if(bytes){
            size_t page=getpagesize(),length=(bytes+page-1)/page*page;
            const char *tmp=getenv("TMPDIR");struct statvfs space{};
            if(!tmp || statvfs(tmp,&space) || uint64_t(space.f_bavail)*space.f_frsize<length+512ULL*1024*1024)
                throw std::runtime_error("insufficient temporary space for file-backed KV");
            std::string path=std::string(tmp)+"/flash-native-kv-XXXXXX";
            int fd=mkstemp(&path[0]);
            if(fd<0)throw std::runtime_error("could not open native KV backing file");
            unlink(path.c_str());
            void *data=ftruncate(fd,length)?MAP_FAILED:mmap(nullptr,length,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
            close(fd);
            if(data==MAP_FAILED)throw std::runtime_error("could not map native KV backing file");
            mapped_files.emplace_back(data,[length](void *ptr){munmap(ptr,length);});
            buf.reset(ggml_backend_dev_buffer_from_host_ptr(dev,data,length,largest));
            if(!buf)throw std::runtime_error("could not register file-backed KV with Metal");
            auto alloc=ggml_tallocr_new(buf.get());
            for(auto *t=ggml_get_first_tensor(ctx.get());t;t=ggml_get_next_tensor(ctx.get(),t)){
                if(t->buffer)continue;
                auto status=t->view_src?ggml_backend_view_init(t):ggml_tallocr_alloc(&alloc,t);
                if(status!=GGML_STATUS_SUCCESS)throw std::runtime_error("could not place file-backed KV tensor");
            }
            printf("native_file_kv_bytes=%zu largest_tensor=%zu\n",length,largest);
        }
    }
#endif
    if(!buf){
        buf=alloc_buf(ctx.get(),buft,no_alloc,name);
        ggml_backend_buffer_clear(buf.get(),0);
    } // Freshly truncated file mappings already have zero-filled padding.

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

// collects the tensors that a state write visits, without keeping the data
struct llama_memory_tensors_writer : public llama_io_write_i {
    std::set<ggml_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> buffers;
    for (ggml_tensor * tensor : llama_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<ggml_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_tensor *>(writer.tensors.begin(), writer.tensors.end());
}
