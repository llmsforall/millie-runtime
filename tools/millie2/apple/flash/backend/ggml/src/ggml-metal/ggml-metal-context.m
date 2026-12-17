#include "ggml-phone-stream.h"
#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-metal-fusion.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>
#import <mach/mach_time.h>
#include <sys/stat.h>
#include <stdatomic.h>
#include <fcntl.h>
#import "phone-route-vote.h"

// Cached per graph, see ggml_metal_env.
#define getenv(name) ggml_metal_env(name)

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

// Host output belongs to the decode call. The segmented graph has already
// completed its last command buffer before the ordinary readback API runs.
static _Thread_local void *phone_requested_output;
static _Thread_local size_t phone_requested_bytes;
void phone_bind_readback(void *dst,size_t bytes){
    phone_requested_output=dst;phone_requested_bytes=bytes;
}
struct phone_read_hint {const float *score;uint64_t owned[4];int layer;unsigned epoch;};
extern unsigned phone_hint_owners(int,uint64_t *);
extern void phone_hint_pages(int,const float *,const uint64_t *,float,unsigned);
struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy;  // for async copies
    ggml_metal_event_t ev_sync; // destination completion signal

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;

    struct ggml_metal_fusion_info * finfo;

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers

    // first node of each extra command buffer, then the end of the graph
    int cb_start[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // buffers to release after async Metal operations complete
    // if Metal released them, it would do so on a Metal-internal thread without an autorelease pool, which could cause leaks
    NSMutableArray * buf_refs;
    id<MTLComputePipelineState> phone_map_pipe,phone_top_pipe,phone_vote_pipe, phone_map_forecast_pipe, phone_block_pipe, phone_union_pipe;
    dispatch_group_t phone_compile;
    id<MTLBuffer> phone_maps[128], phone_forecasts[128],phone_observed[128];
    id<MTLBuffer> hot_down_tmp;
    struct phone_read_hint hints[128];
    uint32_t predicted_wait_us[130];
    id<MTLSharedEvent> history_progress,admission_progress;
    id<MTLBuffer> admission_snapshot;
    dispatch_queue_t history_service;
    uint64_t history_ticket;
    id<MTLSharedEvent> phone_ready[128],phone_map_ready[128],phone_down_ready[128], phone_arrived,phone_actual;
    bool phase_layer[128],late_gate_layer[128];
    bool split_arrival[128];
    uint64_t phone_counter;
    uint64_t program_uids[8];
    NSMutableDictionary *programs[8];
    const struct ggml_tensor *completed_tokens,*completed_logits,*copied_logits;
    void *copied_host;size_t copied_bytes;
    id<MTLBuffer> phone_audit;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;
};

static void phone_init_routing(ggml_metal_t ctx,id<MTLDevice> device);
ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

    @autoreleasepool {
#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
        // Show all the Metal device instances in the system
        NSArray * devices = MTLCopyAllDevices();
        for (id<MTLDevice> device in devices) {
            GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
        }
        [devices release]; // since it was created by a *Copy* C method
#endif

        // init context
        ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

        id<MTLDevice> device = ggml_metal_device_get_obj(dev);

        GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

        // TODO: would it be better to have one queue for the backend and one queue for the device?
        //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
        //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
        if (queue == nil) {
            GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
            free(res);
            return NULL;
        }

        res->dev = dev;
        res->lib = ggml_metal_device_get_library(dev);
        if (res->lib == NULL) {
            GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
            GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

            res->lib = ggml_metal_library_init(dev);
            if (res->lib == NULL) {
                GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

                free(res);

                return NULL;
            }
        }

        res->ev_cpy  = ggml_metal_device_event_init(dev);
        res->ev_sync = ggml_metal_device_event_init(dev);

        const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

        snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

        res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

        res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

        {
            const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
            res->debug_graph = val ? atoi(val) : 0;
        }

        res->use_graph_optimize = true;

        if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
            res->use_graph_optimize = false;
        }

        res->finfo = ggml_metal_device_get_fusion_info(dev);
        if (ggml_metal_fusion_info_stats(res->finfo)) {
            ggml_metal_fusion_info_labels_init(res->finfo);
            res->n_cb = 0;
        }

        GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, ggml_metal_fusion_info_enabled(res->finfo) ? "true" : "false");
        GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
        GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

        res->capture_compute = 0;
        res->capture_started = false;
        res->capture_scope = nil;

        {
            const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
            if (val) {
                res->capture_compute = atoi(val);
            }
        }

        res->has_error = false;

        res->gf = nil;
        res->encode_async = nil;
        for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
            res->cmd_bufs[i].obj = nil;
        }

        res->cmd_bufs_ext = [[NSMutableArray alloc] init];
        res->buf_refs     = [[NSMutableArray alloc] init];

        res->cmd_buf_last = nil;

        res->pipelines_ext = ggml_metal_pipelines_init();

        if(getenv("PHONE_PRECOMPILE") && getenv("PHONE_PIPE")){
            res->phone_compile=dispatch_group_create();
            dispatch_group_async(res->phone_compile,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                @autoreleasepool {phone_init_routing(res,device);}
            });
        }
        return res;
    }
}

void ggml_metal_free(ggml_metal_t ctx) {
    if(ctx)for(int i=0;i<8;++i)[ctx->programs[i] release];
    if(ctx && ctx->phone_compile){
        dispatch_group_wait(ctx->phone_compile,DISPATCH_TIME_FOREVER);
        dispatch_release(ctx->phone_compile);
    }
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
        [ctx->buf_refs release];
    }

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);

        const int n_fusions = ggml_metal_fusion_info_n_fusions(ctx->finfo);
        for (int i = 0; i < n_fusions; i++) {
            const uint64_t count = ggml_metal_fusion_info_count(ctx->finfo, i);
            if (count == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_metal_fusion_info_label(ctx->finfo, i), count);
        }
    }

    [ctx->admission_progress release];[ctx->admission_snapshot release];
    [ctx->history_progress release];
    if(ctx->history_service)dispatch_release(ctx->history_service);
    [ctx->phone_vote_pipe release];[ctx->phone_top_pipe release];[ctx->phone_audit release];[ctx->phone_union_pipe release];[ctx->phone_block_pipe release];[ctx->phone_map_forecast_pipe release];[ctx->phone_map_pipe release];[ctx->phone_arrived release];
    [ctx->hot_down_tmp release];
    for(int i=0;i<128;++i){[ctx->phone_maps[i] release];[ctx->phone_observed[i] release];[ctx->phone_forecasts[i] release];[ctx->phone_ready[i] release];[ctx->phone_down_ready[i] release];[ctx->phone_map_ready[i] release];}
    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);
    ggml_metal_device_event_free(ctx->dev, ctx->ev_sync);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

// Check whether the down output can be written before its scheduled node.
static bool phone_down_range_free(struct ggml_cgraph *graph,int gate,int down){
    const struct ggml_tensor *dst=graph->nodes[down];
    uintptr_t low=(uintptr_t)dst->data,high=low+ggml_nbytes(dst);
    if(!low)return false;
    for(int i=gate;i<=down;++i){
        const struct ggml_tensor *node=graph->nodes[i];
        for(int j=-1;j<GGML_MAX_SRC;++j){
            if(i==down && j<0)continue;
            const struct ggml_tensor *t=j<0?node:node->src[j];
            if(!t)continue;
            const struct ggml_tensor *root=t->view_src?t->view_src:t;
            if(!root->data || !root->buffer)return false;
            const uintptr_t begin=(uintptr_t)root->data;
            if(begin>=high)continue;
            size_t size=ggml_backend_buffer_get_alloc_size(root->buffer,root);
            if(begin+size>low)return false;
        }
    }
    return true;
}

static id<MTLIOCommandQueue> phone_storage_queue;
void *phone_io_file(const char *path){
    @autoreleasepool{
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        static dispatch_once_t once;
        dispatch_once(&once,^{
            MTLIOCommandQueueDescriptor *d=[[MTLIOCommandQueueDescriptor alloc] init];
            d.priority=MTLIOPriorityHigh;d.type=MTLIOCommandQueueTypeConcurrent;
            NSError *error=nil;
            phone_storage_queue=[dev newIOCommandQueueWithDescriptor:d error:&error];
            [d release];
            if(!phone_storage_queue)printf("metal_io_queue_failed=%s\n",error.localizedDescription.UTF8String);
        });
        NSError *error=nil;
        NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        id<MTLIOFileHandle> h=phone_storage_queue?[dev newIOFileHandleWithURL:url error:&error]:nil;
        [dev release];
        if(error)printf("metal_io_open_failed=%s\n",error.localizedDescription.UTF8String);
        return h;
    }
}
static void phone_io_flush_groups(void **batch,dispatch_group_t group,dispatch_group_t slot_group){
    id<MTLIOCommandBuffer> cmd=(id<MTLIOCommandBuffer>)*batch;
    if(!cmd)return;
    *batch=NULL;
    dispatch_group_enter(group);
    if(slot_group)dispatch_group_enter(slot_group);
    [cmd addCompletedHandler:^(id<MTLIOCommandBuffer> done){
        if(done.status!=MTLIOStatusComplete)GGML_ABORT("metal io read failed: %s",done.error.localizedDescription.UTF8String);
        if(slot_group)dispatch_group_leave(slot_group);
        dispatch_group_leave(group);
    }];
    [cmd commit];[cmd release];
}
void phone_io_flush(void **batch,dispatch_group_t group){phone_io_flush_groups(batch,group,NULL);}
void phone_io_submit(struct ggml_tensor **banks,const size_t *dst,void **files,const size_t *src,
                     const size_t *length,int n,dispatch_group_t group,void **batch,dispatch_group_t slot_group){
    @autoreleasepool{
        void *local=NULL;
        void **handle=batch?batch:&local;
        if(!*handle)*handle=[[phone_storage_queue commandBuffer] retain];
        id<MTLIOCommandBuffer> cmd=(id<MTLIOCommandBuffer>)*handle;
        for(int j=0;j<n;++j){
            struct ggml_metal_buffer_id b=ggml_metal_get_buffer_id(banks[j]);
            [cmd loadBuffer:b.metal offset:b.offs+dst[j] size:length[j] sourceHandle:(id<MTLIOFileHandle>)files[j] sourceHandleOffset:src[j]];
        }
        if(!batch)phone_io_flush_groups(handle,group,slot_group);
    }
}

#import <os/lock.h>
static os_unfair_lock phone_prefill_ring_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLCommandBuffer> phone_prefill_slot_cmd[3] = { nil, nil, nil };
extern int phone_take_consumed_prefill_ring_slot(void);

static void phone_record_prefill_ring_cmd(id<MTLCommandBuffer> cmd_buf) {
    const int slot = phone_take_consumed_prefill_ring_slot();
    if (slot >= 0 && slot < 3 && cmd_buf != nil) {
        [cmd_buf retain];
        id<MTLCommandBuffer> old = nil;
        os_unfair_lock_lock(&phone_prefill_ring_lock);
        old = phone_prefill_slot_cmd[slot];
        phone_prefill_slot_cmd[slot] = cmd_buf;
        os_unfair_lock_unlock(&phone_prefill_ring_lock);
        if (old) [old release];
    }
}

void phone_wait_prefill_ring_slot(int slot) {
    if (slot < 0 || slot >= 3) return;
    id<MTLCommandBuffer> cmd = nil;
    os_unfair_lock_lock(&phone_prefill_ring_lock);
    cmd = phone_prefill_slot_cmd[slot];
    phone_prefill_slot_cmd[slot] = nil;
    os_unfair_lock_unlock(&phone_prefill_ring_lock);
    if (cmd) {
        [cmd waitUntilCompleted];
        [cmd release];
    }
}

void * phone_shared_prefill_dst(const struct ggml_tensor *t){
    struct ggml_metal_buffer_id b=ggml_metal_get_buffer_id(t);
    id<MTLBuffer> metal=b.metal;
    if(!metal || metal.storageMode!=MTLStorageModeShared)return NULL;
    return (uint8_t *)metal.contents+b.offs;
}
void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ctx->completed_logits=NULL;
    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_src];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if(ctx->copied_logits==tensor && ctx->copied_host==data && !offset && size==ctx->copied_bytes){
        ctx->copied_logits=NULL;
        static unsigned seen=0;unsigned nt=tensor->ne[1];
        if(nt<=4 && !(seen & (1u<<nt))){seen|=1u<<nt;printf("folded_readback_positions=%u bytes=%zu\n",nt,size);}
        return;
    }
    if(ctx->completed_logits==tensor){
        ctx->completed_logits=NULL;
        const void *source=phone_shared_prefill_dst(tensor);
        if(source && offset<=ggml_nbytes(tensor) && size<=ggml_nbytes(tensor)-offset){
            memcpy(data,(const uint8_t *)source+offset,size);
            static unsigned seen=0;const unsigned nt=(unsigned)tensor->ne[1];
            if(nt<31 && !(seen&(1u<<nt))){seen|=1u<<nt;printf("shared_logits_rows=%u bytes=%zu\n",nt,size);}
            return;
        }
    }
    if(ctx->completed_tokens==tensor && ggml_nbytes(tensor)<=5*sizeof(int32_t)){
        const void *source=phone_shared_prefill_dst(tensor);
        if(source){
            memcpy(data,(const uint8_t *)source+offset,size);
            static bool logged=false;if(!logged){logged=true;printf("direct_greedy_readback=1\n");}
            return;
        }
    }
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_dst];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandQueue> dst_queue = ggml_metal_device_get_queue(ctx_dst->dev);
        id<MTLCommandBuffer> sync_cmd_buf = [dst_queue commandBuffer];

        ggml_metal_event_encode_signal(ctx_dst->ev_sync, sync_cmd_buf);

        [sync_cmd_buf commit];

        [ctx_dst->cmd_bufs_ext addObject:sync_cmd_buf];
        ctx_dst->cmd_buf_last = sync_cmd_buf;

        [sync_cmd_buf retain];

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        ggml_metal_event_encode_wait(ctx_dst->ev_sync, cmd_buf);
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

static bool phone_router_node(const struct ggml_tensor * t) {
    return (t->op==GGML_OP_MAP_CUSTOM1 || t->op==GGML_OP_MAP_CUSTOM2) &&
           t->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]==0x51424b31;
}
static struct ggml_tensor phone_shared_tensor(const struct ggml_tensor * t) {
    struct ggml_tensor result=*t;
    struct ggml_metal_buffer_id bid=ggml_metal_get_buffer_id(t);
    id<MTLBuffer> metal=bid.metal;
    GGML_ASSERT(metal.contents);
    result.data=(char *)metal.contents+bid.offs;
    return result;
}
static uint64_t phone_service_arrival,phone_service_forecast,phone_service_fallback,phone_service_test;
static uint64_t phone_fallback_count,phone_forecast_count;
static void phone_release_projection(ggml_metal_t ctx,struct phone_stream_bridge *b,uint64_t seq,dispatch_group_t workers){
    const int l=b->layer;
    if(!ctx->phone_down_ready[l])return;
    if(!ctx->phase_layer[l]){b->down_ready(b->state,1);return;}
    if(b->down_ready(b->state,0)){ctx->phone_down_ready[l].signaledValue=seq;return;}
    if(getenv("PHONE_NOTIFY_READS") && b->all_reads){
        dispatch_group_t pending=(dispatch_group_t)b->all_reads(b->state,0);
        if(pending){
            dispatch_group_enter(workers);
            dispatch_group_notify(pending,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                ctx->phone_down_ready[l].signaledValue=seq;
                dispatch_group_leave(workers);
            });
            return;
        }
    }
    dispatch_group_async(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
        b->down_ready(b->state,1);
        ctx->phone_down_ready[l].signaledValue=seq;
    });
}
static enum ggml_status phone_serve(ggml_metal_t ctx,id<MTLCommandBuffer> cmd,uint64_t seq,int count,
        const int *order,struct phone_stream_bridge *const *markers,struct ggml_tensor *const *nodes,
        const int *previous_origin,const atomic_bool *cancelled) {
    const bool row_routing=getenv("PHONE_ROW_ROUTING")!=NULL;
    const bool timed=getenv("PHONE_BRIDGE_TIMES")!=NULL;
    struct service_span {int64_t forecast,submitted,actual,selected,released;int full,incoming;};
    struct service_span spans[128]={0};
    struct service_span *tracked=(getenv("PHONE_SERIES_ACTIVE") || (getenv("PHONE_SERVICE_SPANS") && (seq==44 || seq==51 || seq==59)))?spans:NULL;
    bool sent[128]={0};
    if(getenv("PHONE_DIRECT_FIRST"))sent[0]=true;
    const bool event_wait=getenv("PHONE_EVENT_WAIT")!=NULL;
    const char *hybrid_setting=getenv("PHONE_EVENT_SPIN");
    const int event_spin_us=hybrid_setting?MAX(0,atoi(hybrid_setting)):0;

    const bool inline_publish=getenv("PHONE_INLINE_PUBLISH")!=NULL;
    const bool inline_if_ready=getenv("PHONE_INLINE_IF_READY")!=NULL;
    const char *spin_setting=getenv("PHONE_SPIN_US");
    const int spin_us=spin_setting?atoi(spin_setting):100;
    const char *guard_setting=getenv("PHONE_WAIT_GUARD_US");
    const int guard_us=guard_setting?MAX(0,atoi(guard_setting)):0;
    mach_timebase_info_data_t wait_timebase={0};
    if(guard_setting)mach_timebase_info(&wait_timebase);
    const char *hint_setting=getenv("PHONE_CAUSAL_ADVICE");
    const float hint_threshold=hint_setting?atof(hint_setting):0.f;
    const bool opt_complete_map = getenv("PHONE_COMPLETE_MAP") != NULL;
    const bool opt_direct_forecast = getenv("PHONE_DIRECT_FORECAST") != NULL;
    const bool opt_first_overlap = getenv("PHONE_FIRST_OVERLAP") != NULL;
    const bool opt_flash_partial_prefetch = getenv("PHONE_FLASH_PARTIAL_PREFETCH") != NULL;
    const int wait_pressure = getenv("PHONE_WAIT_PRESSURE") ? atoi(getenv("PHONE_WAIT_PRESSURE")) : 0;
    const bool opt_flash_winner_wait = getenv("PHONE_FLASH_WINNER_WAIT") != NULL;
    const bool opt_forecast_only = getenv("PHONE_FORECAST_ONLY") != NULL;
    const bool opt_keep_forecast = getenv("PHONE_KEEP_FORECAST") != NULL;
    const bool opt_local_read_wait = getenv("PHONE_LOCAL_READ_WAIT") != NULL;
    const bool opt_notify_reads = getenv("PHONE_NOTIFY_READS") != NULL;
    const bool opt_overlap_rows = getenv("PHONE_OVERLAP_ROWS") != NULL;
    const bool opt_parallel_miss = getenv("PHONE_PARALLEL_MISS") != NULL;
    const bool opt_parallel_phase = getenv("PHONE_PARALLEL_PHASE") != NULL;
    const bool opt_row_selective = getenv("PHONE_ROW_SELECTIVE") != NULL;
    const bool opt_split_arrival = getenv("PHONE_SPLIT_ARRIVAL") != NULL;
    const bool opt_winner_ids = getenv("PHONE_WINNER_IDS") != NULL;
        dispatch_group_t workers=dispatch_group_create();
        for(int j=0;j<count+(previous_origin?1:0);++j) {
            if(opt_forecast_only && j==count-1 && markers[order[j]]->destination<0 && sent[order[j]])break;
            int64_t started=ggml_time_us();
            const uint32_t expected=ctx->predicted_wait_us[j];
            if(guard_setting && expected>guard_us+40 && ctx->phone_arrived.signaledValue<seq*128+j+1){
                uint64_t nap=MIN(expected-guard_us,750u);
                mach_wait_until(mach_absolute_time()+nap*1000*wait_timebase.denom/wait_timebase.numer);
            }
            while(ctx->phone_arrived.signaledValue<seq*128+j+1) {
                if(atomic_load_explicit(cancelled,memory_order_relaxed) ||
                   cmd.status==MTLCommandBufferStatusError || ggml_time_us()-started>60000000) {
                    for(int k=0;k<count;++k){ctx->phone_map_ready[order[k]].signaledValue=seq;ctx->phone_ready[order[k]].signaledValue=seq;ctx->phone_down_ready[order[k]].signaledValue=seq;}
                    dispatch_group_wait(workers,DISPATCH_TIME_FOREVER);dispatch_release(workers);
                    GGML_LOG_ERROR("pipelined routing failed %s\n",cmd.error.localizedDescription.UTF8String);
                    return GGML_STATUS_FAILED;
                }
                if(event_wait){if(!event_spin_us || ggml_time_us()-started>=event_spin_us)[ctx->phone_arrived waitUntilSignaledValue:seq*128+j+1 timeoutMS:2];}
                else if(ggml_time_us()-started>spin_us)usleep(5);
            }
            if(guard_setting){
                const uint32_t observed=(uint32_t)MIN(1600ll,ggml_time_us()-started);
                ctx->predicted_wait_us[j]=expected?(3*expected+observed)/4:observed;
            }
            if(timed)phone_service_arrival+=ggml_time_us()-started;
            if(hint_setting && j<count && ctx->hints[j].score){
                struct phone_read_hint h=ctx->hints[j];
                dispatch_group_async(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                    phone_hint_pages(h.layer,h.score,h.owned,hint_threshold,h.epoch);
                });
            }
            if(previous_origin && j>0){
                int done=order[j-1];int src=previous_origin[done];
                if(src>=0){
                    // The GPU crossed the following marker, so the prior bank can now be renewed.
                    dispatch_group_async(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                        markers[src]->nominate(markers[src]->state,ctx->phone_forecasts[src].contents);
                        markers[done]->publish(markers[done]->state,NULL,ctx->phone_maps[done].contents);
                    });
                }
            }
            if(j==count)break;
            int l=order[j];struct phone_stream_bridge * b=markers[l];
            if(getenv("PHONE_DIAGNOSE_WIDE") && nodes[l]->src[0]->ne[1]>5){
                if(j==0 || j+1==count)fprintf(stderr,"wide_route marker=%d/%d layer=%d destination=%d next_bridge=%p actual=%p forecast=%p map=%p\n",j,count,l,b->destination,
                    b->destination>=0?(void*)markers[b->destination]:NULL,(void*)nodes[l]->src[0],(void*)nodes[l]->src[1],(void*)ctx->phone_maps[l].contents);
                if(b->destination>=0)GGML_ASSERT(markers[b->destination] && nodes[l]->src[1]);
            }
            if(previous_origin && previous_origin[l]>=0)continue;
            if(opt_row_selective){
                if(opt_complete_map && !opt_winner_ids){
                    if(!sent[l] && b->destination>=0 && (opt_parallel_miss || opt_parallel_phase)){
                        struct ggml_tensor actual=phone_shared_tensor(nodes[l]->src[0]);
                        sent[l]=true;
                        dispatch_group_async(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                            if(ctx->split_arrival[l]){
                                BOOL ready=[ctx->phone_actual waitUntilSignaledValue:seq*128+j+1 timeoutMS:1000];
                                GGML_ASSERT(ready);
                            }
                            if(tracked)tracked[l].actual=ggml_time_us();
                        b->rows(b->state,actual.data,ctx->phone_maps[l].contents,(int)actual.ne[1],0);
                        if(tracked)tracked[l].selected=ggml_time_us();
                            phone_release_projection(ctx,b,seq,workers);
                            if(tracked)tracked[l].released=ggml_time_us();ctx->phone_ready[l].signaledValue=seq;
                        });
                    }
                    if(b->destination>=0){
                        int dest=b->destination,rows=(int)nodes[l]->src[1]->ne[1];
                        struct phone_stream_bridge *next=markers[dest];
                        const float *forecast=opt_keep_forecast?phone_shared_tensor(nodes[l]->src[1]).data:ctx->phone_forecasts[l].contents;
                        int64_t start=timed?ggml_time_us():0;
                        if(tracked)tracked[dest].forecast=ggml_time_us();
                        next->predict_rows(next->state,forecast,rows);
                        if(timed){++phone_forecast_count;phone_service_forecast+=ggml_time_us()-start;start=ggml_time_us();}
                        const bool full=next->complete_rows(next->state,ctx->phone_maps[dest].contents,rows);
                        if(tracked){tracked[dest].submitted=ggml_time_us();tracked[dest].full=full;tracked[dest].incoming=next->incoming_count(next->state);}
                        if(timed)phone_service_test+=ggml_time_us()-start;
                        if((ctx->late_gate_layer[dest] || opt_forecast_only) &&
                           !(opt_flash_partial_prefetch && opt_split_arrival))GGML_ASSERT(full);
                        bool select_wait=opt_flash_winner_wait && !next->ready(next->state) &&
                            (!wait_pressure || next->incoming_count(next->state)>=wait_pressure);
                        if(select_wait && wait_pressure){
                            static int reported=0;
                            if(reported++<8)printf("pressure_winner_wait=%d incoming=%d layer=%d rows=%d\n",wait_pressure,next->incoming_count(next->state),dest,rows);
                        }
                        if(full && !select_wait){
                            sent[dest]=true;
                            if(ctx->late_gate_layer[dest])ctx->phone_map_ready[dest].signaledValue=seq;
                            phone_release_projection(ctx,next,seq,workers);
                            if(next->ready(next->state)){if(tracked)tracked[dest].released=ggml_time_us();ctx->phone_ready[dest].signaledValue=seq;}
                            else if(opt_local_read_wait){
                                next->wait_reads(next->state);if(tracked)tracked[dest].released=ggml_time_us();ctx->phone_ready[dest].signaledValue=seq;
                                static bool logged=false;if(!logged){logged=true;printf("forecast_reader_inline_wait=1\n");}
                            }
                            else if(opt_notify_reads && next->all_reads && next->all_reads(next->state,1)){
                                dispatch_group_t pending=(dispatch_group_t)next->all_reads(next->state,1);
                                dispatch_group_enter(workers);
                                dispatch_group_notify(pending,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                                    if(tracked)tracked[dest].released=ggml_time_us();
                                    ctx->phone_ready[dest].signaledValue=seq;
                                    dispatch_group_leave(workers);
                                });
                                static bool seen=false;if(!seen){seen=true;printf("notify_full_reads=1\n");}
                            }
                            else dispatch_group_async(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                                next->wait_reads(next->state);if(tracked)tracked[dest].released=ggml_time_us();ctx->phone_ready[dest].signaledValue=seq;
                            });
                        }
                    }
                    if(!sent[l]){
                        if(ctx->split_arrival[l]){
                            BOOL ready=[ctx->phone_actual waitUntilSignaledValue:seq*128+j+1 timeoutMS:1000];
                            GGML_ASSERT(ready);
                        }
                        struct ggml_tensor actual=phone_shared_tensor(nodes[l]->src[0]);
                        int64_t start=timed?ggml_time_us():0;
                        if(tracked)tracked[l].actual=ggml_time_us();
                        const bool async_late=ctx->late_gate_layer[l];
                        b->rows(b->state,actual.data,ctx->phone_maps[l].contents,(int)actual.ne[1],async_late?2:0);
                        if(tracked)tracked[l].selected=ggml_time_us();
                        if(timed){++phone_fallback_count;phone_service_fallback+=ggml_time_us()-start;}
                        if(async_late){
                            ctx->phone_map_ready[l].signaledValue=seq;
                        }
                        phone_release_projection(ctx,b,seq,workers);
                        if(!async_late || b->ready(b->state)){
                            if(tracked)tracked[l].released=ggml_time_us();
                            ctx->phone_ready[l].signaledValue=seq;
                        }else{
                            dispatch_group_async(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                                b->wait_reads(b->state);
                                if(tracked)tracked[l].released=ggml_time_us();
                                ctx->phone_ready[l].signaledValue=seq;
                            });
                        }
                    }
                    continue;
                }
                if(opt_overlap_rows && b->destination>=0){
                    // Device scratch can be reused as soon as the current layer is released.
                    // Copy its small forecast before handing the current map to another worker.
                    const int rows=(int)nodes[l]->src[1]->ne[1];
                    GGML_ASSERT(rows>=1 && rows<=8);
                    float forecast[8*256];
                    const float *source=opt_direct_forecast?
                        phone_shared_tensor(nodes[l]->src[1]).data:ctx->phone_forecasts[l].contents;
                    memcpy(forecast,source,rows*256*sizeof(float));
                    const struct ggml_tensor actual=phone_shared_tensor(nodes[l]->src[0]);
                    dispatch_group_async(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                        b->rows(b->state,actual.data,ctx->phone_maps[l].contents,(int)actual.ne[1],0);
                        ctx->phone_ready[l].signaledValue=seq;
                    });
                    struct phone_stream_bridge *next=markers[b->destination];
                    next->predict_rows(next->state,forecast,rows);
                    continue;
                }
                if(b->destination>=0){
                    struct phone_stream_bridge *next=markers[b->destination];
                    const float *forecast=ctx->phone_forecasts[l].contents;
                    if(opt_direct_forecast)forecast=phone_shared_tensor(nodes[l]->src[1]).data;
                    next->predict_rows(next->state,forecast,(int)nodes[l]->src[1]->ne[1]);
                }
                struct ggml_tensor actual=phone_shared_tensor(nodes[l]->src[0]);
                b->rows(b->state,actual.data,ctx->phone_maps[l].contents,(int)actual.ne[1],0);
                ctx->phone_ready[l].signaledValue=seq;
                continue;
            }
            const bool predict_first=!sent[l] && !row_routing && !previous_origin &&
                b->destination>=0 && opt_first_overlap;
            if(predict_first)b->nominate(b->state,ctx->phone_forecasts[l].contents);
            if(!sent[l]) {
                struct ggml_tensor actual=phone_shared_tensor(nodes[l]->src[0]);
                if(row_routing)b->rows(b->state,actual.data,ctx->phone_maps[l].contents,(int)actual.ne[1],0);
                else b->publish(b->state,actual.data,ctx->phone_maps[l].contents);
                ctx->phone_ready[l].signaledValue=seq;
            }
            if(!previous_origin && b->destination>=0) {
                if(row_routing){
                    const int dest=b->destination;
                    struct phone_stream_bridge *next=markers[dest];
                    const int rows=(int)nodes[l]->src[1]->ne[1];
                    GGML_ASSERT(next && rows==nodes[dest]->src[0]->ne[1] && rows<=8);
                    sent[dest]=true;
                    dispatch_group_async(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                        next->rows(next->state,ctx->phone_forecasts[l].contents,ctx->phone_maps[dest].contents,rows,1);
                        ctx->phone_ready[dest].signaledValue=seq;
                    });
                    continue;
                }
                if(!predict_first)b->nominate(b->state,ctx->phone_forecasts[l].contents);
                int dest=b->destination;struct phone_stream_bridge *next=markers[dest];
                if(next) {
                    sent[dest]=true;
                    if(inline_publish || (inline_if_ready && next->ready(next->state))){
                        next->publish(next->state,NULL,ctx->phone_maps[dest].contents);
                        ctx->phone_ready[dest].signaledValue=seq;
                        continue;
                    }
                    dispatch_group_async(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                        next->publish(next->state,NULL,ctx->phone_maps[dest].contents);
                        ctx->phone_ready[dest].signaledValue=seq;
                    });
                }
            }
        }
        dispatch_group_wait(workers,DISPATCH_TIME_FOREVER);dispatch_release(workers);
        if(tracked)for(int ix=0;ix<count;++ix){
            const int l=order[ix];const struct service_span h=tracked[l];
            if(h.forecast)printf("service_span seq=%llu layer=%d full=%d fills=%d forecast_us=%lld signal_us=%lld select_us=%lld actual_delay_us=%lld\n",(unsigned long long)seq,l,h.full,h.incoming,(long long)(h.submitted-h.forecast),(long long)(h.released-h.forecast),(long long)(h.selected-h.actual),(long long)(h.actual?h.actual-h.forecast:0));
        }
    return GGML_STATUS_SUCCESS;
}
// Diagnostics run separately from the throughput benchmark. Preserve inputs before graph scratch is reused.
enum { audit_stride=3*8*256 };
static const int32_t *audit_memory;
static unsigned audit_layers;
static bool audit_inline[128];
static uint8_t audit_seen[128][256], audit_previous[128][256];
static uint64_t audit_rows,audit_covered,audit_overlap,audit_transitions,audit_frequency[9];
static int32_t *phone_route_sample=NULL;
static unsigned phone_route_layers;
static uint64_t phone_verified_groups[5],phone_verified_blocks;
void phone_group_sample(void){
    if(!phone_route_sample)return;
    for(unsigned l=0;l<phone_route_layers;++l){
        int32_t *ids=phone_route_sample+32*l;unsigned frequency[256]={};
        for(int j=0;j<32;++j){GGML_ASSERT(ids[j]>=0 && ids[j]<256);++frequency[ids[j]];}
        for(unsigned j=0;j<256;++j)if(frequency[j]){GGML_ASSERT(frequency[j]<=4);++phone_verified_groups[frequency[j]];}
        if(l%10==0 && phone_verified_blocks%5==0){printf("group_sample block=%llu layer=%u slots=",(unsigned long long)phone_verified_blocks,l);
            for(int j=0;j<32;++j)printf("%02x",ids[j]);puts("");}
    }
    ++phone_verified_blocks;
}
void phone_group_report(void){
    printf("grouped_verify_blocks=%llu layers=%u",(unsigned long long)phone_verified_blocks,phone_route_layers);
    for(unsigned i=1;i<=4;++i)printf(" count%u=%llu",i,(unsigned long long)phone_verified_groups[i]);puts("");
}
void phone_audit_rows(int rows){
    if(!audit_memory || rows<=0)return;
    for(unsigned l=0;l<audit_layers;++l){
        const int32_t *base=audit_memory+l*audit_stride;
        uint8_t frequencies[256]={0};
        for(int r=0;r<rows;++r){
            const int32_t *map=base+(getenv("PHONE_ROW_ROUTING")?r*256:0);
            const float *all=(const float *)(base+8*256)+r*256,*masked=all+8*256;
            int full[8],slots[8];
            for(int k=0;k<8;++k)full[k]=slots[k]=-1;
            for(int e=0;e<256;++e){
                for(int which=0;which<2;++which){
                    if(which && (audit_inline[l] || map[e]<0))continue;
                    const float *p=which?masked:all;int *order=which?slots:full;
                    for(int k=0;k<8;++k)if(order[k]<0 || p[e]>p[order[k]]){
                        for(int j=7;j>k;--j)order[j]=order[j-1];order[k]=e;break;
                    }
                }
            }
            if(audit_inline[l]){
                const int32_t *selected=base+16*256+r*8;
                for(int j=0;j<8;++j){GGML_ASSERT(selected[j]>=0 && selected[j]<256);slots[j]=selected[j];}
            }
            if(getenv("PHONE_CACHE_TRACE")){
                char ids[17]={};
                for(int j=0;j<8;++j){GGML_ASSERT(map[slots[j]]>=0);snprintf(ids+2*j,3,"%02x",map[slots[j]]);}
                printf("cache_demand=%llu layer=%u actual=%s\n",(unsigned long long)audit_rows+r,l,ids);
            }
            uint8_t current[256]={0};
            for(int k=0;k<8;++k){
                GGML_ASSERT(slots[k]>=0 && map[slots[k]]>=0);
                int expert=map[slots[k]];current[expert]=1;audit_seen[l][expert]=1;++frequencies[expert];
                if(audit_rows || r>0) audit_overlap+=audit_previous[l][expert];
                for(int j=0;j<8;++j)if(full[j]==expert){++audit_covered;break;}
            }
            if(getenv("PHONE_ROUTE_TRACE")){
                uint64_t set_hash=1469598103934665603ull;
                for(int e=0;e<256;++e)if(current[e])set_hash=(set_hash^(uint64_t)e)*1099511628211ull;
                if(getenv("PHONE_NOM_TRACE") && ((audit_rows+r==47 && l==27) || (audit_rows+r==68 && l==30))){
                    printf("actual_scores=%llu layer=%u values=",(unsigned long long)audit_rows+r,l);
                    for(int e=0;e<256;++e)printf("%s%.9g",e?",":"",all[e]);
                    printf("\n");
                }
                printf("route_step=%llu layer=%u ids=%016llx\n",(unsigned long long)audit_rows+r,l,(unsigned long long)set_hash);
            }
            if(audit_rows || r>0)++audit_transitions;
            memcpy(audit_previous[l],current,256);
        }
        for(int e=0;e<256;e++)if(frequencies[e])++audit_frequency[frequencies[e]];
    }
    audit_rows+=rows;
}
void phone_audit_report(void){
    if(!audit_rows)return;
    for(int f=1;f<=8;++f)if(audit_frequency[f])printf("block_route_frequency=%d groups=%llu\n",f,(unsigned long long)audit_frequency[f]);
    unsigned unique=0;
    for(unsigned l=0;l<audit_layers;++l)for(int e=0;e<256;++e)unique+=audit_seen[l][e];
    printf("route_audit rows=%llu layers=%u unrestricted_matches=%llu choices=%llu consecutive_matches=%llu transitions=%llu distinct_layer_experts=%u\n",
           (unsigned long long)audit_rows,audit_layers,(unsigned long long)audit_covered,(unsigned long long)(8*audit_layers*audit_rows),
           (unsigned long long)audit_overlap,(unsigned long long)(8*audit_transitions),unique);
}
static uint64_t phone_encode_us,phone_gpu_us,phone_exec_us;
void phone_pipeline_times(uint64_t *encode,uint64_t *gpu,uint64_t *exec){
    *encode=phone_encode_us;*gpu=phone_gpu_us;*exec=phone_exec_us;
    if(getenv("PHONE_BRIDGE_TIMES"))
        printf("service_event_us=%llu predict_us=%llu complete_map_us=%llu fallback_us=%llu predictions=%llu fallbacks=%llu\n",
               (unsigned long long)phone_service_arrival,(unsigned long long)phone_service_forecast,
               (unsigned long long)phone_service_test,(unsigned long long)phone_service_fallback,
               (unsigned long long)phone_forecast_count,(unsigned long long)phone_fallback_count);
}
static void phone_init_routing(ggml_metal_t ctx,id<MTLDevice> device){
        if(!ctx->phone_map_pipe) {
            NSError *error=nil;
            NSString *source=@"#include <metal_stdlib>\nusing namespace metal; kernel void slot_scores(device const float *p,device const int *m,device float *o,uint i[[thread_position_in_grid]]){int e=m[i%256];o[i]=e>=0?p[(i/256)*256+e]:0.0f;} kernel void slot_forecast(device const float *p,device const int *m,device float *o,device const float *f,device float *saved,uint i[[thread_position_in_grid]]){int e=m[i%256];o[i]=e>=0?p[(i/256)*256+e]:0.0f;if(i<256)saved[i]=f[i];}";
            source=[source stringByAppendingString:
              @" kernel void block_budget(device const float *p,device const int *m,device float *o,constant uint2 &cfg,uint i[[thread_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){"
               "threadgroup float partial[64],rank[256];float values[8];int e=m[i];"
               "for(uint t=0;t<cfg.x;++t){values[t]=e>=0?p[t*256+e]:0;float v=simd_max(values[t]);if(lane==0)partial[t*8+sg]=v;}"
               "threadgroup_barrier(mem_flags::mem_threadgroup);float importance=-1;"
               "if(e>=0)for(uint t=0;t<cfg.x;++t){float peak=0;for(uint j=0;j<8;++j)peak=max(peak,partial[t*8+j]);"
               "importance=max(importance,values[t]>=peak?2.0f:values[t]/max(peak,1e-30f));}"
               "rank[i]=importance;threadgroup_barrier(mem_flags::mem_threadgroup);uint better=0;"
               "if(e>=0)for(uint j=0;j<256 && better<cfg.y;++j)better+=uint(rank[j]>importance || (rank[j]==importance && j<i));"
               "for(uint t=0;t<cfg.x;++t)o[t*256+i]=e>=0 && better<cfg.y?values[t]:0.0f; }"];
            source=[source stringByAppendingString:
              @" kernel void forecast_union(device const float *p,device float *out,constant uint &n,uint i[[thread_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){"
               "threadgroup float partial[64];float v[8];for(uint t=0;t<n;++t){v[t]=p[t*256+i];float m=simd_max(v[t]);if(lane==0)partial[t*8+sg]=m;}"
               "threadgroup_barrier(mem_flags::mem_threadgroup);float best=-1e30f,avg=0;"
               "for(uint t=0;t<n;++t){float peak=partial[t*8];for(uint k=1;k<8;++k)peak=max(peak,partial[t*8+k]);float x=v[t]-peak;best=max(best,x);avg+=x;}"
               "out[i]=best+0.1f*avg/float(n);}"];
            if(getenv("PHONE_INLINE_TOP"))
                source=[source stringByAppendingString:
                    @" kernel void route_top(device const float *p,device const int *m,device float *o,constant float &eps,constant uint &rows,constant uint &slots,uint t[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]){"
                     "float v[8],chosen=0;uint pick=0;"
                     "uint groups=(slots+31)/32;for(uint j=0;j<groups;j++){int e=32*j+lane<slots?m[256*t+32*j+lane]:-1;v[j]=e<0?-INFINITY:p[256*t+e];}"
                     "for(uint r=0;r<8;r++){float best=-INFINITY;uint id=256;"
                     "for(uint j=0;j<groups;j++)if(v[j]>best){best=v[j];id=32*j+lane;}"
                     "float mx=simd_max(best);uint win=simd_min(best==mx?id:256u);"
                     "if(lane==r){chosen=mx;pick=win;}if(win<256 && id==win)v[win/32]=-INFINITY;}"
                     "float sum=simd_sum(chosen);if(lane<8){o[t*8+lane]=as_type<float>(pick);o[(rows+t)*8+lane]=chosen/(eps>0?sum+eps:max(sum,6.103515625e-5f));}}"];
            if(getenv("PHONE_ROUTE_GROUP_MAP") && getenv("PHONE_INLINE_TOP")){
                source=[source stringByReplacingOccurrencesOfString:@"uint t[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]){float v[8]"
                    withString:@"ushort t[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){threadgroup uint selected[64];float v[8]"];
                source=[source stringByReplacingOccurrencesOfString:@"o[t*8+lane]=as_type<float>(pick);" withString:@"selected[t*8+lane]=pick;o[t*8+lane]=as_type<float>(pick);"];
                source=[source stringByReplacingOccurrencesOfString:@"max(sum,6.103515625e-5f));}}" withString:
                    @"max(sum,6.103515625e-5f));}threadgroup_barrier(mem_flags::mem_threadgroup);"
                     "if(rows>5)return;if(lane<8){uint pos=8*t+lane,id=selected[pos],packed=0,n=0;"
                     "device uint2 *map=(device uint2 *)(o+16*rows);"
                     "for(uint i=0;i<rows*8;i++)if(selected[i]==id){if(i<pos){map[pos]=uint2(0);return;}packed|=i<<(6*n++);}"
                     "map[pos]=uint2(id|(n<<8),packed);}}"];
                if(getenv("PHONE_EXPERT_EIGHT")){
                    // A packed uint holds five 6-bit positions. Two four-row
                    // tiles keep eight input rows representable even when all
                    // rows choose the same expert. Positions remain absolute.
                    source=[source stringByReplacingOccurrencesOfString:@"if(rows>5)return;if(lane<8)"
                        withString:@"if(rows>5 && rows!=8)return;if(lane<8)"];
                    source=[source stringByReplacingOccurrencesOfString:@"for(uint i=0;i<rows*8;i++)if(selected[i]==id)"
                        withString:@"uint begin=rows==8?(t/4)*32:0,end=rows==8?begin+32:rows*8;for(uint i=begin;i<end;i++)if(selected[i]==id)"];
                }
                if(getenv("PHONE_SPLIT_HOT_GATE")){
                    GGML_ASSERT(!getenv("PHONE_INDIRECT_GROUPS") && (getenv("PHONE_FULL_BANK") || getenv("PHONE_FLASH_PARTIAL_PREFETCH")));
                    if(getenv("PHONE_COMPACT_HOT_GATE")){
                        source=[source stringByReplacingOccurrencesOfString:@"threadgroup uint selected[64];" withString:@"threadgroup uint selected[64],kind[64];"];
                        source=[source stringByReplacingOccurrencesOfString:@"packed=0,n=0;" withString:@"packed=0,n=0;bool owner=true;"];
                        source=[source stringByReplacingOccurrencesOfString:@"map[pos]=uint2(0);return;" withString:@"owner=false;break;"];
                        source=[source stringByReplacingOccurrencesOfString:@"map[pos]=uint2(id|(n<<8),packed);}}" withString:
                            @"map[pos]=owner?uint2(id|(n<<8),packed):uint2(0);kind[pos]=((rows==4 || rows==5) && owner)?1u+uint(m[256*rows+id]!=0):0u;}"
                             "threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);"
                             "uint ix=t*32+lane;if((rows==4 || rows==5) && ix<8*rows && kind[ix]){uint k=kind[ix],prefix=0;for(uint j=0;j<ix;j++)prefix+=uint(kind[j]==k);"
                             "((device uint2 *)(o+(k==1?64:80)*rows))[prefix]=((device uint2 *)(o+16*rows))[ix];}"
                             "if((rows==4 || rows==5) && ix<20){uint k=1+ix/10,count=0;for(uint j=0;j<8*rows;j++)count+=uint(kind[j]==k);"
                             "((device uint4 *)(o+(k==1?96:112)*rows))[ix%10]=uint4(1u<<(ix%10),count,1,0);}}"];
                    }else{
                    source=[source stringByReplacingOccurrencesOfString:@"map[pos]=uint2(0);return;"
                        withString:@"map[pos]=uint2(0);if(rows==4 || rows==5){((device uint2 *)(o+64*rows))[pos]=uint2(0);((device uint2 *)(o+80*rows))[pos]=uint2(0);}return;"];
                    source=[source stringByReplacingOccurrencesOfString:@"map[pos]=uint2(id|(n<<8),packed);}}"
                        withString:@"uint2 entry=uint2(id|(n<<8),packed);map[pos]=entry;if(rows==4 || rows==5){bool cold=m[256*rows+id]!=0;((device uint2 *)(o+64*rows))[pos]=cold?uint2(0):entry;((device uint2 *)(o+80*rows))[pos]=cold?entry:uint2(0);}}}"];
                    }
                }
                if(getenv("PHONE_INDIRECT_GROUPS")){
                    source=[source stringByReplacingOccurrencesOfString:@"threadgroup uint selected[64];" withString:@"threadgroup uint selected[64],first[64];"];
                    source=[source stringByReplacingOccurrencesOfString:@"packed=0,n=0;" withString:@"packed=0,n=0;bool owner=true;"];
                    source=[source stringByReplacingOccurrencesOfString:@"map[pos]=uint2(0);return;" withString:@"owner=false;break;"];
                    if(getenv("PHONE_COMPACT_BALLOT") && !getenv("PHONE_GROUP_ORDER")){
                        source=[source stringByReplacingOccurrencesOfString:@"selected[64],first[64];" withString:@"selected[64],first[64];threadgroup uint2 work[64];"];
                        source=[source stringByReplacingOccurrencesOfString:@"map[pos]=uint2(id|(n<<8),packed);}}" withString:
                            @"uint2 value=owner?uint2(id|(n<<8),packed):uint2(0);map[pos]=value;work[pos]=value;}"
                             "threadgroup_barrier(mem_flags::mem_threadgroup);"
                             "if(t==0){uint nslots=rows*8;uint2 v=lane<nslots?work[lane]:uint2(0);uint live=uint(v.x!=0);"
                             "uint prefix=simd_prefix_exclusive_sum(live),count=simd_sum(live);device uint2 *dst=(device uint2*)(o+32*rows);"
                             "if(live)dst[prefix]=v;"
                             "if(nslots>32){uint2 tail=lane+32<nslots?work[lane+32]:uint2(0);uint used=uint(tail.x!=0);"
                             "uint ix=simd_prefix_exclusive_sum(used);if(used)dst[count+ix]=tail;count+=simd_sum(used);}"
                             "if(lane<10)((device uint4*)(o+48*rows))[lane]=uint4(1u<<lane,count,1,0);}}"];
                        puts("compact_ballot_routes=1");
                    }else
                    source=[source stringByReplacingOccurrencesOfString:@"map[pos]=uint2(id|(n<<8),packed);}}" withString:
                        @"map[pos]=owner?uint2(id|(n<<8),packed):uint2(0);first[pos]=owner?1:0;}"
                         "threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);"
                         "uint ix=t*32+lane;if(ix<8*rows && first[ix]){uint prefix=0;for(uint j=0;j<ix;j++)prefix+=first[j];"
                         "((device uint2 *)(o+32*rows))[prefix]=((device uint2 *)(o+16*rows))[ix];}"
                         "if(ix<10){uint count=0;for(uint j=0;j<8*rows;j++)count+=first[j];"
                         "((device uint4 *)(o+48*rows))[ix]=uint4(1u<<ix,count,1,0);}}"];
                    const char *value=getenv("PHONE_GROUP_ORDER");if(value){
                        const int mode=atoi(value);
                        GGML_ASSERT(mode==1 || mode==2 || mode==3);
                        NSString *key=mode==1?@"((8-(entry.x>>8))*256+(entry.x&255))":mode==2?@"(entry.x&255)":@"((entry.x>>8)*256+(entry.x&255))";
                        NSString *code=[NSString stringWithFormat:
                            @"device uint2 *entries=(device uint2 *)(o+16*rows);uint2 entry=entries[ix];uint mykey=%@;"
                             "for(uint j=0;j<8*rows;j++)if(first[j]){entry=entries[j];uint key=%@;prefix+=key<mykey;}",key,key];
                        source=[source stringByReplacingOccurrencesOfString:@"for(uint j=0;j<ix;j++)prefix+=first[j];" withString:code];
                        printf("ordered_gpu_groups=%d\n",mode);
                    }
                }
            }
            if(getenv("PHONE_WINNER_IDS") && getenv("PHONE_ROW_SELECTIVE"))
                source=[source stringByReplacingOccurrencesOfString:@"e>=0?p[(i/256)*256+e]:0.0f" withString:@"e>=0?p[(i/256)*256+e]:(e<=-2?float(-2-e):0.0f)"];
            if(getenv("PHONE_ROW_ROUTING"))source=[source stringByReplacingOccurrencesOfString:@"m[i%256]" withString:@"m[i]"];
            if(getenv("PHONE_MAP_VOTE") || getenv("PHONE_RESERVE_VOTE"))source=[source stringByAppendingString:phone_route_vote_source];
            id<MTLLibrary> lib=[device newLibraryWithSource:source options:nil error:&error];
            GGML_ASSERT(lib);
            id<MTLFunction> fn=[lib newFunctionWithName:@"slot_scores"];
            ctx->phone_map_pipe=[device newComputePipelineStateWithFunction:fn error:&error];
            [fn release];
            if(getenv("PHONE_MAP_VOTE") || getenv("PHONE_RESERVE_VOTE")){
                fn=[lib newFunctionWithName:@"route_vote"];
                ctx->phone_vote_pipe=[device newComputePipelineStateWithFunction:fn error:&error];[fn release];GGML_ASSERT(ctx->phone_vote_pipe);
            }
            if(getenv("PHONE_INLINE_TOP")){
                fn=[lib newFunctionWithName:@"route_top"];
                ctx->phone_top_pipe=[device newComputePipelineStateWithFunction:fn error:&error];
                [fn release];GGML_ASSERT(ctx->phone_top_pipe);
            }
            fn=[lib newFunctionWithName:@"slot_forecast"];
            ctx->phone_map_forecast_pipe=[device newComputePipelineStateWithFunction:fn error:&error];
            [fn release];
            fn=[lib newFunctionWithName:@"block_budget"];ctx->phone_block_pipe=[device newComputePipelineStateWithFunction:fn error:&error];
            [fn release];fn=[lib newFunctionWithName:@"forecast_union"];
            ctx->phone_union_pipe=[device newComputePipelineStateWithFunction:fn error:&error];
            [fn release];[lib release];GGML_ASSERT(ctx->phone_union_pipe && ctx->phone_map_pipe && ctx->phone_map_forecast_pipe && ctx->phone_block_pipe);
            ctx->phone_arrived=[device newSharedEvent];
            if(getenv("PHONE_SPLIT_ARRIVAL"))ctx->phone_actual=[device newSharedEvent];
        }
}
// Sample the original compute-pass boundaries without splitting a command
// buffer, so the measured gaps include the normal shared-event dependencies.
struct phone_timeline {
    id<MTLCounterSampleBuffer> buffer,cycles;
    id<MTLDevice> device;
    uint64_t cpu0,gpu0;
    int layer,first,last,count;
    char kind;
    struct {int layer,first,last;char kind;} records[1024];
};
static char phone_measure_kernel(const struct ggml_tensor *n){
    const char *pick=getenv("PHONE_OP_TIMING");
    if(pick){
        bool hit=false;
        if(pick[0]=='#'){
            hit=n->op==GGML_OP_CUSTOM && (uint32_t)n->op_params[GGML_MAX_OP_PARAMS/4-1]==(uint32_t)strtoul(pick+1,NULL,16);
        }else if(pick[0]=='@'){
            hit=strcmp(ggml_op_name(n->op),pick+1)==0;
        }else if(n->op==GGML_OP_MUL_MAT && n->src[0]){
            hit=strstr(n->src[0]->name,pick)!=NULL;
        }
        if(hit)return 'Z';
    }
    if(n->op==GGML_OP_GATED_DELTA_NET)return 'K';
    if(n->op==GGML_OP_TOP_K && n->ne[0]==512)return 'T';
    if(n->op==GGML_OP_FLASH_ATTN_EXT)return 'F';
    if(n->op==GGML_OP_MUL_MAT_ID)return 'D';
    if(n->op==GGML_OP_CUSTOM)switch(n->op_params[GGML_MAX_OP_PARAMS/4-1]){
        case 0x52424938:
            if(n->src[2])return 'E';
            return n->src[1]->ne[2]>=16384?'A':'L';
        case 0x51424843:return 'H';
        case 0x51424844:return 'B';
        case 0x51424744:return 'G';
        case 0x51425370:return 'U';
        case 0x51425371:return 'W';
        case 0x51424438:return 'D';
    }
    if(n->op==GGML_OP_MUL_MAT && n->src[0]){
        const char *name=n->src[0]->name;
        if(strstr(name,"output.weight") && n->ne[0]>32000)return 'V';
        if(strstr(name,"attn_qkv") || strstr(name,"attn_gate"))return 'Q';
        if(strstr(name,"ssm_out"))return 'S';
        if(getenv("PHONE_TIMELINE_ALL")){
            if(strstr(name,"shexp"))return 'X';
            if(getenv("PHONE_TIMELINE_NAMES")){
                // one letter per distinct weight-name stem (text before the first '.' after "blk.N.")
                static char stems[26][48];static int nstems=0;
                const char *stem=name;if(!strncmp(stem,"blk.",4)){stem=strchr(stem+4,'.');stem=stem?stem+1:name;}
                char key[48];snprintf(key,sizeof(key),"%s",stem);{char *dot=strchr(key,'.');if(dot)*dot=0;}
                for(int i=0;i<nstems;++i)if(!strcmp(stems[i],key))return 'a'+i;
                if(nstems<26){snprintf(stems[nstems],48,"%s",key);printf("timeline_name %c=%s\n",'a'+nstems,key);return 'a'+nstems++;}
            }
            return 'M';
        }
    }
    if(getenv("PHONE_TIMELINE_ALL")){
        if(n->op==GGML_OP_CUSTOM)return 'Y';
        if(n->op==GGML_OP_RMS_NORM || n->op==GGML_OP_NORM)return 'N';
        if(!strcmp(ggml_op_name(n->op),"DSV4_HC_POST"))return 'P';
    }
    return 0;
}
static _Thread_local struct phone_timeline *phone_timed_graph;
id<MTLComputeCommandEncoder> phone_timed_encoder(id<MTLCommandBuffer> cmd,bool concurrent){
    struct phone_timeline *trace=phone_timed_graph;
    if(!trace || !trace->buffer || trace->count>=1024)return nil;
    int i=trace->count++;
    trace->records[i].layer=trace->layer;trace->records[i].first=trace->first;
    trace->records[i].last=trace->last;trace->records[i].kind=trace->kind;
    MTLComputePassDescriptor *pass=[MTLComputePassDescriptor computePassDescriptor];
    pass.dispatchType=concurrent?MTLDispatchTypeConcurrent:MTLDispatchTypeSerial;
    pass.sampleBufferAttachments[0].sampleBuffer=trace->buffer;
    pass.sampleBufferAttachments[0].startOfEncoderSampleIndex=2*i;
    pass.sampleBufferAttachments[0].endOfEncoderSampleIndex=2*i+1;
    if(trace->cycles){
        pass.sampleBufferAttachments[1].sampleBuffer=trace->cycles;
        pass.sampleBufferAttachments[1].startOfEncoderSampleIndex=2*i;
        pass.sampleBufferAttachments[1].endOfEncoderSampleIndex=2*i+1;
    }
    return [cmd computeCommandEncoderWithDescriptor:pass];
}
static void phone_start_timeline(struct phone_timeline *trace,id<MTLDevice> device){
    if(![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]){puts("stage_timestamp_supported=0");return;}
    id<MTLCounterSet> set=nil;
    for(id<MTLCounterSet> s in device.counterSets)if([s.name isEqualToString:MTLCommonCounterSetTimestamp]){set=s;break;}
    if(!set){puts("stage_timestamp_set=absent");return;}
    MTLCounterSampleBufferDescriptor *desc=[MTLCounterSampleBufferDescriptor new];
    desc.counterSet=set;desc.storageMode=MTLStorageModeShared;desc.sampleCount=2048;
    NSError *error=nil;trace->buffer=[device newCounterSampleBufferWithDescriptor:desc error:&error];
    if(getenv("PHONE_CYCLE_PROFILE")){
        static bool printed=false;
        for(id<MTLCounterSet> other in device.counterSets){
            if(!printed)for(id<MTLCounter> counter in other.counters)
                printf("gpu_counter_set=%s counter=%s\n",other.name.UTF8String,counter.name.UTF8String);
            if([other.name isEqualToString:MTLCommonCounterSetStageUtilization]){
                desc.counterSet=other;
                trace->cycles=[device newCounterSampleBufferWithDescriptor:desc error:nil];
            }
        }
        printed=true;
    }
    [desc release];
    if(!trace->buffer){printf("stage_timestamp_error=%s\n",error.localizedDescription.UTF8String);return;}
    trace->device=device;[device sampleTimestamps:&trace->cpu0 gpuTimestamp:&trace->gpu0];
    phone_timed_graph=trace;
}
static void phone_end_timeline(struct phone_timeline *trace,unsigned long long seq,NSArray *batches){
    phone_timed_graph=NULL;if(!trace->buffer)return;
    uint64_t cpu1=0,gpu1=0;[trace->device sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
    mach_timebase_info_data_t tb;mach_timebase_info(&tb);
    const double calibration=(double)(cpu1-trace->cpu0)*tb.numer/tb.denom/1000.0/MAX(1ULL,gpu1-trace->gpu0);
    double start_gpu=HUGE_VAL,end_gpu=0;for(id<MTLCommandBuffer> cmd in batches){
        if(cmd.GPUStartTime>0)start_gpu=fmin(start_gpu,cmd.GPUStartTime);
        end_gpu=fmax(end_gpu,cmd.GPUEndTime);
    }
    NSData *data=[trace->buffer resolveCounterRange:NSMakeRange(0,2*trace->count)];
    if(data.length>=2*trace->count*sizeof(uint64_t)){
        const uint64_t *t=data.bytes;uint64_t origin=0,latest=0;
        for(int i=0;i<trace->count;++i)if(t[2*i] && t[2*i]!=MTLCounterErrorValue && t[2*i+1]!=MTLCounterErrorValue && t[2*i+1]>=t[2*i]){
            if(!origin)origin=t[2*i];latest=MAX(latest,t[2*i+1]);
        }
        const bool nano=origin && fabs(origin*1e-9-start_gpu)<1.0;
        const double envelope_us=(end_gpu-start_gpu)*1e6;
        const double us=nano?1e-3:envelope_us/MAX(1ULL,latest-origin);
        printf("pass_calibration seq=%llu raw_first=%llu raw_span=%llu gpu_begin=%.9f gpu_span_us=%.3f counter_ns=%d device_sample_us_per_tick=%.7f normalized_us_per_tick=%.8f dispatch_samples=%d\n",
            seq,(unsigned long long)origin,(unsigned long long)(latest-origin),start_gpu,envelope_us,nano,calibration,us,
            [trace->device supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]);
        if(trace->cycles){
            NSData *data_cycles=[trace->cycles resolveCounterRange:NSMakeRange(0,2*trace->count)];
            if(data_cycles.length>=2*trace->count*sizeof(MTLCounterResultStageUtilization)){
                const MTLCounterResultStageUtilization *v=data_cycles.bytes;
                double durations[128]={0};uint64_t cycles[128]={0};
                for(int i=0;i<trace->count;++i){
                    uint64_t first=v[2*i].totalCycles,last=v[2*i+1].totalCycles;
                    if(first==MTLCounterErrorValue || last<=first || !t[2*i] || t[2*i+1]<=t[2*i] || t[2*i+1]==MTLCounterErrorValue)continue;
                    unsigned group=(unsigned char)trace->records[i].kind;
                    if(group<128){cycles[group]+=last-first;durations[group]+=(t[2*i+1]-t[2*i])*us;}
                }
                for(int k=1;k<128;++k)if(cycles[k] && durations[k]>0)
                    printf("stage_ticks seq=%llu kind=%c cycles=%llu us=%.3f cycles_per_us=%.3f\n",seq,k,cycles[k],durations[k],cycles[k]/durations[k]);
            }
        }
        for(int i=0;i<trace->count;++i){
            if(!t[2*i] || t[2*i]==MTLCounterErrorValue || t[2*i+1]==MTLCounterErrorValue || t[2*i+1]<t[2*i])continue;
            if(!origin)origin=t[2*i];
            printf("metal_pass seq=%llu layer=%d kind=%c first=%d last=%d start_us=%.2f end_us=%.2f\n",
                seq,trace->records[i].layer,trace->records[i].kind,trace->records[i].first,trace->records[i].last,
                (double)((int64_t)t[2*i]-(int64_t)origin)*us,(double)((int64_t)t[2*i+1]-(int64_t)origin)*us);
        }
    }
    [trace->cycles release];[trace->buffer release];printf("metal_pass_count=%d seq=%llu\n",trace->count,seq);
}
extern void phone_begin_direct_output(const struct ggml_tensor *,struct ggml_metal_buffer_id);
extern bool phone_end_direct_output(void);
static const struct ggml_tensor *phone_last_logits(const struct ggml_cgraph *gf,size_t bytes){
    for(int i=gf->n_nodes-1;i>=0;--i){
        const struct ggml_tensor *v=gf->nodes[i];
        if(v->op!=GGML_OP_MUL_MAT || v->view_src || v->type!=GGML_TYPE_F32 ||
           (v->ne[1]!=1 && v->ne[1]!=4) || v->ne[0]<32000 || strcmp(v->name,"result_output") ||
           !ggml_is_contiguous(v) || ggml_nbytes(v)!=bytes)continue;
        if(ggml_backend_buffer_get_alloc_size(v->buffer,v)!=bytes)return NULL;
        for(int j=i+1;j<gf->n_nodes;++j)for(int k=0;k<GGML_MAX_SRC;++k){
            const struct ggml_tensor *src=gf->nodes[j]->src[k];
            if(src && (src==v || src->view_src==v))return NULL;
        }
        return v;
    }
    return NULL;
}
static bool phone_history_read_node(const struct ggml_tensor *t){
    const int tag=t->op_params[GGML_MAX_OP_PARAMS/4-1];
    return t->op==GGML_OP_CUSTOM && (tag==0x51414852 || tag==0x52424131 || tag==0x52424132 || tag==0x52424134);
}
static _Thread_local const struct ggml_tensor *phone_history_output;
void phone_archive_io_release(void *object){[(id)object release];}
bool phone_archive_io_load(void **queue_ptr,void **file_ptr,int fd,const struct phone_archive_io_record *records,
                           size_t count,size_t row_bytes,size_t plane_bytes,bool interleaved){
    if(!phone_history_output || !count)return false;
    @autoreleasepool {
        struct ggml_metal_buffer_id dst=ggml_metal_get_buffer_id(phone_history_output);
        id<MTLBuffer> buffer=dst.metal;
        id<MTLDevice> device=buffer.device;
        if(@available(iOS 17.0,macOS 14.0,*)){
            NSError *error=nil;
            if(!*queue_ptr){
                MTLIOCommandQueueDescriptor *desc=[MTLIOCommandQueueDescriptor new];
                desc.type=MTLIOCommandQueueTypeConcurrent;
                desc.priority=MTLIOPriorityHigh;
                *queue_ptr=[device newIOCommandQueueWithDescriptor:desc error:&error];
                [desc release];
                if(!*queue_ptr){NSLog(@"Archive I/O queue: %@",error);return false;}
            }
            if(!*file_ptr){
                char path[PATH_MAX];
                struct stat file,opened;
                if(fcntl(fd,F_GETPATH,path)<0 || fstat(fd,&opened) || stat(path,&file) ||
                   file.st_dev!=opened.st_dev || file.st_ino!=opened.st_ino)return false;
                NSString *name=[[NSFileManager defaultManager] stringWithFileSystemRepresentation:path length:strlen(path)];
                *file_ptr=[device newIOFileHandleWithURL:[NSURL fileURLWithPath:name] error:&error];
                if(!*file_ptr){NSLog(@"Archive I/O handle: %@",error);return false;}
            }
            const bool pipeline=getenv("PHONE_HISTORY_PIPELINE_IO")!=NULL;
            NSMutableArray *submitted=pipeline?[NSMutableArray array]:nil;
            id<MTLIOCommandBuffer> commands=nil;
            size_t batch_start=0;
            const size_t half_record=4*row_bytes;
            for(size_t i=0;i<count;++i){
                if(!commands || (pipeline && i-batch_start>=64)){
                    if(commands){[commands commit];[submitted addObject:commands];}
                    commands=[(id<MTLIOCommandQueue>)*queue_ptr commandBuffer];
                    batch_start=i;
                }
                const size_t source=(size_t)records[i].physical*2*half_record;
                if(interleaved){
                    size_t end=i+1;
                    while(end<count && records[end].physical==records[end-1].physical+1 && records[end].row==records[end-1].row+4)++end;
                    const size_t length=(end-i)*2*half_record;
                    const size_t offset=dst.offs+2*(size_t)records[i].row*row_bytes;
                    GGML_ASSERT(offset+length<=buffer.length);
                    [commands loadBuffer:buffer offset:offset size:length sourceHandle:(id)*file_ptr sourceHandleOffset:source];
                    i=end-1;
                    continue;
                }
                const size_t offset=dst.offs+(size_t)records[i].row*row_bytes;
                GGML_ASSERT(offset+plane_bytes+half_record<=buffer.length);
                [commands loadBuffer:buffer offset:offset size:half_record sourceHandle:(id)*file_ptr sourceHandleOffset:source];
                [commands loadBuffer:buffer offset:offset+plane_bytes size:half_record sourceHandle:(id)*file_ptr sourceHandleOffset:source+half_record];
            }
            [commands commit];
            if(pipeline){
                [submitted addObject:commands];
                bool complete=true;
                for(id<MTLIOCommandBuffer> part in submitted){
                    [part waitUntilCompleted];
                    if(part.status!=MTLIOStatusComplete){NSLog(@"Archive Metal read: %@",part.error);complete=false;}
                }
                if(complete && submitted.count>1){
                    static dispatch_once_t once;
                    dispatch_once(&once,^{printf("archive_concurrent_io_batches=%lu\n",(unsigned long)submitted.count);});
                }
                return complete;
            }
            [commands waitUntilCompleted];
            if(commands.status!=MTLIOStatusComplete){NSLog(@"Archive Metal read: %@",commands.error);return false;}
            return true;
        }
        return false;
    }
}
static void phone_read_attention_history(struct ggml_tensor *node){
    struct ggml_tensor storage[7],out=phone_shared_tensor(node);
    const int tag=node->op_params[GGML_MAX_OP_PARAMS/4-1];
    if(tag==0x52424131 || tag==0x52424132 || tag==0x52424134){
        int n=node->src[3]?4:(node->src[2]?3:2);
        for(int i=0;i<n;++i){storage[i]=phone_shared_tensor(node->src[i]);out.src[i]=&storage[i];}
        struct ggml_custom_op_params params;
        memcpy(&params,node->op_params,sizeof(params));
        params.fun(&out,0,1,params.userdata);
        return;
    }
    for(int i=0;i<6+node->op_params[13];++i){storage[i]=phone_shared_tensor(node->src[i]);out.src[i]=&storage[i];}
    struct ggml_custom_op_params params;
    memcpy(&params,node->op_params,sizeof(params));
    struct ggml_tensor *destination=&out;
    if(getenv("PHONE_HISTORY_METAL_IO") && getenv("PHONE_HISTORY_UNION")){
        phone_history_output=node;
        params.fun(destination,0,1,params.userdata);
        phone_history_output=NULL;
        return;
    }
    if((getenv("PHONE_HISTORY_SERIAL_SERVICE") || getenv("PHONE_HISTORY_DIRECT_WORKERS")) && getenv("PHONE_HISTORY_UNION")){
        // The union gather dispatches its own I/O workers from task zero.
        static dispatch_once_t once;
        dispatch_once(&once,^{puts("archive_direct_gather_workers=1");});
        params.fun(destination,0,1,params.userdata);
        return;
    }
    dispatch_apply(4,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i){
        params.fun(destination,(int)i,4,params.userdata);
    });
}
static enum ggml_status phone_pipeline_graph(ggml_metal_t ctx,struct ggml_cgraph * gf) {
    @autoreleasepool {
        id<MTLDevice> device=ggml_metal_device_get_obj(ctx->dev);
        id<MTLCommandQueue> queue=ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        if(ctx->phone_compile)dispatch_group_wait(ctx->phone_compile,DISPATCH_TIME_FOREVER);
        phone_init_routing(ctx,device);
        int64_t graph_start=ggml_time_us();
        if(getenv("PHONE_DUMP_NODES") && gf->n_nodes>0){
            static unsigned dumped=0;
            const struct ggml_tensor *last=gf->nodes[gf->n_nodes-1];
            const unsigned key=1u<<(unsigned)(gf->n_nodes>0 && gf->nodes[0]->src[1]?gf->nodes[0]->src[1]->ne[1]%16:0);
            (void)last;
            static int large=0;
            if(gf->n_nodes>1000 && ++large==atoi(getenv("PHONE_DUMP_NODES"))){
                dumped|=key;
                for(int j=0;j<gf->n_nodes;++j){
                    const struct ggml_tensor *v=gf->nodes[j];
                    printf("graph_node %d op=%s name=%s ne=%lld,%lld,%lld tag=%x\n",j,ggml_op_desc(v),v->name,
                           (long long)v->ne[0],(long long)v->ne[1],(long long)v->ne[2],(unsigned)v->op_params[GGML_MAX_OP_PARAMS/4-1]);
                }
            }
        }
        int segment=getenv("PHONE_SEGMENT")?atoi(getenv("PHONE_SEGMENT")):0;
        const char *first_segment_setting=getenv("PHONE_FIRST_SEGMENT");
        int first_segment=first_segment_setting?atoi(first_segment_setting):segment;
        if(first_segment<=0)first_segment=segment;
        dispatch_group_t service=dispatch_group_create();
        bool launched=false;
        __block enum ggml_status service_status=GGML_STATUS_SUCCESS;
        atomic_bool archive_failed=false;
        atomic_bool *cancel_service=&archive_failed;
        NSMutableArray *batches=[NSMutableArray arrayWithObject:cmd];
        uint64_t seq=++ctx->phone_counter;
        bool observe=getenv("PHONE_ROUTE_CALIBRATE") && seq%4==0;
        struct phone_stream_bridge * markers[128]={0};
        struct ggml_tensor * nodes[128]={0};
        const bool split_arrival=getenv("PHONE_SPLIT_ARRIVAL") && getenv("PHONE_COMPLETE_MAP");
        const bool early_raw=getenv("PHONE_EARLY_SIGNAL") && (!getenv("PHONE_ROW_ROUTING") || split_arrival) &&
            !getenv("PHONE_LAG_ADMIT") && !getenv("PHONE_NOMINATE_WIDTH") && !getenv("PHONE_FUSE_FORECAST");
        int early_at[gf->n_nodes+1];
        memset(early_at,0,sizeof(early_at));
        bool early_layer[128]={0},actual_early[128]={0};
        int actual_at[gf->n_nodes+1];memset(actual_at,0,sizeof(actual_at));
        const bool two_signals=getenv("PHONE_TWO_SIGNALS") && split_arrival;
        const bool phase_read=getenv("PHONE_PHASE_READ");
        if(phase_read)GGML_ASSERT(getenv("PHONE_DIRECT_FIRST") && getenv("PHONE_COMPLETE_MAP") &&
            !getenv("PHONE_PARALLEL_MISS") && !getenv("PHONE_DOWN_REDUCE") && !getenv("PHONE_LAG_ADMIT") && !getenv("PHONE_WINNER_IDS"));
        struct phone_timeline timeline={};
        if(getenv("PHONE_ENCODER_TIMELINE") && getenv("PHONE_TIMELINE_ACTIVE")){
            static unsigned active=0;unsigned step=++active;
            int period=getenv("PHONE_INTERVAL_SPANS")?atoi(getenv("PHONE_INTERVAL_SPANS")):0;
            if(period>0?(step==3 || step%period==0):(step==3 || step==10 || step==18))phone_start_timeline(&timeline,device);
        }
        int capture_head=-1;
        id<MTLBuffer> saved_head=nil;
        if(getenv("PHONE_CAPTURE_HEAD") && (seq==3 || seq==17 || seq==49 || seq==81)){
            for(int i=0;i<gf->n_nodes;++i){
                const struct ggml_tensor *d=gf->nodes[i];
                if(d->op!=GGML_OP_MUL_MAT || d->src[1]->type!=GGML_TYPE_F32 || d->src[1]->ne[0]!=2048 || d->src[1]->ne[1]!=1)continue;
                const struct ggml_tensor *w=d->src[0]->view_src?d->src[0]->view_src:d->src[0];
                if(strstr(w->name,"output.weight") && d->ne[0]>200000){
                    capture_head=i;saved_head=[device newBufferWithLength:8192 options:MTLResourceStorageModeShared];break;
                }
            }
        }
        int down_at[gf->n_nodes+1];memset(down_at,0,sizeof(down_at));
        int down_count=0;
        if(phase_read){
            memset(ctx->phase_layer,0,sizeof(ctx->phase_layer));
            int last_layer=-1;
            for(int i=0;i<gf->n_nodes;++i){
                struct ggml_tensor *d=gf->nodes[i];
                if(phone_router_node(d)){
                    struct phone_stream_bridge *b=NULL;
                    memcpy(&b,(char *)d->op_params+32,sizeof(b));last_layer=b->layer;
                }else if(last_layer>0 && d->op==GGML_OP_MUL_MAT_ID && strstr(d->src[0]->name,"ffn_down_exps")){
                    down_at[i]=last_layer;ctx->phase_layer[last_layer]=true;++down_count;
                }
            }
        }
        int gate_at[gf->n_nodes+1];memset(gate_at,0,sizeof(gate_at));
        memset(ctx->late_gate_layer,0,sizeof(ctx->late_gate_layer));
        const char *split_filter=getenv("PHONE_SPLIT_LAYERS");
        const uint64_t split_layers=split_filter?strtoull(split_filter,NULL,16):UINT64_MAX;
        if(getenv("PHONE_LATE_GATE_WAIT")){
            GGML_ASSERT((getenv("PHONE_FULL_BANK") || getenv("PHONE_FLASH_PARTIAL_PREFETCH")) && getenv("PHONE_DIRECT_FIRST") && getenv("PHONE_COMPLETE_MAP"));
            int layer=-1,active=0;
            const bool five_only=getenv("PHONE_LATE_GATE_FIVE_ONLY")!=NULL;
            const bool partial_prefetch=getenv("PHONE_FLASH_PARTIAL_PREFETCH")!=NULL;
            for(int i=0;i<gf->n_nodes;++i){
                struct ggml_tensor *d=gf->nodes[i];
                if(phone_router_node(d)){
                    struct phone_stream_bridge *b=NULL;
                    memcpy(&b,(char *)d->op_params+32,sizeof(b));
                    const int rows=d->src[0]->ne[1];
                    layer=((rows==4 && !five_only) || (rows==5 && partial_prefetch))?b->layer:-1;
                }else if(layer>0 && (split_layers&(UINT64_C(1)<<layer)) && ((d->op==GGML_OP_CUSTOM && d->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424744) ||
                                     d->op==GGML_OP_MUL_MAT_ID)){
                    gate_at[i]=layer;ctx->late_gate_layer[layer]=true;
                    if(!ctx->phone_map_ready[layer])ctx->phone_map_ready[layer]=[device newSharedEvent];
                    ++active;layer=-1;
                }
            }
            static bool logged=false;if(active && !logged){logged=true;printf("late_gate_wait_layers=%d\n",active);}
        }
        int hot_down[gf->n_nodes+1], cold_down[gf->n_nodes+1];
        memset(hot_down,0,sizeof(hot_down));memset(cold_down,0,sizeof(cold_down));
        if(getenv("PHONE_SPLIT_HOT_DOWN")){
            int gate=-1,count=0,direct=0;
            for(int j=0;j<gf->n_nodes;++j){
                struct ggml_tensor *d=gf->nodes[j];
                if(gate_at[j])gate=j;
                else if(gate>=0 && d->op==GGML_OP_MUL_MAT_ID && strstr(d->src[0]->name,"ffn_down_exps")){
                    struct ggml_tensor *g=gf->nodes[gate];
                    if(d->src[1]==g && !d->src[3] && g->op==GGML_OP_CUSTOM && g->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424744){
                        hot_down[gate]=j;cold_down[j]=1;++count;
                        if(getenv("PHONE_EARLY_DOWN_DST") && phone_down_range_free(gf,gate,j)){cold_down[j]=2;++direct;}
                        if(!ctx->hot_down_tmp)ctx->hot_down_tmp=[device newBufferWithLength:5*ggml_nbytes(d)/d->ne[2] options:MTLResourceStorageModePrivate];
                        GGML_ASSERT(ctx->hot_down_tmp.length>=ggml_nbytes(d));
                    }else if(!count && gate_at[gate]==1){printf("hot_down_inputs=%s,%s,src3_%s\n",g->name,d->src[1]->name,d->src[3]?d->src[3]->name:"none");}
                    gate=-1;
                }
            }
            static bool logged=false;if(!logged && count){logged=true;printf("hot_expert_down_layers=%d\n",count);if(getenv("PHONE_EARLY_DOWN_DST"))printf("early_down_direct_layers=%d\n",direct);}
        }
        int previous_marker=-1;
        int order[128],count=0;
        for(int i=0;i<gf->n_nodes;++i){
            struct ggml_tensor *node=gf->nodes[i];if(!phone_router_node(node))continue;
            struct phone_stream_bridge * bridge=NULL;
            memcpy(&bridge,(char *)node->op_params+32,sizeof(bridge));
            GGML_ASSERT(bridge && count<128);
            int l=bridge->layer;
            GGML_ASSERT(l>=0 && l<128 && !markers[l]);
            markers[l]=bridge;nodes[l]=node;order[count++]=l;
            if(getenv("PHONE_FORECAST_ONLY") && bridge->destination>=0){
                GGML_ASSERT((getenv("PHONE_FULL_BANK") || getenv("PHONE_FLASH_PARTIAL_PREFETCH")) && getenv("PHONE_DIRECT_FIRST") && getenv("PHONE_COMPLETE_MAP"));
                for(int k=previous_marker+1;k<i;++k)if(gf->nodes[k]==node->src[1]){
                    early_at[k]=count;early_layer[l]=true;
                    static bool seen=false;if(!seen){seen=true;printf("full_bank_forecast_signal=1\n");}
                    break;
                }
            }else if(two_signals && bridge->destination>=0){
                int predicted=-1,actual=-1;
                for(int k=previous_marker+1;k<i;++k){
                    if(gf->nodes[k]==node->src[1])predicted=k;
                    if(gf->nodes[k]==node->src[0])actual=k;
                }
                if(predicted>=0 && actual>=0){
                    early_at[predicted]=count;early_layer[l]=true;
                    // Full physical maps need only the forecast. Signal actual scores at the
                    // existing router boundary so the intervening shared kernels stay together.
                    if(!getenv("PHONE_LAZY_ACTUAL")){
                        actual_at[actual]=count;actual_early[l]=true;
                    }else{
                        static unsigned seen_widths=0;
                        const unsigned width=node->src[0]->ne[1];
                        if(width<16 && !(seen_widths&(1u<<width))){
                            seen_widths|=1u<<width;printf("actual_at_router_positions=%u\n",width);
                        }
                    }
                    static bool seen=false;if(!seen){seen=true;printf("separate_route_signals=1 shared_window_nodes=%d\n",i-actual-1);}
                }
            }else if(getenv("PHONE_SHARED_WINDOW") && !getenv("PHONE_LAG_ADMIT") && !getenv("PHONE_NOMINATE_WIDTH") &&
               !getenv("PHONE_FUSE_FORECAST") && !getenv("PHONE_DIRECT_FORECAST")){
                int anchor=-1;bool actual=false,forecast=bridge->destination<0;
                for(int k=previous_marker+1;k<i;++k){
                    if(gf->nodes[k]==node->src[0]){anchor=k;actual=true;}
                    if(bridge->destination>=0 && gf->nodes[k]==node->src[1]){anchor=k;forecast=true;}
                }
                if(actual && forecast && anchor+1<i){
                    early_at[anchor]=count;early_layer[l]=true;
                    static bool logged[6][2]={};
                    int width=(int)node->src[0]->ne[1];
                    if(width>0 && width<=5 && !logged[width][l==0]){
                        logged[width][l==0]=true;
                        printf("shared_window_nodes=%d layer=%d width=%d\n",i-anchor-1,l,width);
                    }
                }
            }else if(early_raw && count>1 && bridge->destination>=0 && markers[order[count-2]]->destination==l){
                for(int k=i-1;k>previous_marker;--k){
                    if(gf->nodes[k]!=node->src[1])continue;
                    early_at[k]=count;
                    early_layer[l]=true;
                    break;
                }
            }
            ctx->split_arrival[l]=split_arrival && early_layer[l];
            previous_marker=i;
            if(!ctx->phone_ready[l]) {
                ctx->phone_ready[l]=[device newSharedEvent];
                if(phase_read && l>0)ctx->phone_down_ready[l]=[device newSharedEvent];
                ctx->phone_maps[l]=[device newBufferWithLength:(getenv("PHONE_ROW_ROUTING")?9216:1024) options:MTLResourceStorageModeShared];
                ctx->phone_forecasts[l]=[device newBufferWithLength:(getenv("PHONE_ROW_ROUTING")?8192:1024) options:MTLResourceStorageModeShared];
                if(l==0 && getenv("PHONE_DIRECT_FIRST")){
                    int32_t *map=(int32_t*)ctx->phone_maps[l].contents;
                    for(size_t e=0;e<ctx->phone_maps[l].length/sizeof(*map);++e)map[e]=e%256;
                }
            }
        }
        if(getenv("PHONE_CAUSAL_ADVICE")){
            memset(ctx->hints,0,sizeof(ctx->hints));
            int pending=-1,used=0;
            for(int k=0;k<gf->n_nodes;++k){
                int l=0,d=0;
                if(!strncmp(gf->nodes[k]->name,"readhint_",9) && sscanf(gf->nodes[k]->name,"readhint_%d_%d",&l,&d)==2 && d==2)pending=k;
                if(early_at[k] && pending>=0){
                    const struct ggml_tensor *hint=gf->nodes[pending];
                    sscanf(hint->name,"readhint_%d_%d",&l,&d);
                    struct ggml_metal_buffer_id src=ggml_metal_get_buffer_id(hint);
                    id<MTLBuffer> buf=src.metal;
                    if(buf.storageMode==MTLStorageModeShared && markers[order[early_at[k]-1]]->layer<l){
                        struct phone_read_hint *h=&ctx->hints[early_at[k]-1];
                        h->score=(const float *)((const char *)buf.contents+src.offs);h->layer=l;
                        h->epoch=phone_hint_owners(l,h->owned);++used;
                    }
                    pending=-1;
                }
            }
            static int high=0;if(used>high){high=used;printf("causal_hint_layers=%d\n",used);}
        }
        if(phase_read){
            static unsigned largest=0;if(count>(int)largest){largest=count;printf("phased_projection_waits=%d routing_markers=%d\n",down_count,count);}
        }
        static unsigned verify_samples=0;
        const bool sample=getenv("PHONE_PROFILE") && segment>0 && (getenv("PHONE_VERIFY_REGION")?++verify_samples==3:seq==12);
        const bool debug_groups=getenv("PHONE_QUIET_ENCODER")==NULL;
        int origins[128];for(int l=0;l<128;++l)origins[l]=-1;
        bool lag=getenv("PHONE_LAG_ADMIT") && seq>8 && count==40;
        for(int j=0;j<count;++j){
            int origin=order[j],dest=markers[origin]->destination;
            if(dest>=0)origins[dest]=origin;
            if(ctx->phone_ready[origin].signaledValue==0)lag=false;
        }
        const int *previous_origin=lag?origins:NULL;
        int stride=getenv("PHONE_LAG_GROUP")?atoi(getenv("PHONE_LAG_GROUP")):1;
        const bool row_routing_enabled=getenv("PHONE_ROW_ROUTING")!=NULL;
        const bool read_kept_forecast=getenv("PHONE_READ_KEPT_FORECAST") && getenv("PHONE_KEEP_FORECAST") &&
            getenv("PHONE_JOIN_ROUTERS") && getenv("PHONE_COMPLETE_MAP") && getenv("PHONE_ROW_SELECTIVE") &&
            !getenv("PHONE_WINNER_IDS") && !getenv("PHONE_NOMINATE_WIDTH") && !lag;
        NSMutableDictionary *programs=nil;
        unsigned replayed_programs=0;
        if(getenv("PHONE_ENCODE_PROGRAM") && gf->uid && !debug_groups && !getenv("PHONE_PROFILE") &&
           !getenv("PHONE_CAPTURE_HEAD") && !getenv("PHONE_ROUTE_AUDIT") && !getenv("PHONE_SPLIT_HOT_GATE") &&
           !getenv("PHONE_SPLIT_HOT_DOWN")){
            int slot=gf->uid%8;
            if(ctx->program_uids[slot]!=gf->uid){
                [ctx->programs[slot] release];ctx->programs[slot]=[[NSMutableDictionary alloc] init];
                ctx->program_uids[slot]=gf->uid;
            }
            programs=ctx->programs[slot];
        }
        const struct ggml_tensor *direct=NULL;
        id<MTLBuffer> direct_buf=nil;
        if(phone_requested_output && !programs && getenv("PHONE_DIRECT_OUTPUT")){
            direct=phone_last_logits(gf,phone_requested_bytes);
            if(direct)direct_buf=[device newBufferWithBytesNoCopy:phone_requested_output length:phone_requested_bytes
                                                    options:MTLResourceStorageModeShared deallocator:nil];
            if(direct_buf)phone_begin_direct_output(direct,(struct ggml_metal_buffer_id){direct_buf,0});
        }
        int encoded_markers=0;
        const int *orders_ptr=order;
        struct phone_stream_bridge **markers_ptr=markers;
        struct ggml_tensor **nodes_ptr=nodes;
        const bool first_forecast_submit=getenv("PHONE_SUBMIT_FORECAST") && segment>0 && two_signals && !previous_origin && !sample;
        void (^begin_service)(id<MTLCommandBuffer>)=^(id<MTLCommandBuffer> first){
            dispatch_group_async(service,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                service_status=phone_serve(ctx,first,seq,count,orders_ptr,markers_ptr,nodes_ptr,previous_origin,cancel_service);
            });
        };
        const bool overlap_admit=getenv("PHONE_DEFER_ADMISSION_WAIT") && getenv("PHONE_GENERATING_RBA");
        int admission_wait_at=-1;
        uint64_t admission_value=0;
        for(int i=0;i<gf->n_nodes;) {
            struct ggml_tensor * node=gf->nodes[i];
            if(i==admission_wait_at){
                [cmd encodeWaitForEvent:ctx->admission_progress value:admission_value];
                admission_wait_at=-1;
            }
            if(phone_history_read_node(node)){
                if(overlap_admit && node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x52424131 && node->src[2] && !getenv("PHONE_CHECK_RBA")){
                    GGML_ASSERT(admission_wait_at<0 && node->src[2]->type==GGML_TYPE_I32 && ggml_nelements(node->src[2])==512);
                    for(int next=i+1;next<gf->n_nodes && admission_wait_at<0;++next){
                        struct ggml_tensor *candidate=gf->nodes[next];
                        if(phone_history_read_node(candidate))admission_wait_at=next;
                        for(int j=0;j<GGML_MAX_SRC && candidate->src[j];++j){
                            if(candidate->src[j]==node)admission_wait_at=next;
                        }
                    }
                    GGML_ASSERT(admission_wait_at>i);
                    if(!ctx->admission_progress)ctx->admission_progress=[device newSharedEvent];
                    if(!ctx->admission_snapshot)ctx->admission_snapshot=[device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                    GGML_ASSERT(ctx->admission_progress && ctx->admission_snapshot);
                    const struct ggml_metal_buffer_id ids=ggml_metal_get_buffer_id(node->src[2]),pos=ggml_metal_get_buffer_id(node->src[1]);
                    id<MTLBlitCommandEncoder> save=[cmd blitCommandEncoder];
                    [save copyFromBuffer:ids.metal sourceOffset:ids.offs toBuffer:ctx->admission_snapshot destinationOffset:0 size:2048];
                    [save copyFromBuffer:pos.metal sourceOffset:pos.offs toBuffer:ctx->admission_snapshot destinationOffset:2048 size:4];
                    [save endEncoding];
                    id<MTLSharedEvent> event=ctx->admission_progress;
                    uint64_t ready=(++ctx->history_ticket)*2;
                    admission_value=ready+1;
                    [cmd encodeSignalEvent:event value:ready];
                    dispatch_group_async(service,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                        while(![event waitUntilSignaledValue:ready timeoutMS:5]){
                            if(cmd.status==MTLCommandBufferStatusError){event.signaledValue=ready+1;return;}
                        }
                        struct ggml_tensor out=phone_shared_tensor(node);
                        struct ggml_tensor raw=*node->src[0],position=*node->src[1],nominated=*node->src[2];
                        nominated.data=ctx->admission_snapshot.contents;
                        position.data=(char*)nominated.data+2048;
                        out.src[0]=&raw;out.src[1]=&position;out.src[2]=&nominated;
                        struct ggml_custom_op_params params;memcpy(&params,node->op_params,sizeof(params));
                        params.fun(&out,0,1,params.userdata);
                        event.signaledValue=ready+1;
                    });
                    if(getenv("PHONE_FLUSH_RBA_ADMISSION")){
                        [cmd commit];
                        if(!launched){launched=true;begin_service(cmd);}
                        cmd=[queue commandBuffer];[batches addObject:cmd];
                    }
                    static bool reported=false;if(!reported){reported=true;printf("rba_admission_overlap_nodes=%d\n",admission_wait_at-i-1);}
                    ++i;continue;
                }
                bool prefill_read=false;
                if(node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51414852){
                    const struct ggml_tensor *selection=node->src[node->op_params[13]?1:0];
                    prefill_read=selection && selection->ne[1]>1;
                }
                if(getenv("PHONE_HISTORY_ASYNC") || (prefill_read && getenv("PHONE_ASYNC_ARCHIVE_PREFILL"))){
                    if(!ctx->history_progress)ctx->history_progress=[device newSharedEvent];
                    id<MTLSharedEvent> event=ctx->history_progress;
                    uint64_t ready=(++ctx->history_ticket)*2;
                    [cmd encodeSignalEvent:event value:ready];
                    id<MTLCommandBuffer> producer=cmd;
                    if(getenv("PHONE_HISTORY_ASYNC") || (prefill_read && getenv("PHONE_ASYNC_ARCHIVE_PREFILL"))){
                        [cmd commit];
                        if(!launched){launched=true;begin_service(cmd);}
                        cmd=[queue commandBuffer];[batches addObject:cmd];
                    }
                    dispatch_queue_t host_queue=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
                    if(getenv("PHONE_HISTORY_SERIAL_SERVICE") || (prefill_read && getenv("PHONE_ASYNC_ARCHIVE_PREFILL"))){
                        // The GPU consumes gathers in layer order. Queue the next
                        // rendezvous behind the current one instead of blocking a
                        // global worker on every outstanding layer's future event.
                        if(!ctx->history_service){
                            dispatch_queue_attr_t attr=dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INITIATED,0);
                            ctx->history_service=dispatch_queue_create("millie.attention.archive",attr);
                            puts("archive_serial_host_service=1");
                        }
                        host_queue=ctx->history_service;
                    }
                    dispatch_group_async(service,host_queue,^{
                        const int64_t wait_start=ggml_time_us();
                        while(event.signaledValue<ready){
                            if(producer.status==MTLCommandBufferStatusError){event.signaledValue=ready+1;return;}
                            if(ggml_time_us()-wait_start>=1500){
                                [event waitUntilSignaledValue:ready timeoutMS:2];
                            }
                        }
                        phone_read_attention_history(node);
                        event.signaledValue=ready+1;
                    });
                    [cmd encodeWaitForEvent:event value:ready+1];
                    ++i;continue;
                }
                [cmd commit];
                if(!launched){launched=true;begin_service(cmd);}
                const bool timing=getenv("PHONE_RBA_BARRIER_TIMING") && getenv("PHONE_GENERATING_RBA");
                const int64_t begin=timing?ggml_time_us():0;
                [cmd waitUntilCompleted];
                if(cmd.status!=MTLCommandBufferStatusCompleted){
                    GGML_LOG_ERROR("archive Metal command buffer failed: %s\n",
                                   cmd.error.localizedDescription.UTF8String ?: "unknown error");
                    atomic_store_explicit(cancel_service,true,memory_order_relaxed);
                    dispatch_group_wait(service,DISPATCH_TIME_FOREVER);
                    dispatch_release(service);
                    if(direct_buf){
                        phone_end_direct_output();
                        [direct_buf release];
                    }
                    [saved_head release];
                    return GGML_STATUS_FAILED;
                }
                const int64_t ready=timing?ggml_time_us():0;
                phone_read_attention_history(node);
                if(timing){
                    const uint32_t tag=node->op_params[GGML_MAX_OP_PARAMS/4-1];
                    int stage=tag==0x52424131?0:(tag==0x52424132?1:2);
                    static uint64_t waits[3],bodies[3],counts[3];
                    waits[stage]+=ready-begin;bodies[stage]+=ggml_time_us()-ready;
                    if(++counts[stage]%320==0)printf("archive_host_barrier stage=%s calls=%llu drain_us=%llu callback_us=%llu\n",
                            stage==0?"admit":(stage==1?"rerank":"gather"),(unsigned long long)counts[stage],
                            (unsigned long long)waits[stage],(unsigned long long)bodies[stage]);
                }
                cmd=[queue commandBuffer];[batches addObject:cmd];
                ++i;continue;
            }
            if(!phone_router_node(node)) {
                if(i==capture_head){
                    struct ggml_metal_buffer_id b=ggml_metal_get_buffer_id(node->src[1]);
                    id<MTLBlitCommandEncoder> blit=[cmd blitCommandEncoder];
                    [blit copyFromBuffer:b.metal sourceOffset:b.offs toBuffer:saved_head destinationOffset:0 size:8192];
                    [blit endEncoding];
                }
                const bool split_gate=gate_at[i] && getenv("PHONE_SPLIT_HOT_GATE") && node->op==GGML_OP_CUSTOM &&
                    node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424744;
                if(split_gate){
                    ggml_metal_op_t hot=ggml_metal_op_init(ctx->dev,cmd,gf,ctx->finfo,i,i+1,ctx->use_concurrency,debug_groups,0);
                    phone_set_gate_phase(hot,1);GGML_ASSERT(ggml_metal_op_encode(hot,0)==1);
                    ggml_metal_op_free(hot);
                    if(hot_down[i]){
                        int j=hot_down[i];
                        ggml_metal_op_t early=ggml_metal_op_init(ctx->dev,cmd,gf,ctx->finfo,j,j+1,ctx->use_concurrency,debug_groups,0);
                        phone_set_down_phase(early,1,cold_down[j]==2?NULL:ctx->hot_down_tmp);
                        GGML_ASSERT(ggml_metal_op_encode(early,0)==1);
                        ggml_metal_op_free(early);
                    }
                    static bool seen=false;if(!seen){seen=true;printf("hot_expert_gate_before_reads=1\n");}
                }
                if(gate_at[i])[cmd encodeWaitForEvent:ctx->phone_ready[gate_at[i]] value:seq];
                if(down_at[i])[cmd encodeWaitForEvent:ctx->phone_down_ready[down_at[i]] value:seq];
                if(cold_down[i]==1){
                    struct ggml_metal_buffer_id dst=ggml_metal_get_buffer_id(node);
                    id<MTLBlitCommandEncoder> blit=[cmd blitCommandEncoder];
                    [blit copyFromBuffer:ctx->hot_down_tmp sourceOffset:0 toBuffer:dst.metal destinationOffset:dst.offs size:ggml_nbytes(node)];
                    [blit endEncoding];
                }
                int end=i+1;
                bool measure=sample && launched && (encoded_markers==9 || encoded_markers==12 || encoded_markers==40);
                bool fused_profile=measure && getenv("PHONE_FUSED_PROFILE");
                if(measure){
                    if(cmd.label!=nil || i>0){[cmd commit];cmd=[queue commandBuffer];[batches addObject:cmd];}
                    const struct ggml_tensor *input=node->src[0];
                    cmd.label=[NSString stringWithFormat:@"probe_%d_%s_%s_src_%s_%lldx%lld",encoded_markers,ggml_op_name(node->op),node->name,input?input->name:"none",(long long)(input?input->ne[0]:0),(long long)(input?input->ne[1]:0)];
                }
                if(!cold_down[i] && (!measure || fused_profile)){
                    while(end<gf->n_nodes&&end!=admission_wait_at&&end!=capture_head&&!gate_at[end]&&!cold_down[end]&&!down_at[end]&&!early_at[end-1]&&!actual_at[end-1]&&!phone_history_read_node(gf->nodes[end])&&!phone_router_node(gf->nodes[end])) ++end;
                }
                if(phone_timed_graph && getenv("PHONE_TIMELINE_DETAIL")){
                    for(int k=i+1;k<end;++k){
                        struct ggml_tensor *d=gf->nodes[k];
                        if((d->op==GGML_OP_CUSTOM && (d->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424744 ||
                            d->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424843)) || d->op==GGML_OP_MUL_MAT_ID ||
                           (d->op==GGML_OP_MUL_MAT && d->src[0] && (strstr(d->src[0]->name,"attn_qkv") ||
                             strstr(d->src[0]->name,"ssm_out") || strstr(d->src[0]->name,"output.weight")))){
                            end=k;break;
                        }
                    }
                    char scope='C';
                    if(node->op==GGML_OP_CUSTOM && node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424744)scope='G';
                    if(node->op==GGML_OP_MUL_MAT_ID)scope='D';
                    if(node->op==GGML_OP_CUSTOM && node->op_params[GGML_MAX_OP_PARAMS/4-1]==0x51424843)scope='H';
                    if(node->op==GGML_OP_MUL_MAT && node->src[0]){
                        const char *n=node->src[0]->name;if(strstr(n,"attn_qkv"))scope='Q';else if(strstr(n,"ssm_out"))scope='S';
                        else if(strstr(n,"output.weight"))scope=node->ne[0]>32000?'V':'O';
                    }
                    timeline.kind=scope;
                }
                const char *scope_filter=phone_timed_graph?getenv("PHONE_ISOLATE_KERNEL"):NULL;
                bool single_scope=false;
                if(scope_filter){
                    const char kind=phone_measure_kernel(node);
                    single_scope=kind && strchr(scope_filter,kind);
                    timeline.kind=single_scope?kind:'C';
                    if(!single_scope)for(int k=i+1;k<end;++k){
                        const char next=phone_measure_kernel(gf->nodes[k]);
                        if(next && strchr(scope_filter,next)){end=k;break;}
                    }
                }
                NSNumber *key=programs?@(((uint64_t)(uint32_t)i<<32)|(uint32_t)end):nil;
                id previous=key?[programs objectForKey:key]:nil;
                int program_state=previous?phone_program_state(previous):0;
                if(program_state==1){
                    phone_program_replay(previous,cmd,ctx->use_concurrency);++replayed_programs;
                }else{
                id recording=(programs && program_state==0)?phone_program_new():nil;
                if(phone_timed_graph){timeline.layer=encoded_markers;if(!scope_filter && !getenv("PHONE_TIMELINE_DETAIL"))timeline.kind='C';timeline.first=i;timeline.last=end;}
                ggml_metal_op_t op=ggml_metal_op_init(ctx->dev,cmd,gf,ctx->finfo,i,end,ctx->use_concurrency,debug_groups,0);
                if(recording)phone_record_commands(op,recording);
                if(split_gate)phone_set_gate_phase(op,2);
                if(cold_down[i])phone_set_down_phase(op,2,NULL);
                for(int j=0;j<ggml_metal_op_n_nodes(op);) {
                    int n=ggml_metal_op_encode(op,j);if(n==0)break;
                    if(seq==44 && getenv("PHONE_OP_LEDGER")){
                        int index=phone_fused_index(op,j);const struct ggml_tensor *head=gf->nodes[index];
                        const struct ggml_tensor *src=head->src[0];
                        printf("op_ledger i=%d n=%d op=%s tag=%x dims=%lld,%lld,%lld weight=%s name=%s bytes=%zu\n",
                            index,n,ggml_op_name(head->op),head->op==GGML_OP_CUSTOM?(unsigned)head->op_params[GGML_MAX_OP_PARAMS/4-1]:0,
                            (long long)head->ne[0],(long long)head->ne[1],(long long)head->ne[2],
                            src?src->name:"none",head->name,ggml_nbytes(head));
                    }
                    if(fused_profile){
                        struct ggml_tensor *head=gf->nodes[phone_fused_index(op,j)];
                        const struct ggml_tensor *src=head->src[0];
                        cmd.label=[NSString stringWithFormat:@"probe_%d_fused%d_%s_%s_src_%s",encoded_markers,n,ggml_op_name(head->op),head->name,src?src->name:"none"];
                        end=phone_fused_index(op,j+n);break;
                    }
                    j+=n;
                    if(single_scope){
                        if(j<ggml_metal_op_n_nodes(op))end=phone_fused_index(op,j);
                        if(timeline.count>0)timeline.records[timeline.count-1].last=end;
                        break;
                    }
                }
                ggml_metal_op_free(op);
                if(recording){
                    if(previous)phone_program_check(previous,recording);
                    else [programs setObject:recording forKey:key];
                }
                }
                if(early_at[end-1]){
                    const int ordinal=early_at[end-1];
                    const int layer=order[ordinal-1];
                    const bool direct=read_kept_forecast || (getenv("PHONE_KEEP_FORECAST") && getenv("PHONE_FORECAST_ONLY"));
                    if(read_kept_forecast){static bool once=false;if(!once){once=true;puts("kept_forecast_skipped_blit=1");}}
                    if(direct){
                        static bool seen=false;if(!seen){seen=true;printf("direct_full_bank_forecast=1\n");}
                    }
                    if(markers[layer]->destination>=0 && !direct){
                        const struct ggml_tensor *src=nodes[layer]->src[1];
                        struct ggml_metal_buffer_id forecast=ggml_metal_get_buffer_id(src);
                        id<MTLBlitCommandEncoder> blit=[cmd blitCommandEncoder];
                        [blit copyFromBuffer:forecast.metal sourceOffset:forecast.offs toBuffer:ctx->phone_forecasts[layer] destinationOffset:0 size:(row_routing_enabled?1024*src->ne[1]:1024)];
                        [blit endEncoding];
                    }
                    [cmd encodeSignalEvent:ctx->phone_arrived value:seq*128+ordinal];
                    if(seq<=2 && ordinal==2)printf("early_forecast_signal=1\n");
                }
                if(actual_at[end-1])[cmd encodeSignalEvent:ctx->phone_actual value:seq*128+actual_at[end-1]];
                if(first_forecast_submit && !launched && early_at[end-1]==1){
                    [cmd commit];launched=true;begin_service(cmd);
                    cmd=[queue commandBuffer];[batches addObject:cmd];
                    static unsigned seen=0;const unsigned nt=nodes[order[0]]->src[0]->ne[1];
                    if(nt<16 && !(seen&(1u<<nt))){seen|=1u<<nt;printf("submitted_first_forecast_positions=%u\n",nt);}
                }
                i=end;continue;
            }
            if(sample && [cmd.label hasPrefix:@"probe_"]){
                [cmd commit];cmd=[queue commandBuffer];[batches addObject:cmd];
                cmd.label=[NSString stringWithFormat:@"probe_%d_routing_wait_map",encoded_markers];
            }
            int l=order[encoded_markers++];struct phone_stream_bridge *bridge=markers[l];
            uint32_t cfg[2]={(uint32_t)(ggml_nelements(node)/256),getenv("PHONE_BLOCK_BUDGET")?(uint32_t)atoi(getenv("PHONE_BLOCK_BUDGET")):0};
            bool budget=cfg[0]>1 && cfg[0]<=8 && cfg[1]>=8 && cfg[1]<=32;
            bool multi_forecast=bridge->destination>=0 && getenv("PHONE_NOMINATE_WIDTH") && node->src[1]->ne[1]>1;
            bool fused=!multi_forecast && !budget && lag && stride>1 && origins[l]>=0 && bridge->destination>=0;
            const bool direct_forecast=getenv("PHONE_DIRECT_FORECAST") && getenv("PHONE_ROW_SELECTIVE") && !lag && !multi_forecast;
            const bool publish_after_map=getenv("PHONE_FUSE_FORECAST") && !lag && !row_routing_enabled && !budget &&
                !multi_forecast && origins[l]>=0 && bridge->destination>=0 && cfg[0]==1;
            fused=fused || publish_after_map;
            if(observe && origins[l]>=0){
                if(!ctx->phone_observed[l])ctx->phone_observed[l]=[device newBufferWithLength:1024 options:MTLResourceStorageModeShared];
                struct ggml_metal_buffer_id src=ggml_metal_get_buffer_id(node->src[0]);
                id<MTLBlitCommandEncoder> observer=[cmd blitCommandEncoder];
                [observer copyFromBuffer:src.metal sourceOffset:src.offs toBuffer:ctx->phone_observed[l] destinationOffset:0 size:1024];
                [observer endEncoding];
            }
            if(multi_forecast){
                uint32_t rows=(uint32_t)node->src[1]->ne[1];GGML_ASSERT(rows<=8);
                struct ggml_metal_buffer_id src=ggml_metal_get_buffer_id(node->src[1]);
                id<MTLComputeCommandEncoder> reducer=[cmd computeCommandEncoder];
                [reducer setComputePipelineState:ctx->phone_union_pipe];
                [reducer setBuffer:src.metal offset:src.offs atIndex:0];
                [reducer setBuffer:ctx->phone_forecasts[l] offset:0 atIndex:1];
                [reducer setBytes:&rows length:sizeof(rows) atIndex:2];
                [reducer dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [reducer endEncoding];
            }else if(bridge->destination>=0 && !fused && !direct_forecast && !read_kept_forecast && !early_layer[l]) {
                struct ggml_metal_buffer_id src=ggml_metal_get_buffer_id(node->src[1]);
                id<MTLBlitCommandEncoder> blit=[cmd blitCommandEncoder];
                [blit copyFromBuffer:src.metal sourceOffset:src.offs toBuffer:ctx->phone_forecasts[l] destinationOffset:0 size:(getenv("PHONE_ROW_ROUTING")?1024*node->src[1]->ne[1]:1024)];
                [blit endEncoding];
            }
            if(ctx->split_arrival[l] && !actual_early[l])
                [cmd encodeSignalEvent:ctx->phone_actual value:seq*128+encoded_markers];
            if(!early_layer[l] && !publish_after_map && (!lag || origins[l]<0 || encoded_markers%stride==0))[cmd encodeSignalEvent:ctx->phone_arrived value:seq*128+encoded_markers];
            if(first_forecast_submit && !launched && encoded_markers==1 && !early_layer[l]){
                // A backend split can place the first forecast-producing tensor in
                // the upstream graph. Its first in-graph signal then lives here.
                [cmd commit];launched=true;begin_service(cmd);
                cmd=[queue commandBuffer];[batches addObject:cmd];
                static unsigned seen=0;const unsigned nt=node->src[0]->ne[1];
                if(nt<16 && !(seen&(1u<<nt))){seen|=1u<<nt;printf("submitted_first_forecast_positions=%u at_router=1\n",nt);}
            }
            if((!lag || origins[l]<0) && !(l==0 && getenv("PHONE_DIRECT_FIRST")))[cmd encodeWaitForEvent:(ctx->late_gate_layer[l]?ctx->phone_map_ready[l]:ctx->phone_ready[l]) value:seq];
            struct ggml_metal_buffer_id src=ggml_metal_get_buffer_id(node->src[0]),dst=ggml_metal_get_buffer_id(node);
            if(phone_timed_graph){timeline.layer=l;timeline.kind='R';timeline.first=i;timeline.last=i+1;}
            id<MTLComputeCommandEncoder> enc=phone_timed_graph?phone_timed_encoder(cmd,false):nil;
            if(!enc)enc=[cmd computeCommandEncoder];
            bool inline_top=node->op_params[10]==0x51425450;
            uint32_t vote=0;
            if(ctx->phone_vote_pipe && getenv("PHONE_MAP_VOTE") && inline_top && (cfg[0]==1 || cfg[0]==4) &&
               getenv("PHONE_ROUTE_GROUP_MAP") && !getenv("PHONE_INDIRECT_GROUPS") && !getenv("PHONE_SPLIT_HOT_GATE"))
                vote=atoi(getenv("PHONE_MAP_VOTE"));
            if(vote){
                [enc setBytes:&vote length:4 atIndex:6];
                static unsigned seen=0;if(!(seen&cfg[0])){seen|=cfg[0];printf("route_vote_rows=%u mode=%u\n",cfg[0],vote);}
            }
            [enc setComputePipelineState:vote?ctx->phone_vote_pipe:inline_top?ctx->phone_top_pipe:(budget?ctx->phone_block_pipe:(fused?ctx->phone_map_forecast_pipe:ctx->phone_map_pipe))];
            if(inline_top){
                GGML_ASSERT(!fused && !budget && row_routing_enabled);
                [enc setBytes:node->op_params+11 length:4 atIndex:3];
                uint32_t slots=getenv("PHONE_TOP_LIMIT")?(uint32_t)node->op_params[12]:256;
                [enc setBytes:&slots length:4 atIndex:5];
                [enc setBytes:cfg length:4 atIndex:4];
                static bool seen=false;if(!seen){seen=true;printf("inline_router_top8=1\n");}
            }
            [enc setBuffer:src.metal offset:src.offs atIndex:0];
            [enc setBuffer:ctx->phone_maps[l] offset:0 atIndex:1];
            [enc setBuffer:dst.metal offset:dst.offs atIndex:2];
            if(fused){
                struct ggml_metal_buffer_id forecast=ggml_metal_get_buffer_id(node->src[1]);
                [enc setBuffer:forecast.metal offset:forecast.offs atIndex:3];
                [enc setBuffer:ctx->phone_forecasts[l] offset:0 atIndex:4];
            }
            if(budget)[enc setBytes:cfg length:sizeof(cfg) atIndex:3];
            bool make_groups=inline_top && getenv("PHONE_ROUTE_GROUP_MAP");
            [enc dispatchThreadgroups:MTLSizeMake(budget||make_groups?1:cfg[0],1,1)
                threadsPerThreadgroup:MTLSizeMake(make_groups?32*cfg[0]:(inline_top?32:256),1,1)];
            [enc endEncoding];
            if(publish_after_map)[cmd encodeSignalEvent:ctx->phone_arrived value:seq*128+encoded_markers];
            ++i;
            if(getenv("PHONE_GROUP_SAMPLE") && inline_top && cfg[0]==4){
                GGML_ASSERT(!getenv("PHONE_ROUTE_AUDIT") && l<128 && count<=128);
                if(!ctx->phone_audit)ctx->phone_audit=[device newBufferWithLength:128*32*sizeof(int32_t) options:MTLResourceStorageModeShared];
                id<MTLBlitCommandEncoder> blit=[cmd blitCommandEncoder];
                [blit copyFromBuffer:dst.metal sourceOffset:dst.offs toBuffer:ctx->phone_audit destinationOffset:l*32*sizeof(int32_t) size:32*sizeof(int32_t)];
                [blit endEncoding];
                phone_route_sample=ctx->phone_audit.contents;phone_route_layers=count;
            }
            if(getenv("PHONE_ROUTE_AUDIT")){
                if(!ctx->phone_audit)ctx->phone_audit=[device newBufferWithLength:128*audit_stride*4 options:MTLResourceStorageModeShared];
                size_t base=(size_t)l*audit_stride*4;
                id<MTLBlitCommandEncoder> capture=[cmd blitCommandEncoder];
                [capture copyFromBuffer:ctx->phone_maps[l] sourceOffset:0 toBuffer:ctx->phone_audit destinationOffset:base size:(row_routing_enabled?cfg[0]:1)*1024];
                [capture copyFromBuffer:src.metal sourceOffset:src.offs toBuffer:ctx->phone_audit destinationOffset:base+8*1024 size:cfg[0]*1024];
                [capture copyFromBuffer:dst.metal sourceOffset:dst.offs toBuffer:ctx->phone_audit destinationOffset:base+16*1024 size:(inline_top?8*cfg[0]*sizeof(int32_t):cfg[0]*1024)];
                [capture endEncoding];
                audit_inline[l]=inline_top;
                audit_memory=ctx->phone_audit.contents;
                audit_layers=count;
            }
            if(segment>0 && encoded_markers>=first_segment && (encoded_markers-first_segment)%segment==0 && encoded_markers<count){
                [cmd commit];
                if(!launched){
                    launched=true;
                    begin_service(cmd);
                }
                cmd=[queue commandBuffer];[batches addObject:cmd];
            }
        }
        const struct ggml_tensor *folded=NULL;
        if(direct_buf){
            if(phone_end_direct_output()){
                folded=direct;static unsigned seen=0;unsigned nt=direct->ne[1];
                if(!(seen & (1u<<nt))){seen|=1u<<nt;printf("direct_output_positions=%u bytes=%zu\n",nt,phone_requested_bytes);}
            }
            [direct_buf release];
        }
        if(!folded && phone_requested_output && phone_requested_bytes){
            for(int j=gf->n_nodes-1;j>=0;--j){
                const struct ggml_tensor *v=gf->nodes[j];
                if(v->type!=GGML_TYPE_F32 || (v->ne[1]!=1 && v->ne[1]!=4) || v->ne[0]<32000 ||
                   strcmp(v->name,"result_output") || !ggml_is_contiguous(v) || ggml_nbytes(v)!=phone_requested_bytes)continue;
                struct ggml_metal_buffer_id src=ggml_metal_get_buffer_id(v);
                id<MTLBuffer> dst=[device newBufferWithBytesNoCopy:phone_requested_output length:phone_requested_bytes
                                                          options:MTLResourceStorageModeShared deallocator:nil];
                if(dst && src.metal){
                    id<MTLBlitCommandEncoder> copy=[cmd blitCommandEncoder];
                    [copy copyFromBuffer:src.metal sourceOffset:src.offs toBuffer:dst destinationOffset:0 size:phone_requested_bytes];
                    [copy endEncoding];folded=v;
                }
                [dst release];break;
            }
        }
        if(lag)[cmd encodeSignalEvent:ctx->phone_arrived value:seq*128+count+1];
        [cmd commit];
        int64_t encoded=ggml_time_us();
        if(!launched)service_status=phone_serve(ctx,cmd,seq,count,order,markers,nodes,previous_origin,cancel_service);
        dispatch_group_wait(service,DISPATCH_TIME_FOREVER);dispatch_release(service);
        [cmd waitUntilCompleted];
        if(phone_timed_graph)phone_end_timeline(&timeline,seq,batches);
        if(getenv("PHONE_EARLIER_TRACE") && getenv("PHONE_FRONTIER_ACTIVE") && service_status==GGML_STATUS_SUCCESS){
            extern void phone_report_earlier(const float *,int,int,int);
            for(int j=0;j<gf->n_nodes;++j){
                const struct ggml_tensor *v=gf->nodes[j];int l=0,dist=0;
                if(strncmp(v->name,"readhint_",9) || sscanf(v->name,"readhint_%d_%d",&l,&dist)!=2)continue;
                struct ggml_metal_buffer_id src=ggml_metal_get_buffer_id(v);id<MTLBuffer> buf=src.metal;
                if(buf.storageMode==MTLStorageModeShared)phone_report_earlier((const float *)((const uint8_t*)buf.contents+src.offs),v->ne[1],l,dist);
                else {static bool warned=false;if(!warned){warned=true;printf("earlier_private_outputs=1\n");}}
            }
        }
        if(saved_head){
            NSData *v=[NSData dataWithBytes:saved_head.contents length:8192];
            printf("head_activations_step=%llu base64=%s\n",(unsigned long long)seq,[v base64EncodedStringWithOptions:0].UTF8String);
            [saved_head release];
        }
        if(observe && service_status==GGML_STATUS_SUCCESS){
            for(int j=0;j<count;++j){int l=order[j];if(origins[l]>=0)markers[l]->observe(markers[l]->state,ctx->phone_observed[l].contents);}
        }
        phone_encode_us+=encoded-graph_start;
        phone_exec_us+=ggml_time_us()-graph_start;
        for(id<MTLCommandBuffer> batch in batches){
            if(batch.status!=MTLCommandBufferStatusCompleted)return GGML_STATUS_FAILED;
            const double gpu_sec=(batch.GPUStartTime>0.0 && batch.GPUEndTime>batch.GPUStartTime)?(batch.GPUEndTime-batch.GPUStartTime):0.0;
            if(sample && [batch.label hasPrefix:@"probe_"])
                printf("gpu_scope=%s usec=%.2f\n",batch.label.UTF8String,1e6*gpu_sec);
            if(gpu_sec>0.0)phone_gpu_us+=(uint64_t)(1e6*gpu_sec);
        }
        if(replayed_programs){static bool seen=false;if(!seen){seen=true;printf("reused_encoding_segments=%u\n",replayed_programs);}}
        if(folded && service_status==GGML_STATUS_SUCCESS && cmd.status==MTLCommandBufferStatusCompleted){
            ctx->copied_logits=folded;ctx->copied_host=phone_requested_output;ctx->copied_bytes=phone_requested_bytes;
        }
        const bool shared_logits=getenv("PHONE_SHARED_LOGITS")!=NULL;
        const bool shared_verify_logits=getenv("PHONE_DFLASH_SKIP_ANCHOR")!=NULL;
        if((shared_logits || shared_verify_logits) && service_status==GGML_STATUS_SUCCESS && cmd.status==MTLCommandBufferStatusCompleted){
            for(int i=gf->n_nodes-1;i>=0;--i){
                const struct ggml_tensor *node=gf->nodes[i];
                if(node->type==GGML_TYPE_F32 && node->ne[0]>=32000 &&
                   ((shared_logits && (node->ne[1]==1 || node->ne[1]==4)) || (shared_verify_logits && node->ne[1]>=1 && node->ne[1]<=5)) &&
                   ggml_is_contiguous(node) && !strcmp(node->name,"result_output")){
                    ctx->completed_logits=node;break;
                }
            }
        }
        if(getenv("PHONE_READ_TOKEN") && service_status==GGML_STATUS_SUCCESS){
            for(int i=gf->n_nodes-1;i>=0;--i){
                if(gf->nodes[i]->op==GGML_OP_ARGMAX && strcmp(gf->nodes[i]->name,"phone_greedy_tokens")==0){
                    ctx->completed_tokens=gf->nodes[i];break;
                }
            }
        }
        return service_status;
    }
}

static enum ggml_status phone_stream_graph(ggml_metal_t ctx,struct ggml_cgraph * gf) {
    @autoreleasepool {
        id<MTLDevice> device=ggml_metal_device_get_obj(ctx->dev);
        id<MTLSharedEvent> event=[device newSharedEvent];
        id<MTLCommandQueue> queue=ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> buffer=[queue commandBuffer];
        uint64_t seq=0;
        for(int i=0;i<gf->n_nodes;) {
            if(phone_router_node(gf->nodes[i])) {
                [buffer encodeSignalEvent:event value:++seq];
                [buffer encodeWaitForEvent:event value:++seq];
                ++i; continue;
            }
            int end=i+1;
            while(end<gf->n_nodes && !phone_router_node(gf->nodes[end])) ++end;
            ggml_metal_op_t op=ggml_metal_op_init(ctx->dev,buffer,gf,ctx->finfo,i,end,ctx->use_concurrency,true,0);
            for(int j=0;j<ggml_metal_op_n_nodes(op);) {
                int consumed=ggml_metal_op_encode(op,j);
                if(consumed==0) break;
                j+=consumed;
            }
            ggml_metal_op_free(op);
            i=end;
        }
        [buffer commit];
        seq=1;
        for(int i=0;i<gf->n_nodes;++i) {
            struct ggml_tensor * node=gf->nodes[i];
            if(!phone_router_node(node)) continue;
            int64_t started=ggml_time_us();
            while(event.signaledValue<seq) {
                if(buffer.status==MTLCommandBufferStatusError || ggml_time_us()-started>10000000) {
                    GGML_LOG_ERROR("stream graph error: %s\n",buffer.error.localizedDescription.UTF8String);
                    event.signaledValue=UINT64_MAX;[event release];return GGML_STATUS_FAILED;
                }
                if(ggml_time_us()-started>100) usleep(5);
            }
            struct ggml_tensor dest=phone_shared_tensor(node);
            struct ggml_tensor first=phone_shared_tensor(node->src[0]);
            if(node->op==GGML_OP_MAP_CUSTOM1) {
                struct ggml_map_custom1_op_params params;
                memcpy(&params,node->op_params,sizeof(params));
                params.fun(&dest,&first,0,1,params.userdata);
            } else {
                struct ggml_tensor second=phone_shared_tensor(node->src[1]);
                struct ggml_map_custom2_op_params params;
                memcpy(&params,node->op_params,sizeof(params));
                params.fun(&dest,&first,&second,0,1,params.userdata);
            }
            event.signaledValue=seq+1;
            seq+=2;
        }
        [buffer waitUntilCompleted];
        [event release];
        return buffer.status==MTLCommandBufferStatusCompleted ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    ggml_metal_env_reset();
    ctx->completed_tokens=NULL;ctx->completed_logits=NULL;ctx->copied_logits=NULL;
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (gf->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

    // Wide prefill can split the archive gather into a graph without a router.
    // Its host callbacks still need the ordered Metal command-buffer pipeline.
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (phone_history_read_node(gf->nodes[i])) {
            ggml_metal_device_rsets_keep_alive(ctx->dev);
            return phone_pipeline_graph(ctx, gf);
        }
    }
    if(getenv("PHONE_ROUTER_EVENT")) {
        for(int i=0;i<gf->n_nodes;++i) if(phone_router_node(gf->nodes[i])) {
            ggml_metal_device_rsets_keep_alive(ctx->dev);
            return getenv("PHONE_PIPE") ? phone_pipeline_graph(ctx,gf) : phone_stream_graph(ctx,gf);
        }
    }
    // number of nodes encoded by the main thread (empirically determined)
    const int n_main = MAX(64, 0.1*gf->n_nodes);

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_main nodes are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        // the main thread encodes [0, cb_start[0]) and the extra command buffer i encodes [cb_start[i], cb_start[i + 1])
        // a fusion cannot span two command buffers, so each boundary moves to the end of the fusable group it falls
        // into and the encoders fuse the same nodes as with a single command buffer
        {
            const int n_rest   = gf->n_nodes - MIN(n_main, gf->n_nodes);
            const int n_per_cb = n_cb > 0 ? (n_rest + n_cb - 1) / n_cb : 0;

            int i = 0;
            for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
                const int target = MIN(n_main + cb_idx*n_per_cb, gf->n_nodes);
                while (i < target) {
                    i += ggml_metal_fusion_max(gf, i);
                }
                ctx->cb_start[cb_idx] = MIN(i, gf->n_nodes);
            }
            ctx->cb_start[n_cb] = gf->n_nodes;
        }

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                const bool ok = [[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error];

                [descriptor release];

                if (!ok) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s' (did you set METAL_CAPTURE_ENABLED=1 ?)\n", __func__, [[error localizedDescription] UTF8String]);
                    [ctx->capture_scope release];
                    ctx->capture_scope = nil;
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // with one command buffer thread (the default), encode the graph in chunks and commit each chunk as soon as it
        // is encoded, so the GPU runs a chunk while the next one is encoded. the path below lets the GPU wait while the
        // last 90% of the nodes are encoded. the abort callback and the capture keep the path below
        if (n_cb == 1 && ctx->abort_callback == NULL && !use_capture) {
            // PHONE_DRAFT_PROFILE=1: time every fused op of graphs with a TOP_K node (the DFlash draft)
            // in its own command buffer, and print per-op GPU ms averaged over 40 such graphs.
            static NSMutableDictionary *prof_ms=nil;static int prof_graphs=0;
            bool prof=false;
            if(getenv("PHONE_DRAFT_PROFILE"))for(int k=0;k<gf->n_nodes;++k)if(gf->nodes[k]->op==GGML_OP_TOP_K){prof=true;break;}
            const bool prefill_prof=getenv("PHONE_PREFILL_PROFILE")!=NULL && gf->n_nodes>0;
            if(prefill_prof)prof=true;
            if(prof && !prof_ms)prof_ms=[[NSMutableDictionary alloc] init];
            // PHONE_DRAFT_GPU_TIME=1: sum the GPU time of the draft graph's command buffers (no serialization).
            static double gpu_ms_total=0;static int gpu_graphs=0;
            bool gpu_time=false;
            if(getenv("PHONE_DRAFT_GPU_TIME"))for(int k=0;k<gf->n_nodes;++k)if(gf->nodes[k]->op==GGML_OP_TOP_K){gpu_time=true;break;}
            if(gpu_time && ++gpu_graphs%50==0)printf("draft_gpu graphs=%d gpu_ms_per_graph=%.2f nodes=%d\n",gpu_graphs,gpu_ms_total/(gpu_graphs-1),gf->n_nodes);
            const int n_nodes_chunk = prof ? 1 : 256;

            for (int i0 = 0; i0 < gf->n_nodes; ) {
                // a fusion cannot span two command buffers, so a chunk ends at the end of a fusable group
                int i1 = i0;
                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {
                    i1 += ggml_metal_fusion_max(gf, i1);
                }
                i1 = MIN(i1, gf->n_nodes);

                id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                [cmd_buf enqueue];

                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,
                        ctx->use_concurrency, false, ctx->debug_graph);

                for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                    const int res = ggml_metal_op_encode(ctx_op, idx);
                    if (res == 0) {
                        break;
                    }

                    idx += res - 1;
                }

                ggml_metal_op_free(ctx_op);

                if(gpu_time)[cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> b){gpu_ms_total+=(b.GPUEndTime-b.GPUStartTime)*1000.0;}];
                [cmd_buf commit];
                phone_record_prefill_ring_cmd(cmd_buf);

                if(prof){
                    [cmd_buf waitUntilCompleted];
                    const struct ggml_tensor *head=gf->nodes[i0];
                    char key[160],wbuf[96];const char *w=head->src[0]?head->src[0]->name:"";
                    const char *hash1=strchr(w,'#');
                    if(hash1)w=hash1+1;
                    if(!strncmp(w,"blk.",4)){const char *dot=strchr(w+4,'.');if(dot)w=dot+1;}
                    snprintf(wbuf,sizeof(wbuf),"%s",w);
                    char *hash2=strchr(wbuf,'#');if(hash2)*hash2='\0';
                    snprintf(key,sizeof(key),"%s n=%d %s ne=%lld,%lld",ggml_op_desc(head),i1-i0,wbuf,(long long)head->ne[0],(long long)head->ne[1]);
                    NSString *k=[NSString stringWithUTF8String:key];
                    prof_ms[k]=@([prof_ms[k] doubleValue]+(cmd_buf.GPUEndTime-cmd_buf.GPUStartTime)*1000.0);
                }

                // checked and released by ggml_metal_synchronize
                [ctx->cmd_bufs_ext addObject:cmd_buf];

                ctx->cmd_buf_last = cmd_buf;

                i0 = i1;
            }
            if(prof && !prefill_prof && ++prof_graphs==40){
                double total=0;for(NSString *k in prof_ms)total+=[prof_ms[k] doubleValue];
                NSArray *keys=[prof_ms keysSortedByValueUsingComparator:^NSComparisonResult(id a,id b){return [b compare:a];}];
                printf("draft_profile graphs=%d total_ms_per_graph=%.2f\n",prof_graphs,total/prof_graphs);
                for(NSString *k in keys)printf("draft_profile %7.3f ms %s\n",[prof_ms[k] doubleValue]/prof_graphs,k.UTF8String);
            }
            if(prefill_prof && ++prof_graphs%202==0){
                double total=0;for(NSString *k in prof_ms)total+=[prof_ms[k] doubleValue];
                NSArray *keys=[prof_ms keysSortedByValueUsingComparator:^NSComparisonResult(id a,id b){return [b compare:a];}];
                printf("prefill_gpu_profile splits=%d total_gpu_ms=%.2f\n",prof_graphs,total);
                int shown=0;
                for(NSString *k in keys){
                    if(++shown>35)break;
                    printf("prefill_gpu_op %8.2f ms %s\n",[prof_ms[k] doubleValue],k.UTF8String);
                }
            }

            phone_note_metal_split_tail(gf);
            return GGML_STATUS_SUCCESS;
        }

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
            phone_record_prefill_ring_cmd(cmd_buf);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[cb_idx].obj) {
                [ctx->cmd_bufs[cb_idx].obj release];
            }
            ctx->cmd_bufs[cb_idx].obj = cmd_buf;

            // always enqueue the first two command buffers
            // enqueue all of the command buffers if we don't need to abort
            if (cb_idx < 2 || ctx->abort_callback == NULL) {
                [cmd_buf enqueue];

                // update the pointer to the last queued command buffer
                // this is needed to implement synchronize()
                ctx->cmd_buf_last = cmd_buf;
            }
        }

        dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);
        phone_note_metal_split_tail(gf);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            enum ggml_status res = GGML_STATUS_SUCCESS;

            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    res = GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb && res == GGML_STATUS_SUCCESS; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }
                    res = GGML_STATUS_FAILED;
                    break;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    res = GGML_STATUS_ABORTED;
                    break;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            [ctx->capture_scope release];
            ctx->capture_scope = nil;

            ctx->capture_started = false;

            if (res != GGML_STATUS_SUCCESS) {
                return res;
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    //const int64_t t_start = ggml_time_us();

    if (ctx->use_graph_optimize) {
        ggml_graph_optimize(gf);
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    const char * phone_count = getenv("PHONE_METAL_COMMAND_BUFFERS");
    if (phone_count) n_cb = atoi(phone_count);
    // when fusion stats are collected the graph must be encoded by a single thread so the
    // counters are race-free; override whatever the caller requested
    if (ggml_metal_fusion_info_stats(ctx->finfo)) {
        n_cb = 0;
    }

    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        int idx_start = 0;
        int idx_end   = ctx->cb_start[0];

        if (cb_idx < n_cb_l) {
            idx_start = ctx->cb_start[cb_idx];
            idx_end   = ctx->cb_start[cb_idx + 1];
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            ctx->finfo,
            idx_start,
            idx_end,
            ctx->use_concurrency,
            ctx->capture_compute == 0,
            ctx->debug_graph);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
