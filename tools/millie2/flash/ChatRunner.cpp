#include "../ChatProtocol.hpp"
#include "Checkpoint.hpp"
#include "Sampler.hpp"
#include "../apple/flash/Model.hpp"
#include "../apple/flash/backend/src/models/flash-residency.h"
#include <atomic>
#include <mutex>
#include "ggml-cpu.h"

namespace {
using namespace millie2::flash;
using millie2::Json;
template<class T,void (*Free)(T*)> using Owner=std::unique_ptr<T,decltype(Free)>;
using Context=Owner<llama_context,llama_free>;
using Batch=Owner<llama_batch_ext,llama_batch_ext_free>;
constexpr int limit=1048576;
struct Sequence {
    Context ctx{nullptr,llama_free};
    Batch batch{nullptr,llama_batch_ext_free};
    int batchSize;
    Sequence(llama_model *model,size_t capacity,int threads,size_t expertCacheBytes,int maxBatch):
        batchSize(capacity>=1024?maxBatch:256) {
        auto params=llama_context_default_params();
        params.n_ctx=std::max<size_t>(512,capacity);
        params.moe_cache_size=expertCacheBytes;
        params.n_batch=params.n_ubatch=batchSize;
        params.n_threads=params.n_threads_batch=threads;
        params.type_k=params.type_v=GGML_TYPE_Q8_0;
        params.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx.reset(llama_init_from_model(model,params));
        if(!ctx)throw std::runtime_error("Cannot allocate Flash context");
        batch.reset(llama_batch_ext_init(ctx.get()));
        if(!batch)throw std::runtime_error("Cannot allocate Flash batch");
    }
    void step(const llama_token *tokens,int position,int count,bool output){
        llama_batch_ext_clear(batch.get());
        for(int i=0;i<count;++i){
            int row=llama_batch_ext_add_token(batch.get(),0,tokens[i]);
            auto pos=position+i;llama_batch_ext_set_pos(batch.get(),row,&pos);
            llama_batch_ext_set_output_logits(batch.get(),row,output && i==count-1);
        }
        if(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get()))throw std::runtime_error("Flash inference failed");
    }
};
static ggml_backend_dev_t flashDevice(){
    auto gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return gpu?gpu:ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
}
static fs::path executionCache(const fs::path &root,int gpuLayers,int threads){
    std::string id=std::to_string(threads);
    const int residents=flash_preview::resident_count(64);
    if(residents!=64)id+=":residents="+std::to_string(residents);
    const auto cpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if(!cpu)throw std::runtime_error("No Flash CPU backend available");
    const auto registration=ggml_backend_dev_backend_reg(cpu);
    const auto features=reinterpret_cast<ggml_backend_get_features_t>(
        ggml_backend_reg_get_proc_address(registration,"ggml_backend_get_features"));
    if(features){
        for(auto feature=features(registration);feature->name;++feature)
            id+=":"+std::string(feature->name)+"="+feature->value;
    }
    if(gpuLayers){
        auto gpu=flashDevice();
        if(gpu)id+=":"+std::string(ggml_backend_dev_description(gpu));
    }
    auto path=fs::absolute(root/key(id)).lexically_normal();
#ifdef _WIN32
    auto native=path.make_preferred().native();
    if(native.compare(0,4,LR"(\\?\)")==0)return path;
    if(native.compare(0,2,LR"(\\)")==0)
        return fs::path(LR"(\\?\UNC\)"+native.substr(2));
    return fs::path(LR"(\\?\)"+native);
#else
    return path;
#endif
}
struct Engine {
    std::string expertPattern;
    std::array<llama_model_tensor_buft_override,2> placement{};
    Owner<llama_model,llama_model_free> model{nullptr,llama_model_free};
    const llama_vocab *vocab=nullptr;
    std::string backend="cpu";
    int maxBatch=256;
    size_t expertCacheBytes;
    int threads;
    fs::path cache;
    CacheLock lock;
    std::unique_ptr<Sequence> sequence;
    Tokens liveTokens;
    fs::path liveChat;
    Engine(const fs::path &shard,const fs::path &root,int gpuLayers,int cpuExperts,int threadCount,size_t cacheBytes):
        expertCacheBytes(cacheBytes),threads(threadCount),cache(executionCache(root,gpuLayers,threadCount)),lock(cache){
        const auto configure=[](const char *name,const char *value){
#ifdef _WIN32
            const int result=_putenv_s(name,value?value:"");
#else
            const int result=value?setenv(name,value,1):unsetenv(name);
#endif
            if(result)throw std::runtime_error("Cannot configure Flash router");
        };
        configure("PHONE_BIAS","0.5");
        if(!std::getenv("PHONE_FLASH_RESIDENTS"))configure("PHONE_FLASH_RESIDENTS","64");
        configure("PHONE_FLASH_ONE_EXEMPT",nullptr);
        configure("PHONE_FAST_FLASH_MASK","1");
        configure("PHONE_WIDE_SIMD_FORECAST","1");
        auto p=llama_model_default_params();p.n_gpu_layers=gpuLayers;
        if(gpuLayers && flashDevice())backend="vulkan";
        if(backend=="vulkan")maxBatch=(cpuExperts==0 && gpuLayers==41)?1024:512;
        if(cacheBytes && backend=="cpu")throw std::runtime_error("Flash expert cache needs a Vulkan GPU");
        // Keep CPU-only weights in their file mappings. The GPU expert cache
        // also needs the original GGUF layout for its uploads.
        if(cacheBytes || backend=="cpu")p.use_extra_bufts=false;
        if(cpuExperts){
            std::string layers="0";
            for(int i=1;i<cpuExperts;++i)layers+="|"+std::to_string(i);
            expertPattern=R"(^blk\.()"+layers+R"()\.ffn_(up|down|gate|gate_up)_(ch|)exps\.)";
            placement[0]={expertPattern.c_str(),ggml_backend_cpu_buffer_type()};
            p.tensor_buft_overrides=placement.data();
        }
        model.reset(loadTarget(shard,p));
        if(!model)throw std::runtime_error("Cannot load Flash model");
        vocab=llama_model_get_vocab(model.get());
        millie_flash_router_reset();
    }
    void grow(size_t capacity,size_t pos,llama_token next){
        // The sampler has selected next, but the old sequence has not evaluated it.
        // Spill state while replacing the context to avoid holding both KV caches in RAM.
        const auto file=cache/"growing-sequence";
        struct Cleanup {
            fs::path path;
            ~Cleanup(){std::error_code ec;fs::remove(path,ec);}
        } cleanup{file};
        Ages ages;
        if(!millie_flash_router_state(ages.data(),ages.size(),int(pos),false) ||
           !llama_state_seq_save_file(sequence->ctx.get(),file.u8string().c_str(),0,&next,1))
            throw std::runtime_error("Could not save Flash context for growth");
        sequence.reset();
        auto larger=std::make_unique<Sequence>(model.get(),capacity,threads,expertCacheBytes,maxBatch);
        llama_token saved=LLAMA_TOKEN_NULL;
        size_t count=0;
        if(!llama_state_seq_load_file(larger->ctx.get(),file.u8string().c_str(),0,&saved,1,&count) ||
           count!=1 || saved!=next || !millie_flash_router_state(ages.data(),ages.size(),int(pos),true))
            throw std::runtime_error("Could not restore Flash context after growth");
        sequence=std::move(larger);
    }
    template<class F>
    millie2::ChatUsage reply(const Prompt &p,const Json &request,size_t budget,F emit){
        auto chat=cache/("chat-"+key(request.at("conversationId").get<std::string>()));
        const size_t limit=p.ids.size()+budget;
        const size_t capacity=request.contains("max_tokens")?limit:p.ids.size()+std::min<size_t>(256,budget);
        const size_t allocated=sequence?llama_n_ctx(sequence->ctx.get()):0;
        const bool matches=liveChat==chat && !liveTokens.empty() && liveTokens.size()<p.ids.size() &&
            std::equal(liveTokens.begin(),liveTokens.end(),p.ids.begin());
        size_t pos=matches?liveTokens.size():0;
        const bool resize=allocated<capacity || allocated>std::max<size_t>(4096,2*capacity);
        if(matches && resize)save(sequence->ctx.get(),chat,liveTokens,pos);
        liveTokens.clear();
        if(resize){
            sequence.reset();
            sequence=std::make_unique<Sequence>(model.get(),capacity,threads,expertCacheBytes,maxBatch);
            pos=0;
        }
        if(!pos){
            if(!resize){
                // Reuse immutable expert weights across chats. Clear the conversation's state.
                llama_synchronize(sequence->ctx.get());
                llama_memory_clear(llama_get_memory(sequence->ctx.get()),true);
            }
            millie_flash_router_reset();
            for(const auto &candidate:candidates(cache,chat,p.ids)){
                if(restore(sequence->ctx.get(),candidate,p.ids)){pos=candidate.length;break;}
                sequence.reset();
                sequence=std::make_unique<Sequence>(model.get(),capacity,threads,expertCacheBytes,maxBatch);
                millie_flash_router_reset();
            }
        }
        size_t reused=pos;
        for(size_t end:p.boundaries){
            if(end<=pos)continue;
            while(pos<end){
                const int n=int(std::min<size_t>(sequence->batchSize,end-pos));
                sequence->step(p.ids.data()+pos,int(pos),n,pos+n==p.ids.size());
                pos+=n;
            }
            if(end==p.systemEnd || end==p.turnEnd)save(sequence->ctx.get(),end==p.systemEnd?cache/"system":chat,p.ids,pos);
        }
        Owner<llama_sampler,llama_sampler_free> sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()),llama_sampler_free);
        Sampling sampling;
        sampling.temperature=request.value("temperature",sampling.temperature);
        sampling.topK=request.value("top_k",sampling.topK);
        sampling.topP=request.value("top_p",sampling.topP);
        sampling.minP=request.value("min_p",sampling.minP);
        sampling.presencePenalty=request.value("presence_penalty",sampling.presencePenalty);
        sampling.seed=request.value("seed",sampling.seed);
        addSampling(sampler.get(),vocab,sampling);
        int thinking=request.at("promptTemplate").at("thinkingBudgetTokens");
        Tokens close;append(close,vocab,"</think>",true);
        if(close.size()!=1)throw std::runtime_error("Invalid Flash thinking delimiter");
        Tokens evaluated;
        size_t produced=0;
        bool reasoning=thinking>0;
        std::vector<char> bytes(512);
        while(produced<size_t(budget)){
            auto id=reasoning && !thinking ? close[0] : llama_sampler_sample(sampler.get(),sequence->ctx.get(),-1);
            if(llama_vocab_is_eog(vocab,id)){if(!reasoning)break;id=close[0];}
            if(reasoning){if(id==close[0])reasoning=false;else --thinking;}
            int n=llama_token_to_piece(vocab,id,bytes.data(),int(bytes.size()),0,true);
            if(n<0){
                bytes.resize(size_t(-n));n=llama_token_to_piece(vocab,id,bytes.data(),int(bytes.size()),0,true);
                if(n<0)throw std::runtime_error("Could not decode Flash token");
            }
            emit(std::string(bytes.data(),n));
            if(++produced<budget){
                const size_t current=llama_n_ctx(sequence->ctx.get());
                if(pos>=current)grow(std::min(limit,current*2),pos,id);
                sequence->step(&id,int(pos++),1,true);
                evaluated.push_back(id);
            }
        }
        if(produced){
            liveTokens=p.ids;
            liveTokens.insert(liveTokens.end(),evaluated.begin(),evaluated.end());
            liveChat=chat;
        }
        return {p.ids.size(),produced,reused};
    }
};
}
static int serve(int argc,const char *const *argv){
    try{
        if(argc<7 || argc>11)throw std::invalid_argument("Expected first shard, cache directory, port, model identity, GPU layer count and context limit");
        int port=std::stoi(argv[3]),layers=std::stoi(argv[5]),context=std::stoi(argv[6]);
        int cpuExperts=argc>=8?std::stoi(argv[7]):0;
        const int defaultThreads=int(std::min(8u,std::max(1u,std::thread::hardware_concurrency())));
        const int threads=argc>=9 && std::string(argv[8])!="0"?std::stoi(argv[8]):defaultThreads;
        int expertCacheMiB=argc>=10?std::stoi(argv[9]):0;
        const int budgetMiB=argc==11?std::stoi(argv[10]):0;
        if(budgetMiB<0 || expertCacheMiB<0 || (expertCacheMiB && !cpuExperts) || threads<1 || threads>1024 || cpuExperts<0 || cpuExperts>40 || port<1 || port>65535 || layers< -1 || layers>41 || context<1 || context>limit)throw std::invalid_argument("Invalid Flash server configuration");
#ifdef _WIN32
        const auto libraries=fs::absolute(fs::u8path(argv[0])).parent_path().u8string();
        ggml_backend_load_all_from_path(libraries.c_str());
#else
        ggml_backend_load_all();
#endif
        llama_backend_init();
        if(layers==-1){
            size_t available=0,total=0;
            if(auto device=flashDevice())ggml_backend_dev_memory(device,&available,&total);
            size_t memoryMiB=available>>20;
            if(budgetMiB)memoryMiB=std::min(memoryMiB,size_t(budgetMiB));
            // Short-context measurements include 2.3 GiB for dense weights,
            // KV, and scratch space with all routed experts on the host.
            layers=memoryMiB>=3072?41:0;
            if(layers && memoryMiB<21504){
                cpuExperts=40;
                expertCacheMiB=int(std::min<size_t>(16384,(memoryMiB-3072)/256*256));
            }
        }
        const auto profile=std::to_string(layers)+"-"+std::to_string(cpuExperts)+"-"+std::to_string(expertCacheMiB);
        Engine engine(fs::u8path(argv[1]),fs::u8path(argv[2])/profile,layers,cpuExperts,threads,size_t(expertCacheMiB)<<20);
        const auto model=modelAlias(fs::u8path(argv[1]));
        std::mutex inference;
        std::atomic<uint64_t> id{0};httplib::Server server;
        millie2::chatMetadata(server,model,argv[4],context,{{"backend",engine.backend},{"resident_experts",64},{"expert_bias",0.5},{"exception",false},
            {"kv_type","Q8_0"},{"hyperconnection_precision","bf16"},{"attention","native"},{"gpu_layers",engine.backend=="vulkan"?layers:0},{"cpu_expert_layers",cpuExperts},{"threads",threads},{"expert_cache_mib",expertCacheMiB}});
        server.Post("/tokenize",[&](const auto &req,auto &res){try{
            auto body=Json::parse(req.body);Tokens ids;
            append(ids,engine.vocab,body.value("content",body.value("prompt",std::string())),true);
            millie2::respond(res,{{"tokens",ids}});
        }catch(const std::exception &e){millie2::respond(res,{{"error",{{"message",e.what()}}}},400);}});
        auto responses=millie2::responseRoutes(server);
        server.Post(R"(/v1/(chat/completions|responses))",[&](const auto &req,auto &res){try{
            millie2::ChatProtocol protocol(req,responses);const auto &body=protocol.body;auto request=chatRequest(body,false,model);auto prompt=format(engine.vocab,request);
            if(prompt.ids.size()>=size_t(context))throw std::invalid_argument("Prompt fills the Flash context");
            size_t budget=request.value("max_tokens",size_t(context)-prompt.ids.size());
            if(prompt.ids.size()+budget>size_t(context))throw std::invalid_argument("Requested output exceeds Flash context");
            auto tools=body.value("tools",Json::array());
            const bool thinking=request.at("promptTemplate").value("thinkingBudgetTokens",0)>0;
            millie2::serveChatReply(req,res,std::move(protocol),std::to_string(++id),model,thinking,std::move(tools),budget,
                [&,budget,request=std::move(request),prompt=std::move(prompt)](const auto &emit,const auto &stop){
                    std::lock_guard guard(inference);
                    if (stop()) throw std::runtime_error("Client disconnected");
                    return engine.reply(prompt,request,budget,emit);
                });
        }catch(const millie2::PreviousResponseNotFound &e){millie2::respond(res,{{"error",{{"message",e.what()}}}},404);}catch(const std::exception &e){millie2::respond(res,{{"error",{{"message",e.what()}}}},400);}});
        if(!server.listen("127.0.0.1",port))throw std::runtime_error("Could not listen on localhost");
        return 0;
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}

#ifdef _WIN32
int wmain(int argc,wchar_t **argv){
    std::vector<std::string> arguments;
    std::vector<const char *> pointers;
    for(int i=0;i<argc;++i)arguments.push_back(fs::path(argv[i]).u8string());
    for(const auto &argument:arguments)pointers.push_back(argument.c_str());
    return serve(argc,pointers.data());
}
#else
int main(int argc,char **argv){
    return serve(argc,argv);
}
#endif
