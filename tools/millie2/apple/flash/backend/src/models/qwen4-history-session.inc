// Commit live model state and trained router ages at a completed four-token
// spill. Archive files are append-only, so the last manifest stays usable if a
// later process is interrupted while saving the next boundary.
namespace flash_history {
constexpr uint32_t prefix_version=6;
constexpr uint32_t rba_prefix_version=7;
struct prefix_manifest {uint32_t version=prefix_version;int end=0,pools=0,capacity=0;};
static bool compatible_prefix(const prefix_manifest &meta){
    // Older snapshots are reusable until their first spill. An APFS clone
    // made with an unwritten Metal mapping could lose archived KV pages.
    return meta.version==prefix_version || meta.version==rba_prefix_version || (meta.version==5 && meta.pools==0);
}
static std::string state_name(int end){return session_dir+"/native-"+std::to_string(end);}
static void sync_file(const std::string &name){
    int fd=open(name.c_str(),O_RDWR|O_NOFOLLOW);
    bool good=fd>=0 && fsync(fd)==0;
    if(fd>=0)close(fd);
    if(!good)throw std::runtime_error("cannot flush rolling model state");
}
struct router_snapshot {int position;std::array<int,256> ages;std::array<int,64> recent;int valid;};
static int restore_session(llama_context *ctx,const char *directory,const llama_token *prompt,int count){
    session_dir=directory;
    FILE *raw=fopen((session_dir+"/manifest").c_str(),"rb");
    if(!raw){if(errno==ENOENT)return 0;throw std::runtime_error("cannot read rolling manifest");}
    std::unique_ptr<FILE,decltype(&fclose)> f(raw,fclose);
    prefix_manifest meta;
    const int capacity=(atoi(getenv("PHONE_HISTORY_LIMIT"))+3)/4;
    if(fread(&meta,sizeof(meta),1,raw)!=1 || !compatible_prefix(meta) ||
       meta.end<1 || meta.end>count || meta.pools<0 || meta.pools>meta.end/4 || meta.capacity!=capacity)
        throw std::runtime_error("invalid rolling manifest");
    {
        // Validate the complete prefix before changing either KV or routing state.
        std::array<llama_token,1024> saved;
        for(int offset=0;offset<meta.end;){
            size_t n=std::min<int>(saved.size(),meta.end-offset);
            if(fread(saved.data(),sizeof(llama_token),n,raw)!=n)
                throw std::runtime_error("Incomplete Flash prefix token record");
            if(!std::equal(saved.begin(),saved.begin()+n,prompt+offset))
                throw std::runtime_error("Flash prefix tokens differ");
            offset+=n;
        }
    }
    session_end=meta.end;committed_pools=meta.pools;
    std::array<router_snapshot,40> routers;
    if(fread(routers.data(),sizeof(routers),1,raw)!=1)
        throw std::runtime_error("incomplete rolling router snapshot");
    if(meta.version==rba_prefix_version){
        for(auto &layer:layers){
            int info[2];
            if(fread(info,sizeof(int),2,raw)!=2 || info[0]<-1 || info[0]>=meta.end ||
               info[1]<0 || info[1]>65536 || ((info[0]<0)!=(info[1]==0)) ||
               (info[1] && !layer.k))
                throw std::runtime_error("Invalid archived attention checkpoint");
            auto &saved=layer.saved_rba;
            saved.position=info[0];saved.ages.resize(info[1]);
            if(fread(saved.ages.data(),sizeof(int),saved.ages.size(),raw)!=saved.ages.size())
                throw std::runtime_error("Incomplete archived attention checkpoint");
            if(saved.ages.empty())continue;
            std::vector<bool> seen(saved.position/4);
            for(int id:saved.ages){
                if(id<0 || size_t(id)>=seen.size() || seen[id])
                    throw std::runtime_error("Invalid resident attention block");
                seen[id]=true;
            }
        }
    }
    if(fgetc(raw)!=EOF)throw std::runtime_error("Unexpected Flash prefix data");
    int restored_layers=0;
    for(auto &l:layers)if(meta.pools && l.k){
        open_rolling_layer(l,capacity);++restored_layers;
        if(l.mapped_index==MAP_FAILED || l.mapped_kv==MAP_FAILED)throw std::runtime_error("rolling session requires mapped index and KV");
        struct stat st{};size_t stride=l.disk_record_bytes?l.disk_record_bytes:l.row_bytes*8;
        if(fstat(l.fd,&st) || uint64_t(st.st_size)<stride*meta.pools)throw std::runtime_error("incomplete rolling archive");
    }
    if(meta.pools && restored_layers!=10)throw std::runtime_error("missing trained attention layers at restore");
    llama_token tail[4];size_t loaded=0;
    const int tail_count=std::min(4,meta.end);
    if(!llama_state_seq_load_file(ctx,state_name(meta.end).c_str(),0,tail,4,&loaded) ||
       loaded!=size_t(tail_count) || memcmp(tail,prompt+meta.end-tail_count,tail_count*sizeof(llama_token)))throw std::runtime_error("cannot restore live rolling state");
    // Keep the on-disk layout. Larger profiles rebuild the list from all saved ages.
    const bool cached_order=flash_preview::resident_count(64)<=int(routers.front().recent.size());
    for(size_t i=0;i<routers.size();++i){
        auto &l=flash_preview::layers()[i];const auto &r=routers[i];
        l.position=r.position;l.age=r.ages;l.order_valid=r.valid && cached_order;
        std::copy(r.recent.begin(),r.recent.end(),l.recent.begin());
        l.record_order=false;l.delta_history=false;l.saved_order=0;l.history_start=-1;
    }
    pools=meta.pools;
    printf("rolling_restored tokens=%d archived=%d layers=%d\n",meta.end,4*pools,restored_layers);
    return meta.end;
}
static bool checkpoint_session(llama_context *ctx,const llama_token *prompt,int end){
    if(session_dir.empty() || end<=session_end)return false;
    llama_synchronize(ctx);
    for(auto &l:layers)if(l.fd>=0){
        if(pools==committed_pools)continue;
        if(fsync(l.fd) || l.index_fd<0 || fsync(l.index_fd))
            throw std::runtime_error("cannot sync newly archived rows");
    }
    const auto state=state_name(end);
    const int tail_count=std::min(4,end);
    if(!llama_state_seq_save_file(ctx,(state+".tmp").c_str(),0,prompt+end-tail_count,tail_count))
        throw std::runtime_error("cannot save live sequence state");
    sync_file(state+".tmp");
    if(rename((state+".tmp").c_str(),state.c_str()))throw std::runtime_error("cannot commit live state");
    std::array<router_snapshot,40> routers;
    const bool store_order=flash_preview::resident_count(64)<=int(routers.front().recent.size());
    for(size_t i=0;i<routers.size();++i){
        auto &l=flash_preview::layers()[i];GGML_ASSERT(l.history_start<0);
        auto &r=routers[i];
        r.position=l.position;r.ages=l.age;r.valid=int(l.order_valid && store_order);
        std::copy_n(l.recent.begin(),r.recent.size(),r.recent.begin());
    }
    prefix_manifest meta{prefix_version,end,pools,(atoi(getenv("PHONE_HISTORY_LIMIT"))+3)/4};
    for(auto &layer:layers){
        if(layer.saved_rba.position>=0 || (layer.rba && layer.rba->position>=0)){
            meta.version=rba_prefix_version;break;
        }
    }
    auto path=session_dir+"/manifest";
    FILE *f=fopen((path+".tmp").c_str(),"wb");
    if(!f)throw std::runtime_error("cannot create rolling manifest");
    bool good=fwrite(&meta,sizeof(meta),1,f)==1 && fwrite(prompt,sizeof(llama_token),end,f)==size_t(end) && fwrite(routers.data(),sizeof(routers),1,f)==1;
    if(meta.version==rba_prefix_version){
        for(auto &layer:layers){
            auto saved=layer.saved_rba;
            if(layer.rba && layer.rba->position>=0){
                saved.position=layer.rba->position;
                saved.ages.assign(layer.rba->ages.begin(),layer.rba->ages.end());
            }
            const int info[]={saved.position,int(saved.ages.size())};
            good=good && fwrite(info,sizeof(int),2,f)==2 &&
                 fwrite(saved.ages.data(),sizeof(int),saved.ages.size(),f)==saved.ages.size();
        }
    }
    good=good && !fflush(f) && !fsync(fileno(f));
    if(fclose(f) || !good || rename((path+".tmp").c_str(),path.c_str()))throw std::runtime_error("cannot commit rolling manifest");
    if(session_end)unlink(state_name(session_end).c_str());
    session_end=end;committed_pools=pools;
    return true;
}
}
extern "C" int millie_flash_prefix_live_rows(const char *directory,size_t count){
    using namespace flash_history;
    const std::string path=std::string(directory)+"/manifest";
    FILE *file=fopen(path.c_str(),"rb");
    if(!file)return -1;
    prefix_manifest meta;
    const bool valid=fread(&meta,sizeof(meta),1,file)==1 && compatible_prefix(meta) &&
        meta.end>0 && size_t(meta.end)==count && meta.pools>=0 && meta.pools<=meta.end/4;
    fclose(file);
    return valid?meta.end-4*meta.pools:-1;
}
extern "C" bool millie_flash_prefix_matches_length(const char *directory,size_t count){
    return millie_flash_prefix_live_rows(directory,count)>=0;
}
extern "C" int millie_flash_open_prefix(llama_context *ctx,const char *directory,const llama_token *ids,int count){
    if(!directory || !*directory || count<0)throw std::runtime_error("Invalid Flash cache directory or token count");
    return flash_history::restore_session(ctx,directory,ids,count);
}
extern "C" bool millie_flash_save_prefix(llama_context *ctx,const llama_token *ids,int count){
    return flash_history::checkpoint_session(ctx,ids,count);
}
extern "C" int millie_flash_archived_tokens(){
    return 4*flash_history::pools;
}
extern "C" bool millie_flash_rebind_working_dir(const char *new_dir,int expected_end,int max_end){
    using namespace flash_history;
    if(!new_dir || !*new_dir || session_end!=expected_end || committed_pools!=pools || max_end<expected_end)
        return false;
    const int needed_pools=(max_end+3)/4;
    const size_t page=size_t(getpagesize());
    for(const auto &l:layers){
        if(l.fd<0)continue;
        if(!l.pooled || l.pooled->ne[2]<needed_pools)return false;
        const size_t pinned=l.gpu_kv?ggml_nbytes(l.gpu_kv):0;
        if(pinned%page!=0 || (l.mapped_kv!=MAP_FAILED && pinned>l.kv_bytes))return false;
    }
    const std::string prev_dir=session_dir;
    session_dir=new_dir;
    std::array<int,40> new_kv,new_idx;
    new_kv.fill(-1);
    new_idx.fill(-1);
    auto rollback_open=[&](){
        for(int fd:new_kv)if(fd>=0)close(fd);
        for(int fd:new_idx)if(fd>=0)close(fd);
        session_dir=prev_dir;
    };
    try{
        for(size_t i=0;i<layers.size();++i){
            const auto &l=layers[i];
            if(l.fd<0)continue;
            new_kv[i]=open_backing(l,"kv");
            if(l.index_fd>=0)new_idx[i]=open_backing(l,"index");
        }
    }catch(...){
        rollback_open();
        return false;
    }
    for(size_t i=0;i<layers.size();++i){
        auto &l=layers[i];
        if(l.fd<0)continue;
        if(l.rba){
            if(l.rba->fetch.valid())l.rba->fetch.get();
            if(l.rba->position>=0){
                l.saved_rba.position=l.rba->position;
                l.saved_rba.ages.assign(l.rba->ages.begin(),l.rba->ages.end());
            }
            l.rba.reset();
        }
        if(l.io_file){
            phone_archive_io_release(l.io_file);
            l.io_file=nullptr;
            l.io_unavailable=false;
        }
        if(getenv("PHONE_HISTORY_UNCACHED_RECORDS") && !getenv("PHONE_RBA_COALESCED_READS")){
            (void)fcntl(new_kv[i],F_NOCACHE,1);
            (void)fcntl(new_kv[i],F_RDAHEAD,0);
        }else if(getenv("PHONE_HISTORY_READV") || getenv("PHONE_RBA_COALESCED_READS")){
            (void)fcntl(new_kv[i],F_NOCACHE,0);
            (void)fcntl(new_kv[i],F_RDAHEAD,0);
        }
        const size_t pinned=l.gpu_kv?ggml_nbytes(l.gpu_kv):0;
        if(l.mapped_kv!=MAP_FAILED && pinned<l.kv_bytes){
            uint8_t *addr=static_cast<uint8_t *>(l.mapped_kv)+pinned;
            const size_t len=l.kv_bytes-pinned;
            if(mmap(addr,len,PROT_READ,MAP_SHARED|MAP_FIXED,new_kv[i],off_t(pinned))==MAP_FAILED){
                rollback_open();
                throw std::runtime_error("cannot rebind historical KV mapping");
            }
            madvise(addr,len,MADV_RANDOM);
        }
        close(l.fd);
        l.fd=new_kv[i];
        new_kv[i]=-1;
        if(l.index_fd>=0){
            close(l.index_fd);
            l.index_fd=new_idx[i];
            new_idx[i]=-1;
        }
    }
    return true;
}
