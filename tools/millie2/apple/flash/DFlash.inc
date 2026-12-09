struct DFlash {
    llama_context *ctx=nullptr;
    llama_batch_ext *batch=nullptr;
    int mask=0;
    int vocabSize=0;
    static constexpr int maxBatchWidth=128;
    int batchWidth=maxBatchWidth;
    static constexpr int candidateCount=16;
    static constexpr int latticeWidth=2048;

    static std::shared_ptr<llama_model> load(const char *path) {
        auto params=llama_model_default_params();
        params.n_gpu_layers=99;
        params.use_extra_bufts=false;
        std::shared_ptr<llama_model> model(llama_model_load_from_file(path,params),llama_model_free);
        if (!model) throw std::runtime_error("Could not load the Flash DFlash model");
        if (llama_model_dflash_variant(model.get())!=LLAMA_DFLASH_VARIANT_DFLASH2 ||
                llama_model_dflash_selector_top_k(model.get())!=candidateCount ||
                llama_model_n_embd(model.get())!=latticeWidth) {
            throw std::runtime_error("Incompatible Flash DFlash2 head");
        }
        const auto *layers=llama_model_target_layer_ids(model.get());
        if (llama_model_target_layer_ids_n(model.get())!=5)
            throw std::runtime_error("Flash DFlash requires five target layers");
        for (int i=0;i<5;++i) {
            if (layers[i]!=20+4*i) throw std::runtime_error("Incompatible Flash DFlash target layers");
        }
        if (llama_vocab_mask(llama_model_get_vocab(model.get()))!=248077)
            throw std::runtime_error("Incompatible Flash DFlash vocabulary");
        return model;
    }

    void open(llama_context *target,const std::shared_ptr<llama_model> &model,size_t prompt,int budget,int targetBatchWidth) {
        auto params=llama_context_default_params();
        params.ctx_other=target;
        params.swa_full=false;
        params.n_ctx=uint32_t(std::max<size_t>(512,(prompt+size_t(budget)+255)/256*256));
        // Reserve up to one target batch or the anchor and four proposals.
        batchWidth=std::clamp(targetBatchWidth, 5, maxBatchWidth);
        params.n_batch=params.n_ubatch=batchWidth;
        params.n_threads=params.n_threads_batch=4;
        params.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        const auto *layers=llama_model_target_layer_ids(model.get());
        for (int i=0;i<5;++i) llama_set_embeddings_layer_inp(target,layers[i],true);
        llama_set_embeddings_layer_inp_dev(target,true);
        ctx=llama_init_from_model(model.get(),params);
        if (!ctx || !llama_supports_embd_row(ctx)) throw std::runtime_error("DFlash device rows unavailable");
        llama_set_embeddings_nextn(ctx,true,false);
        llama_set_causal_attn(ctx,true);
        const auto *vocab=llama_model_get_vocab(model.get());
        mask=llama_vocab_mask(vocab);
        vocabSize=llama_vocab_n_tokens(vocab);
        batch=llama_batch_ext_init(ctx);
        if (!batch) throw std::runtime_error("Could not allocate the DFlash input batch");
    }

    void forward() {
        if (llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch))
            throw std::runtime_error("DFlash inference failed");
    }

    void inject(int pos,int count) {
        for (int start=0;start<count;start+=batchWidth) {
            llama_batch_ext_clear(batch);
            for (int i=start;i<std::min(start+batchWidth,count);++i) {
                const int at=pos+i;
                const int positions[4]={at,at,at,0};
                const int row=llama_batch_ext_add_embd_row(batch,0,i);
                if (row<0 || !llama_batch_ext_set_pos(batch,row,positions))
                    throw std::runtime_error("Could not stage DFlash prompt rows");
                llama_batch_ext_set_output_logits(batch,row,false);
            }
            forward();
        }
    }

    Tokens propose(int pos,int anchor,int depth) {
        Tokens ids{anchor};
        if (depth==0) return ids;
        llama_batch_ext_clear(batch);
        for (int j=0;j<=depth;++j) {
            const int at=pos+j;
            const int positions[4]={at,at,at,0};
            const int row=llama_batch_ext_add_token(batch,0,j?mask:anchor);
            if (row<0 || !llama_batch_ext_set_pos(batch,row,positions))
                throw std::runtime_error("Could not stage DFlash proposals");
            llama_batch_ext_set_output_logits(batch,row,false);
        }
        forward();
        const float *lattice=llama_get_embeddings_nextn(ctx);
        if (!lattice) throw std::runtime_error("Missing DFlash proposals");
        int predecessor=0;
        for (int j=1;j<=depth;++j) {
            const float *row=lattice+j*latticeWidth;
            const float *scores=row+candidateCount+candidateCount*predecessor;
            predecessor=int(std::max_element(scores,scores+candidateCount)-scores);
            const float id=row[predecessor];
            if (!(id>=0 && id<vocabSize))break;
            ids.push_back(llama_token(id));
        }
        return ids;
    }

    ~DFlash() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
    }
};
