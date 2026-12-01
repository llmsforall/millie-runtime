#pragma once
#include "MTPSequence.hpp"
#include <atomic>
#include <functional>
#include <optional>

namespace millie_vk {
struct SessionState {
    uint32_t position=0;
    std::vector<uint32_t> history;
    std::string mtp_identity;
    std::vector<float> mtp_hidden;
    std::vector<std::map<std::string,std::vector<uint8_t>>> layers;
};
// Session snapshots live in host memory. Only the populated KV prefix is copied;
// a turn checkpoint must not reserve another full context on the GPU.
class SessionAdapter {
    Model model;
    std::unique_ptr<MTP> draft;
    std::unique_ptr<MTPSequence> sequence;
    uint32_t batch_size;
    size_t state_bytes(const std::string& name,const Buffer& b,uint32_t pos,size_t layer) const {
        if(layer==48&&pos)pos--;
        if(name=="k"||name=="v")return size_t(pos)*272*2;
        if(name=="index_keys")return size_t(pos/4)*128*4;
        return b.size;
    }
public:
    std::atomic<bool>* cancel;
    std::function<void(int,int)> prefillProgress;
    SessionAdapter(const std::string& path,const std::string& assets,const std::string& shaders,
                   uint32_t device,uint32_t context,uint32_t batch,std::atomic<bool>* token,
                   const std::string& mtp_path="",uint32_t mtp_drafts=4,float mtp_margin=1)
        :model(device,path,assets,shaders,context),batch_size(batch),cancel(token) {
        if(!batch||batch>4096)throw std::invalid_argument("Prefill batch must be 1..4096");
        if(model.offload.budget)throw std::invalid_argument("Server session checkpoints currently require full residency");
        if(!mtp_path.empty()){
            draft=std::make_unique<MTP>(model,mtp_path,shaders,mtp_drafts+1);
            sequence=std::make_unique<MTPSequence>(model,*draft,mtp_drafts,mtp_margin,[this]{check_cancel();});
        }
    }
    void synchronize(){model.drain_prefetch();check(vkDeviceWaitIdle(model.g.device),"session synchronization");}
    void check_cancel()const{if(cancel&&cancel->load())throw std::runtime_error("Cancelled");}
    J mtp_metrics()const{return sequence?sequence->metrics():J::object();}
    std::string mtp_identity()const{return draft?draft->identity():std::string{};}
    std::vector<float> step(int token){check_cancel();return sequence?sequence->step(token):model.step(token);}
    std::vector<float> prefill(const std::vector<int>& ids,int explicit_batch=0){
        if(ids.empty())throw std::invalid_argument("Empty prefill");
        if(sequence)sequence->flush();
        uint32_t capacity=explicit_batch?explicit_batch:batch_size;
        std::vector<float> logits;
        if(prefillProgress)prefillProgress(0,ids.size());
        Batch batch(model,std::min<size_t>(capacity,ids.size()));
        for(size_t at=0;at<ids.size();){
            check_cancel();size_t end=std::min(ids.size(),at+capacity);
            std::vector<uint32_t>part(ids.begin()+at,ids.begin()+end);std::vector<float>hidden;uint32_t position=model.position;
            logits=batch.run(part,end==ids.size(),sequence?&hidden:nullptr);
            if(sequence){
                std::vector<uint32_t>cache_tokens;std::vector<float>cache_hidden;
                if(position){cache_tokens=part;cache_hidden=sequence->last_hidden();}
                else cache_tokens.assign(part.begin()+1,part.end());
                cache_hidden.insert(cache_hidden.end(),hidden.begin(),hidden.end()-10240);
                if(!cache_tokens.empty())draft->prefill(cache_tokens,cache_hidden,position?position-1:0,&batch);
                sequence->reset({hidden.end()-10240,hidden.end()});
            }
            at=end;if(prefillProgress)prefillProgress(at,ids.size());
        }
        return logits;
    }
    std::shared_ptr<const SessionState> snapshot(){
        if(sequence)sequence->flush();
        synchronize();auto result=std::make_shared<SessionState>();
        if(sequence){result->mtp_identity=draft->identity();result->mtp_hidden=sequence->last_hidden();}
        result->position=model.position;result->history=model.history;result->layers.resize(model.state.size());
        for(size_t i=0;i<model.state.size();i++)for(auto&[name,b]:model.state[i]){
            auto& bytes=result->layers[i][name];bytes.resize(state_bytes(name,b,model.position,i));
            if(bytes.empty())continue;
            if(name=="k"||name=="v")for(size_t head=0;head<2;head++){
                auto src=b;src.offset+=head*size_t(model.context)*272;src.size=bytes.size()/2;
                model.g.download(src,bytes.data()+head*src.size,src.size);
            }else if(name=="index_keys"){
                // Keep the portable session format compatible with FP32 reference-key snapshots.
                std::vector<uint16_t> packed(bytes.size()/4);
                model.g.download(b,packed.data(),packed.size()*sizeof(uint16_t));
                for(size_t j=0;j<packed.size();j++){
                    uint32_t bits=uint32_t(packed[j])<<16;
                    std::memcpy(bytes.data()+4*j,&bits,4);
                }
            }else model.g.download(b,bytes.data(),bytes.size());
        }
        return result;
    }
    void restore(const SessionState& saved){
        // Validate the entire snapshot before mutating the live sequence.
        if(saved.position>model.context||saved.history.size()!=saved.position||saved.layers.size()!=model.state.size())
            throw std::invalid_argument("Invalid session checkpoint dimensions");
        for(auto token:saved.history)if(token>=248077)throw std::invalid_argument("Invalid checkpoint token");
        if(draft){
            if(saved.mtp_identity!=draft->identity()||saved.mtp_hidden.size()!=(saved.position?10240u:0u))throw std::invalid_argument("Invalid MTP checkpoint identity or hidden state");
            for(float v:saved.mtp_hidden)if(!std::isfinite(v))throw std::invalid_argument("Nonfinite MTP checkpoint hidden state");
        }else if(!saved.mtp_identity.empty()||!saved.mtp_hidden.empty())throw std::invalid_argument("Unexpected MTP checkpoint state");
        for(size_t i=0;i<model.state.size();i++){
            if(saved.layers[i].size()!=model.state[i].size())throw std::invalid_argument("Invalid checkpoint layer");
            for(auto&[name,b]:model.state[i])if(saved.layers[i].at(name).size()!=state_bytes(name,b,saved.position,i))
                throw std::invalid_argument("Invalid checkpoint buffer size");
        }
        synchronize();model.g.cancel_recording();
        for(size_t i=0;i<model.state.size();i++)for(auto&[name,b]:model.state[i]){
            auto&bytes=saved.layers[i].at(name);if(bytes.empty())continue;
            if(name=="k"||name=="v")for(size_t head=0;head<2;head++){
                auto dst=b;dst.offset+=head*size_t(model.context)*272;dst.size=bytes.size()/2;
                model.g.upload(dst,bytes.data()+head*dst.size,dst.size);
            }else if(name=="index_keys"){
                std::vector<uint16_t> packed(bytes.size()/4);
                for(size_t j=0;j<packed.size();j++){
                    uint32_t bits;
                    std::memcpy(&bits,bytes.data()+4*j,4);
                    packed[j]=uint16_t(bits>>16);
                }
                model.g.upload(b,packed.data(),packed.size()*sizeof(uint16_t));
            }else model.g.upload(b,bytes.data(),bytes.size());
        }
        model.position=saved.position;model.history=saved.history;
        if(sequence)sequence->reset(saved.mtp_hidden);
    }
};
}
namespace millie2 {
using Engine=millie_vk::SessionAdapter;
using Logits=std::vector<float>;
inline void synchronizeEngine(Engine& m){m.synchronize();}
inline nlohmann::json readJson(const std::string& path){std::ifstream f(path);if(!f)throw std::runtime_error("Cannot open model assets");return nlohmann::json::parse(f);}
inline const float* logitsData(const Logits& v){return v.data();}
inline int greedyToken(const Logits& v){return std::max_element(v.begin(),v.end())-v.begin();}
struct Checkpoint {
    std::shared_ptr<const millie_vk::SessionState> state;
    std::optional<Logits> logits;
};
inline Checkpoint checkpoint(Engine& m,std::optional<Logits> logits={}){return {m.snapshot(),std::move(logits)};}
inline void restore(Engine& m,const Checkpoint& s){if(!s.state)throw std::invalid_argument("Empty checkpoint");m.restore(*s.state);}
}
