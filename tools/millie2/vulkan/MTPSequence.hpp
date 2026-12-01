#pragma once
#include "MTP.hpp"
#include <functional>

namespace millie_vk {
// Accept caller-selected tokens. Draft predictions only avoid repeated target
// work; sampling and response boundaries remain with the caller.
class MTPSequence {
 Model& model;MTP& mtp;Batch verifier;
 uint64_t reused=0,rejected=0,blocks=0,draft_steps=0,verified_tokens=0;
 double draft_seconds=0,verify_seconds=0,restore_seconds=0,refresh_seconds=0;
 double draft_record_seconds=0,draft_execute_seconds=0,verify_record_seconds=0,verify_execute_seconds=0,verify_readback_seconds=0;
 using Clock=std::chrono::steady_clock;
 static double elapsed(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
 uint32_t draft_count,consumed=0,start_position=0;float minimum_margin;
 std::vector<uint32_t> proposed;
 std::vector<float> hidden,prefix_hidden,verified_hidden,verified_logits;
 std::function<void()> check_cancel;
 static std::vector<float> row(const std::vector<float>&v,size_t i,size_t width){
  if(i>=v.size()/width||v.size()%width)throw std::runtime_error("Invalid verified row");
  return {v.begin()+i*width,v.begin()+(i+1)*width};
 }
 void clear_predictions(){proposed.clear();verified_hidden.clear();verified_logits.clear();prefix_hidden.clear();consumed=0;}
public:
 MTPSequence(Model&model,MTP&mtp,uint32_t drafts,float margin,std::function<void()> cancel={})
  :model(model),mtp(mtp),verifier(model,drafts+1),draft_count(drafts),minimum_margin(margin),check_cancel(std::move(cancel)){
  if(drafts>4||drafts+1>mtp.verification_buffers().size()||!std::isfinite(margin)||margin<0)throw std::invalid_argument("Invalid draft controls");
 }
 void reset(const std::vector<float>&last_hidden){
  if(last_hidden.size()!=10240&&!(model.position==0&&last_hidden.empty()))throw std::invalid_argument("Invalid last target hidden state");
  hidden=last_hidden;clear_predictions();
 }
 uint64_t reused_tokens()const{return reused;}
 uint64_t rejected_predictions()const{return rejected;}
 J metrics()const{return J{{"blocks",blocks},{"draft_steps",draft_steps},{"verified_tokens",verified_tokens},{"reused_tokens",reused},{"rejected_predictions",rejected},{"draft_seconds",draft_seconds},{"verify_seconds",verify_seconds},{"restore_seconds",restore_seconds},{"refresh_seconds",refresh_seconds},{"draft_record_seconds",draft_record_seconds},{"draft_execute_seconds",draft_execute_seconds},{"verify_record_seconds",verify_record_seconds},{"verify_execute_seconds",verify_execute_seconds},{"verify_readback_seconds",verify_readback_seconds}};}
 const std::vector<float>& last_hidden()const{return hidden;}
 uint32_t position()const{return proposed.empty()?model.position:start_position+consumed;}
 // Commit before snapshots, prompt extension, or direct use of the target.
 void flush(){
  if(proposed.empty())return;
  if(!consumed)throw std::runtime_error("No accepted speculative prefix");
  auto started=Clock::now();
  if(consumed<proposed.size())mtp.accept_verified(proposed,consumed);
  std::vector<float>cache_hidden=prefix_hidden;
  cache_hidden.insert(cache_hidden.end(),verified_hidden.begin(),verified_hidden.begin()+size_t(consumed-1)*10240);
  mtp.prefill({proposed.begin(),proposed.begin()+consumed},cache_hidden,start_position-1,&verifier);
  refresh_seconds+=elapsed(started);clear_predictions();
 }
 void discard_predictions(){flush();}
 std::vector<float> step(uint32_t token){
  if(check_cancel)check_cancel();
  if(hidden.size()!=10240||position()==0||position()>=model.context||token>=248077)throw std::invalid_argument("Invalid MTP sequence step");
  uint32_t at=position();
  if(consumed<proposed.size()&&proposed[consumed]!=token)rejected++;
  if(consumed>=proposed.size()||proposed[consumed]!=token){
   flush();start_position=model.position;prefix_hidden=hidden;proposed.push_back(token);std::vector<float>draft_hidden=hidden;
   mtp.save_draft();mtp.save_target(false);
   try{
    auto started=Clock::now();uint32_t limit=std::min<uint32_t>(draft_count+1,model.context-at);
    // A verification batch uses one attention policy. End it at the attach position.
    if(at<model.rba_floor)limit=std::min(limit,model.rba_floor-at);
    for(uint32_t i=1;i<limit;i++){
     if(check_cancel)check_cancel();uint32_t next;float margin;
     draft_steps++;mtp.step(proposed.back(),draft_hidden,at+i-2,&draft_hidden,true,&next,&margin);
     draft_record_seconds+=model.g.record_seconds;draft_execute_seconds+=model.g.execute_seconds;
     if(margin<minimum_margin)break;proposed.push_back(next);
    }
    draft_seconds+=elapsed(started);if(check_cancel)check_cancel();started=Clock::now();
    if(proposed.size()==1){verified_logits=model.step(token,&verified_hidden);}
    else verifier.run(proposed,false,&verified_hidden,&verified_logits,&mtp.verification_buffers());
    verify_record_seconds+=model.g.record_seconds;verify_execute_seconds+=model.g.execute_seconds;verify_readback_seconds+=model.g.readback_seconds;
    verify_seconds+=elapsed(started);blocks++;verified_tokens+=proposed.size();started=Clock::now();mtp.restore_draft();restore_seconds+=elapsed(started);
   }catch(...){model.g.cancel_recording();mtp.restore_draft();clear_predictions();throw;}
  }else reused++;
  consumed++;
  hidden=row(verified_hidden,consumed-1,10240);
  return row(verified_logits,consumed-1,model.logit_width);
 }
};
}
