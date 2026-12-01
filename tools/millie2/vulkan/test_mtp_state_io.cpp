#include "StateIO.hpp"
#include <iostream>
int main(int argc,char**argv){try{
 if(argc!=2)throw std::invalid_argument("Expected a temporary cache path");
 std::string path=argv[1];auto state=std::make_shared<millie_vk::SessionState>();
 state->position=1;state->history={123};state->mtp_identity=std::string(64,'a');state->mtp_hidden.assign(10240,.5f);state->layers.resize(49);
 for(size_t i=0;i<49;i++){
  auto&layer=state->layers[i];
  if(i%4==3||i==48){size_t position=i==48?0:1;layer["k"].resize(position*544);layer["v"].resize(position*544);layer["index_tail"].resize(2048);layer["index_keys"].resize(position/4*512);}
  else{layer["conv"].resize(122880);layer["recurrent"].resize(3145728);}
  if(i==1)layer["ple"].resize(368640);
 }
 millie2::Checkpoint saved{state,millie2::Logits(248077,.25f)};
 nlohmann::json identity={{"context",16},{"mtp_head",state->mtp_identity}};
 millie2::saveBenchmarkState(path,saved,identity);auto restored=millie2::loadBenchmarkState(path,identity);
 if(restored.state->layers!=state->layers||restored.state->mtp_hidden!=state->mtp_hidden||restored.state->mtp_identity!=state->mtp_identity||restored.logits!=saved.logits)throw std::runtime_error("MTP roundtrip mismatch");
 auto rejected=[&](auto action){try{action();}catch(const std::exception&){return;}throw std::runtime_error("Invalid MTP cache accepted");};
 auto other=identity;other["mtp_head"]=std::string(64,'b');rejected([&]{millie2::loadBenchmarkState(path,other);});
 other.erase("mtp_head");rejected([&]{millie2::loadBenchmarkState(path,other);});
 state->mtp_hidden.clear();rejected([&]{millie2::saveBenchmarkState(path+".invalid",saved,identity);});
 state->mtp_identity.clear();state->layers.pop_back();auto plain_identity=identity;plain_identity.erase("mtp_head");
 millie2::saveBenchmarkState(path+".plain",saved,plain_identity);auto plain=millie2::loadBenchmarkState(path+".plain",plain_identity);
 if(plain.state->layers!=state->layers||!plain.state->mtp_hidden.empty()||!plain.state->mtp_identity.empty()||plain.logits!=saved.logits)throw std::runtime_error("Ordinary cache roundtrip mismatch");std::filesystem::remove(path+".plain");
 std::filesystem::resize_file(path,100);rejected([&]{millie2::loadBenchmarkState(path,identity);});std::filesystem::remove(path);
 std::cout<<"MTP cache: exact roundtrip, head mismatch, missing state and truncation checks passed\n";
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
