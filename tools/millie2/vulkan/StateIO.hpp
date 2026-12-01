#pragma once
#include "SessionAdapter.hpp"
#include <filesystem>
#include <sys/stat.h>
namespace millie2 {
inline nlohmann::json vulkanCacheIdentity(const std::string& path,const std::string& assets,int context) {
    struct stat s{};if(stat(path.c_str(),&s))throw std::runtime_error("Model stat failed");
    return {{"format","vulkan-session-v1"},{"model",std::filesystem::canonical(path).string()},
        {"size",s.st_size},{"mtime_sec",s.st_mtim.tv_sec},{"mtime_nsec",s.st_mtim.tv_nsec},
        {"header",readJson(assets+"/manifest.json").at("header_sha256")},{"context",context}};
}
inline void writeExact(std::ostream& f,const void* p,size_t bytes){
    if(!f.write(static_cast<const char*>(p),bytes))throw std::runtime_error("Cannot write session cache");
}
inline void readExact(std::istream& f,void* p,size_t bytes){
    if(!f.read(static_cast<char*>(p),bytes))throw std::runtime_error("Truncated session cache");
}
inline void saveBenchmarkState(const std::string& path,const Checkpoint& s,const nlohmann::json& identity){
    if(!s.state||!s.logits||s.logits->size()!=248077)throw std::runtime_error("Missing checkpoint logits");
    bool mtp=identity.contains("mtp_head");
    if(mtp){
        if(identity.at("mtp_head")!=s.state->mtp_identity||s.state->mtp_hidden.size()!=10240||s.state->layers.size()!=49)
            throw std::runtime_error("Missing or incompatible MTP checkpoint state");
        for(float v:s.state->mtp_hidden)if(!std::isfinite(v))throw std::runtime_error("Nonfinite MTP hidden state");
    }else if(!s.state->mtp_identity.empty()||!s.state->mtp_hidden.empty()||s.state->layers.size()!=48)
        throw std::runtime_error("Unexpected MTP checkpoint state");
    nlohmann::json layout=nlohmann::json::array();
    for(auto& layer:s.state->layers){nlohmann::json sizes=nlohmann::json::object();for(auto&[name,bytes]:layer)sizes[name]=bytes.size();layout.push_back(sizes);}
    auto header=nlohmann::json{{"identity",identity},{"position",s.state->position},{"layout",layout}}.dump();
    uint64_t length=header.size();std::string temporary=path+".tmp";
    try {
        std::ofstream f(temporary,std::ios::binary|std::ios::trunc);
        writeExact(f,mtp?"M2VKMT01":"M2VKST01",8);writeExact(f,&length,sizeof(length));writeExact(f,header.data(),header.size());
        writeExact(f,s.state->history.data(),s.state->history.size()*4);
        for(auto& layer:s.state->layers)for(auto&[name,bytes]:layer)if(!bytes.empty())writeExact(f,bytes.data(),bytes.size());
        if(mtp)writeExact(f,s.state->mtp_hidden.data(),s.state->mtp_hidden.size()*4);
        writeExact(f,s.logits->data(),s.logits->size()*4);f.close();if(!f)throw std::runtime_error("Cannot finish session cache");
        std::filesystem::rename(temporary,path);
    }catch(...){std::error_code error;std::filesystem::remove(temporary,error);throw;}
}
inline Checkpoint loadBenchmarkState(const std::string& path,const nlohmann::json& identity){
    std::ifstream f(path,std::ios::binary);char magic[8];uint64_t length;
    readExact(f,magic,8);readExact(f,&length,sizeof(length));
    bool mtp=identity.contains("mtp_head");
    if(std::string(magic,8)!=(mtp?"M2VKMT01":"M2VKST01")||length>1024*1024)throw std::runtime_error("Invalid session cache header");
    std::string header(length,'\0');readExact(f,header.data(),length);auto meta=nlohmann::json::parse(header);
    if(meta.at("identity")!=identity)throw std::runtime_error("Session cache model/config mismatch");
    auto state=std::make_shared<millie_vk::SessionState>();state->position=meta.at("position").get<uint32_t>();
    if(!state->position||state->position>identity.at("context").get<uint32_t>())throw std::runtime_error("Invalid session cache position");
    const auto&layout=meta.at("layout");if(!layout.is_array()||layout.size()!=(mtp?49u:48u))throw std::runtime_error("Invalid session cache layers");
    // Validate exact shapes before allocating or reading model state.
    for(size_t i=0;i<layout.size();i++){
        uint32_t position=i==48?state->position-1:state->position;
        nlohmann::json expected=(i%4==3||i==48)?nlohmann::json{{"k",size_t(position)*544},{"v",size_t(position)*544},
            {"index_tail",2048},{"index_keys",size_t(position/4)*512}}:
            nlohmann::json{{"conv",122880},{"recurrent",3145728}};
        if(i==1)expected["ple"]=368640;
        if(layout[i]!=expected)throw std::runtime_error("Invalid session cache state layout");
    }
    uint64_t expected_bytes=16+length+uint64_t(state->position)*4+248077*4+(mtp?10240*4:0);
    for(auto&layer:layout)for(auto&size:layer)expected_bytes+=size.get<uint64_t>();
    if(std::filesystem::file_size(path)!=expected_bytes)throw std::runtime_error("Invalid session cache length");
    state->history.resize(state->position);readExact(f,state->history.data(),state->history.size()*4);
    for(auto token:state->history)if(token>=248077)throw std::runtime_error("Invalid session cache token");
    state->layers.resize(layout.size());
    for(size_t i=0;i<layout.size();i++)for(auto it=layout[i].begin();it!=layout[i].end();++it){auto&bytes=state->layers[i][it.key()];bytes.resize(it.value().get<size_t>());if(!bytes.empty())readExact(f,bytes.data(),bytes.size());}
    if(mtp){state->mtp_identity=identity.at("mtp_head").get<std::string>();state->mtp_hidden.resize(10240);
        readExact(f,state->mtp_hidden.data(),state->mtp_hidden.size()*4);
        for(float v:state->mtp_hidden)if(!std::isfinite(v))throw std::runtime_error("Nonfinite MTP hidden state");
    }
    Logits logits(248077);readExact(f,logits.data(),logits.size()*4);
    for(float value:logits)if(!std::isfinite(value))throw std::runtime_error("Nonfinite cached logits");
    return {state,std::move(logits)};
}
}
