#pragma once
// Private benchmark format, not a public session interchange format.
#include "Session.hpp"
#include "ModelIdentity.hpp"
#include <mlx/io.h>
#include <filesystem>
namespace millie2 {
inline nm::J benchmarkIdentity(nm::Model& m,const std::string& path) {
    validateHeader(path,m.w.manifest);
    struct stat s{};if(fstat(m.w.fd,&s))throw std::runtime_error("Model stat failed");
    return {{"rope",{{"factor",nm::yarnFactor()},{"original_max",262144},{"theta",10000000},{"rotary_dim",64}}},{"format",1},{"routing","trained-admission-local-execution-v1"},
        {"model",std::filesystem::canonical(path).string()},{"size",s.st_size},
        {"mtime_sec",s.st_mtimespec.tv_sec},{"mtime_nsec",s.st_mtimespec.tv_nsec},
        {"header",m.w.manifest.at("header_sha256")},{"hot",m.hot},{"bias",m.bias},
        {"skipping",m.skipping},{"fixed",m.fixed}};
}
inline void saveBenchmarkState(const std::string& path,const Checkpoint& s,const nm::J& identity) {
    std::unordered_map<std::string,nm::A> arrays;
    nm::J keys=nm::J::array();
    for(int i=0;i<48;i++)for(auto&[key,v]:s.states.at(i)){
        std::string name=std::to_string(i)+"/"+key;arrays.emplace(name,nm::mx::contiguous(v));keys.push_back({i,key});
    }
    if(!s.logits)throw std::runtime_error("Benchmark state needs next-token logits");
    arrays.emplace("logits",*s.logits);
    nm::J meta={{"identity",identity},{"position",s.position},{"history",s.history},{"orders",s.orders},{"keys",keys}};
    const auto temporary=path+".tmp.safetensors";
    nm::mx::save_safetensors(temporary,std::move(arrays),{{"millie2",meta.dump()}});
    std::filesystem::rename(temporary,path);
}
inline Checkpoint loadBenchmarkState(const std::string& path,const nm::J& identity,bool allowBF16ToQ8=false) {
    auto [arrays,metadata]=nm::mx::load_safetensors(path);
    auto meta=nm::J::parse(metadata.at("millie2"));
    auto sourceIdentity=meta.at("identity");
    if(sourceIdentity!=identity){
        auto compatible=identity;compatible.erase("selector_format");
        if(!allowBF16ToQ8 || identity.value("selector_format",std::string())!="q8-row128-fp16scale-v1" || sourceIdentity!=compatible)
            throw std::runtime_error("Benchmark model/config identity mismatch");
    }
    Checkpoint s{meta.at("position"),meta.at("history").get<std::vector<int>>(),std::vector<std::map<std::string,nm::A>>(48),meta.at("orders").get<std::vector<std::deque<int>>>(),arrays.at("logits")};
    if(s.position<1||s.position>nm::MaxContext||s.history.size()!=size_t(s.position)||s.orders.size()!=48)throw std::runtime_error("Invalid benchmark state");
    for(auto& order:s.orders){std::vector<bool>seen(512);if(order.size()!=identity.at("hot"))throw std::runtime_error("Invalid cache order size");for(int e:order){if(e<0||e>=512||seen[e])throw std::runtime_error("Invalid expert ID");seen[e]=true;}}
    for(auto& item:meta.at("keys")){int layer=item.at(0);auto key=item.at(1).get<std::string>();s.states.at(layer).emplace(key,arrays.at(std::to_string(layer)+"/"+key));}
    nm::V values;for(auto& layer:s.states)for(auto&[_,v]:layer)values.push_back(v);values.push_back(*s.logits);nm::mx::eval(values);
    return s;
}
}
