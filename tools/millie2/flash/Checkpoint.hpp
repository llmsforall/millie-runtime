#pragma once
#include "Prompt.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include "../../../examples/gguf-hash/deps/sha256/sha256.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

extern "C" void millie_flash_router_reset();
extern "C" bool millie_flash_router_state(int32_t *,size_t,int,bool);

namespace millie2::flash {
namespace fs=std::filesystem;
inline std::string hexDigest(unsigned char *digest){
    constexpr char digits[]="0123456789abcdef";
    std::string hex;
    for(size_t i=0;i<32;++i){hex+=digits[digest[i]>>4];hex+=digits[digest[i]&15];}
    return hex;
}
inline std::string key(const std::string &value){
    unsigned char digest[32];
    sha256_hash(digest,reinterpret_cast<const unsigned char *>(value.data()),value.size());
    return hexDigest(digest);
}
inline std::string fileDigest(const fs::path &path){
    std::ifstream file(path,std::ios::binary);
    if(!file)throw std::runtime_error("Could not open saved Flash state");
    std::array<unsigned char,65536> buf;
    sha256_t state;sha256_init(&state);
    while(file){
        file.read(reinterpret_cast<char *>(buf.data()),buf.size());
        sha256_update(&state,buf.data(),size_t(file.gcount()));
    }
    if(!file.eof())throw std::runtime_error("Failed reading saved Flash state");
    unsigned char digest[32];sha256_final(&state,digest);return hexDigest(digest);
}
class CacheLock {
#ifdef _WIN32
    HANDLE handle;
#else
    int fd;
#endif
public:
    explicit CacheLock(const fs::path &root){
        fs::create_directories(root);
        const auto lock=root/"session.lock";
#ifdef _WIN32
        handle=CreateFileW(lock.c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(handle==INVALID_HANDLE_VALUE)throw std::runtime_error("Flash cache is already in use or unavailable");
#else
        fd=open(lock.c_str(),O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW,0600);
        if(fd<0)throw std::runtime_error("Could not open Flash cache lock");
        if(flock(fd,LOCK_EX|LOCK_NB)){close(fd);throw std::runtime_error("Flash cache is already in use");}
#endif
    }
    CacheLock(const CacheLock&)=delete;
    CacheLock& operator=(const CacheLock&)=delete;
    ~CacheLock(){
#ifdef _WIN32
        CloseHandle(handle);
#else
        close(fd);
#endif
    }
};
using Ages=std::array<int32_t,40*256>;
inline void discardSnapshot(const fs::path &path){
    // A snapshot is flat. Remove its four owned files explicitly, including
    // any subset left behind by a process interrupted during a write.
    for(const char *name:{"sequence","ages","tokens","sha256"}){
#ifdef _WIN32
        if(!DeleteFileW((path/name).c_str())){
            const auto error=GetLastError();
            if(error!=ERROR_FILE_NOT_FOUND && error!=ERROR_PATH_NOT_FOUND)
                throw std::system_error(error,std::system_category(),"Removing Flash checkpoint file");
        }
#else
        fs::remove(path/name);
#endif
    }
#ifdef _WIN32
    if(!RemoveDirectoryW(path.c_str())){
        const auto error=GetLastError();
        if(error!=ERROR_FILE_NOT_FOUND && error!=ERROR_PATH_NOT_FOUND)
            throw std::system_error(error,std::system_category(),"Removing Flash checkpoint directory");
    }
#else
    fs::remove(path);
#endif
}
inline void save(llama_context *ctx,const fs::path &slot,const Tokens &ids,size_t pos){
    fs::create_directories(slot);
    const auto work=slot/"writing",current=slot/"current",prior=slot/"previous";
    discardSnapshot(work);fs::create_directory(work);
    Ages ages;
    if(!millie_flash_router_state(ages.data(),ages.size(),int(pos),false))
        throw std::runtime_error("Flash router position differs from prompt position");
    if(!llama_state_seq_save_file(ctx,(work/"sequence").u8string().c_str(),0,ids.data(),pos))
        throw std::runtime_error("Could not save Flash sequence");
    auto write=[&](const char *name,const void *data,size_t bytes){
        std::ofstream file(work/name,std::ios::binary);
        file.write(static_cast<const char *>(data),bytes);file.close();
        if(!file)throw std::runtime_error("Could not write Flash checkpoint");
    };
    write("ages",ages.data(),sizeof(ages));write("tokens",ids.data(),pos*sizeof(llama_token));
    const auto sum=fileDigest(work/"sequence")+fileDigest(work/"ages")+fileDigest(work/"tokens");
    write("sha256",sum.data(),sum.size());
    if(fs::exists(current)){discardSnapshot(prior);fs::rename(current,prior);}
    fs::rename(work,current);
}
struct Candidate {fs::path path;size_t length;};
inline std::vector<Candidate> candidates(const fs::path &root,const fs::path &chat,const Tokens &ids){
    std::vector<Candidate> matches;
    for(const auto &slot:{root/"system",chat}){
        for(const char *name:{"current","previous"}){
            auto path=slot/name;
            std::error_code ec;
            auto bytes=fs::file_size(path/"tokens",ec);
            if(ec || !bytes || bytes%sizeof(llama_token) || bytes>=ids.size()*sizeof(llama_token))continue;
            Tokens stored(bytes/sizeof(llama_token));
            std::ifstream input(path/"tokens",std::ios::binary);
            if(input.read(reinterpret_cast<char *>(stored.data()),bytes) && std::equal(stored.begin(),stored.end(),ids.begin()))
                matches.push_back({path,stored.size()});
        }
    }
    std::stable_sort(matches.begin(),matches.end(),[](const auto &a,const auto &b){return a.length>b.length;});
    return matches;
}
inline bool restore(llama_context *ctx,const Candidate &c,const Tokens &ids){
    try{
        std::ifstream sums(c.path/"sha256",std::ios::binary);
        std::string sum(192,'\0');
        if(!sums.read(sum.data(),sum.size()) || sums.peek()!=EOF ||
            sum!=fileDigest(c.path/"sequence")+fileDigest(c.path/"ages")+fileDigest(c.path/"tokens"))return false;
        Ages ages;std::ifstream route(c.path/"ages",std::ios::binary);
        if(!route.read(reinterpret_cast<char *>(ages.data()),sizeof(ages)) || route.peek()!=EOF)return false;
        Tokens tokens(c.length);size_t n=0;
        if(!llama_state_seq_load_file(ctx,(c.path/"sequence").u8string().c_str(),0,tokens.data(),tokens.size(),&n) ||
           n!=c.length || !std::equal(tokens.begin(),tokens.end(),ids.begin()))return false;
        return millie_flash_router_state(ages.data(),ages.size(),int(n),true);
    }catch(const std::exception&){return false;}
}
}
