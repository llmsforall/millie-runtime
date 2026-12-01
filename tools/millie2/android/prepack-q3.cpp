#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/statvfs.h>
#include <nlohmann/json.hpp>
#include "q3/native-opencl/src/PackedReference.hpp"
#include "q3/native-hexagon/NativeQ3Tiles.hpp"
using J=nlohmann::json;
static void io_exact(int fd,uint8_t*data,size_t bytes,uint64_t offset,bool writing){
 while(bytes){ssize_t n=writing?pwrite(fd,data,bytes,offset):pread(fd,data,bytes,offset);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error(writing?"Native prepack write":"Native prepack read");data+=n;bytes-=n;offset+=n;}
}
int main(int argc,char**argv){try{
 if(argc!=4)throw std::runtime_error("MODEL MANIFEST OUTPUT_PREFIX");
 std::ifstream f(argv[2]);J source;f>>source;
 std::string prefix=argv[3],partial=prefix+".bin.partial",final=prefix+".bin",index=prefix+".json";
 if(access(final.c_str(),F_OK)==0||access(index.c_str(),F_OK)==0||access(partial.c_str(),F_OK)==0)throw std::runtime_error("Native prepack output exists; preserve it");
 J plan=J::object();uint64_t file_bytes=0;
 for(unsigned layer=0;layer<48;layer++)for(unsigned phase=0;phase<2;phase++){
  std::string name="model.language_model.layers."+std::to_string(layer)+".mlp.experts."+(phase?"down_proj":"gate_up_proj");const auto&t=source.at("tensors").at(name);
  auto shape=t.at("logical_shape").get<std::vector<unsigned>>();
  if(t.at("kind")!="q3"||shape!=std::vector<unsigned>{512,phase?2560u:1280u,phase?640u:2560u})throw std::runtime_error("Native prepack source shape");
  uint64_t bytes=uint64_t(shape[0])*shape[1]*shape[2]/4096*1600;file_bytes=(file_bytes+4095)/4096*4096;
  plan[name]={{"logical_shape",shape},{"source_offset",t.at("offset")},{"source_nbytes",t.at("nbytes")},{"offset",file_bytes},{"nbytes",bytes},{"expert_stride",bytes/512}};file_bytes+=bytes;
 }
 struct statvfs fs{};std::string parent=prefix.substr(0,prefix.find_last_of('/'));
 if(statvfs(parent.c_str(),&fs)||uint64_t(fs.f_bavail)*fs.f_frsize<file_bytes)throw std::runtime_error("Insufficient space for native output bytes");
 int src=open(argv[1],O_RDONLY|O_CLOEXEC);struct stat source_stat{};
 if(src<0||fstat(src,&source_stat)||source_stat.st_size!=source.at("file_bytes").get<int64_t>())throw std::runtime_error("Native prepack source size");
 int out=open(partial.c_str(),O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC,0600);if(out<0)throw std::runtime_error("Native prepack exclusive output create");
 uint64_t verified=0;auto start=std::chrono::steady_clock::now();
 for(auto&item:plan.items()){
  const auto&e=item.value();auto shape=e.at("logical_shape").get<std::vector<unsigned>>();size_t source_stride=e.at("source_nbytes").get<uint64_t>()/512;uint64_t offset=e.at("offset");
  for(unsigned first=0;first<512;first+=32){
   std::vector<uint8_t>raw(32*source_stride);uint64_t source_offset=e.at("source_offset").get<uint64_t>()+uint64_t(first)*source_stride;io_exact(src,raw.data(),raw.size(),source_offset,false);
   auto encoded=q3_to_native_tiles(raw.data(),raw.size(),shape[1],shape[2]);
   if(encoded.size()!=32*e.at("expert_stride").get<size_t>())throw std::runtime_error("Native prepack encoded extent");
   uint64_t destination=offset+uint64_t(first)*e.at("expert_stride").get<uint64_t>();io_exact(out,encoded.data(),encoded.size(),destination,true);
   std::vector<uint8_t>check(encoded.size());io_exact(out,check.data(),check.size(),destination,false);if(check!=encoded)throw std::runtime_error("Native prepack byte readback mismatch");verified+=32;
   posix_fadvise(src,source_offset,raw.size(),POSIX_FADV_DONTNEED);posix_fadvise(out,destination,encoded.size(),POSIX_FADV_DONTNEED);
  }
  if(fdatasync(out))throw std::runtime_error("Native prepack tensor sync");
  std::cerr<<J{{"tensor",item.key()},{"verified_experts",verified},{"file_bytes",file_bytes},{"seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()}}.dump()<<std::endl;
 }
 if(ftruncate(out,file_bytes)||fsync(out))throw std::runtime_error("Native prepack final sync");
 struct stat encoded_stat{};if(fstat(out,&encoded_stat)||uint64_t(encoded_stat.st_size)!=file_bytes)throw std::runtime_error("Native prepack final size");close(out);close(src);
 if(syscall(SYS_renameat2,AT_FDCWD,partial.c_str(),AT_FDCWD,final.c_str(),1))throw std::runtime_error("Native prepack exclusive rename publish");
 J receipt={{"format","millie-q3-native-tiles-v1"},{"model_sha256",source.at("model_sha256")},{"source_size",source_stat.st_size},{"source_mtime",source_stat.st_mtime},{"file_bytes",file_bytes},{"verified_experts",verified},{"full_write_readback_byte_equivalence",true},{"tensors",plan}};
 auto text=receipt.dump(2)+"\n";int meta=open(index.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);if(meta<0)throw std::runtime_error("Native prepack index exists");io_exact(meta,reinterpret_cast<uint8_t*>(text.data()),text.size(),0,true);if(fsync(meta))throw std::runtime_error("Native prepack index sync");close(meta);
 std::cout<<receipt.dump(2)<<std::endl;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
