#pragma once
#include "engine/NativeModel.hpp"
#include <sys/mman.h>
// One teacher file mapped read-only; no student-logit files accumulated.
struct SweepKL {
 int fd=-1;void*base=MAP_FAILED;size_t bytes=0,offset=0,rows=0;nm::J values=nm::J::array();
 explicit SweepKL(const std::string&path){
  fd=open(path.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("Cannot open teacher array");struct stat st{};if(fstat(fd,&st))throw std::runtime_error("Cannot stat teacher array");bytes=st.st_size;
  base=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);if(base==MAP_FAILED)throw std::runtime_error("Cannot map teacher array");auto p=static_cast<const uint8_t*>(base);
  if(bytes<12||memcmp(p,"\x93NUMPY",6))throw std::runtime_error("Invalid NPY teacher array");
  size_t h=0;if(p[6]==1){h=p[8]|(size_t(p[9])<<8);offset=10+h;}else if(p[6]==2){h=p[8]|(size_t(p[9])<<8)|(size_t(p[10])<<16)|(size_t(p[11])<<24);offset=12+h;}else throw std::runtime_error("Unsupported NPY version");
  if(offset>bytes)throw std::runtime_error("Truncated NPY header");std::string header(reinterpret_cast<const char*>(p)+(p[6]==1?10:12),h);
  if(header.find("'<f2'")==std::string::npos||header.find("'fortran_order': False")==std::string::npos||header.find("(512, 248320)")==std::string::npos)throw std::runtime_error("Unexpected teacher dtype/layout/shape");
  rows=512;if(bytes-offset!=rows*248320*2)throw std::runtime_error("Teacher data size mismatch");
 }
 ~SweepKL(){if(base!=MAP_FAILED)munmap(base,bytes);if(fd>=0)close(fd);}
 void add(const nm::A&logits,int target){
  using namespace nm;size_t row=values.size();if(row>=rows||logits.size()!=248320||target<0||target>=248320)throw std::runtime_error("KL row/target mismatch");
  auto a=mx::contiguous(fp(logits));mx::eval(a);auto s=a.data<float>();auto t=reinterpret_cast<const _Float16*>(static_cast<const uint8_t*>(base)+offset)+row*248320;
  double sm=-INFINITY,tm=-INFINITY;for(int i=0;i<248320;i++){if(!std::isfinite(s[i])||!std::isfinite(float(t[i])))throw std::runtime_error("Nonfinite raw logits in KL; no masking or clipping applied");sm=std::max(sm,double(s[i]));tm=std::max(tm,double(t[i]));}
  double ss=0,ts=0;for(int i=0;i<248320;i++){ss+=std::exp(double(s[i])-sm);ts+=std::exp(double(t[i])-tm);}double sz=sm+std::log(ss),tz=tm+std::log(ts),st=0,tt=0;
  for(int i=0;i<248320;i++){double ls=double(s[i])-sz,lt=double(t[i])-tz;st+=std::exp(ls)*(ls-lt);tt+=std::exp(lt)*(lt-ls);}
  if(st< -1e-9||tt< -1e-9||!std::isfinite(st)||!std::isfinite(tt))throw std::runtime_error("Invalid KL accumulation");
  values.push_back(J{{"q3_to_teacher",st},{"teacher_to_q3",tt},{"q3_target_nll",sz-s[target]},{"teacher_target_nll",tz-float(t[target])}});
 }
 nm::J result(){double st=0,tt=0;for(auto&v:values){st+=v["q3_to_teacher"].get<double>();tt+=v["teacher_to_q3"].get<double>();}return {{"positions",values.size()},{"mean_q3_to_teacher",st/values.size()},{"mean_teacher_to_q3",tt/values.size()},{"per_position",values},{"filters_applied",false},{"precision","CPU float64 accumulation, FP16 teacher storage, FP32 student logits"}};}
};
