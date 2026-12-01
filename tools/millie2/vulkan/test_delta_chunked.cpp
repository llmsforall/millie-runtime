#include "Graph.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=4&&argc!=5)throw std::runtime_error("REFERENCE_SHADER PREPARE_SHADER RECURRENT_SHADER [normalized]");Graph g(0);g.kernel("reference",argv[1]);g.kernel("prepare",argv[2]);g.kernel("candidate",argv[3]);
 for(uint32_t n:{1u,16u,17u,65u,4096u,8192u}){
  std::vector<float> q(size_t(n)*4096),v(size_t(n)*10240),gb(size_t(n)*96),state(48*128*128);
  for(size_t i=0;i<q.size();i++)q[i]=sin(float(i%8191)*.019f)*.03f;
  for(size_t i=0;i<v.size();i++)v[i]=sin(float(i%4093)*.037f);
  if(argc==5){
   uint32_t seed=72;
   for(auto&x:q){seed=1664525u*seed+1013904223u;x=(float(seed>>8)/16777216.f-.5f);}
   for(uint32_t t=0;t<n;t++)for(uint32_t head=0;head<32;head++){float ss=0;for(uint32_t j=0;j<128;j++){float x=q[t*4096+head*128+j];ss+=x*x;}float scale=1/std::sqrt(ss+1e-6f);if(head<16)scale/=std::sqrt(128.f);for(uint32_t j=0;j<128;j++)q[t*4096+head*128+j]*=scale;}
  }
  for(uint32_t t=0;t<n;t++)for(uint32_t h=0;h<48;h++){gb[t*96+h]=(h%7==0?1.f:h%11==0?0.f:.91f);gb[t*96+h+48]=(h%5==0?0.f:.4f);}
  for(size_t i=0;i<state.size();i++)state[i]=cos(float(i%127)*.1f)*.01f;
  auto upload=[&](const std::vector<float>&a){auto b=g.floats(a.size());g.upload(b,a.data(),a.size()*4);return b;};auto qb=upload(q),vb=upload(v),gbb=upload(gb),sb=upload(state),output=g.floats(size_t(n)*6144),prepared=g.floats(size_t((n+15)/16)*48*8464);
  std::vector<float> ref(size_t(n)*6144),got(ref.size()),refstate(state.size()),gotstate(state.size());
  for(auto name:{"reference","candidate"}){g.upload(sb,state.data(),state.size()*4);g.begin();for(int rep=0;rep<5;rep++){if(std::string(name)=="reference")g.dispatch(name,{qb,vb,gbb,output,sb},{n},32,48);else{g.dispatch("prepare",{qb,vb,gbb,prepared},{n},(n+15)/16,48);g.dispatch("candidate",{prepared,prepared,prepared,output,sb},{n},4,48);}}g.finish();bool original=std::string(name)=="reference";g.download(output,original?ref.data():got.data(),ref.size()*4);g.download(sb,original?refstate.data():gotstate.data(),state.size()*4);std::cout<<n<<" "<<name<<" "<<g.execute_seconds*200<<" ms\n";g.release_temporaries();}
  auto check=[&](const std::vector<float>&a,const std::vector<float>&b,double tolerance){double se=0,sr=0;size_t differences=0;for(size_t i=0;i<a.size();i++){double d=a[i]-b[i];if(!std::isfinite(d))throw std::runtime_error("Nonfinite recurrence");se+=d*d;sr+=double(b[i])*b[i];differences+=a[i]!=b[i];}double rms=sqrt(se/std::max(sr,1e-30));std::cout<<"RMS "<<rms<<", differing floats "<<differences<<"\n";if(rms>tolerance)throw std::runtime_error("Recurrence differs");};check(got,ref,2e-6);check(gotstate,refstate,1e-5);
  for(uint32_t h:{7u,11u,1u}){
   double se_ref=0,se_got=0,sr=0,max_ref=0,max_got=0;
   for(uint32_t dv=0;dv<4;dv++){
    double s[128];for(uint32_t k=0;k<128;k++)s[k]=state[(h*128+dv)*128+k];
    for(int rep=0;rep<5;rep++)for(uint32_t t=0;t<n;t++){
     double dot=0;for(uint32_t k=0;k<128;k++){s[k]*=double(gb[t*96+h]);dot+=s[k]*double(q[t*4096+2048+(h/3)*128+k]);}
     double d=(double(v[t*10240+4096+h*128+dv])-dot)*double(gb[t*96+48+h]);
     for(uint32_t k=0;k<128;k++)s[k]+=double(q[t*4096+2048+(h/3)*128+k])*d;
    }
    for(uint32_t k=0;k<128;k++){auto i=(h*128+dv)*128+k;double a=refstate[i]-s[k],b=gotstate[i]-s[k];se_ref+=a*a;se_got+=b*b;sr+=s[k]*s[k];max_ref=std::max(max_ref,std::abs(a));max_got=std::max(max_got,std::abs(b));}
   }
   if(std::sqrt(se_got/std::max(sr,1e-30))>1e-5||max_got>1e-5)throw std::runtime_error("Chunked state exceeds double-reference tolerance");
   std::cout<<"double-reference head="<<h<<" serial_rms="<<sqrt(se_ref/std::max(sr,1e-30))<<" chunked_rms="<<sqrt(se_got/std::max(sr,1e-30))<<" serial_max="<<max_ref<<" chunked_max="<<max_got<<std::endl;
  }

  for(auto b:{qb,vb,gbb,sb,output,prepared})g.release(b);
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
