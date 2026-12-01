#pragma once
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include "Runtime.hpp"
#include "PackedIndexStore.hpp"
#include "MappedHalfCopy.hpp"
namespace millie_htp {
struct GPUSelectorContext {
 bool dot8_enabled=getenv("MILLIE_INDEX_DOT8")!=nullptr;bool q8_enabled=getenv("MILLIE_INDEX_Q8")!=nullptr;void*lib=nullptr;cl_context context=nullptr;cl_command_queue queue=nullptr;cl_device_id device=nullptr;std::array<cl_program,17>programs{};std::array<cl_kernel,17>kernels{};cl_mem query_buffer=nullptr,output_buffer=nullptr;size_t output_bytes=0;cl_mem selected_buffer=nullptr;size_t selected_capacity=0;std::mutex mutex;
#define API(name) decltype(&::name) name=nullptr;
 API(clGetPlatformIDs) API(clGetDeviceIDs) API(clCreateContext) API(clCreateCommandQueueWithProperties) API(clCreateProgramWithSource) API(clBuildProgram) API(clGetProgramBuildInfo) API(clCreateKernel) API(clCreateBuffer) API(clSetKernelArg) API(clEnqueueNDRangeKernel) API(clEnqueueReadBuffer) API(clEnqueueWriteBuffer) API(clGetEventProfilingInfo) API(clReleaseEvent) API(clFinish) API(clEnqueueMapBuffer) API(clEnqueueUnmapMemObject) API(clEnqueueCopyBuffer) API(clReleaseMemObject) API(clReleaseKernel) API(clReleaseProgram) API(clReleaseCommandQueue) API(clReleaseContext)
#undef API
 static void check(cl_int e,const char*what){if(e)throw std::runtime_error(std::string("GPU selector ")+what+" "+std::to_string(e));}
 GPUSelectorContext(){
  if(dot8_enabled&&!q8_enabled)throw std::runtime_error("DOT8 selector requires Q8 reference keys");
  lib=dlopen("/vendor/lib64/libOpenCL.so",RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
#define LOAD(name) name=(decltype(name))dlsym(lib,#name);if(!name)throw std::runtime_error(#name);
 LOAD(clGetPlatformIDs) LOAD(clGetDeviceIDs) LOAD(clCreateContext) LOAD(clCreateCommandQueueWithProperties) LOAD(clCreateProgramWithSource) LOAD(clBuildProgram) LOAD(clGetProgramBuildInfo) LOAD(clCreateKernel) LOAD(clCreateBuffer) LOAD(clSetKernelArg) LOAD(clEnqueueNDRangeKernel) LOAD(clEnqueueReadBuffer) LOAD(clEnqueueWriteBuffer) LOAD(clGetEventProfilingInfo) LOAD(clReleaseEvent) LOAD(clFinish) LOAD(clEnqueueMapBuffer) LOAD(clEnqueueUnmapMemObject) LOAD(clEnqueueCopyBuffer) LOAD(clReleaseMemObject) LOAD(clReleaseKernel) LOAD(clReleaseProgram) LOAD(clReleaseCommandQueue) LOAD(clReleaseContext)
#undef LOAD
  cl_platform_id platform;check(clGetPlatformIDs(1,&platform,nullptr),"platform");check(clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,1,&device,nullptr),"device");cl_int error;context=clCreateContext(nullptr,1,&device,nullptr,nullptr,&error);check(error,"context");const cl_queue_properties props[]={CL_QUEUE_PROPERTIES,cl_queue_properties(getenv("MILLIE_GPU_SELECTOR_PROFILE")?CL_QUEUE_PROFILING_ENABLE:0),0};queue=clCreateCommandQueueWithProperties(context,device,props,&error);check(error,"queue");query_buffer=clCreateBuffer(context,CL_MEM_READ_ONLY,16*512*4,nullptr,&error);check(error,"query buffer");
 }
 ~GPUSelectorContext(){if(queue)clFinish(queue);if(output_buffer)clReleaseMemObject(output_buffer);if(selected_buffer)clReleaseMemObject(selected_buffer);if(query_buffer)clReleaseMemObject(query_buffer);for(auto k:kernels)if(k)clReleaseKernel(k);for(auto p:programs)if(p)clReleaseProgram(p);if(queue)clReleaseCommandQueue(queue);if(context)clReleaseContext(context);if(lib)dlclose(lib);}
 cl_kernel kernel(unsigned rows){
  if(rows<1||rows>16)throw std::runtime_error("GPU selector query extent");if(kernels[rows])return kernels[rows];
  const char*source=R"CL(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#if INDEX_DOT8
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#endif
inline float key_bf(float x){uint bits=as_uint(x);bits+=0x7fff+((bits>>16)&1);return as_float(bits&0xffff0000);}
__kernel void selector(__global const uchar*keys,__constant const float4*query,__global float*out,uint blocks,__global const uint*selected,uint use_selected){
 uint slot=get_global_id(0);if(slot>=blocks)return;
 uint block=use_selected?selected[slot]:slot;
#if INDEX_Q8
 uint tile=(block/32)*4224,lane=block%32;float scale=vload_half(0,(__global const half*)(keys+tile+4096+lane*2));
#endif
#if INDEX_DOT8
 __constant const uchar*queries=(__constant const uchar*)query;
 int4 acc[ROWS];int key_sum=0;
 #pragma unroll
 for(uint t=0;t<ROWS;t++)acc[t]=(int4)(0);
 for(uint j=0;j<32;j++){
  uint k=as_uint(vload4(0,(__global const uchar*)(keys+tile+j*128+lane*4)));key_sum=qcom_dot8_acc(k,0x01010101u,key_sum);
  #pragma unroll
  for(uint t=0;t<ROWS;t++){
   acc[t].x=qcom_dot8_acc(k,as_uint(vload4(0,(__constant const uchar*)(queries+(t*4+0)*132+j*4))),acc[t].x);
   acc[t].y=qcom_dot8_acc(k,as_uint(vload4(0,(__constant const uchar*)(queries+(t*4+1)*132+j*4))),acc[t].y);
   acc[t].z=qcom_dot8_acc(k,as_uint(vload4(0,(__constant const uchar*)(queries+(t*4+2)*132+j*4))),acc[t].z);
   acc[t].w=qcom_dot8_acc(k,as_uint(vload4(0,(__constant const uchar*)(queries+(t*4+3)*132+j*4))),acc[t].w);
  }
 }
 #pragma unroll
 for(uint t=0;t<ROWS;t++){
  float4 qs=(float4)(*(__constant const float*)(queries+(t*4+0)*132+128),*(__constant const float*)(queries+(t*4+1)*132+128),*(__constant const float*)(queries+(t*4+2)*132+128),*(__constant const float*)(queries+(t*4+3)*132+128));
  float4 v=convert_float4(acc[t]-(int4)(128*key_sum))*qs*scale;float score=0;score+=fmax(v.x,0.f);score+=fmax(v.y,0.f);score+=fmax(v.z,0.f);score+=fmax(v.w,0.f);out[t*blocks+slot]=score;
 }
#else
 float4 a[ROWS],b[ROWS];
 #pragma unroll
 for(uint t=0;t<ROWS;t++){a[t]=(float4)(0);b[t]=(float4)(0);}
 for(uint j=0;j<64;j++){
  #if INDEX_Q8
  float lo=key_bf(scale*convert_float(as_char(keys[tile+j*32+lane]))),hi=key_bf(scale*convert_float(as_char(keys[tile+(64+j)*32+lane])));
#else
  __global const ushort*bfkeys=(__global const ushort*)keys;float lo=as_float(((uint)bfkeys[(block/32)*4096+j*32+block%32])<<16),hi=as_float(((uint)bfkeys[(block/32)*4096+(64+j)*32+block%32])<<16);
#endif
  #pragma unroll
  for(uint t=0;t<ROWS;t++){a[t]=mad(query[t*128+j],(float4)(lo),a[t]);b[t]=mad(query[t*128+64+j],(float4)(hi),b[t]);}
 }
 #pragma unroll
 for(uint t=0;t<ROWS;t++){float4 v=a[t]+b[t];float score=0;score+=fmax(v.x,0.f);score+=fmax(v.y,0.f);score+=fmax(v.z,0.f);score+=fmax(v.w,0.f);out[t*blocks+slot]=score;}
#endif
}
)CL";cl_int error;auto program=clCreateProgramWithSource(context,1,&source,nullptr,&error);check(error,"program");programs[rows]=program;std::string options=std::string(dot8_enabled?"-cl-std=CL3.0 -DROWS=":"-cl-std=CL1.2 -DROWS=")+std::to_string(rows)+" -DINDEX_Q8="+(q8_enabled?"1":"0")+" -DINDEX_DOT8="+(dot8_enabled?"1":"0");error=clBuildProgram(program,1,&device,options.c_str(),nullptr,nullptr);if(error){size_t n=0;clGetProgramBuildInfo(program,device,CL_PROGRAM_BUILD_LOG,0,nullptr,&n);std::vector<char>log(n+1);clGetProgramBuildInfo(program,device,CL_PROGRAM_BUILD_LOG,n,log.data(),nullptr);throw std::runtime_error(log.data());}kernels[rows]=clCreateKernel(program,"selector",&error);check(error,"kernel");return kernels[rows];
 }
};
struct GPUSelectorKeys {
 std::shared_ptr<GPUSelectorContext>ctx;cl_mem buffer=nullptr;unsigned capacity=0,uploaded=0;uint64_t calls=0,key_upload_bytes=0;double key_seconds=0,score_seconds=0,kernel_seconds=0;
 explicit GPUSelectorKeys(std::shared_ptr<GPUSelectorContext>c):ctx(std::move(c)){}
 ~GPUSelectorKeys(){if(buffer)ctx->clReleaseMemObject(buffer);}
 void truncate(unsigned blocks){uploaded=std::min(uploaded,blocks);}
 size_t storage_stride()const{return ctx->q8_enabled?132:256;}
 size_t capacity_bytes()const{return size_t(capacity)*storage_stride();}
 void sync(const PackedIndexStore&keys,unsigned blocks){
  if(keys.q8_enabled!=ctx->q8_enabled)throw std::runtime_error("GPU selector key format mismatch");if(keys.size()<size_t(blocks)*128)throw std::runtime_error("GPU selector key extent");
  if(blocks>capacity){unsigned next_capacity=(blocks+1023)/1024*1024;cl_int error;auto next=ctx->clCreateBuffer(ctx->context,CL_MEM_READ_ONLY,size_t(next_capacity)*storage_stride(),nullptr,&error);GPUSelectorContext::check(error,"key buffer");if(buffer){GPUSelectorContext::check(ctx->clEnqueueCopyBuffer(ctx->queue,buffer,next,0,0,size_t(capacity)*storage_stride(),0,nullptr,nullptr),"key grow copy");GPUSelectorContext::check(ctx->clFinish(ctx->queue),"key grow finish");ctx->clReleaseMemObject(buffer);}else if(keys.base)throw std::runtime_error("GPU selector missing canonical history");buffer=next;capacity=next_capacity;}
  if(uploaded==blocks)return;if(uploaded>blocks)uploaded=blocks;
  unsigned first=uploaded/32*32,end=(blocks+31)/32*32;std::vector<uint8_t>packed(size_t(end-first)*storage_stride());
  for(unsigned block=first;block<blocks;block++){if(ctx->q8_enabled){auto*row=keys.q8_row(block);size_t tile=size_t((block-first)/32)*4224;for(unsigned j=0;j<128;j++)packed[tile+(ctx->dot8_enabled?(j/4)*128+(block%32)*4+j%4:j*32+block%32)]=row[j];memcpy(packed.data()+tile+4096+(block%32)*2,row+128,2);}else for(unsigned j=0;j<128;j++){uint16_t value=keys[size_t(block)*128+j];size_t at=(size_t((block-first)/32)*4096+j*32+block%32)*2;memcpy(packed.data()+at,&value,2);}}
  GPUSelectorContext::check(ctx->clEnqueueWriteBuffer(ctx->queue,buffer,CL_TRUE,size_t(first)*storage_stride(),packed.size(),packed.data(),0,nullptr,nullptr),"key upload");uploaded=blocks;key_upload_bytes+=packed.size();
 }
 Vec scores(const PackedIndexStore&keys,const Vec&query,unsigned blocks,unsigned rows,const std::vector<uint32_t>*selected=nullptr){
  std::lock_guard<std::mutex>lock(ctx->mutex);auto started=Clock::now();sync(keys,blocks);key_seconds+=seconds(started);started=Clock::now();calls++;auto kernel=ctx->kernel(rows);
  const cl_uint count=selected?selected->size():blocks;
  const cl_uint use_selected=selected!=nullptr;
  if(!count||count>blocks)throw std::runtime_error("GPU score candidate count");
  if(selected){
   for(auto id:*selected)if(id>=blocks)throw std::runtime_error("GPU score candidate extent");
   if(count>ctx->selected_capacity){
    cl_int error;auto next=ctx->clCreateBuffer(ctx->context,CL_MEM_READ_ONLY,size_t(count)*sizeof(cl_uint),nullptr,&error);
    GPUSelectorContext::check(error,"candidate buffer");
    if(ctx->selected_buffer)ctx->clReleaseMemObject(ctx->selected_buffer);
    ctx->selected_buffer=next;ctx->selected_capacity=count;
   }
   GPUSelectorContext::check(ctx->clEnqueueWriteBuffer(ctx->queue,ctx->selected_buffer,CL_TRUE,0,size_t(count)*sizeof(cl_uint),selected->data(),0,nullptr,nullptr),"candidate upload");
  }
  size_t bytes=size_t(rows)*count*4;if(bytes>ctx->output_bytes){if(ctx->output_buffer)ctx->clReleaseMemObject(ctx->output_buffer);cl_int error;ctx->output_buffer=ctx->clCreateBuffer(ctx->context,CL_MEM_WRITE_ONLY,bytes,nullptr,&error);GPUSelectorContext::check(error,"score buffer");ctx->output_bytes=bytes;}
  Vec packed(size_t(rows)*512);for(unsigned t=0;t<rows;t++)for(unsigned j=0;j<128;j++)for(unsigned h=0;h<4;h++)packed[(t*128+j)*4+h]=query[t*512+h*128+j];
  std::vector<uint8_t> quantized;
  const void*query_data=packed.data();size_t query_bytes=packed.size()*4;
  if(ctx->dot8_enabled){quantized.resize(size_t(rows)*4*132);for(unsigned t=0;t<rows;t++)for(unsigned h=0;h<4;h++){auto*out=quantized.data()+(t*4+h)*132;float peak=0;for(unsigned j=0;j<128;j++)peak=std::max(peak,std::abs(query[t*512+h*128+j]));float scale=peak>0?peak/127.f:1.f;memcpy(out+128,&scale,4);for(unsigned j=0;j<128;j++)out[j]=uint8_t(128+std::clamp(int(std::nearbyint(query[t*512+h*128+j]/scale)),-127,127));}query_data=quantized.data();query_bytes=quantized.size();}
  GPUSelectorContext::check(ctx->clEnqueueWriteBuffer(ctx->queue,ctx->query_buffer,CL_TRUE,0,query_bytes,query_data,0,nullptr,nullptr),"query upload");cl_mem args[]={buffer,ctx->query_buffer,ctx->output_buffer};for(unsigned j=0;j<3;j++)GPUSelectorContext::check(ctx->clSetKernelArg(kernel,j,sizeof(cl_mem),args+j),"argument");GPUSelectorContext::check(ctx->clSetKernelArg(kernel,3,sizeof(count),&count),"candidate count");
  auto ids=selected?ctx->selected_buffer:buffer;
  GPUSelectorContext::check(ctx->clSetKernelArg(kernel,4,sizeof(ids),&ids),"candidate IDs");
  GPUSelectorContext::check(ctx->clSetKernelArg(kernel,5,sizeof(use_selected),&use_selected),"use candidate IDs");
  size_t local=64,global=(count+63)/64*64;cl_event event=nullptr;GPUSelectorContext::check(ctx->clEnqueueNDRangeKernel(ctx->queue,kernel,1,nullptr,&global,&local,0,nullptr,getenv("MILLIE_GPU_SELECTOR_PROFILE")?&event:nullptr),"dispatch");Vec result(size_t(rows)*count);GPUSelectorContext::check(ctx->clEnqueueReadBuffer(ctx->queue,ctx->output_buffer,CL_TRUE,0,bytes,result.data(),0,nullptr,nullptr),"score readback");for(auto&v:result)v/=std::sqrt(128.f);score_seconds+=seconds(started);if(event){cl_ulong a,z;GPUSelectorContext::check(ctx->clGetEventProfilingInfo(event,CL_PROFILING_COMMAND_START,sizeof(a),&a,nullptr),"profile start");GPUSelectorContext::check(ctx->clGetEventProfilingInfo(event,CL_PROFILING_COMMAND_END,sizeof(z),&z,nullptr),"profile end");kernel_seconds+=double(z-a)*1e-9;ctx->clReleaseEvent(event);}return result;
 }
};
class GPUSelectorMapped {
 std::shared_ptr<GPUSelectorContext>ctx;std::unique_lock<std::mutex>lock;cl_mem buffer;const uint8_t*data=nullptr;unsigned blocks;
public:
 GPUSelectorMapped(GPUSelectorKeys&owner,const PackedIndexStore&keys,unsigned n):ctx(owner.ctx),lock(ctx->mutex),buffer(nullptr),blocks(n){owner.sync(keys,n);buffer=owner.buffer;cl_int error;data=static_cast<const uint8_t*>(ctx->clEnqueueMapBuffer(ctx->queue,buffer,CL_TRUE,CL_MAP_READ,0,size_t((n+31)/32)*32*owner.storage_stride(),0,nullptr,nullptr,&error));GPUSelectorContext::check(error,"canonical key map");if(!data)throw std::runtime_error("Null mapped selector keys");}
 GPUSelectorMapped(const GPUSelectorMapped&)=delete;
 ~GPUSelectorMapped(){if(data){ctx->clEnqueueUnmapMemObject(ctx->queue,buffer,const_cast<uint8_t*>(data),0,nullptr,nullptr);ctx->clFinish(ctx->queue);}}
 void close(){if(data){GPUSelectorContext::check(ctx->clEnqueueUnmapMemObject(ctx->queue,buffer,const_cast<uint8_t*>(data),0,nullptr,nullptr),"canonical key unmap");data=nullptr;GPUSelectorContext::check(ctx->clFinish(ctx->queue),"canonical key unmap finish");}}
 size_t size()const{return size_t(blocks)*128;}
 bool encoded_q8()const{return ctx->q8_enabled;}
 void copy_encoded_rows(unsigned first,unsigned count,uint8_t*out)const{
  if(first>blocks||count>blocks-first)throw std::runtime_error("Mapped encoded copy extent");
  for(unsigned i=0;i<count;i++){unsigned block=first+i,lane=block%32;
   if(ctx->q8_enabled){size_t tile=size_t(block/32)*4224;auto*row=out+size_t(i)*132;for(unsigned j=0;j<128;j++){size_t offset=ctx->dot8_enabled?(j/4)*128+lane*4+j%4:j*32+lane;row[j]=data[tile+offset];}memcpy(row+128,data+tile+4096+lane*2,2);row[130]=row[131]=0;
   }else{for(unsigned j=0;j<128;j++)memcpy(out+size_t(i)*256+j*2,data+(size_t(block/32)*4096+j*32+lane)*2,2);}
  }
 }
 void copy_half_rows(unsigned first,unsigned count,_Float16*out,Pool&pool)const{
  if(first>blocks||count>blocks-first)throw std::runtime_error("Mapped half copy extent");
  if(getenv("MILLIE_NPU_SELECTOR_NEON_KEYS")&&first%32==0){pool.run((count+31)/32,[&](size_t tile){unsigned n=std::min(32u,count-unsigned(tile)*32);if(ctx->q8_enabled)mapped_q8_half_tile(data+(size_t(first/32)+tile)*4224,n,ctx->dot8_enabled,out+tile*32*128);else{auto*src=reinterpret_cast<const uint16_t*>(data)+(size_t(first/32)+tile)*4096;mapped_bf16_half_tile(src,n,out+tile*32*128);}});return;}
  pool.run(count,[&](size_t i){for(unsigned j=0;j<128;j++){uint32_t bits=uint32_t((*this)[(size_t(first)+i)*128+j])<<16;float v;memcpy(&v,&bits,4);out[i*128+j]=(_Float16)v;}});
 }

 uint16_t operator[](size_t i)const{if(i>=size())throw std::runtime_error("Mapped selector key extent");unsigned block=i/128,j=i%128,lane=block%32;if(!ctx->q8_enabled){uint16_t value;memcpy(&value,data+((size_t(block/32)*4096+j*32+lane)*2),2);return value;}size_t tile=size_t(block/32)*4224;_Float16 scale;memcpy(&scale,data+tile+4096+lane*2,2);size_t offset=ctx->dot8_enabled?(j/4)*128+lane*4+j%4:j*32+lane;return PackedIndexStore::pack(float(scale)*float(int8_t(data[tile+offset])));}
};

}
