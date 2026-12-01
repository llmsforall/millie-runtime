#pragma once
#include "Runtime.hpp"
#include "../native-opencl/src/PrefetchWorker.hpp"
#include "SparseScores.hpp"
#include "PackedIndexStore.hpp"
#include "SelectorReduce.hpp"
namespace millie_htp {
class NPUSelector {
 bool neon_reduce=getenv("MILLIE_NPU_SELECTOR_NEON_REDUCE")!=nullptr;
 unsigned tile_keys=getenv("MILLIE_NPU_SELECTOR_KEYS")?std::stoul(getenv("MILLIE_NPU_SELECTOR_KEYS")):16384;
 unsigned tile_rows;ggml_backend_t backend;
 Context weights{4096},ctx;ggml_tensor *w=nullptr,*q=nullptr,*out=nullptr;ggml_cgraph*graph=nullptr;
 std::unique_ptr<millie_vk::PrefetchWorker>reduce_worker;
 bool overlap_reduce=getenv("MILLIE_NPU_SELECTOR_OVERLAP_REDUCE")!=nullptr;
 std::unique_ptr<Context>second_ctx;ggml_tensor *second_q=nullptr,*second_out=nullptr;ggml_cgraph*second_graph=nullptr;
 std::vector<_Float16>key_tile;Vec query_tile;
 template<class K>static auto copy_keys(const K&keys,unsigned first,unsigned count,_Float16*out,Pool&pool,int)->decltype(keys.copy_half_rows(first,count,out,pool),void()){keys.copy_half_rows(first,count,out,pool);}
 template<class K>static void copy_keys(const K&keys,unsigned first,unsigned count,_Float16*out,Pool&pool,long){pool.run(count,[&](size_t i){for(unsigned j=0;j<128;j++)out[i*128+j]=(_Float16)sparse_key(keys[(size_t(first)+i)*128+j]);});}
public:
 double key_seconds=0,compute_seconds=0,reduce_seconds=0;uint64_t calls=0;
 explicit NPUSelector(ggml_backend_t b,unsigned key_count=0):tile_rows(getenv("MILLIE_NPU_SELECTOR_ROWS")?std::stoul(getenv("MILLIE_NPU_SELECTOR_ROWS")):128),backend(b){
  if(key_count)tile_keys=key_count;
  if(tile_keys!=2048&&tile_keys!=4096&&tile_keys!=8192&&tile_keys!=16384&&tile_keys!=32768&&tile_keys!=65536)throw std::runtime_error("NPU selector keys2048/4096/8192/16384/32768/65536");
  if(tile_rows!=64&&tile_rows!=128&&tile_rows!=256)throw std::runtime_error("NPU selector rows64/128/256");
  w=ggml_new_tensor_2d(weights.ctx,GGML_TYPE_F16,128,tile_keys);weights.allocate(backend);ggml_backend_buffer_set_usage(weights.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  q=ggml_new_tensor_2d(ctx.ctx,GGML_TYPE_F32,128,tile_rows*4);out=ggml_mul_mat(ctx.ctx,w,q);ggml_set_output(out);graph=ggml_new_graph_custom(ctx.ctx,32,false);ggml_build_forward_expand(graph,out);if(!ggml_backend_dev_supports_op(ggml_backend_get_device(backend),out))throw std::runtime_error("NPU selector graph unsupported");ctx.allocate(backend);
  if(overlap_reduce){if(getenv("MILLIE_NPU_SELECTOR_PERSISTENT_REDUCER"))reduce_worker=std::make_unique<millie_vk::PrefetchWorker>();second_ctx=std::make_unique<Context>();second_q=ggml_new_tensor_2d(second_ctx->ctx,GGML_TYPE_F32,128,tile_rows*4);second_out=ggml_mul_mat(second_ctx->ctx,w,second_q);ggml_set_output(second_out);second_graph=ggml_new_graph_custom(second_ctx->ctx,32,false);ggml_build_forward_expand(second_graph,second_out);second_ctx->allocate(backend);}
  key_tile.resize(size_t(tile_keys)*128);query_tile.resize(size_t(tile_rows)*512);
 }
 template<class KeyStore,class Output> void scores(const KeyStore&keys,const Vec&queries,unsigned blocks,unsigned rows,Pool&pool,std::vector<Output>&result){
  if(!blocks||!rows||queries.size()!=size_t(rows)*512||keys.size()<size_t(blocks)*128)throw std::runtime_error("NPU selector input extent");result.resize(size_t(rows)*blocks);calls++;
  for(unsigned first=0;first<blocks;first+=tile_keys){unsigned count=std::min(tile_keys,blocks-first);auto begin=Clock::now();
   copy_keys(keys,first,count,key_tile.data(),pool,0);std::fill(key_tile.begin()+size_t(count)*128,key_tile.end(),(_Float16)0);ggml_backend_tensor_set(w,key_tile.data(),0,key_tile.size()*2);key_seconds+=seconds(begin);
   std::future<double>pending_reduce;
   struct Drain {std::future<double>&future;~Drain(){if(future.valid())future.wait();}}drain{pending_reduce};
   for(unsigned at=0;at<rows;at+=tile_rows){unsigned n=std::min(tile_rows,rows-at);bool second=overlap_reduce&&((at/tile_rows)%2);auto*query=second?second_q:q;auto*output=second?second_out:out;auto*compute_graph=second?second_graph:graph;begin=Clock::now();std::copy_n(queries.data()+size_t(at)*512,size_t(n)*512,query_tile.data());std::fill(query_tile.begin()+size_t(n)*512,query_tile.end(),0.f);ggml_backend_tensor_set(query,query_tile.data(),0,query_tile.size()*4);if(ggml_backend_graph_compute(backend,compute_graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("NPU selector execution failed");ggml_backend_synchronize(backend);compute_seconds+=seconds(begin);begin=Clock::now();
    if(pending_reduce.valid())reduce_seconds+=pending_reduce.get();
    const float*p=static_cast<const float*>(output->data);
    auto reduce=[&,p,n,at,first,count]{auto started=Clock::now();pool.run(n,[&](size_t t){if(neon_reduce)selector_reduce_neon(p+t*4*tile_keys,tile_keys,count,result.data()+(size_t(at)+t)*blocks+first);else for(unsigned k=0;k<count;k++){float value=0;for(unsigned h=0;h<4;h++)value+=std::max(p[(t*4+h)*tile_keys+k],0.f);result[(size_t(at)+t)*blocks+first+k]=value/std::sqrt(128.f);}},true);return seconds(started);};
    if(reduce_worker){auto task=std::make_shared<std::packaged_task<double()>>(reduce);pending_reduce=task->get_future();reduce_worker->submit([task]{(*task)();});}
    else if(overlap_reduce)pending_reduce=std::async(std::launch::async,reduce);else reduce_seconds+=reduce();
   }
   // Finish all CPU readers before changing the key tile or returning its mapping.
   if(pending_reduce.valid())reduce_seconds+=pending_reduce.get();
  }
 }
};
}
