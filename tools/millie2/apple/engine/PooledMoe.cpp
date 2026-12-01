#include "NativeModel.hpp"
#include <numeric>
#include <set>
namespace nm{
A Model::pooledMoe(const A&x,int i,const A&admission,PrefillReads reads){
 if(mappedExperts)throw std::runtime_error("Mapped backend does not support pooled prefill yet");
 poolPrefetched+=reads.size();for(auto&[e,future]:reads)if(future.wait_for(std::chrono::seconds(0))==std::future_status::ready)poolReadyAtEntry++;
 using Clock=std::chrono::steady_clock;int n=x.shape(0),pool=n==4?10:128;auto p=P+"layers."+std::to_string(i)+".mlp";auto&c=caches[i];auto began=Clock::now();
 auto local=fp(batchLinear(x,p+".gate"));auto probs=mx::softmax(poolPolicy==2&&n>4?fp(admission):local,-1);auto scores=mx::sum(probs,0);mx::eval({local,scores});const float*l=local.data<float>(),*s=scores.data<float>();
 std::vector<int>candidates(512);std::iota(candidates.begin(),candidates.end(),0);std::partial_sort(candidates.begin(),candidates.begin()+pool,candidates.end(),[&](int a,int b){return s[a]==s[b]?a<b:s[a]>s[b];});candidates.resize(pool);
 std::vector<int>selected(n*10);std::vector<float>weights(n*10);std::set<int>needed;for(int t=0;t<n;t++){auto active=candidates;if(pool>10){std::partial_sort(active.begin(),active.begin()+10,active.end(),[&](int a,int b){return l[t*512+a]==l[t*512+b]?a<b:l[t*512+a]>l[t*512+b];});active.resize(10);}float largest=-INFINITY;for(int e:active)largest=std::max(largest,l[t*512+e]);float sum=0;for(int k=0;k<10;k++){int e=active[k];selected[t*10+k]=e;needed.insert(e);weights[t*10+k]=std::exp(l[t*512+e]-largest);sum+=weights[t*10+k];}for(int k=0;k<10;k++)weights[t*10+k]/=sum;}
 std::deque<int>order;for(int e:candidates){if(order.size()==hot)break;order.push_back(e);}for(int e:c.queue){if(order.size()==hot)break;if(std::find(order.begin(),order.end(),e)==order.end())order.push_back(e);}if(order.size()!=hot)throw std::runtime_error("Incomplete pooled cache");needed.insert(order.begin(),order.end());poolRouteSeconds+=std::chrono::duration<double>(Clock::now()-began).count();
 auto loadStart=Clock::now();poolReadExperts+=reads.size();for(int e:needed)if(!c.slots.count(e)&&!reads.count(e)){reads.emplace(e,w.io.submit([this,i,e]{return readPrefillExpert(i,e);}));poolReadExperts++;poolLateLoads++;}
 auto sh=batchGroup(x,p+".shared_expert.");auto shared=batchLinear(bf(silu(sh[0])*sh[1]),p+".shared_expert.down_proj");auto sharedGate=batchLinear(x,p+".shared_expert_gate");mx::async_eval({shared,sharedGate});
 bool inplace=n==4&&getenv("POOL_INPLACE");
 if(inplace){
  mx::eval({*c.gpuUp,*c.gpuDown});std::set<int>wanted(order.begin(),order.end());std::vector<bool>occupied(hot);std::map<int,int>kept;
  for(auto [e,slot]:c.slots)if(wanted.count(e)){kept[e]=slot;occupied[slot]=true;}
  std::vector<int>free;for(int k=0;k<hot;k++)if(!occupied[k])free.push_back(k);
  for(int e:order)if(!kept.count(e)){int slot=free.back();free.pop_back();auto bytes=reads.at(e).get();memcpy(c.gpuUp->data<uint8_t>()+size_t(slot)*641600,bytes.first.data(),641600);memcpy(c.gpuDown->data<uint8_t>()+size_t(slot)*320800,bytes.second.data(),320800);kept[e]=slot;}
  c.slots=kept;
 }
 V ups,downs;std::map<int,int>slots;for(int e:needed){slots[e]=int(ups.size());auto found=c.slots.find(e);if(found!=c.slots.end()){ups.push_back(cut(*c.gpuUp,found->second*641600,(found->second+1)*641600));downs.push_back(cut(*c.gpuDown,found->second*320800,(found->second+1)*320800));}else{auto bytes=reads.at(e).get();ups.push_back(w.packed(bytes.first));downs.push_back(w.packed(bytes.second));}}
 poolLoadSeconds+=std::chrono::duration<double>(Clock::now()-loadStart).count();
 for(int&e:selected)e=slots.at(e);int ec=needed.size();std::vector<int>mapping(ec*n),counts(ec);for(int t=0;t<n;t++)for(int k=0;k<10;k++){int e=selected[t*10+k];mapping[e*n+counts[e]++]=t*10+k;}
 std::vector<int>execution;for(int e=0;e<ec;e++)if(counts[e])execution.push_back(e);std::stable_sort(execution.begin(),execution.end(),[&](int a,int b){return counts[a]>counts[b];});V pieces;std::vector<int>restore;
 for(int first=0;first<int(execution.size());first+=16){std::vector<int>map(16*n),count(16),offset(16);int total=0,maxCount=0;V wu,wd;for(int e=0;e<16;e++){int g=execution[std::min(first+e,int(execution.size())-1)];wu.push_back(ups[g]);wd.push_back(downs[g]);offset[e]=total;if(first+e>=execution.size())continue;count[e]=counts[g];maxCount=std::max(maxCount,count[e]);for(int t=0;t<count[e];t++){map[e*n+t]=mapping[g*n+t];restore.push_back(map[e*n+t]);}total+=count[e];}
 auto mg=A(map.data(),{16,n},mx::int32),cg=A(count.data(),{16},mx::int32),og=A(offset.data(),{16},mx::int32);int tile=n==4?8:16;
 auto project=[&](V weights,const A&input,int rows,int cols,bool split){weights.insert(weights.end(),{input,mg,cg,og});return kb.call("swe_prefill_matrix_buffers",weights,{{total,rows}},{mx::float32},{rows/64*256,(maxCount+tile-1)/tile,16},{256,1,1},{{"N",n},{"M",rows},{"K",cols},{"SPLIT",split},{"BN",tile},{"TK",136},{"RM",64}})[0];};
 auto gu=mx::astype(project(wu,mx::astype(x,mx::float16),1280,2560,false),mx::float16);auto split=mx::split(gu,2,-1);auto act=mx::astype(silu(split[0])*split[1],mx::float16);pieces.push_back(mx::astype(project(wd,act,2560,640,true),mx::float16));}
 if(restore.size()!=n*10)throw std::runtime_error("Incomplete pooled map");auto out=kb.call("swe_prefill_scatter",{mx::concatenate(pieces),A(restore.data(),{n*10},mx::int32)},{{n,10,2560}},{mx::float16},{n*10*2560,1,1},{256,1,1},{{"N",n}})[0];auto mix=fp(bf(A(weights.data(),{n,10},mx::float32)));auto result=bf(bf(mx::sum(fp(out)*mx::reshape(mix,{n,10,1}),1))+shared*mx::sigmoid(sharedGate));
 if(inplace){std::vector<int>physical(hot);for(auto[e,slot]:c.slots)physical[slot]=e;c.gpuIDs=A(physical.data(),{hot},mx::int32);c.queue=order;mx::async_eval(result);return result;}
 V keepUp,keepDown;c.slots.clear();std::vector<int>keys(order.begin(),order.end());for(int e:keys){c.slots[e]=keepUp.size();keepUp.push_back(ups[slots.at(e)]);keepDown.push_back(downs[slots.at(e)]);}c.gpuUp=mx::concatenate(keepUp);c.gpuDown=mx::concatenate(keepDown);c.gpuIDs=A(keys.data(),{hot},mx::int32);c.queue=order;mx::async_eval({result,*c.gpuUp,*c.gpuDown});return result;
}
}
