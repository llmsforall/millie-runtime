#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
namespace mtp_sampling {
struct Distribution {
 std::vector<uint32_t> ids;std::vector<double> probability;
 double at(uint32_t id)const{auto i=std::find(ids.begin(),ids.end(),id);return i==ids.end()?0:probability[i-ids.begin()];}
 uint32_t draw(std::mt19937&rng)const{if(ids.empty())throw std::runtime_error("Empty sampling distribution");return ids[std::discrete_distribution<size_t>(probability.begin(),probability.end())(rng)];}
};
inline Distribution distribution(const float*logits,size_t n,double temperature=1,int k=20,double top_p=.95){
 if(!n||temperature<=0||k<1||top_p<=0||top_p>1)throw std::runtime_error("Sampling parameters");
 Distribution d;k=std::min<size_t>(k,n);
 auto better=[&](uint32_t a,uint32_t b){return logits[a]==logits[b]?a<b:logits[a]>logits[b];};
 if(getenv("MILLIE_MTP_TOPK_STREAM")){
  d.ids.resize(k);std::iota(d.ids.begin(),d.ids.end(),0);std::make_heap(d.ids.begin(),d.ids.end(),better);
  auto consider=[&](size_t i){
   // IDs are visited in ascending order, so a tie can never displace an existing ID.
   if(logits[i]>logits[d.ids.front()]){std::pop_heap(d.ids.begin(),d.ids.end(),better);d.ids.back()=uint32_t(i);std::push_heap(d.ids.begin(),d.ids.end(),better);}
  };
  size_t i=k;
#if defined(__aarch64__)
  for(;i+4<=n;i+=4){if(vmaxvq_f32(vld1q_f32(logits+i))<=logits[d.ids.front()])continue;for(size_t j=0;j<4;j++)consider(i+j);}
#endif
  for(;i<n;i++)consider(i);
  std::sort_heap(d.ids.begin(),d.ids.end(),better);
 }else{
  d.ids.resize(n);std::iota(d.ids.begin(),d.ids.end(),0);
  std::partial_sort(d.ids.begin(),d.ids.begin()+k,d.ids.end(),better);d.ids.resize(k);
 }
 double sum=0;for(auto id:d.ids){double w=std::exp((double(logits[id])-logits[d.ids[0]])/temperature);if(!std::isfinite(w))throw std::runtime_error("Nonfinite sampling weight");d.probability.push_back(w);sum+=w;}
 size_t keep=0;double cumulative=0;for(double w:d.probability){cumulative+=w;keep++;if(cumulative>=top_p*sum)break;}d.ids.resize(keep);d.probability.resize(keep);for(double&w:d.probability)w/=cumulative;return d;
}
inline bool accept(const Distribution&p,const Distribution&q,uint32_t token,std::mt19937&rng){double qx=q.at(token);if(qx<=0)throw std::runtime_error("Draft token has zero proposal probability");return std::generate_canonical<double,53>(rng)<std::min(1.,p.at(token)/qx);}
inline Distribution residual(const Distribution&p,const Distribution&q){Distribution r;double sum=0;for(size_t i=0;i<p.ids.size();i++){double w=std::max(0.,p.probability[i]-q.at(p.ids[i]));if(w>0){r.ids.push_back(p.ids[i]);r.probability.push_back(w);sum+=w;}}if(!(sum>0))throw std::runtime_error("Rejected identical distributions");for(double&w:r.probability)w/=sum;return r;}
}
