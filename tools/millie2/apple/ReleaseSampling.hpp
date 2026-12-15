#pragma once
#include "../ReleaseSampler.hpp"
#include <deque>
#include <optional>
#include <set>

// The sampling a request may change. The defaults are the release policy, so a
// request that sets them to these values draws the same tokens as one that does not.
struct RequestSampling {
 double temperature=1.0,topP=0.95,minP=0.0,presencePenalty=0.0;
 int topK=20;
};

struct ReleaseSampler : ReleaseSamplerCore<nm::J> {
 std::optional<RequestSampling> requested;std::deque<int> recent;
 ReleaseSampler(const nm::J&policy,uint32_t seed,std::optional<RequestSampling> sampling={}):ReleaseSamplerCore<nm::J>(policy,seed),requested(sampling){}
 int next(const nm::A&logits){
  auto values=nm::mx::contiguous(nm::fp(logits));nm::mx::eval(values);
  const bool defaultPolicy=!requested || (requested->temperature==1.0 && requested->topP==0.95 &&
   requested->minP==0.0 && requested->presencePenalty==0.0 && requested->topK==20);
  if(defaultPolicy)return draw(values.data<float>(),values.size());
  int token=drawRequested(values.data<float>(),values.size());
  // 64 is llama.cpp's default window (repeat_last_n) for the presence penalty.
  recent.push_back(token);if(recent.size()>64)recent.pop_front();
  return token;
 }
 // The order follows llama.cpp's default chain, as in the Flash server: presence
 // penalty, top-k, top-p, min-p, temperature. Temperature 0 picks the top token.
 int drawRequested(const float*data,int n){
  if(n!=248320)throw std::runtime_error("Release sampling vocabulary mismatch");
  const auto&s=*requested;
  std::vector<float> logits(data,data+n);
  for(float value:logits)if(std::isnan(value)||value==std::numeric_limits<float>::infinity())throw std::runtime_error("Nonfinite generation logits");
  if(s.presencePenalty!=0)for(int id:std::set<int>(recent.begin(),recent.end()))logits[id]-=float(s.presencePenalty);
  auto before=[&](int a,int b){return logits[a]==logits[b]?a<b:logits[a]>logits[b];};
  if(s.temperature<=0){int best=0;for(int id=1;id<n;id++)if(before(id,best))best=id;return best;}
  const size_t k=s.topK<=0||s.topK>n?size_t(n):size_t(s.topK);
  std::iota(indices.begin(),indices.end(),0);
  std::partial_sort(indices.begin(),indices.begin()+k,indices.end(),before);
  std::vector<double> candidates(k);double total=0.;
  for(size_t j=0;j<k;j++){candidates[j]=std::exp(double(logits[indices[j]])-logits[indices[0]]);total+=candidates[j];}
  if(!std::isfinite(total)||total<=0.)throw std::runtime_error("Invalid generation probabilities");
  double cumulative=0.;size_t keep=0;for(double weight:candidates){cumulative+=weight;++keep;if(cumulative>=s.topP*total)break;}
  // The candidates are sorted, and the first one has weight 1, so min-p trims the tail.
  while(keep>1&&candidates[keep-1]<s.minP)--keep;
  if(s.temperature!=1)for(size_t j=0;j<keep;j++)candidates[j]=std::exp((double(logits[indices[j]])-logits[indices[0]])/s.temperature);
  return indices[std::discrete_distribution<int>(candidates.begin(),candidates.begin()+keep)(rng)];
 }
};
