#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include <numeric>
// Sampling block copied byte-for-byte from the audited Q3 phone generator.
// No greedy fallback, extra repetition penalty, or forced thinking closure.
template<class Policy>
struct ReleaseSamplerCore {
 Policy policy;std::mt19937 rng;std::vector<int> indices;std::vector<double> weights;
 explicit ReleaseSamplerCore(const Policy&p,uint32_t seed):policy(p),rng(seed),indices(248320),weights(20){
  auto c=p.at("parameters");
  if(c.at("temperature")!=1.0||c.at("top_p")!=.95||c.at("top_k")!=20||c.at("min_p")!=0.0||c.at("presence_penalty")!=0.0||c.at("repetition_penalty")!=1.0||p.at("thinking_budget")!=-1||p.at("stop_token_ids")!=Policy({248044,248046}))throw std::runtime_error("Release sampling policy mismatch");
 }
 int draw(const float*data,int n){
  if(n!=248320)throw std::runtime_error("Release sampling vocabulary mismatch");
  std::iota(indices.begin(),indices.end(),0);
  for(int id:indices)if(std::isnan(data[id])||data[id]==std::numeric_limits<float>::infinity())throw std::runtime_error("Nonfinite generation logits");
  std::partial_sort(indices.begin(),indices.begin()+20,indices.end(),[&](int a,int b){return data[a]==data[b]?a<b:data[a]>data[b];});
  double total=0.;for(int j=0;j<20;j++){weights[j]=std::exp(double(data[indices[j]])-data[indices[0]]);total+=weights[j];}
  if(!std::isfinite(total)||total<=0.)throw std::runtime_error("Invalid generation probabilities");
  double cumulative=0.;size_t keep=0;for(double weight:weights){cumulative+=weight;++keep;if(cumulative>=.95*total)break;}
  int token=indices[std::discrete_distribution<int>(weights.begin(),weights.begin()+keep)(rng)];
  return token;
 }
};
