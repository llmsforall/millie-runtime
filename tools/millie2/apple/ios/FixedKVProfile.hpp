#pragma once
#ifdef __APPLE__
#import <Foundation/Foundation.h>
#endif
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdint>
#include <stdexcept>
struct FixedKVProfile {
 static uint64_t deviceMemoryBytes(){
#ifdef __APPLE__
  return NSProcessInfo.processInfo.physicalMemory;
#else
  return 16ULL<<30;
#endif
 }
 static bool highMemoryTier(){return deviceMemoryBytes()>=(15ULL<<30);}
 int residentTokens=highMemoryTier()?65536:16384;
 double bias=highMemoryTier()?0.5:1.0;
 FixedKVProfile()=default;
 FixedKVProfile(int tokens,double biasStd):residentTokens(tokens),bias(biasStd){}
 int blocks()const{return residentTokens/4;}
 void validate()const{if(residentTokens<2048||residentTokens>262144||residentTokens%4||!std::isfinite(bias)||bias<0||bias>8)throw std::runtime_error("Invalid fixed KV residency profile");}
 nlohmann::json json()const{return {{"resident_tokens_per_layer",residentTokens},{"resident_blocks_per_layer",blocks()},{"bias_std",bias}};}
 static FixedKVProfile fromJSON(const nlohmann::json&v){FixedKVProfile p(v.at("resident_tokens_per_layer").get<int>(),v.at("bias_std").get<double>());p.validate();return p;}
};
