#pragma once
#include <nlohmann/json.hpp>
#include <cmath>
#include <stdexcept>
struct FixedKVProfile {
 int residentTokens=4096;
 double bias=2;
 int blocks()const{return residentTokens/4;}
 void validate()const{if(residentTokens<2048||residentTokens>262144||residentTokens%4||!std::isfinite(bias)||bias<0||bias>8)throw std::runtime_error("Invalid fixed KV residency profile");}
 nlohmann::json json()const{return {{"resident_tokens_per_layer",residentTokens},{"resident_blocks_per_layer",blocks()},{"bias_std",bias}};}
 static FixedKVProfile fromJSON(const nlohmann::json&v){FixedKVProfile p;p.residentTokens=v.at("resident_tokens_per_layer");p.bias=v.at("bias_std");p.validate();return p;}
};
