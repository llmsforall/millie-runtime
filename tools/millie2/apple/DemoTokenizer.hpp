#pragma once
#import <Foundation/Foundation.h>
#include <nlohmann/json.hpp>
#include <fstream>
#include <unordered_map>
#include <vector>
#include <string>
class DemoTokenizer {
 struct Merge{int rank,id;};
 std::unordered_map<uint64_t,Merge> merges;
 std::vector<int> bytes;
 std::vector<std::pair<std::string,int>> specials;
 NSRegularExpression* regex;
 static uint64_t key(int a,int b){return (uint64_t(a)<<32)|uint32_t(b);}
 void ordinary(NSString*text,std::vector<int>&out){
  text=[text precomposedStringWithCanonicalMapping];
  auto piece=[&](NSRange range){if(!range.length)return;NSData*d=[[text substringWithRange:range] dataUsingEncoding:NSUTF8StringEncoding];auto p=(const unsigned char*)d.bytes;std::vector<int>ids;for(NSUInteger i=0;i<d.length;i++)ids.push_back(bytes[p[i]]);
   while(ids.size()>1){int rank=INT_MAX,id=0;size_t at=0;for(size_t i=0;i+1<ids.size();i++){auto it=merges.find(key(ids[i],ids[i+1]));if(it!=merges.end()&&it->second.rank<rank){rank=it->second.rank;id=it->second.id;at=i;}}if(rank==INT_MAX)break;ids[at]=id;ids.erase(ids.begin()+at+1);}out.insert(out.end(),ids.begin(),ids.end());};
  NSUInteger end=0;for(NSTextCheckingResult*m in [regex matchesInString:text options:0 range:NSMakeRange(0,text.length)]){if(m.range.location>end)piece(NSMakeRange(end,m.range.location-end));piece(m.range);end=NSMaxRange(m.range);}if(end<text.length)piece(NSMakeRange(end,text.length-end));
 }
 public:
 explicit DemoTokenizer(const std::string&path){std::ifstream f(path);auto j=nlohmann::json::parse(f);bytes=j["bytes"].get<std::vector<int>>();int rank=0;for(auto&m:j["merges"])merges.emplace(key(m[0],m[1]),Merge{rank++,m[2]});for(auto&[s,id]:j["specials"].items())specials.emplace_back(s,id.get<int>());NSError*e=nil;std::string pattern=j["pattern"];regex=[NSRegularExpression regularExpressionWithPattern:[NSString stringWithUTF8String:pattern.c_str()] options:0 error:&e];if(!regex)throw std::runtime_error(e.localizedDescription.UTF8String);}
 std::vector<int> encode(const std::string&text){std::vector<int>out;size_t pos=0;while(pos<text.size()){size_t found=std::string::npos;const std::pair<std::string,int>*selected=nullptr;for(auto&s:specials){size_t at=text.find(s.first,pos);if(at<found||(at==found&&selected&&s.first.size()>selected->first.size())){found=at;selected=&s;}}size_t end=selected?found:text.size();if(end>pos){NSString*s=[[NSString alloc]initWithBytes:text.data()+pos length:end-pos encoding:NSUTF8StringEncoding];if(!s)throw std::runtime_error("Invalid UTF-8 prompt");ordinary(s,out);}if(!selected)break;out.push_back(selected->second);pos=found+selected->first.size();}return out;}
 std::vector<int> prompt(const std::string&text,bool thinking){NSString*raw=[NSString stringWithUTF8String:text.c_str()];std::string trimmed=[[raw stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet] UTF8String];return encode(std::string(thinking?"<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>\n":"")+"<|im_start|>user\n"+trimmed+"<|im_end|>\n<|im_start|>assistant\n"+(thinking?"<think>\n":"<think>\n\n</think>\n\n"));}
};
