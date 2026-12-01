#pragma once
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/ustring.h>
#include <nlohmann/json.hpp>
#include <climits>
#include <fstream>
#include <memory>
#include <unordered_map>
#include <vector>
// Same byte merges, special tokens, NFC normalization and ICU regex as the Mac
// tokenizer. Matchers are per-call because tokenization endpoints are concurrent.
class DemoTokenizer {
    struct Merge {int rank,id;};
    std::unordered_map<uint64_t,Merge> merges;
    std::vector<int> bytes;
    std::vector<std::pair<std::string,int>> specials;
    std::unique_ptr<icu::RegexPattern> pattern;
    static uint64_t key(int a,int b){return(uint64_t(a)<<32)|uint32_t(b);}
    static void check(UErrorCode status){if(U_FAILURE(status))throw std::runtime_error(std::string("Tokenizer: ")+u_errorName(status));}
    void ordinary(const std::string& input,std::vector<int>& out)const{
        UErrorCode status=U_ZERO_ERROR;int32_t length=0;
        u_strFromUTF8(nullptr,0,&length,input.data(),input.size(),&status);
        if(status!=U_BUFFER_OVERFLOW_ERROR)check(status);
        status=U_ZERO_ERROR;std::vector<UChar> utf16(length+1);
        u_strFromUTF8(utf16.data(),utf16.size(),&length,input.data(),input.size(),&status);check(status);
        icu::UnicodeString text;icu::Normalizer2::getNFCInstance(status)->normalize(icu::UnicodeString(utf16.data(),length),text,status);check(status);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(text,status));check(status);
        auto piece=[&](int32_t start,int32_t end){
            if(start==end)return;std::string raw;text.tempSubStringBetween(start,end).toUTF8String(raw);
            std::vector<int> ids;for(unsigned char c:raw)ids.push_back(bytes.at(c));
            while(ids.size()>1){int rank=INT_MAX,id=0;size_t at=0;
                for(size_t i=0;i+1<ids.size();i++){auto it=merges.find(key(ids[i],ids[i+1]));if(it!=merges.end()&&it->second.rank<rank){rank=it->second.rank;id=it->second.id;at=i;}}
                if(rank==INT_MAX)break;ids[at]=id;ids.erase(ids.begin()+at+1);
            }out.insert(out.end(),ids.begin(),ids.end());
        };
        int32_t end=0;while(matcher->find(status)){int32_t start=matcher->start(status),next=matcher->end(status);check(status);piece(end,start);piece(start,next);end=next;}
        check(status);piece(end,text.length());
    }
public:
    explicit DemoTokenizer(const std::string& path){
        std::ifstream f(path);auto j=nlohmann::json::parse(f);bytes=j.at("bytes").get<std::vector<int>>();
        if(bytes.size()!=256)throw std::runtime_error("Invalid tokenizer byte table");
        int rank=0;for(auto&m:j.at("merges"))merges.emplace(key(m[0],m[1]),Merge{rank++,m[2]});
        for(auto&[s,id]:j.at("specials").items()){if(s.empty())throw std::runtime_error("Empty special token");specials.emplace_back(s,id.get<int>());}
        UErrorCode status=U_ZERO_ERROR;pattern.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(j.at("pattern").get<std::string>()),0,status));check(status);
    }
    std::vector<int> encode(const std::string& text)const{
        std::vector<int> out;size_t pos=0;
        while(pos<text.size()){
            size_t found=std::string::npos;const std::pair<std::string,int>*selected=nullptr;
            for(auto&s:specials){size_t at=text.find(s.first,pos);if(at<found||(at==found&&selected&&s.first.size()>selected->first.size())){found=at;selected=&s;}}
            size_t end=selected?found:text.size();if(end>pos)ordinary(text.substr(pos,end-pos),out);
            if(!selected)break;out.push_back(selected->second);pos=found+selected->first.size();
        }return out;
    }
};
