#pragma once
#include "engine/NativeModel.hpp"
namespace nm {
inline A exactHierarchicalTop(const A&scores,int tile){int n=scores.size();if(tile==0||n<=tile)return mx::sort(mx::astype(cut(mx::argsort(-scores),0,512),mx::int32));int groups=(n+tile-1)/tile;auto padded=n==groups*tile?scores:mx::concatenate({scores,mx::full({groups*tile-n},-INFINITY,mx::float32)});auto rows=mx::reshape(padded,{groups,tile});auto local=mx::astype(cut(mx::argsort(-rows,1),0,512,1),mx::int32);auto ids=mx::reshape(local+mx::reshape(mx::arange(groups,mx::int32)*A(tile,mx::int32),{groups,1}),{-1});auto vals=mx::take(padded,ids);auto chosen=mx::astype(cut(mx::argsort(-vals),0,512),mx::int32);return mx::sort(mx::take(ids,chosen));}
}
