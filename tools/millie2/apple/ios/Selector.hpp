#pragma once
#include "engine/NativeModel.hpp"
namespace prefillopt {
using namespace nm;
inline A baseline(const A&s){return mx::sort(mx::astype(cut(mx::argsort(-s,-1),0,512,1),mx::int32),-1);}
inline A hierarchical(const A&s,int tile){
 int n=s.shape(0),width=s.shape(1);if(width<=tile)return baseline(s);
 int groups=(width+tile-1)/tile;
 auto pad=width==groups*tile?s:mx::concatenate({s,mx::full({n,groups*tile-width},-INFINITY,mx::float32)},1);
 auto rows=mx::reshape(pad,{n,groups,tile});
 auto local=mx::astype(cut(mx::argsort(-rows,-1),0,512,2),mx::int32);
 auto ids=mx::reshape(local+mx::reshape(mx::arange(groups,mx::int32)*A(tile,mx::int32),{1,groups,1}),{n,groups*512});
 auto vals=mx::take_along_axis(pad,ids,1);
 auto chosen=mx::astype(cut(mx::argsort(-vals,-1),0,512,1),mx::int32);
 return mx::sort(mx::take_along_axis(ids,chosen,1),-1);
}
}
