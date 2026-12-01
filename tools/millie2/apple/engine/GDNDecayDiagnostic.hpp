// Private opt-in numerical diagnostic. Apple exp2 is not NVIDIA ex2.approx.
#pragma once
namespace nm {
inline A diagnosticTableDecay(const A&a,const A&metadata,const A&values,int layer){
 if(layer<0||layer>=48||layer%4==3||a.dtype()!=mx::bfloat16||a.size()!=48)throw std::runtime_error("Invalid compact GDN decay lookup");
 auto kernel=mx::fast::metal_kernel("diagnostic_compact_GDN_decay",{"a","metadata","values","layer"},{"decay"},R"TABLE(
 uint head=thread_position_in_grid.x;if(head>=48)return;
 uint bits=uint(as_type<ushort>(a[head])),sign=bits>>15;
 uint row=((uint(layer[0])*48+head)*2+sign)*6;
 if((bits&0x7fffu)>0x7f80u){decay[head]=as_type<float>(uint(metadata[row+5]));return;}
 uint lo=uint(metadata[row]),hi=uint(metadata[row+1]);
 decay[head]=bits<lo?as_type<float>(uint(metadata[row+3])):bits>=hi?as_type<float>(uint(metadata[row+4])):values[uint(metadata[row+2])+bits-lo];
 )TABLE","");
 auto result=kernel({a,metadata,values,A({layer-layer/4},mx::int32)},{{48}},{mx::float32},{64,1,1},{64,1,1},{},std::nullopt,false,mx::Device::gpu)[0];
 return mx::reshape(result,{1,1,48});
}
inline A diagnosticSourceDecay(const A&a,const A&al,const A&dt){
 const std::string header=R"COEFF(
inline float native_source_log(float x){
 bool small=x<as_type<float>(0x00800000u);float a=small?x*as_type<float>(0x4b000000u):x;
 uint eb=(as_type<uint>(a)-1059760811u)&0xff800000u;
 float m=as_type<float>(as_type<uint>(a)-eb);
 float ef=fma(float(as_type<int>(eb)),as_type<float>(0x34000000u),small?-23.f:0.f),t=m-1.f;
 float p=fma(as_type<float>(0xbe055027u),t,as_type<float>(0x3e1039f6u));
 p=fma(p,t,as_type<float>(0xbdf8cdccu));p=fma(p,t,as_type<float>(0x3e0f2955u));
 p=fma(p,t,as_type<float>(0xbe2ad8b9u));p=fma(p,t,as_type<float>(0x3e4ced0bu));
 p=fma(p,t,as_type<float>(0xbe7fff22u));p=fma(p,t,as_type<float>(0x3eaaaa78u));p=fma(p,t,-.5f);
 float mul=t*p;float body=fma(mul,t,t);return fma(ef,as_type<float>(0x3f317218u),body);
}
)COEFF";
 auto kernel=mx::fast::metal_kernel("diagnostic_network_source_decay",{"a","al","dt"},{"decay"},R"COEFF(
 uint i=thread_position_in_grid.x;if(i>=48)return;
 float scale=as_type<float>(0x3fb8aa3bu),x=float(a[i])+float(dt[i]);
 float soft=x<=20.f?native_source_log(1.f+metal::exp2(x*scale)):x;
 float logg=(-metal::exp2(float(al[i])*scale))*soft;
 decay[i]=metal::exp2(logg*scale);
 )COEFF",header);
 return mx::reshape(kernel({a,al,dt},{{48}},{mx::float32},{64,1,1},{64,1,1},{},std::nullopt,false,mx::Device::gpu)[0],{1,1,48});
}
}
