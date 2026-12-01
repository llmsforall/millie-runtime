#include "Graph.hpp"
#include "PackedReference.hpp"
#include "../apple/ios/engine/YarnFrequencies.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char** argv) try {
    if(argc!=3) throw std::invalid_argument("DEVICE SHADERS");
    Graph g(std::stoul(argv[1])); g.scratch_mib=8;
    const std::string shaders=argv[2];
    const auto input=g.floats(256), output=g.floats(256);
    std::array<float,256> x, result, control;
    for(unsigned i=0;i<x.size();++i) x[i]=bf_round(std::sin(i*.131f)*.9f);
    g.upload(input,x.data(),sizeof(x));
    g.kernel("native",shaders+"/ops.spv");
    size_t coordinates=0;
    for(uint32_t factor:{1u,2u,4u}){
        g.kernel("rope",shaders+"/ops.spv",{factor});
        g.kernel("batch",shaders+"/batch_ops.spv",{factor});
        const float scale=float(1.+.1*std::log(double(factor)));
        for(uint32_t pos:{0u,127u,2048u,65535u,262143u,524287u,999999u}) {
            auto evaluate=[&](const char* kernel,std::array<float,256>& values){
                g.begin();g.dispatch(kernel,{input,input,input,output},{14,256,256,0,0,0,pos,0},2);g.finish();
                g.download(output,values.data(),sizeof(values));g.release_temporaries();
            };
            evaluate("rope",result);
            evaluate("batch",control);
            if(result!=control)throw std::runtime_error("Scalar and batch rotary differ");
            if(factor==1){
                evaluate("native",control);
                if(result!=control)throw std::runtime_error("Native rotary regression");
            }else for(unsigned i=0;i<256;i++){
                const unsigned j=i%32;
                const float f=factor==2?YarnFreq2[j]:YarnFreq4[j], angle=float(pos)*f;
                const float c=bf_round(std::cos(angle)*scale), s=bf_round(std::sin(angle)*scale);
                const float expected=i>=64?x[i]:i<32?bf_round(bf_round(x[j]*c)-bf_round(x[j+32]*s)):bf_round(bf_round(x[j+32]*c)+bf_round(x[j]*s));
                if(std::abs(result[i]-expected)>0.008f){
                    std::cerr<<factor<<" "<<pos<<" "<<i<<" expected "<<expected<<" got "<<result[i]<<"\n";
                    throw std::runtime_error("Rotary coordinate differs from the Apple basis");
                }
            }
            coordinates+=256;
        }
    }
    std::cout<<coordinates<<" Vulkan rotary coordinates checked for native, factor two and factor four\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
