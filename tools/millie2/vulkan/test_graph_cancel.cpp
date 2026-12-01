#include "Graph.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");Graph g(0);g.scratch_mib=64;g.kernel("ops",std::string(argv[1])+"/ops.spv");auto input=g.floats(256);std::vector<float>data(256,7),got(256);g.upload(input,data.data(),1024);
 bool failed=false;g.begin_async();auto output=g.floats(256);g.dispatch("ops",{input,input,input,output},{15,256},2);g.flush_async();
 try{g.floats(64ull*1024*1024/4);}catch(const std::runtime_error&e){failed=std::string(e.what()).find("Graph scratch exhausted: need")!=std::string::npos;g.cancel_recording();}
 if(!failed)throw std::runtime_error("Expected scratch rejection");g.download(output,got.data(),1024);if(got!=data)throw std::runtime_error("Submitted work was not drained");g.release_temporaries();g.begin_async();output=g.floats(256);g.dispatch("ops",{input,input,input,output},{15,256},2);g.finish_readback(output,got.data(),1024);if(got!=data)throw std::runtime_error("Graph did not recover after cancellation");g.release_temporaries();std::cout<<"Scratch overflow preserves original error, drains submitted work and permits graph reset\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
