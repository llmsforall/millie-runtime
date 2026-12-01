#include "DiskWeights.hpp"
#include "HostRows.hpp"
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("TEMP_DIRECTORY");
 std::string pattern=std::string(argv[1])+"/millie-disk-test-XXXXXX";std::vector<char>path(pattern.begin(),pattern.end());path.push_back(0);int fd=mkstemp(path.data());if(fd<0)throw std::runtime_error("Cannot create storage fixture");
 struct Cleanup{int fd;char*path;~Cleanup(){close(fd);unlink(path);}}cleanup{fd,path.data()};
 std::vector<uint8_t>expected(2*1024*1024+31);for(size_t i=0;i<expected.size();i++)expected[i]=uint8_t((i*37+i/997)%251);size_t done=0;while(done<expected.size()){auto n=write(fd,expected.data()+done,expected.size()-done);if(n<=0)throw std::runtime_error("Fixture write failed");done+=n;}if(fsync(fd))throw std::runtime_error("Fixture sync failed");
 DiskWeights disk(path.data(),512*1024);std::vector<uint8_t>out(expected.size());
 disk.read_many({{0,out.data(),out.size()}});if(out!=expected)throw std::runtime_error("Eviction or final partial-page read differs");if(disk.stats().peak>512*1024)throw std::runtime_error("Cache exceeded limit");
 disk.clear();disk.reset_stats();std::vector<uint8_t>a(9000),b(12000);disk.read_many({{262140,a.data(),a.size()},{263000,b.data(),b.size()}});if(memcmp(a.data(),expected.data()+262140,a.size())||memcmp(b.data(),expected.data()+263000,b.size()))throw std::runtime_error("Overlapping unaligned ranges differ");auto reads=disk.stats().read_bytes;disk.read_many({{262140,a.data(),a.size()}});if(disk.stats().read_bytes!=reads)throw std::runtime_error("Cache hit reread disk");
 HostRows ram,storage;ram.tables.emplace("x",HostRows::Table{expected,4096,160,512,258,0});storage.tables.emplace("x",HostRows::Table{{},4096,160,512,258,0,0,expected.size()});storage.disk=&disk;std::vector<HostRows::Request>requests{{"x",0,0},{"x",1023,160},{"x",1,320},{"x",1023,480}};auto rp=ram.gather(requests),dp=storage.gather(requests);if(rp.bytes!=dp.bytes||rp.entries!=dp.entries)throw std::runtime_error("Disk embedding packet differs");
 DiskWeights smaller(path.data(),512*1024,64*1024);std::fill(out.begin(),out.end(),0);smaller.read_many({{0,out.data(),out.size()}});if(out!=expected||smaller.stats().peak>512*1024)throw std::runtime_error("Small-block cache differs or exceeds budget");
 bool rejected=false;try{disk.read_many({{expected.size()-1,a.data(),2}});}catch(const std::runtime_error&){rejected=true;}if(!rejected)throw std::runtime_error("Out of range read accepted");
 disk.clear();if(ftruncate(fd,0))throw std::runtime_error("Truncate fixture failed");rejected=false;try{disk.read_many({{0,a.data(),a.size()}});}catch(const std::runtime_error&){rejected=true;}if(!rejected||disk.stats().resident)throw std::runtime_error("Short read accepted or cached");
 if(pwrite(fd,expected.data(),expected.size(),0)!=ssize_t(expected.size())||fsync(fd))throw std::runtime_error("Cannot restore fixture");disk.read_many({{0,a.data(),a.size()}});if(memcmp(a.data(),expected.data(),a.size()))throw std::runtime_error("Failed read poisoned cache reuse");
 std::cout<<"Direct reads, eviction, cache bounds, overlapping ranges, partial final page, embedding packets and truncation rejection passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
