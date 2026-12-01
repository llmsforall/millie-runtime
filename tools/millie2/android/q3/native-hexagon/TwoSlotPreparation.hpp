#pragma once
#include <condition_variable>
#include <exception>
#include <future>
#include <mutex>
#include <cstddef>
namespace millie_htp {
// Read ahead into two alternating slots. A slot stays owned by the consumer
// until its callback returns. Both callbacks are joined on every exit path.
template<class Read,class Consume>
void two_slot_preparation(size_t count,Read read,Consume consume){
 std::mutex mutex;std::condition_variable changed;bool ready[2]={false,false},cancel=false;
 std::exception_ptr read_error;
 auto producer=std::async(std::launch::async,[&]{
  try{for(size_t i=0;i<count;i++){
   const unsigned slot=i%2;
   {std::unique_lock<std::mutex>lock(mutex);changed.wait(lock,[&]{return cancel||!ready[slot];});if(cancel)return;}
   read(i,slot);
   {std::lock_guard<std::mutex>lock(mutex);ready[slot]=true;}
   changed.notify_all();
  }}catch(...){
   {std::lock_guard<std::mutex>lock(mutex);read_error=std::current_exception();}
   changed.notify_all();
  }
 });
 try{for(size_t i=0;i<count;i++){
  const unsigned slot=i%2;
  {std::unique_lock<std::mutex>lock(mutex);changed.wait(lock,[&]{return read_error||ready[slot];});if(read_error)std::rethrow_exception(read_error);}
  consume(i,slot);
  {std::lock_guard<std::mutex>lock(mutex);ready[slot]=false;}
  changed.notify_all();
 }}catch(...){
  {std::lock_guard<std::mutex>lock(mutex);cancel=true;}
  changed.notify_all();producer.get();throw;
 }
 producer.get();
}
}
