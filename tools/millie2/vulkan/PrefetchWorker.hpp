#pragma once
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
namespace millie_vk {
// One persistent coordinator keeps admission readback and transfer preparation
// off the compute-submission thread. Tasks drain before owned GPU buffers die.
class PrefetchWorker {
 std::mutex mutex;std::condition_variable changed;bool stopping=false;
 std::deque<std::packaged_task<void()>> tasks;std::thread thread;
public:
 PrefetchWorker():thread([this]{for(;;){std::packaged_task<void()> task;{std::unique_lock<std::mutex>lock(mutex);changed.wait(lock,[&]{return stopping||!tasks.empty();});if(tasks.empty())return;task=std::move(tasks.front());tasks.pop_front();}task();}}){}
 ~PrefetchWorker(){{std::lock_guard<std::mutex>lock(mutex);stopping=true;}changed.notify_one();thread.join();}
 template<class F>std::future<void> submit(F&&function){std::packaged_task<void()>task(std::forward<F>(function));auto result=task.get_future();{std::lock_guard<std::mutex>lock(mutex);tasks.push_back(std::move(task));}changed.notify_one();return result;}
};
}
