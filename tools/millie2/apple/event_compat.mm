#include <mlx/event.h>
#import <Metal/Metal.h>
#include <chrono>
#include <thread>
// Host event wait for the installed Mac MLX dylib. Its Event owns a retained
// MTLSharedEvent via shared_ptr<void>; no device-stream synchronization changes.
namespace mlx::core {void Event::wait(){
 if(!valid())return;
 id<MTLSharedEvent> event=(__bridge id<MTLSharedEvent>)event_.get();
 while(event.signaledValue<value_)std::this_thread::sleep_for(std::chrono::microseconds(10));
}}
