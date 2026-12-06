// Compiled in the Flash graph translation unit, alongside its trained router.
extern "C" LLAMA_API void millie_flash_router_reset() {
    auto &layers=flash_preview::layers();
    static const auto initial=[] {
        std::array<std::array<int,256>,40> ages{};
        const auto &trained=flash_preview::layers();
        for(size_t i=0;i<ages.size();++i)ages[i]=trained[i].age;
        return ages;
    }();
    for(size_t i=0;i<layers.size();++i){
        layers[i].age=initial[i];
        layers[i].position=0;
        layers[i].order_valid=false;
        layers[i].history_start=-1;
    }
}

extern "C" LLAMA_API bool millie_flash_router_state(int32_t *ages,size_t count,int position,bool restore) {
    auto &layers=flash_preview::layers();
    if(position<0 || count!=layers.size()*layers.front().age.size())return false;
    for(auto &layer:layers){
        if(restore){
            std::copy_n(ages,layer.age.size(),layer.age.begin());
            layer.position=position;
            layer.order_valid=false;
            layer.history_start=-1;
        }else{
            if(layer.position!=position)return false;
            std::copy(layer.age.begin(),layer.age.end(),ages);
        }
        ages+=layer.age.size();
    }
    return true;
}
