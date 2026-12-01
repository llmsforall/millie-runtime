#pragma once
#include "Model.hpp"

namespace millie_vk {
// Append-only K/V and completed index keys are already in place. Save the
// recurrent and tail tensors that subsequent tokens overwrite, including the
// draft head's partial four-token block. One checkpoint belongs to one server.
class PromptCheckpoint {
    Model& model;
    Buffer backup{};
    std::vector<std::pair<Buffer,size_t>> regions;
    std::vector<int> prefix;
    std::vector<ExpertCache> experts;
    std::vector<uint32_t> history;
    std::vector<float> previous_hidden;
    bool attempted = false;
    void transfer(bool save) {
        model.g.submit([&](VkCommandBuffer command) {
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            for (const auto& [live,offset] : regions) {
                const auto from = save ? live : backup;
                const auto to = save ? backup : live;
                const VkBufferCopy range{save ? live.offset : offset, save ? offset : live.offset, live.size};
                vkCmdCopyBuffer(command,from.buffer,to.buffer,1,&range);
            }
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
        });
    }
public:
    explicit PromptCheckpoint(Model& engine) : model(engine) {}
    void prepare() {
        if (attempted) return;
        attempted = true;
        if (!OffloadSettings::number("MILLIE_VULKAN_PROMPT_CACHE",1)) return;
        size_t bytes = 0;
        for (const auto& layer : model.state) {
            for (const auto& [name,buffer] : layer) {
                if (name == "k" || name == "v" || name == "index_keys") continue;
                regions.emplace_back(buffer,bytes);
                bytes += buffer.size;
            }
        }
        if (bytes)
            backup = model.g.allocate(bytes,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0,true,true);
    }
    size_t resume(const std::vector<int>& tokens,std::vector<float>& hidden) {
        if (prefix.empty() || tokens.size()<=prefix.size() ||
            !std::equal(prefix.begin(),prefix.end(),tokens.begin())) {
            prefix.clear();
            return 0;
        }
        transfer(false);
        model.position=uint32_t(prefix.size());
        model.history=history;
        if (model.host_routing())
            for (uint32_t i=0;i<model.layers;i++) model.restore_expert_cache(i,experts.at(i));
        hidden=previous_hidden;
        return prefix.size();
    }
    void save(const std::vector<int>& tokens,size_t length,const std::vector<float>& hidden) {
        if (!backup.buffer || length==prefix.size()) return;
        prefix.clear();
        transfer(true);
        if (model.host_routing()) experts=model.expert_caches;
        history=model.history;
        previous_hidden=hidden;
        prefix.assign(tokens.begin(),tokens.begin()+length);
    }
};
}
