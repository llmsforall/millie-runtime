#pragma once
#include "MTPSequence.hpp"

namespace millie_vk {
// A draft consumes the preceding target hidden state for each input after BOS.
// Carry one hidden row across chunk boundaries and leave the final row for decode.
inline std::vector<float> prefill_chunk(Batch& batch, MTP* draft,
                                        const std::vector<uint32_t>& tokens, uint32_t position,
                                        bool final, std::vector<float>& last_hidden,
                                        double& draft_seconds) {
    std::vector<float> hidden;
    auto logits = batch.run(tokens, final, draft ? &hidden : nullptr);
    if (draft) {
        auto start = std::chrono::steady_clock::now();
        constexpr size_t width = 10240;
        if (hidden.size() != tokens.size() * width)
            throw std::runtime_error("Invalid target hidden states for MTP prefill");
        std::vector<uint32_t> inputs(tokens.begin() + (position == 0), tokens.end());
        last_hidden.insert(last_hidden.end(), hidden.begin(), hidden.end() - width);
        if (!inputs.empty()) draft->prefill(inputs, last_hidden, position ? position - 1 : 0, &batch);
        last_hidden.assign(hidden.end() - width, hidden.end());
        draft_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    return logits;
}
}
