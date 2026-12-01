#pragma once
#include "PromptPrefill.hpp"
#include "PromptCheckpoint.hpp"
#include "../ReleaseSampler.hpp"

namespace millie_vk {
class ChatGeneration {
    Model model;
    MTP draft;
    PromptCheckpoint checkpoint;
    J policy;
    uint32_t batch_size;
    uint32_t drafts;
    uint32_t resident_blocks;
    float bias_std;

public:
    ChatGeneration(uint32_t device, const std::string& weights, const std::string& assets,
                   const std::string& shaders, uint32_t context, uint32_t batch,
                   uint32_t draft_count, const J& release_policy, uint32_t resident_tokens, float bias)
        : model(device, weights, assets, shaders, context),
          draft(model, assets + "/mtp", shaders, draft_count + 1, false),
          checkpoint(model), policy(release_policy), batch_size(batch), drafts(draft_count),
          resident_blocks(resident_tokens / 4), bias_std(bias) {
        model.configure_rba(resident_blocks, bias_std, true, 0);
        model.configure_rba(0, 0, false, 0);
        model.use_release_logits(true);
    }

    J configuration() const {
        J result = model.placement_configuration();
        result["attention"] = resident_blocks ? "streamed" : "native";
        result["mtp_draft_tokens"] = drafts;
        if (resident_blocks) {
            result["resident_tokens"] = resident_blocks * 4;
            result["bias_std"] = bias_std;
            result["allocated_resident_blocks_per_layer"] = model.rba_allocated;
        }
        return result;
    }

    struct Result {
        size_t generated;
        size_t cached;
    };

    Result generate(const std::vector<int>& tokens, size_t limit, uint32_t seed,
                    const std::function<void()>& check_connection,
                    const std::function<void(uint32_t)>& emit) {
        std::vector<float> logits, last_hidden;
        // Leave the last prefill batch intact so the logits match a fresh request.
        const size_t capture = (tokens.size() - 1) / batch_size * batch_size;
        // The checkpoint stores the full prompt. Start a new residency policy on each decode.
        model.configure_rba(0, 0, false, 0);
        if (capture) checkpoint.prepare();
        const auto cached = checkpoint.resume(tokens, last_hidden);
        if (!cached) model.reset();
        model.storage_case(false);
        double head_seconds = 0;
        {
            Batch batch(model, std::min<size_t>(batch_size, tokens.size()));
            for (size_t start = cached; start < tokens.size(); start += batch_size) {
                check_connection();
                size_t end = std::min(tokens.size(), start + batch_size);
                std::vector<uint32_t> chunk(tokens.begin() + start, tokens.begin() + end);
                logits = prefill_chunk(batch, &draft, chunk, start, end == tokens.size(),
                                       last_hidden, head_seconds);
                if (end == capture) checkpoint.save(tokens, end, last_hidden);
            }
        }
        size_t count = 0;
        try {
            model.configure_rba(resident_blocks, bias_std, true, tokens.size());
            model.start_decode_pool(drafts);
            MTPSequence sequence(model, draft, drafts, 1.f, check_connection);
            sequence.reset(last_hidden);
            ReleaseSamplerCore<J> sampler(policy, seed);
            for (; count < limit; ++count) {
                check_connection();
                uint32_t token = sampler.draw(logits.data(), logits.size());
                if (token == 248044 || token == 248046) break;
                if (token >= 248077) throw std::runtime_error("Generated token outside tokenizer vocabulary");
                emit(token);
                logits = sequence.step(token);
            }
            sequence.flush();
        } catch (...) {
            model.discard_decode_pool();
            throw;
        }
        model.finish_decode_pool();
        if (resident_blocks) {
            std::cerr << "attention-streaming " << J{{"queries",model.rba_queries},
                {"cold_block_loads",model.rba_loads},{"direct_rows",model.rba_direct_tokens},
                {"resident_rows",model.rba_resident_tokens},{"cached_prompt_tokens",cached},
                {"prompt_tokens",tokens.size()},{"decode_tokens",count}}.dump() << '\n';
        }
        return {count, cached};
    }
};
}
