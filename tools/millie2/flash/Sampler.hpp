#pragma once
#include "llama.h"

namespace millie2::flash {
// The sampling a request may change. The defaults are the fixed sampler Flash
// used before requests could set these fields.
struct Sampling {
    float temperature=1.0f,topP=0.95f,minP=0.0f,presencePenalty=0.0f;
    int topK=20;
    uint32_t seed=LLAMA_DEFAULT_SEED;
};
// The order follows llama.cpp's default chain: penalties, top-k, top-p, min-p, temperature.
inline void addSampling(llama_sampler *chain,const llama_vocab *vocab,const Sampling &s) {
    // 64 is llama.cpp's default window (repeat_last_n) for the penalties.
    if(s.presencePenalty!=0)
        llama_sampler_chain_add(chain,llama_sampler_init_penalties(llama_vocab_n_tokens(vocab),64,1.0f,0.0f,s.presencePenalty));
    llama_sampler_chain_add(chain,llama_sampler_init_top_k(s.topK));
    llama_sampler_chain_add(chain,llama_sampler_init_top_p(s.topP,1));
    llama_sampler_chain_add(chain,llama_sampler_init_min_p(s.minP,1));
    llama_sampler_chain_add(chain,llama_sampler_init_temp(s.temperature));
    llama_sampler_chain_add(chain,llama_sampler_init_dist(s.seed));
}
}
