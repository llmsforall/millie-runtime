#include "models.h"

#include "llama-impl.h"

#include <algorithm>

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    load_tensors_dflash2_conv();

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    const int64_t n_taps = std::min(kernel_size, block_size);
    if (!getenv("PHONE_DISABLE_FUSED_DFLASH_CONV") &&
        hidden->type == GGML_TYPE_F32 && dynamic->type == GGML_TYPE_F32 && base->type == GGML_TYPE_F32 &&
        hidden->nb[0] == sizeof(float) && hidden->nb[1] % sizeof(float) == 0 &&
        hidden->ne[2] == 1 && hidden->ne[3] == 1 &&
        dynamic->nb[0] == sizeof(float) && dynamic->nb[1] % sizeof(float) == 0 &&
        dynamic->ne[1] == n_tokens && dynamic->ne[2] == 1 && dynamic->ne[3] == 1 &&
        ggml_is_contiguous(base) && base->ne[0] == hidden_size &&
        base->ne[1] == kernel_size && base->ne[2] == 2 && n_taps > 0) {
        auto cpu = [](ggml_tensor * dst, int ith, int nth, void *) {
            const auto * h = dst->src[0], * d = dst->src[1], * b = dst->src[2];
            const int64_t hidden_size = dst->ne[0], n_tokens = dst->ne[1];
            const int64_t block_size  = dst->op_params[8];
            const int64_t kernel_size = dst->op_params[9];
            const int64_t group_size  = dst->op_params[10];
            const int64_t side        = dst->op_params[11];
            const int64_t n_taps      = dst->op_params[12];
            const int64_t n_groups    = hidden_size / group_size;
            const size_t  h_stride    = h->nb[1] / sizeof(float);
            const size_t  d_stride    = d->nb[1] / sizeof(float);
            const auto * hp = static_cast<const float *>(h->data);
            const auto * dp = static_cast<const float *>(d->data);
            const auto * bp = static_cast<const float *>(b->data);
            auto * out = static_cast<float *>(dst->data);
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int64_t pos = t % block_size;
                for (int64_t c = ith; c < hidden_size; c += nth) {
                    const int64_t g = c / group_size;
                    float acc = 0.0f;
                    for (int64_t tap = 0; tap < n_taps; ++tap) {
                        const float w = dp[t * d_stride + (side * kernel_size + tap) * n_groups + g] +
                                        bp[(side * kernel_size + tap) * hidden_size + c];
                        const float v = (pos >= tap) ? hp[(t - tap) * h_stride + c] : 0.0f;
                        const float term = w * v;
                        acc = (tap == 0) ? term : (acc + term);
                    }
                    out[t * hidden_size + c] = acc;
                }
            }
        };
        ggml_tensor * args[] = { hidden, dynamic, base };
        ggml_tensor * fused = ggml_custom_4d(ctx0, GGML_TYPE_F32, hidden_size, n_tokens, 1, 1, args, 3, cpu, GGML_N_TASKS_MAX, nullptr);
        fused->op_params[8]  = int32_t(block_size);
        fused->op_params[9]  = int32_t(kernel_size);
        fused->op_params[10] = int32_t(group_size);
        fused->op_params[11] = int32_t(side);
        fused->op_params[12] = int32_t(n_taps);
        fused->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0x44464356;
        return fused;
    }
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, kernel_size, n_tokens,
            coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_cont(ctx0, coeffs_side);
    coeff_all = ggml_reshape_4d(ctx0, coeff_all, 1, n_groups, kernel_size, n_tokens);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        ggml_tensor * weight = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_view_4d(ctx0, weight_all, group_size, n_groups, 1, n_tokens,
                        weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], tap * weight_all->nb[2])),
                hidden_size, n_tokens);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    const int64_t projection_rows = res->t_logits->ne[1];
    const bool omit_anchor = n_blocks == 1 && projection_rows + 1 == n_tokens;
    GGML_ASSERT(projection_rows == n_tokens || omit_anchor);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    ggml_tensor * candidates  = ggml_top_k(ctx0, res->t_logits, top_k);
    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);

    if (!getenv("PHONE_DISABLE_FUSED_DFLASH_SELECTOR") &&
        n_blocks == 1 && top_k == 16 && rank == 256 &&
        block_size >= 1 && block_size <= tokens_per_block && n_embd >= row_used &&
        res->t_logits->type == GGML_TYPE_F32 && res->t_logits->nb[0] == sizeof(float) &&
        res->t_logits->nb[1] % sizeof(float) == 0 &&
        candidates->type == GGML_TYPE_I32 && ggml_is_contiguous(candidates) &&
        tokens->type == GGML_TYPE_I32 && tokens->nb[0] == sizeof(int32_t) &&
        gate->type == GGML_TYPE_F32 && gate->nb[0] == sizeof(float) && gate->nb[1] % sizeof(float) == 0 &&
        model.dflash_selector_next->type == GGML_TYPE_Q8_0 && model.dflash_selector_next->ne[0] == 256 &&
        ggml_is_contiguous(model.dflash_selector_next) &&
        model.dflash_selector_prev->type == GGML_TYPE_Q8_0 && model.dflash_selector_prev->ne[0] == 256 &&
        ggml_is_contiguous(model.dflash_selector_prev)) {
        const float softcap = (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f)
            ? hparams.f_final_logit_softcapping : 0.0f;
        auto cpu = [](ggml_tensor * dst, int ith, int nth, void *) {
            const auto * logits = dst->src[0], * cand = dst->src[1], * tok = dst->src[2];
            const auto * gate_t = dst->src[3], * snext = dst->src[4], * sprev = dst->src[5];
            const int64_t n_embd = dst->ne[0], block_sz = dst->ne[1];
            const int32_t omit = dst->op_params[8];
            float cap = 0.0f;
            memcpy(&cap, &dst->op_params[9], sizeof(float));
            const size_t l_stride = logits->nb[1] / sizeof(float);
            const size_t g_stride = gate_t->nb[1] / sizeof(float);
            const auto * lp = static_cast<const float *>(logits->data);
            const auto * cp = static_cast<const int32_t *>(cand->data);
            const auto * tp = static_cast<const int32_t *>(tok->data);
            const auto * gp = static_cast<const float *>(gate_t->data);
            const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
            auto * out = static_cast<float *>(dst->data);
            for (int64_t p = ith; p < block_sz; p += nth) {
                float * row = out + p * n_embd;
                std::fill(row, row + n_embd, 0.0f);
                if (p == 0) continue;
                const int64_t rcur = p - omit;
                const int64_t npred = (p == 1) ? 1 : 16;
                float cond[16][256];
                for (int64_t j = 0; j < npred; ++j) {
                    const int32_t pid = (p == 1) ? tp[0] : cp[(rcur - 1) * 16 + j];
                    traits->to_float(static_cast<const char *>(sprev->data) + size_t(pid) * sprev->nb[1], cond[j], 256);
                    for (int k = 0; k < 256; ++k) cond[j][k] *= gp[size_t(p) * g_stride + k];
                }
                for (int64_t i = 0; i < 16; ++i) {
                    const int32_t sid = cp[rcur * 16 + i];
                    row[i] = float(sid);
                    const float u = lp[size_t(rcur) * l_stride + size_t(sid)];
                    float sv[256];
                    traits->to_float(static_cast<const char *>(snext->data) + size_t(sid) * snext->nb[1], sv, 256);
                    for (int64_t j = 0; j < npred; ++j) {
                        float dot = 0.0f;
                        for (int k = 0; k < 256; ++k) dot += sv[k] * cond[j][k];
                        float sc = dot + u;
                        if (cap > 0.0f) sc = cap * std::tanh(sc / cap);
                        if (npred == 1) {
                            for (int64_t jj = 0; jj < 16; ++jj) row[16 + jj * 16 + i] = sc;
                        } else {
                            row[16 + j * 16 + i] = sc;
                        }
                    }
                }
            }
        };
        ggml_tensor * args[] = {
            res->t_logits, candidates, tokens, gate,
            model.dflash_selector_next, model.dflash_selector_prev
        };
        ggml_tensor * packed = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, block_size, 1, 1, args, 6, cpu, GGML_N_TASKS_MAX, nullptr);
        packed->op_params[8] = int32_t(omit_anchor ? 1 : 0);
        memcpy(&packed->op_params[9], &softcap, sizeof(float));
        packed->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0x4446534c;
        g.cb(packed, "dflash2_lattice", -1);
        res->t_h_nextn = packed;
        ggml_build_forward_expand(g.gf, packed);
        return;
    }

    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], projection_rows);
    ggml_tensor * unary       = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, projection_rows);
    if (omit_anchor) {
        // The anchor uses the caller's token. Keep its row for selector indexing.
        candidates = ggml_concat(ctx0,ggml_view_2d(ctx0,candidates,top_k,1,candidates->nb[1],0),candidates,1);
        unary = ggml_concat(ctx0,ggml_view_2d(ctx0,unary,top_k,1,unary->nb[1],0),unary,1);
    }

    // Everything below indexes [.., tokens_per_block, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, tokens_per_block, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, tokens_per_block, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * cur        = build_layers(inp_tokens);

    const bool lattice_only = getenv("PHONE_DFLASH_SKIP_ANCHOR") && ubatch.n_seqs_unq == 1 &&
        cur->ne[1] > 1 && ubatch.output &&
        std::none_of(ubatch.output, ubatch.output + ubatch.n_tokens, [](int8_t output) { return output != 0; });
    if (lattice_only) {
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], cur->ne[1] - 1, cur->nb[1], cur->nb[1]);
    }
    build_logits(cur);

    build_dflash2_selector(*this, model, inp_tokens);
    if (lattice_only) {
        res->t_logits = nullptr;
    }
}
