#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

GGML_BACKEND_API struct ggml_tensor * ggml_backend_hexagon_millie_hc_mix(
    struct ggml_context *ctx, struct ggml_tensor *mix, struct ggml_tensor *normalized);

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_hexagon_init(void);

GGML_BACKEND_API bool ggml_backend_is_hexagon(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_hexagon_reg(void);

GGML_BACKEND_API struct ggml_tensor * ggml_backend_hexagon_millie_q4_weight(struct ggml_context *ctx, int64_t cols, int64_t rows);

#ifdef  __cplusplus
}
#endif
