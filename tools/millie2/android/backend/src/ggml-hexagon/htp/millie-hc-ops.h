#ifndef MILLIE_HC_OPS_H
#define MILLIE_HC_OPS_H
#include <stdint.h>

#define HTP_MILLIE_Q3_NATIVE_MODE 193
#define HTP_MILLIE_Q3_NATIVE_A16_MODE 194
#define HTP_MILLIE_Q3_NATIVE_REUSE_MODE 195
#define HTP_MILLIE_Q3_NATIVE_CHAIN_MODE 196
#define HTP_MILLIE_Q3_NATIVE_PAIR_MODE 197
#define HTP_MILLIE_Q3_NATIVE_MAX_TOKENS 32
#define MILLIE_HC_ROW_BYTES (2U * 40960U + 10240U + 5120U)
struct htp_millie_hc_params {
    uint32_t n_threads;
    uint32_t rows;
    uint32_t vtcm_bytes;
    uint32_t reserved;
};
struct htp_ops_context;
int op_millie_hc_mix(struct htp_ops_context *octx);
#endif
