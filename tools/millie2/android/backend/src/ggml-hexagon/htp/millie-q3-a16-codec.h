#ifndef MILLIE_Q3_A16_CODEC_H
#define MILLIE_Q3_A16_CODEC_H
#include <math.h>
#include <stdint.h>
#include <string.h>

// Caller must reject nonfinite inputs before this finite-only codec.
static inline float millie_q3_a16_quantize_group(const float * src, int8_t * low, int8_t * high) {
    float peak = 0;
    for (unsigned i = 0; i < 32; i++) {
        float value = fabsf(src[i]);
        if (value > peak) peak = value;
    }
    if (peak == 0) {
        memset(low, 0, 32);
        memset(high, 0, 32);
        return 0;
    }
    int exponent = ilogbf(peak) - 14;
    if (exponent < -149) exponent = -149;
    float scale = ldexpf(1.f, exponent);
    if (peak > 32512.f * scale) {
        exponent++;
        scale = ldexpf(1.f, exponent);
    }
    float inverse = exponent >= -126 ? ldexpf(1.f, -exponent) : 0;
    for (unsigned i = 0; i < 32; i++) {
        float normalized = inverse ? src[i] * inverse : ldexpf(src[i], -exponent);
        int32_t value = (int32_t) copysignf(floorf(fabsf(normalized) + .5f), normalized);
        if (value < -32512) value = -32512;
        if (value > 32512) value = 32512;
        int32_t lo = (uint32_t) value & 255u;
        if (lo >= 128) lo -= 256;
        low[i] = (int8_t) lo;
        high[i] = (int8_t) ((value - lo) / 256);
    }
    return scale;
}
#endif
