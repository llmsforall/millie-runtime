#pragma once
#include <arm_neon.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace millie_compact_down {
constexpr size_t tiles = 800;
constexpr size_t original_bytes = tiles * 576;
constexpr size_t matrix_bytes = tiles * 512;
constexpr size_t scale_bytes = (tiles / 2) * 64;
constexpr size_t payload_bytes = matrix_bytes + scale_bytes;

// The logical bank stride stays unchanged. Only payload_bytes are transferred
// to the DSP. This format is valid only for the explicitly marked compact path.
inline void prepare_inplace(uint8_t* bank, size_t bytes) {
    if (!bank || bytes != original_bytes) throw std::runtime_error("Compact expert extent");
    alignas(64) thread_local std::array<uint8_t, scale_bytes> scales;
    // Validate and save all scales before compaction can overwrite them.
    for (size_t t = 0; t < tiles; t += 2) {
        if (std::memcmp(bank + t * 576 + 512, bank + (t + 1) * 576 + 512, 64))
            throw std::runtime_error("Compact expert unequal adjacent scales");
        std::memcpy(scales.data() + (t / 2) * 64, bank + t * 576 + 512, 64);
    }
    const uint8x16_t flip = vdupq_n_u8(0xaa);
    // Destination never follows source. Each 64-byte source chunk is loaded
    // before storing its transformed destination, including overlap at t=1.
    for (size_t t = 0; t < tiles; ++t) {
        for (size_t j = 0; j < 512; j += 64) {
            const uint8_t* src = bank + t * 576 + j;
            uint8_t* dst = bank + t * 512 + j;
            const uint8x16_t a = vld1q_u8(src), b = vld1q_u8(src + 16);
            const uint8x16_t c = vld1q_u8(src + 32), d = vld1q_u8(src + 48);
            vst1q_u8(dst, veorq_u8(a, flip));
            vst1q_u8(dst + 16, veorq_u8(b, flip));
            vst1q_u8(dst + 32, veorq_u8(c, flip));
            vst1q_u8(dst + 48, veorq_u8(d, flip));
        }
    }
    std::memcpy(bank + matrix_bytes, scales.data(), scale_bytes);
}
}
