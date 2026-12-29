// core/q5_to_q8.h: Q5_0 and Q5_1 weights as Q8_0.
//
// ggml packs Q8_0 matrices for its fastest kernels (AMX, AVX2, i8mm), but has none for Q5_0 and Q5_1, the usual formats of
// quantized Whisper files. A Q5_0 block is a scale and 32 values of -16 to 15, so the same scale and the same values
// as Q8_0 are the same numbers. Q5_1 has a minimum, too, and must be rounded again: by 1/254 of the largest
// value of the block at most.

#pragma once

#include "core/env_gate.h"
#include "core/ggml_cpu_backend.h"
#include "core/parallel_for.h"
#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace core_q5 {

inline bool is_q5(ggml_type type) {
    return type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1;
}

// Whether matrices are converted while loading, where ggml can pack Q8_0. Q8_0 takes half as much memory again, which
// browsers and other 32-bit programs may not have.
inline bool convert_on_load() {
#ifdef __APPLE__
    // Accelerate computes the Q5 matrices there, and which of the two is faster is not known yet.
    return core_env::on("CRISPASR_Q5_AS_Q8");
#else
    return sizeof(void*) > 4 && !core_env::explicitly_off("CRISPASR_Q5_AS_Q8");
#endif
}

// The fifth bits of eight values, as the bytes `set` and `clear`.
struct FifthBits {
    uint8_t of[256][8];
    FifthBits(uint8_t set, uint8_t clear) {
        for (int bits = 0; bits < 256; bits++)
            for (int j = 0; j < 8; j++)
                of[bits][j] = (bits >> j) & 1 ? set : clear;
    }
};

// The 32 values of a block: from `bits`, the fifth bits (4 bytes) and the low four bits (16).
inline void unpack(const FifthBits& fifth, const uint8_t* bits, uint8_t* v) {
    uint8_t h[32];
    for (int k = 0; k < 4; k++)
        std::memcpy(h + 8 * k, fifth.of[bits[k]], 8);
    for (int j = 0; j < 16; j++)
        v[j] = bits[4 + j] & 0x0F;
    for (int j = 0; j < 16; j++)
        v[j + 16] = bits[4 + j] >> 4;
    for (int j = 0; j < 32; j++)
        v[j] |= h[j];
}

// Q5_0: scale (2 bytes), bits. Q8_0: scale (2), values (32).
inline void q5_0_row_to_q8_0(const uint8_t* src, uint8_t* dst, int64_t width) {
    static const FifthBits value_minus_16(0x00, 0xF0);
    for (int64_t b = 0; b < width / 32; b++, src += 22, dst += 34) {
        uint8_t v[32];
        unpack(value_minus_16, src + 2, v);
        std::memcpy(dst, src, 2);
        std::memcpy(dst + 2, v, sizeof v);
    }
}

// Q5_1: scale (2 bytes), minimum (2), bits.
inline void q5_1_row_to_f32(const uint8_t* src, float* dst, int64_t width) {
    static const FifthBits value(0x10, 0x00);
    for (int64_t b = 0; b < width / 32; b++, src += 24, dst += 32) {
        ggml_fp16_t half[2];
        std::memcpy(half, src, sizeof half);
        const float scale = ggml_fp16_to_fp32(half[0]), min = ggml_fp16_to_fp32(half[1]);
        uint8_t v[32];
        unpack(value, src + 4, v);
        for (int j = 0; j < 32; j++)
            dst[j] = (float)v[j] * scale + min;
    }
}

// `rows` rows of `width` values, a multiple of 32.
inline void to_q8_0(ggml_type type, const void* src, void* dst, int64_t width, int64_t rows, int n_threads) {
    const ggml_from_float_t quantize = core_cpu_backend::from_float_for(GGML_TYPE_Q8_0);
    const size_t src_row = ggml_row_size(type, width), dst_row = ggml_row_size(GGML_TYPE_Q8_0, width);
    core_parallel::for_each_chunk((int)rows, n_threads, [&](int begin, int end) {
        std::vector<float> values(type == GGML_TYPE_Q5_0 ? 0 : (size_t)width);
        for (int64_t r = begin; r < end; r++) {
            const uint8_t* s = (const uint8_t*)src + r * src_row;
            uint8_t* d = (uint8_t*)dst + r * dst_row;
            if (type == GGML_TYPE_Q5_0) {
                q5_0_row_to_q8_0(s, d, width);
                continue;
            }
            q5_1_row_to_f32(s, values.data(), width);
            if (quantize)
                quantize(values.data(), d, width);
            else
                ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), d, 0, 1, width, nullptr);
        }
    });
}

} // namespace core_q5
