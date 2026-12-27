// core/cpu_elu.h: the ELU activation, x or exp(x) - 1 below zero, as one CPU op.
//
// ggml_elu() calls the scalar expm1f() for every element, on one thread.
// This is a ggml custom op, so only for graphs that run on the CPU backend.

#pragma once

#include "ggml.h"

#include <cstdint>
#include <cstring>

namespace core_cpu_elu {

// exp(x) - 1 for x <= 0, as 2^k (exp(r) - 1) + (2^k - 1), so that small x keep their precision; relative error a few
// 1e-7. Below -80 it is -1 in single precision anyway. No branches or calls: compilers vectorize loops over it.
inline float expm1_negative(float x) {
    constexpr float kLn2A = 0.693359375f, kLn2B = -2.12194440e-4f, kInvLn2 = 1.44269504f;
    const float v = x > -80.0f ? x : -80.0f;
    const int32_t k = (int32_t)(v * kInvLn2 - 0.5f);
    const float r = (v - (float)k * kLn2A) - (float)k * kLn2B;
    const float p =
        r * (1.0f + r * (0.5f + r * (1.6666667e-1f + r * (4.1666667e-2f + r * (8.3333333e-3f + r * 1.3888889e-3f)))));
    const int32_t bits = (k + 127) << 23; // 2^k
    float scale;
    std::memcpy(&scale, &bits, sizeof scale);
    return p * scale + (scale - 1.0f);
}

inline void elu(const float* x, float* y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        const float below = expm1_negative(x[i] < 0.0f ? x[i] : 0.0f);
        y[i] = x[i] <= 0.0f ? below : x[i]; // a NaN stays one
    }
}

namespace detail {
inline void elu_op(ggml_tensor* dst, const ggml_tensor* x, int ith, int nth, void*) {
    const int64_t n = ggml_nelements(x), begin = n * ith / nth, end = n * (ith + 1) / nth;
    elu((const float*)x->data + begin, (float*)dst->data + begin, end - begin);
}
} // namespace detail

inline ggml_tensor* elu(ggml_context* ctx, ggml_tensor* x) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    return ggml_map_custom1(ctx, x, detail::elu_op, GGML_N_TASKS_MAX, nullptr);
}

} // namespace core_cpu_elu
