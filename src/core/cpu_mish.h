// core/cpu_mish.h: the Mish activation, x * tanh(softplus(x)), as one CPU op.
//
// Built from ggml nodes it calls the scalar expf(), log1pf() and tanhf() for every element.
// This is a ggml custom op, so only for graphs that run on the CPU backend.

#pragma once

#include "ggml.h"

#include <cstdint>
#include <cstring>

namespace core_cpu_mish {

// With e = exp(x), tanh(softplus(x)) is (e^2 + 2e) / (e^2 + 2e + 2). x is clamped to
// [-80, 20] for e: above, the quotient is 1 in single precision anyway. Relative error of
// the quotient: a few 1e-7. No branches or calls: compilers vectorize it.
inline void mish(const float* x, float* y, int64_t n) {
    constexpr float kLn2A = 0.693359375f, kLn2B = -2.12194440e-4f, kInvLn2 = 1.44269504f;
    for (int64_t i = 0; i < n; i++) {
        float v = x[i] < 20.0f ? x[i] : 20.0f;
        v = v > -80.0f ? v : -80.0f;
        const int32_t k = (int32_t)(v * kInvLn2 + (v < 0.0f ? -0.5f : 0.5f));
        const float r = (v - (float)k * kLn2A) - (float)k * kLn2B;
        const float p =
            1.0f + r * (1.0f + r * (0.5f + r * (1.6666667e-1f +
                                                r * (4.1666667e-2f + r * (8.3333333e-3f + r * 1.3888889e-3f)))));
        const int32_t bits = (k + 127) << 23; // 2^k
        float scale;
        std::memcpy(&scale, &bits, sizeof scale);
        const float e = p * scale;
        const float q = e * (e + 2.0f);
        y[i] = x[i] * (q / (q + 2.0f));
    }
}

namespace detail {
inline void mish_op(ggml_tensor* dst, const ggml_tensor* x, int ith, int nth, void*) {
    const int64_t n = ggml_nelements(x), begin = n * ith / nth, end = n * (ith + 1) / nth;
    mish((const float*)x->data + begin, (float*)dst->data + begin, end - begin);
}
} // namespace detail

inline ggml_tensor* mish(ggml_context* ctx, ggml_tensor* x) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    return ggml_map_custom1(ctx, x, detail::mish_op, GGML_N_TASKS_MAX, nullptr);
}

} // namespace core_cpu_mish
