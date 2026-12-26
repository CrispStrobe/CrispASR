// core/cpu_snake.h — the Snake activation of BigVGAN-style vocoders as one CPU op on (C, T) tensors.
//
// core_act::snake_alpha builds it from five ggml nodes, and ggml_sin calls the scalar sinf() for every element.
// Near the output of a vocoder that is a fifth of the run time. This is a ggml custom op, so only for graphs that
// run on the CPU backend.

#pragma once

#include "ggml.h"

#include <cstdint>
#include <vector>

namespace core_cpu_snake {

// y = x + sin^2(alpha * x) * inv_alpha for one row of n channels. sin^2 has period pi, so the argument is reduced to
// [-pi/2, pi/2] without tracking a sign. Absolute error of the sine: about 2e-7 for |alpha * x| up to 1000.
// No branches or calls: compilers vectorize it.
inline void snake(const float* x, const float* alpha, const float* inv_alpha, float* y, int64_t n) {
    // pi in parts; k * the first two is exact for |k| < 2^13.
    constexpr float kPiA = 3.140625f, kPiB = 9.67025756835937e-4f, kPiC = 6.2783295e-7f, kInvPi = 0.318309886f;
    for (int64_t c = 0; c < n; c++) {
        const float v = alpha[c] * x[c];
        const float k = (float)(int32_t)(v * kInvPi + (v < 0.0f ? -0.5f : 0.5f));
        const float r = ((v - k * kPiA) - k * kPiB) - k * kPiC;
        const float t = r * r;
        const float s = r + r * t *
                                (-1.6666667e-1f +
                                 t * (8.3333333e-3f + t * (-1.9841270e-4f + t * (2.7557319e-6f + t * -2.5052108e-8f))));
        y[c] = x[c] + s * s * inv_alpha[c];
    }
}

namespace detail {
inline void snake_op(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* alpha, int ith, int nth, void*) {
    const int64_t n = x->ne[0], rows = ggml_nrows(x);
    std::vector<float> a((size_t)n), inv((size_t)n);
    for (int64_t c = 0; c < n; c++) {
        a[c] = alpha->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t*)alpha->data)[c])
                                            : ((const float*)alpha->data)[c];
        inv[c] = a[c] != 0.0f ? 1.0f / a[c] : 0.0f; // the limit for alpha = 0 is y = x
    }
    for (int64_t t = rows * ith / nth; t < rows * (ith + 1) / nth; t++)
        snake((const float*)x->data + t * n, a.data(), inv.data(), (float*)dst->data + t * n, n);
}
} // namespace detail

// x (C, T) F32; alpha: C values, F16 or F32. As core_act::snake_alpha.
inline ggml_tensor* snake_alpha(ggml_context* ctx, ggml_tensor* x, ggml_tensor* alpha) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT((alpha->type == GGML_TYPE_F16 || alpha->type == GGML_TYPE_F32) && ggml_is_contiguous(alpha));
    GGML_ASSERT(ggml_nelements(alpha) == x->ne[0]);
    return ggml_map_custom2(ctx, x, alpha, detail::snake_op, GGML_N_TASKS_MAX, nullptr);
}

} // namespace core_cpu_snake
