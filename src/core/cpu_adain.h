// core/cpu_adain.h — adaptive instance norm of (C, T) tensors as one CPU operation.
//
// y = (1 + gamma) * (x - mean) / sqrt(var + eps) + beta, with mean and variance of each channel over time. ggml_norm
// normalizes along the first dimension only, so built from ggml's operations it takes two transposes and four more nodes.
// This is a ggml custom op, so only for graphs that run on the CPU backend.
#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace core_cpu_adain {

namespace detail {
// Channels [c0, c1) of all rows. `style`: C values gamma, then C values beta.
inline void run(const float* x, const float* style, float* y, int64_t C, int64_t T, int64_t c0, int64_t c1, float eps) {
    constexpr int64_t kBlock = 64, kRows = 256;
    for (int64_t b = c0; b < c1; b += kBlock) {
        const int64_t n = std::min(kBlock, c1 - b);
        double sum[kBlock] = {}, sum2[kBlock] = {};
        float mean[kBlock], scale[kBlock], shift[kBlock];
        // Sums of at most kRows rows in single precision
        const auto add = [&](double* total, const float* sub, bool square) {
            for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                float part[kBlock] = {};
                for (int64_t t = t0; t < std::min(T, t0 + kRows); t++) {
                    const float* row = x + t * C + b;
                    if (square)
                        for (int64_t c = 0; c < n; c++)
                            part[c] += (row[c] - sub[c]) * (row[c] - sub[c]);
                    else
                        for (int64_t c = 0; c < n; c++)
                            part[c] += row[c];
                }
                for (int64_t c = 0; c < n; c++)
                    total[c] += part[c];
            }
        };
        add(sum, nullptr, false);
        for (int64_t c = 0; c < n; c++)
            mean[c] = (float)(sum[c] / (double)T);
        add(sum2, mean, true);
        for (int64_t c = 0; c < n; c++) {
            scale[c] = (1.0f + style[b + c]) / std::sqrt((float)(sum2[c] / (double)T) + eps);
            shift[c] = style[C + b + c];
        }
        for (int64_t t = 0; t < T; t++) {
            const float* row = x + t * C + b;
            float* out = y + t * C + b;
            for (int64_t c = 0; c < n; c++)
                out[c] = (row[c] - mean[c]) * scale[c] + shift[c];
        }
    }
}

inline void op(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* style, int ith, int nth, void*) {
    // Threads take whole groups of 16 channels: no two write to one cache line.
    const int64_t C = x->ne[0], T = x->ne[1], groups = (C + 15) / 16;
    run((const float*)x->data, (const float*)style->data, (float*)dst->data, C, T, std::min(C, groups * ith / nth * 16),
        std::min(C, groups * (ith + 1) / nth * 16), /*eps=*/1e-5f);
}
} // namespace detail

// x (C, T) F32; style: 2 C values F32, gamma then beta. eps as PyTorch's InstanceNorm1d.
inline ggml_tensor* adain(ggml_context* ctx, ggml_tensor* x, ggml_tensor* style) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[2] == 1 && x->ne[3] == 1);
    GGML_ASSERT(style->type == GGML_TYPE_F32 && ggml_is_contiguous(style) && ggml_nelements(style) == 2 * x->ne[0]);
    return ggml_map_custom2(ctx, x, style, detail::op, GGML_N_TASKS_MAX, nullptr);
}

} // namespace core_cpu_adain
