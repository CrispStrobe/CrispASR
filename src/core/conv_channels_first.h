// src/core/conv_channels_first.h: CPU convolutions on (channels, W, H) tensors.
//
// ggml's (W, H, C) kernels gather and scatter channels that lie W * H values
// apart. With the channels contiguous a depthwise convolution vectorises over
// them and a pointwise one is a plain mat-mul.
#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace core_conv_cf {

// Depthwise 2-D convolution of x (C, W, H) by w (kw, kh, 1, C); returns (C, W', H'). W must be at least 2 unless H is
// 1, and W * H more than 1: ggml tells the layout from the strides.
inline ggml_tensor* depthwise(ggml_context* g, ggml_tensor* w, ggml_tensor* x, int s, int pw, int ph) {
    ggml_tensor* knl = ggml_cont(g, ggml_permute(g, w, 2, 3, 1, 0)); // (C, 1, kw, kh)
    knl = ggml_permute(g, knl, 3, 2, 0, 1);                          // (kw, kh, 1, C), C contiguous
    ggml_tensor* y = ggml_conv_2d_dw_direct(g, knl, ggml_permute(g, x, 2, 0, 1, 3), s, s, pw, ph, 1, 1);
    return ggml_permute(g, y, 1, 2, 0, 3);
}

// Pointwise convolution of x (C, W, H) by w (1, 1, C, C'); returns (C', W, H).
inline ggml_tensor* pointwise(ggml_context* g, ggml_tensor* w, ggml_tensor* x) {
    ggml_tensor* y = ggml_mul_mat(g, ggml_reshape_2d(g, w, w->ne[2], w->ne[3]),
                                  ggml_reshape_2d(g, x, x->ne[0], x->ne[1] * x->ne[2]));
    return ggml_reshape_3d(g, y, w->ne[3], x->ne[1], x->ne[2]);
}

namespace detail {
// w (K, C, C') F16 or F32 -> (C, K, C') F32
inline void kernel_op(ggml_tensor* dst, int ith, int nth, void*) {
    const ggml_tensor* w = dst->src[0];
    const int64_t K = w->ne[0], C = w->ne[1], n = w->ne[2];
    for (int64_t o = n * ith / nth; o < n * (ith + 1) / nth; o++) {
        const char* from = (const char*)w->data + o * w->nb[2];
        float* to = (float*)((char*)dst->data + o * dst->nb[2]);
        for (int64_t c = 0; c < C; c++)
            for (int64_t k = 0; k < K; k++)
                to[k * C + c] = w->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t*)from)[c * K + k])
                                                         : ((const float*)from)[c * K + k];
    }
}

// column t of dst = the rows t - pad, t - pad + dilation, .. of x (C, T), 0 outside
inline void window_op(ggml_tensor* dst, int ith, int nth, void* dilation_and_pad) {
    const ggml_tensor* x = dst->src[0];
    const int64_t C = x->ne[0], T = x->ne[1], K = dst->ne[0] / C;
    const int64_t dilation = (uintptr_t)dilation_and_pad >> 16, pad = (uintptr_t)dilation_and_pad & 0xffff;
    for (int64_t t = T * ith / nth; t < T * (ith + 1) / nth; t++) {
        float* to = (float*)((char*)dst->data + t * dst->nb[1]);
        for (int64_t k = 0; k < K; k++, to += C) {
            const int64_t from = t - pad + k * dilation;
            if (from >= 0 && from < T)
                std::memcpy(to, (const float*)x->data + from * C, (size_t)C * sizeof(float));
            else
                std::fill(to, to + C, 0.0f);
        }
    }
}
} // namespace detail

// 1-D convolution of x (C, T) F32 by w (K, C, C') F16 or F32 with pad zeros in front; returns (C', T). As ggml_conv_1d
// with pad = (K - 1) * dilation / 2, or for a causal convolution (K - 1) * dilation and the first T frames. CPU only.
inline ggml_tensor* conv_1d(ggml_context* g, ggml_tensor* w, ggml_tensor* x, int dilation, int pad) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_is_matrix(x) && x->ne[0] == w->ne[1]);
    GGML_ASSERT(w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32);
    GGML_ASSERT(dilation > 0 && dilation < 0x8000 && pad >= 0 && pad <= 0xffff);
    const int64_t K = w->ne[0], C = w->ne[1];
    ggml_tensor* args[1] = {w};
    ggml_tensor* kernel =
        ggml_custom_4d(g, GGML_TYPE_F32, C, K, w->ne[2], 1, args, 1, detail::kernel_op, GGML_N_TASKS_MAX, nullptr);
    args[0] = x;
    ggml_tensor* windows = ggml_custom_4d(g, GGML_TYPE_F32, K * C, x->ne[1], 1, 1, args, 1, detail::window_op,
                                          GGML_N_TASKS_MAX, (void*)((uintptr_t)dilation << 16 | (uintptr_t)pad));
    return ggml_mul_mat(g, ggml_reshape_2d(g, kernel, K * C, w->ne[2]), windows);
}
} // namespace core_conv_cf
