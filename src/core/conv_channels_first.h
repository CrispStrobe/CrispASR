// src/core/conv_channels_first.h: CPU convolutions on (channels, W, H) tensors.
//
// ggml's (W, H, C) kernels gather and scatter channels that lie W * H values
// apart. With the channels contiguous a depthwise convolution vectorises over
// them and a pointwise one is a plain mat-mul.
#pragma once

#include "ggml.h"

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

} // namespace core_conv_cf
