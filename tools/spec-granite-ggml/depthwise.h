// SPDX-License-Identifier: MIT
#pragma once

#include "core/conv_channels_first.h"

namespace granite5 {

// Use only the complete stride groups, which is the residual's width.
// The direct convolution rounds odd T up, so discard that final row.
// The channels-first ggml helper requires W > 1; retain ordinary im2col
// for the 1-frame model boundary instead of invoking an unsupported layout.
inline ggml_tensor* depthwise(ggml_context* ctx, ggml_tensor* kernel, ggml_tensor* x, int stride, bool direct) {
    GGML_ASSERT(stride == 1 || stride == 2);
    const int64_t channels = x->ne[0], frames = x->ne[1];
    GGML_ASSERT(kernel->ne[0] == 7 && kernel->ne[1] == 1 && kernel->ne[2] == channels && frames >= stride);
    ggml_tensor* y;
    if (direct && frames > 1) {
        y = core_conv_cf::depthwise(ctx, ggml_reshape_4d(ctx, kernel, 7, 1, 1, channels), x, stride, 3, 0);
    } else {
        y = ggml_conv_1d_dw(ctx, kernel, ggml_cont(ctx, ggml_transpose(ctx, x)), stride, 3, 1);
        y = ggml_cont(ctx, ggml_transpose(ctx, y));
    }
    return ggml_view_2d(ctx, y, channels, frames / stride, y->nb[1], 0);
}

} // namespace granite5
