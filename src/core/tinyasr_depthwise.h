#pragma once

#include "ggml.h"

namespace core_tinyasr {

enum class DepthwiseKernel { taps, ssm };

// Valid cross-correlation with input [channels, padded frames] and weights
// [taps, channels]. Padding and edge scaling belong to the caller.
inline ggml_tensor* depthwise_valid(ggml_context* graph, ggml_tensor* input, ggml_tensor* weights, ggml_tensor* bias,
                                    DepthwiseKernel kernel) {
    const auto channels = input->ne[0];
    const auto padded_frames = input->ne[1];
    const auto count = weights->ne[0];
    const auto frames = padded_frames - count + 1;
    if (kernel == DepthwiseKernel::ssm) {
        auto* time_major = ggml_cont(graph, ggml_transpose(graph, input));
        auto* output = ggml_ssm_conv(graph, ggml_reshape_3d(graph, time_major, padded_frames, channels, 1), weights);
        auto* valid = ggml_reshape_2d(graph, output, channels, frames);
        return bias ? ggml_add(graph, valid, bias) : valid;
    }

    auto* taps = ggml_cont(graph, ggml_transpose(graph, weights));
    auto* output = bias ? ggml_repeat_4d(graph, bias, channels, frames, 1, 1) : nullptr;
    for (int64_t tap = 0; tap < count; ++tap) {
        auto* gain = ggml_view_1d(graph, taps, channels, tap * taps->nb[1]);
        auto* samples = ggml_view_2d(graph, input, channels, frames, input->nb[1], tap * input->nb[1]);
        auto* product = ggml_mul(graph, samples, gain);
        output = output ? ggml_add(graph, output, product) : product;
    }
    return output;
}

} // namespace core_tinyasr
