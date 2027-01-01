#pragma once

#include "core/tinyasr_zipformer.h"

namespace core_tinyasr {

struct ZipformerStackShape {
    ZipformerLayerShape layer;
    int layers;
    int downsample;
};

struct ZipformerEncoder {
    std::vector<ggml_tensor*> layers;
    ggml_tensor* output;
};

// Downsampling groups adjacent frames. When the last group is incomplete,
// reuse the last input frame for every missing entry.
inline ggml_tensor* zipformer_downsample(ggml_context* graph, ggml_tensor* x, ggml_tensor* logits) {
    const auto width = x->ne[0];
    const auto frames = x->ne[1];
    const auto factor = logits->ne[0];
    const auto rows = (frames + factor - 1) / factor;
    const auto padding = rows * factor - frames;
    if (padding) {
        auto* last = ggml_view_2d(graph, x, width, 1, x->nb[1], (frames - 1) * x->nb[1]);
        auto* suffix = ggml_repeat_4d(graph, last, width, padding, 1, 1);
        x = ggml_concat(graph, x, suffix, 1);
    }

    auto* weights = ggml_soft_max(graph, logits);
    const auto weighted_frames = [&](int64_t offset) {
        auto* group = ggml_view_2d(graph, x, width, rows, factor * x->nb[1], offset * x->nb[1]);
        auto* weight = ggml_view_1d(graph, weights, 1, offset * weights->nb[0]);
        return ggml_mul(graph, group, weight);
    };
    auto* pooled = weighted_frames(0);
    for (int64_t offset = 1; offset < factor; ++offset)
        pooled = ggml_add(graph, pooled, weighted_frames(offset));
    return pooled;
}

inline ZipformerEncoder build_zipformer_encoder(ggml_context* graph, ggml_tensor* input, const FindWeight& find,
                                                const std::vector<ZipformerStackShape>& stacks,
                                                const std::function<ggml_tensor*(int64_t, int)>& position_basis,
                                                DepthwiseKernel depthwise = DepthwiseKernel::taps,
                                                bool fused_softmax = false) {
    if (stacks.empty() || !input || input->type != GGML_TYPE_F32 || input->ne[0] != stacks.front().layer.width ||
        input->ne[1] < 1 || input->ne[1] > zipformer_max_diagnostic_frames || input->ne[2] != 1 || input->ne[3] != 1 ||
        !ggml_is_contiguous(input))
        throw std::invalid_argument("invalid TinyASR full Zipformer encoder input");
    ZipformerEncoder encoder{};
    const auto frames = input->ne[1];
    std::vector<ggml_tensor*> stack_outputs;
    auto* x = input;
    for (size_t s = 0; s < stacks.size(); ++s) {
        const auto& stack = stacks[s];
        const int width = stack.layer.width;
        const int ds = stack.downsample;
        if (width < 4 || width > 4096 || ds < 1 || ds > 64 || stack.layers < 1 || stack.layers > 64)
            throw std::invalid_argument("invalid TinyASR Zipformer encoder stack");
        const auto key = "enc." + std::to_string(s);
        if (width > x->ne[0])
            x = ggml_pad_ext(graph, x, 0, width - x->ne[0], 0, 0, 0, 0, 0, 0);
        else if (width < x->ne[0])
            x = ggml_cont(graph, ggml_view_2d(graph, x, width, frames, x->nb[1], 0));
        auto* source = x;
        if (ds != 1) {
            auto* weights = frontend_weight(find, key + ".downsample.bias", {ds, 1, 1, 1});
            x = zipformer_downsample(graph, x, weights);
        }
        auto* pe = position_basis(x->ne[1], stack.layer.position_width);
        for (int l = 0; l < stack.layers; ++l) {
            const auto prefix = key + ".l." + std::to_string(l) + ".";
            x = build_zipformer_layer(graph, x, pe, find, prefix, stack.layer, depthwise, fused_softmax).output;
            encoder.layers.push_back(x);
        }
        if (ds != 1) {
            const auto rows = x->ne[1];
            auto* grouped = ggml_reshape_3d(graph, x, width, 1, rows);
            auto* repeated = ggml_repeat_4d(graph, grouped, width, ds, rows, 1);
            auto* up = ggml_reshape_2d(graph, repeated, width, rows * ds);
            up = ggml_view_2d(graph, up, width, frames, up->nb[1], 0);
            auto* scale = frontend_weight(find, key + ".out_combiner.bypass_scale", {width, 1, 1, 1});
            x = ggml_add(graph, source, ggml_mul(graph, ggml_sub(graph, up, source), scale));
        }
        stack_outputs.push_back(x);
    }

    // Keep the last stack's channels. Restore the missing high channels
    // from earlier, wider stacks in reverse order.
    for (auto it = stack_outputs.rbegin() + 1; it != stack_outputs.rend(); ++it) {
        auto* previous = *it;
        const auto width = x->ne[0];
        if (previous->ne[0] > width) {
            auto* extra = ggml_view_2d(graph, previous, previous->ne[0] - width, frames, previous->nb[1],
                                       width * previous->nb[0]);
            x = ggml_concat(graph, x, ggml_cont(graph, extra), 0);
        }
    }
    constexpr auto output_key = "encoder.downsample_output.bias";
    auto* logits = find(output_key);
    if (!logits || logits->ne[0] < 1 || logits->ne[0] > 64)
        throw std::invalid_argument("invalid TinyASR Zipformer output pooling factor");
    logits = frontend_weight(find, output_key, {logits->ne[0], 1, 1, 1});
    encoder.output = zipformer_downsample(graph, x, logits);
    return encoder;
}

} // namespace core_tinyasr
