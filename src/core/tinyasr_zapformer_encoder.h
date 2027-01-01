#pragma once

#include "core/tinyasr_zapformer.h"

#include <algorithm>

namespace core_tinyasr {

struct ZapformerStackShape {
    ZapformerLayerShape layer;
    int layers;
    int downsample;
};

struct ZapformerEncoder {
    std::vector<ggml_tensor*> layers;
    ggml_tensor* output;
};

inline ZapformerEncoder build_zapformer_encoder(ggml_context* graph, ggml_tensor* input, const FindWeight& find,
                                                const std::vector<ZapformerStackShape>& stacks, int out_ds,
                                                const std::function<ggml_tensor*(int64_t)>& position_basis,
                                                DepthwiseKernel depthwise = DepthwiseKernel::taps,
                                                ZapformerAttention attention = ZapformerAttention::materialized) {
    if (stacks.empty() || !input || input->type != GGML_TYPE_F32 || input->ne[0] != stacks.front().layer.width ||
        input->ne[1] < 1 || input->ne[1] > 750 || input->ne[2] != 1 || input->ne[3] != 1 ||
        !ggml_is_contiguous(input) || out_ds < 1 || out_ds > 16)
        throw std::invalid_argument("invalid TinyASR full Zapformer encoder input");
    const auto width = input->ne[0];
    const auto frames = input->ne[1];
    int max_ds = 1;
    for (const auto& stack : stacks) {
        if (stack.downsample < 1 || stack.downsample > 64 || stack.layers < 1 || stack.layers > 64 ||
            stack.layer.width < 4 || stack.layer.width > 4096)
            throw std::invalid_argument("invalid TinyASR Zapformer encoder stack");
        max_ds = std::max(max_ds, stack.downsample);
    }
    if (max_ds % out_ds != 0)
        throw std::invalid_argument("invalid TinyASR Zapformer output downsampling factor");
    const auto padded_frames = (frames + max_ds - 1) / max_ds * max_ds;
    auto* x = input;
    if (padded_frames > frames) {
        auto* last = ggml_view_2d(graph, input, width, 1, input->nb[1], (frames - 1) * input->nb[1]);
        auto* suffix = ggml_repeat_4d(graph, last, width, padded_frames - frames, 1, 1);
        x = ggml_concat(graph, input, suffix, 1);
    }

    ZapformerEncoder encoder{};
    for (size_t s = 0; s < stacks.size(); ++s) {
        const auto& stack = stacks[s];
        const auto ds = stack.downsample;
        if (padded_frames % ds != 0)
            throw std::invalid_argument("Zapformer stack cannot evenly group the padded sequence");
        const auto rows = padded_frames / ds;
        const auto source_width = width * ds;
        const auto key = "enc." + std::to_string(s);
        auto* projection = frontend_weight(find, key + ".proj.weight", {source_width, stack.layer.width, 1, 1});
        auto* scales = frontend_weight(find, key + ".residual_scales", {stack.layers + 1, 1, 1, 1});
        const auto residual_scale = [&](int i) { return ggml_view_1d(graph, scales, 1, i * scales->nb[0]); };
        auto* input_scale = frontend_weight(find, key + ".input_scale", {1, 1, 1, 1});

        // Adjacent source frames form contiguous feature groups. The transpose
        // of the very same projection maps the accumulator back to those groups.
        auto* grouped = ggml_reshape_2d(graph, x, source_width, rows);
        auto* projected = ggml_mul_mat(graph, projection, grouped);
        auto* state = ggml_mul(graph, projected, input_scale);
        auto* bypass = ggml_mul(graph, projected, residual_scale(0));
        auto* pe = position_basis(rows);
        for (int l = 0; l < stack.layers; ++l) {
            const auto prefix = key + ".l." + std::to_string(l) + ".";
            state = build_zapformer_layer(graph, state, pe, find, prefix, stack.layer, depthwise, attention).back();
            encoder.layers.push_back(state);
            bypass = ggml_add(graph, bypass, ggml_mul(graph, state, residual_scale(l + 1)));
        }
        auto* inverse_layout = ggml_cont(graph, ggml_transpose(graph, projection));
        auto* delta = ggml_mul_mat(graph, inverse_layout, bypass);
        x = ggml_add(graph, x, ggml_reshape_2d(graph, delta, width, padded_frames));
    }

    const auto out_width = width * out_ds;
    const auto out_frames = (frames + out_ds - 1) / out_ds;
    x = ggml_reshape_2d(graph, x, out_width, padded_frames / out_ds);
    x = ggml_view_2d(graph, x, out_width, out_frames, x->nb[1], 0);
    auto* eps = frontend_weight(find, "encoder.out_norm.eps", {1, 1, 1, 1});
    auto* scale = frontend_weight(find, "encoder.out_norm.scale", {1, 1, 1, 1});
    encoder.output = zapformer_rms_norm(graph, x, eps, scale);
    return encoder;
}

} // namespace core_tinyasr
