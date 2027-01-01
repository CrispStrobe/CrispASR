#pragma once

#include "ggml.h"

#include <array>
#include <bitset>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

namespace core_tinyasr {

struct Frontend {
    std::array<ggml_tensor*, 7> stages;
};

using FindWeight = std::function<ggml_tensor*(const std::string&)>;

inline ggml_tensor* frontend_weight(const FindWeight& find, const std::string& name, std::array<int64_t, 4> shape) {
    auto* tensor = find(name);
    if (!tensor || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
        throw std::invalid_argument("missing contiguous F32 TinyASR tensor " + name);
    }
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        if (tensor->ne[axis] != shape[axis])
            throw std::invalid_argument("unexpected TinyASR tensor shape " + name);
    }
    return tensor;
}

// The Tensor order is the original PyTorch order reversed into ggml dimensions.
// Mel and all seven diagnostic stages have one utterance per graph.
inline Frontend build_frontend(ggml_context* graph, ggml_tensor* mel, const FindWeight& find, bool zapformer,
                               unsigned int language, unsigned int languages, std::bitset<4> round_weights = {}) {
    if (!mel || mel->type != GGML_TYPE_F32 || mel->ne[0] != 80 || mel->ne[1] < 9 || mel->ne[2] != 1 ||
        mel->ne[3] != 1 || !ggml_is_contiguous(mel) || language >= languages || languages > 16)
        throw std::invalid_argument("invalid TinyASR fbank dimensions or language slot");

    constexpr int channels = 128;
    constexpr int middle = 384;
    const int64_t hidden = zapformer ? 256 : 192;
    const std::array<int64_t, 4> widths =
        zapformer ? std::array<int64_t, 4>{1, 16, 64, channels} : std::array<int64_t, 4>{1, 8, 32, channels};
    const std::array<int, 3> conv = zapformer ? std::array<int, 3>{0, 3, 5} : std::array<int, 3>{0, 4, 7};
    const auto weight = [&](const std::string& name, std::array<int64_t, 4> shape) {
        return frontend_weight(find, "encoder_embed." + name, shape);
    };
    const auto bias = [&](const std::string& name, int64_t size) { return weight(name + ".bias", {size, 1, 1, 1}); };
    const auto conv_weight = [&](size_t stage, const std::string& name, std::array<int64_t, 4> shape) {
        auto* kernel = weight(name, shape);
        if (round_weights.test(stage))
            kernel = ggml_cast(graph, ggml_cast(graph, kernel, GGML_TYPE_F16), GGML_TYPE_F32);
        return kernel;
    };
    const auto activation = [&](ggml_tensor* src, bool pointwise) {
        if (zapformer) {
            auto* softplus = ggml_softplus(graph, ggml_scale_bias(graph, src, 4.0f, -1.0f));
            return ggml_sub(graph, ggml_scale(graph, softplus, 0.25f), ggml_scale_bias(graph, src, 0.08f, 0.07831542f));
        }
        const float shift = pointwise ? -4.0f : -1.0f;
        const float constant = pointwise ? 0.035f : 0.3132617f;
        return ggml_sub(graph, ggml_softplus(graph, ggml_scale_bias(graph, src, 1.0f, shift)),
                        ggml_scale_bias(graph, src, 0.08f, constant));
    };

    Frontend out{};
    auto* x = mel;
    for (size_t i = 0; i < conv.size(); ++i) {
        const auto key = "conv." + std::to_string(conv[i]);
        auto* kernel = conv_weight(i, key + ".weight", {3, 3, widths[i], widths[i + 1]});
        auto* offset = ggml_reshape_3d(graph, bias(key, widths[i + 1]), 1, 1, widths[i + 1]);
        x = ggml_conv_2d_direct(graph, kernel, x, i == 0 ? 1 : 2, i == 1 ? 2 : 1, i == 0 ? 1 : 0, 0, 1, 1);
        x = activation(ggml_add(graph, x, offset), false);
        out.stages[i] = x;
    }

    const auto width = x->ne[0];
    const auto frames = x->ne[1];
    if (width != 19 || x->ne[2] != channels)
        throw std::invalid_argument("unexpected TinyASR convolution width");
    const auto* name = "convnext.depthwise_conv";
    auto* depthwise = ggml_conv_2d_dw_direct(graph, conv_weight(3, std::string(name) + ".weight", {7, 7, 1, channels}),
                                             x, 1, 1, 3, 3, 1, 1);
    auto* dw_bias = ggml_reshape_3d(graph, bias(name, channels), 1, 1, channels);
    depthwise = ggml_add(graph, depthwise, dw_bias);
    depthwise = ggml_cont(graph, ggml_permute(graph, depthwise, 1, 2, 0, 3));

    const auto pointwise = [&](ggml_tensor* src, const std::string& key, int64_t inputs, int64_t outputs) {
        auto* w = weight(key + ".weight", {1, 1, inputs, outputs});
        auto* matrix = ggml_reshape_2d(graph, w, inputs, outputs);
        return ggml_add(graph, ggml_mul_mat(graph, matrix, src), bias(key, outputs));
    };
    auto* y = ggml_reshape_2d(graph, depthwise, channels, width * frames);
    y = activation(pointwise(y, "convnext.pointwise_conv1", channels, middle), true);
    y = pointwise(y, "convnext.pointwise_conv2", middle, channels);
    auto* residual = ggml_cont(graph, ggml_permute(graph, x, 1, 2, 0, 3));
    y = ggml_add(graph, ggml_reshape_3d(graph, y, channels, width, frames), residual);
    out.stages[3] = y;

    y = ggml_cont(graph, ggml_permute(graph, y, 1, 0, 2, 3));
    y = ggml_reshape_2d(graph, y, width * channels, frames);
    auto* projection = weight("out.weight", {width * channels, hidden, 1, 1});
    x = ggml_add(graph, ggml_mul_mat(graph, projection, y), bias("out", hidden));
    out.stages[4] = x;
    if (zapformer) {
        x = ggml_scale(graph, x, 0.15f);
    } else {
        auto* centered = ggml_sub(graph, x, bias("out_norm", hidden));
        auto* mean_square = ggml_mean(graph, ggml_sqr(graph, centered));
        auto* log_scale = weight("out_norm.log_scale", {1, 1, 1, 1});
        x = ggml_mul(graph, ggml_div(graph, x, ggml_sqrt(graph, mean_square)), ggml_exp(graph, log_scale));
    }
    out.stages[5] = x;
    auto* embeddings = frontend_weight(find, "lang_embed.weight", {hidden, 16, 1, 1});
    auto* selected = ggml_view_1d(graph, embeddings, hidden, embeddings->nb[1] * language);
    out.stages[6] = ggml_add(graph, x, selected);
    return out;
}

} // namespace core_tinyasr
