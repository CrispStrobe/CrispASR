#pragma once

#include "core/tinyasr_frontend.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace core_tinyasr {

inline constexpr std::array<const char*, 14> zipformer_layer0_stages = {
    "l0_input", "l0_pe",    "l0_qkp", "l0_pos", "l0_attention", "l0_ff1",   "l0_nonlin",
    "l0_sa1",   "l0_conv1", "l0_ff2", "l0_mid", "l0_sa2",       "l0_conv2", "l0_ff3",
};

struct ZipformerLayer0 {
    std::array<ggml_tensor*, zipformer_layer0_stages.size()> stages;
    ggml_tensor* output;
};

inline constexpr int zipformer_position_width = 48;
inline constexpr int zipformer_max_diagnostic_frames = 750;

inline std::vector<float> zipformer_relative_encoding(int64_t frames, int width = zipformer_position_width) {
    if (frames < 1 || frames > zipformer_max_diagnostic_frames || width < 2 || width > 1024 || width % 2 != 0)
        throw std::invalid_argument("invalid TinyASR relative encoding dimensions");
    const auto relative_frames = 2 * frames - 1;
    std::vector<float> basis(relative_frames * width);
    const float root = std::sqrt(static_cast<float>(width));
    const float scale = width / (2.0f * 3.14159265358979323846f);
    for (int64_t row = 0; row < relative_frames; ++row) {
        const float distance = static_cast<float>(row - frames + 1);
        const float log_distance = std::log(std::abs(distance) + root) - std::log(root);
        const float angle = std::atan(root * std::copysign(log_distance, distance) / scale);
        for (int i = 0; i < width / 2; ++i) {
            basis[row * width + 2 * i] = std::cos(angle * (i + 1));
            basis[row * width + 2 * i + 1] = std::sin(angle * (i + 1));
        }
        basis[(row + 1) * width - 1] = 1.0f;
    }
    return basis;
}

struct ZipformerLayerShape {
    int width;
    int heads;
    int query;
    int position;
    int value;
    int kernel;
    int position_width;
};

// Full-context graph for one layer. The caller supplies the relative basis
// at the stack's resolution. No streaming cache or mask is used.
inline ZipformerLayer0 build_zipformer_layer(ggml_context* graph, ggml_tensor* input, ggml_tensor* pe,
                                             const FindWeight& find, const std::string& prefix,
                                             const ZipformerLayerShape& shape) {
    const auto [width, heads, query, position, value, kernel, position_width] = shape;
    if (width < 4 || width > 4096 || heads < 1 || heads > 64 || query < 1 || query > 1024 || position < 1 ||
        position > 1024 || value < 1 || value > 1024 || kernel < 1 || kernel > 255 || kernel % 2 == 0 ||
        position_width < 2 || position_width > 1024 || position_width % 2 != 0)
        throw std::invalid_argument("invalid TinyASR Zipformer layer geometry");
    const int hidden = 3 * width / 4;
    const int pad = kernel / 2;
    if (!input || input->type != GGML_TYPE_F32 || input->ne[0] != width || input->ne[1] < 1 ||
        input->ne[1] > zipformer_max_diagnostic_frames || input->ne[2] != 1 || input->ne[3] != 1 ||
        !ggml_is_contiguous(input))
        throw std::invalid_argument("invalid TinyASR Zipformer layer input");
    const auto frames = input->ne[1];
    const auto relative_frames = 2 * frames - 1;
    if (!pe || pe->type != GGML_TYPE_F32 || pe->ne[0] != position_width || pe->ne[1] != relative_frames ||
        pe->ne[2] != 1 || pe->ne[3] != 1 || !ggml_is_contiguous(pe))
        throw std::invalid_argument("invalid TinyASR relative positional encoding");
    const auto weight = [&](const std::string& name, std::array<int64_t, 4> dimensions) {
        return frontend_weight(find, prefix + name, dimensions);
    };
    const auto linear = [&](ggml_tensor* x, const std::string& name, int64_t outputs, bool bias = true) {
        auto* y = ggml_mul_mat(graph, weight(name + ".weight", {x->ne[0], outputs, 1, 1}), x);
        return bias ? ggml_add(graph, y, weight(name + ".bias", {outputs, 1, 1, 1})) : y;
    };
    const auto channels = [&](ggml_tensor* x, int64_t start, int64_t count) {
        return ggml_cont(graph, ggml_view_2d(graph, x, count, frames, x->nb[1], start * sizeof(float)));
    };
    const auto to_heads = [&](ggml_tensor* x, int64_t rows, int64_t columns) {
        auto* reshaped = ggml_reshape_3d(graph, x, columns, heads, rows);
        return ggml_cont(graph, ggml_permute(graph, reshaped, 0, 2, 1, 3));
    };
    const auto swoosh = [&](ggml_tensor* x, float offset, float shift) {
        return ggml_sub(graph, ggml_softplus(graph, ggml_scale_bias(graph, x, 1.0f, -offset)),
                        ggml_scale_bias(graph, x, 0.08f, shift));
    };
    const auto feed_forward = [&](ggml_tensor* x, const std::string& name) {
        const auto key = name + ".in_proj";
        auto* w = find(prefix + key + ".weight");
        if (!w || w->ne[1] < 1 || w->ne[1] > 4 * width)
            throw std::invalid_argument("invalid TinyASR feed-forward width " + name);
        auto* y = swoosh(linear(x, key, w->ne[1]), 4.0f, 0.035f);
        return ggml_add(graph, x, linear(y, name + ".out_proj", width));
    };
    const auto bypass = [&](ggml_tensor* x, const std::string& name) {
        auto* scale = weight(name + ".bypass_scale", {width, 1, 1, 1});
        return ggml_add(graph, input, ggml_mul(graph, ggml_sub(graph, x, input), scale));
    };

    auto* qkp = linear(input, "self_attn_weights.in_proj", heads * (2 * query + position));
    auto* q = to_heads(channels(qkp, 0, heads * query), frames, query);
    auto* k = to_heads(channels(qkp, heads * query, heads * query), frames, query);
    auto* p = to_heads(channels(qkp, 2 * heads * query, heads * position), frames, position);
    auto* pos = linear(pe, "self_attn_weights.linear_pos", heads * position, false);
    auto* rel_scores = ggml_mul_mat(graph, to_heads(pos, relative_frames, position), p);
    // At query i, key j uses relative position frames - 1 - i + j.
    auto* aligned = ggml_view_3d(graph, rel_scores, frames, frames, heads, rel_scores->nb[1] - rel_scores->nb[0],
                                 rel_scores->nb[2], (frames - 1) * rel_scores->nb[0]);
    auto* attention = ggml_soft_max(graph, ggml_add(graph, ggml_mul_mat(graph, k, q), ggml_cont(graph, aligned)));

    const auto self_attention = [&](ggml_tensor* x, const std::string& name) {
        auto* v = linear(x, name + ".in_proj", heads * value);
        v = ggml_reshape_3d(graph, v, value, heads, frames);
        v = ggml_cont(graph, ggml_permute(graph, v, 1, 2, 0, 3));
        auto* y = ggml_mul_mat(graph, v, attention);
        y = ggml_cont(graph, ggml_permute(graph, y, 0, 2, 1, 3));
        return ggml_add(graph, x, linear(ggml_reshape_2d(graph, y, heads * value, frames), name + ".out_proj", width));
    };
    const auto convolution = [&](ggml_tensor* x, const std::string& name) {
        auto* projected = linear(x, name + ".in_proj", 2 * width);
        auto* gated =
            ggml_mul(graph, channels(projected, 0, width), ggml_sigmoid(graph, channels(projected, width, width)));
        const auto convolve = [&](const std::string& kind, int count, int right) {
            const auto key = name + ".dw." + kind;
            auto* w = find(prefix + key + ".weight");
            if (!w || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != count ||
                ggml_nelements(w) != count * width ||
                !((w->ne[1] == width && w->ne[2] == 1) || (w->ne[1] == 1 && w->ne[2] == width)) || w->ne[3] != 1)
                throw std::invalid_argument("invalid TinyASR depthwise kernel " + key);
            auto* taps = ggml_cont(graph, ggml_transpose(graph, ggml_reshape_2d(graph, w, count, width)));
            auto* padded = ggml_pad_ext(graph, gated, 0, 0, pad, right, 0, 0, 0, 0);
            auto* acc = ggml_repeat(graph, weight(key + ".bias", {width, 1, 1, 1}), gated);
            for (int tap = 0; tap < count; ++tap) {
                auto* gain = ggml_view_1d(graph, taps, width, tap * taps->nb[1]);
                auto* samples = ggml_view_2d(graph, padded, width, frames, padded->nb[1], tap * padded->nb[1]);
                acc = ggml_add(graph, acc, ggml_mul(graph, samples, gain));
            }
            return acc;
        };
        auto* causal = convolve("causal_conv", pad + 1, 0);
        auto* chunk = convolve("chunkwise_conv", kernel, pad);
        auto* edge = weight(name + ".dw.chunkwise_conv_scale", {kernel, width, 2, 1});
        const auto extent = std::min<int64_t>(frames, kernel);
        auto* left = ggml_view_2d(graph, edge, extent, width, edge->nb[1], 0);
        auto* right =
            ggml_view_2d(graph, edge, extent, width, edge->nb[1], edge->nb[2] + (kernel - extent) * edge->nb[0]);
        left = ggml_cont(graph, left);
        right = ggml_cont(graph, right);
        if (frames > kernel) {
            left = ggml_pad_ext(graph, left, 0, frames - kernel, 0, 0, 0, 0, 0, 0);
            right = ggml_pad_ext(graph, right, frames - kernel, 0, 0, 0, 0, 0, 0, 0);
        }
        auto* factor = ggml_scale_bias(graph, ggml_add(graph, left, right), 1.0f, 1.0f);
        chunk = ggml_mul(graph, chunk, ggml_cont(graph, ggml_transpose(graph, factor)));
        auto* activation = swoosh(ggml_add(graph, causal, chunk), 1.0f, 0.3132617f);
        return ggml_add(graph, x, linear(activation, name + ".out_proj", width));
    };

    auto* ff1 = feed_forward(input, "feed_forward1");
    auto* nla = linear(ff1, "nonlin_attention.in_proj", 3 * hidden);
    auto* nonlinear = ggml_mul(graph, ggml_tanh(graph, channels(nla, 0, hidden)), channels(nla, hidden, hidden));
    auto* first_head = ggml_view_2d(graph, attention, frames, frames, attention->nb[1], 0);
    nonlinear = ggml_mul_mat(graph, ggml_cont(graph, ggml_transpose(graph, nonlinear)), first_head);
    nonlinear = ggml_mul(graph, nonlinear, channels(nla, 2 * hidden, hidden));
    auto* nonlin = ggml_add(graph, ff1, linear(nonlinear, "nonlin_attention.out_proj", width));
    auto* sa1 = self_attention(nonlin, "self_attn1");
    auto* conv1 = convolution(sa1, "conv_module1");
    auto* ff2 = feed_forward(conv1, "feed_forward2");
    auto* mid = bypass(ff2, "bypass_mid");
    auto* sa2 = self_attention(mid, "self_attn2");
    auto* conv2 = convolution(sa2, "conv_module2");
    auto* ff3 = feed_forward(conv2, "feed_forward3");
    auto* centered = ggml_sub(graph, ff3, weight("norm.bias", {width, 1, 1, 1}));
    auto* rms = ggml_sqrt(graph, ggml_mean(graph, ggml_sqr(graph, centered)));
    auto* norm = ggml_mul(graph, ggml_div(graph, ff3, rms), ggml_exp(graph, weight("norm.log_scale", {1, 1, 1, 1})));
    return {{input, pe, qkp, pos, attention, ff1, nonlin, sa1, conv1, ff2, mid, sa2, conv2, ff3},
            bypass(norm, "bypass")};
}

inline ZipformerLayer0 build_zipformer_layer0(ggml_context* graph, ggml_tensor* input, ggml_tensor* pe,
                                              const FindWeight& find) {
    return build_zipformer_layer(graph, input, pe, find, "enc.0.l.0.",
                                 {192, 4, 32, 4, 12, 31, zipformer_position_width});
}

} // namespace core_tinyasr
