#pragma once

#include "core/tinyasr_frontend.h"

#include <cmath>
#include <limits>
#include <vector>

namespace core_tinyasr {

inline constexpr int zapformer_basis_width = 128;
inline constexpr std::array<const char*, 13> zapformer_layer0_stages = {
    "l0_input",     "l0_pe",  "l0_ff1",   "l0_qkp_input", "l0_qkp",  "l0_pos",          "l0_vg",
    "l0_attention", "l0_sa1", "l0_conv1", "l0_ff2",       "l0_norm", "encoder_layer_0",
};

inline std::vector<float> zapformer_relative_encoding(int64_t frames) {
    if (frames < 1 || frames > 750)
        throw std::invalid_argument("invalid Zapformer relative encoding length");
    constexpr int bands = zapformer_basis_width / 2;
    constexpr double low = 0.001;
    constexpr double pi = 3.14159265358979323846;
    const double lo = std::log(low);
    const double hi = std::log(1.0 + low);
    std::array<double, bands> centers{};
    for (int i = 1; i < bands; ++i)
        centers[i] = pi * (std::exp(lo + (hi - lo) * i / (bands - 1)) - low);
    std::vector<float> basis((2 * frames - 1) * zapformer_basis_width);
    const auto zero = (frames - 1) * zapformer_basis_width;
    for (int k = 0; k < bands; ++k)
        basis[zero + k] = 1.0f;
    for (int64_t lag = 1; lag < frames; ++lag) {
        const auto plus = zero + lag * zapformer_basis_width;
        const auto minus = zero - lag * zapformer_basis_width;
        const double time = static_cast<double>(lag);
        const double time_sq = time * time;
        for (int k = 0; k < bands; ++k) {
            const double center = centers[k];
            const double lower = k == 0 ? centers[1] : center - centers[k - 1];
            const double upper = k + 1 == bands ? lower : centers[k + 1] - center;
            const double area = 0.5 * (lower + upper);
            const double angle = center * time;
            const double right = (center - upper) * time;
            const double left = (center + lower) * time;
            const auto response = [&](double middle, double at_right, double at_left) {
                return static_cast<float>(
                    ((middle - at_right) / (upper * time_sq) + (middle - at_left) / (lower * time_sq)) / area);
            };
            const float real = response(std::cos(angle), std::cos(right), std::cos(left));
            const float imag = response(std::sin(angle), std::sin(right), std::sin(left));
            basis[plus + k] = basis[minus + k] = real;
            basis[plus + bands + k] = imag;
            basis[minus + bands + k] = -imag;
        }
    }
    return basis;
}

// First full-context layer of the pinned Korean preset. The caller supplies
// the already projected, scaled and padded stack input from the reference.
inline std::array<ggml_tensor*, zapformer_layer0_stages.size()> build_zapformer_layer0(ggml_context* graph,
                                                                                       ggml_tensor* input,
                                                                                       ggml_tensor* pe,
                                                                                       const FindWeight& find) {
    constexpr int width = 256;
    constexpr int heads = 4;
    constexpr int query = 48;
    constexpr int position = 4;
    constexpr int value = 64;
    constexpr int kernel = 31;
    if (!input || input->type != GGML_TYPE_F32 || input->ne[0] != width || input->ne[1] < 1 || input->ne[1] > 750 ||
        input->ne[2] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input))
        throw std::invalid_argument("invalid TinyASR Zapformer layer input");
    const auto frames = input->ne[1];
    const auto lags = 2 * frames - 1;
    if (!pe || pe->type != GGML_TYPE_F32 || pe->ne[0] != zapformer_basis_width || pe->ne[1] != lags || pe->ne[2] != 1 ||
        pe->ne[3] != 1 || !ggml_is_contiguous(pe))
        throw std::invalid_argument("invalid TinyASR Zapformer relative encoding");

    const auto weight = [&](const std::string& name, std::array<int64_t, 4> shape) {
        return frontend_weight(find, "enc.0.l.0." + name, shape);
    };
    const auto scalar = [&](const std::string& name) { return weight(name, {1, 1, 1, 1}); };
    const auto linear = [&](ggml_tensor* x, const std::string& group, int64_t outputs) {
        return ggml_add(graph, ggml_mul_mat(graph, weight(group + ".weight", {x->ne[0], outputs, 1, 1}), x),
                        weight(group + ".bias", {outputs, 1, 1, 1}));
    };
    const auto channels = [&](ggml_tensor* x, int64_t start, int64_t count) {
        return ggml_cont(graph, ggml_view_2d(graph, x, count, frames, x->nb[1], start * sizeof(float)));
    };
    const auto as_heads = [&](ggml_tensor* x, int64_t channels, int64_t rows) {
        auto* shaped = ggml_reshape_3d(graph, x, channels, heads, rows);
        return ggml_cont(graph, ggml_permute(graph, shaped, 0, 2, 1, 3));
    };
    const auto feed_forward = [&](ggml_tensor* x, const std::string& name) {
        auto* hidden = ggml_silu(graph, linear(x, name + ".in_proj", 4 * width));
        return ggml_add(graph, x, linear(hidden, name + ".out_proj", width));
    };
    auto* count = ggml_arange(graph, 1.0f, static_cast<float>(frames) + 1.0f, 1.0f);
    const auto sum_over_time = [&](ggml_tensor* x) {
        return ggml_cumsum(graph, ggml_cont(graph, ggml_transpose(graph, x)));
    };
    const auto mean_over_time = [&](ggml_tensor* x) {
        auto* transposed = ggml_div(graph, sum_over_time(x), count);
        return ggml_cont(graph, ggml_transpose(graph, transposed));
    };

    auto* ff1 = feed_forward(input, "feed_forward1");
    constexpr float max_float = std::numeric_limits<float>::max();
    auto* eps2 = ggml_clamp(graph, ggml_sqr(graph, scalar("self_attn.in_norm.eps")), 1e-12f, max_float);
    auto* ms = ggml_mean(graph, ggml_sqr(graph, input));
    auto* rms = ggml_sqrt(graph, ggml_add(graph, ms, eps2));
    auto* qkp_input = ggml_mul(graph, ggml_div(graph, input, rms), scalar("self_attn.in_norm.scale"));
    auto* qkp = linear(qkp_input, "self_attn.qkp_in_proj", heads * (2 * query + position));
    auto* q = as_heads(channels(qkp, 0, heads * query), query, frames);
    auto* k = as_heads(channels(qkp, heads * query, heads * query), query, frames);
    k = ggml_scale(graph, k, 1.0f / std::sqrt(static_cast<float>(query)));
    auto* p = as_heads(channels(qkp, 2 * heads * query, heads * position), position, frames);
    auto* relative = weight("self_attn.rel_pos.weight", {zapformer_basis_width, position, heads, 1});
    relative = ggml_reshape_2d(graph, relative, zapformer_basis_width, position * heads);
    auto* pos = ggml_mul_mat(graph, relative, pe);
    auto* relative_scores = ggml_mul_mat(graph, as_heads(pos, position, lags), p);
    auto* lag_scores =
        ggml_view_3d(graph, relative_scores, frames, frames, heads, relative_scores->nb[1] - relative_scores->nb[0],
                     relative_scores->nb[2], (frames - 1) * relative_scores->nb[0]);
    auto* attention = ggml_soft_max(graph, ggml_add(graph, ggml_mul_mat(graph, k, q), ggml_cont(graph, lag_scores)));

    auto* vg = linear(ff1, "self_attn.vg_in_proj", 3 * heads * value);
    auto* v = ggml_mul(graph, channels(vg, 0, heads * value), ggml_sigmoid(graph, channels(vg, width, width)));
    auto* gated_mean = ggml_mul(graph, mean_over_time(v), weight("self_attn.weighted_mean.weights", {width, 1, 1, 1}));
    auto* by_head = ggml_reshape_3d(graph, v, value, heads, frames);
    by_head = ggml_cont(graph, ggml_permute(graph, by_head, 1, 2, 0, 3));
    auto* weighted = ggml_mul_mat(graph, by_head, attention);
    weighted = ggml_cont(graph, ggml_permute(graph, weighted, 0, 2, 1, 3));
    auto* summary = ggml_add(graph, ggml_reshape_2d(graph, weighted, width, frames), gated_mean);
    summary = ggml_mul(graph, summary, ggml_sigmoid(graph, channels(vg, 2 * width, width)));
    auto* sa1 = ggml_add(graph, ff1, linear(summary, "self_attn.out_proj", width));

    auto* projected = linear(ggml_scale(graph, sa1, 3.0f), "conv_module.in_proj", 2 * width);
    auto* u = channels(projected, 0, width);
    auto* u_gate = ggml_sigmoid(graph, channels(projected, width, width));
    auto* dw = weight("conv_module.dw.weight", {kernel, 1, width, 1});
    auto* taps = ggml_cont(graph, ggml_transpose(graph, ggml_reshape_2d(graph, dw, kernel, width)));
    auto* padded = ggml_pad_ext(graph, u, 0, 0, kernel - 1, 0, 0, 0, 0, 0);
    const auto tap_output = [&](int tap) {
        auto* w = ggml_view_1d(graph, taps, width, tap * taps->nb[1]);
        auto* window = ggml_view_2d(graph, padded, width, frames, padded->nb[1], tap * padded->nb[1]);
        return ggml_mul(graph, window, w);
    };
    auto* filtered = tap_output(0);
    for (int tap = 1; tap < kernel; ++tap)
        filtered = ggml_add(graph, filtered, tap_output(tap));
    auto* mean = ggml_mul(graph, mean_over_time(u), weight("conv_module.weighted_mean.weights", {width, 1, 1, 1}));
    filtered = ggml_silu(graph, ggml_mul(graph, ggml_add(graph, filtered, mean), u_gate));
    auto* conv1 = ggml_add(graph, sa1, linear(filtered, "conv_module.out_proj", width));
    auto* ff2 = feed_forward(conv1, "feed_forward2");

    auto* mixed = ggml_add(graph, input, ggml_scale(graph, ggml_sub(graph, ff2, input), 0.25f));
    auto* ballast_frames = ggml_scale(graph, ggml_abs(graph, scalar("norm.ballast_frames")), 100.0f);
    auto* ballast_sum = ggml_mul(graph, ballast_frames, ggml_sqr(graph, scalar("norm.ballast_rms")));
    auto* run = ggml_add(graph, sum_over_time(ggml_mean(graph, ggml_sqr(graph, mixed))), ballast_sum);
    auto* length = ggml_add(graph, count, ballast_frames);
    auto* ratio = ggml_sqrt(graph, ggml_div(graph, length, ggml_clamp(graph, run, 1e-12f, max_float)));
    auto* gain = ggml_add(graph, ggml_mul(graph, ratio, scalar("norm.scale")), scalar("norm.offset"));
    auto* norm = ggml_mul(graph, mixed, ggml_reshape_2d(graph, gain, 1, frames));
    auto* output = ggml_clamp(graph, norm, -5.0f, 5.0f);
    return {input, pe, ff1, qkp_input, qkp, pos, vg, attention, sa1, conv1, ff2, norm, output};
}

} // namespace core_tinyasr
