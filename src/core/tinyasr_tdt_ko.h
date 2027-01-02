#pragma once

#include "core/tinyasr_tdt.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace core_tinyasr {

inline constexpr int ko_tdt_context_size = 6;

// Decoding::new starts with six learned blank embeddings. Only emitted
// nonblank global IDs extend the context, regardless of the duration.
inline std::array<int32_t, ko_tdt_context_size> ko_tdt_context(const std::vector<int32_t>& emitted) {
    for (const int32_t id : emitted)
        if (id <= 0 || id >= tdt_vocabulary)
            throw std::invalid_argument("invalid TinyASR Korean emitted token");
    std::array<int32_t, ko_tdt_context_size> context{};
    const auto count = std::min(context.size(), emitted.size());
    std::copy(emitted.end() - count, emitted.end(), context.end() - count);
    return context;
}

struct KoTdtPredictor {
    ggml_tensor* embedding;
    ggml_tensor* convolution;
    ggml_tensor* depthwise;
    ggml_tensor* value_gate;
    ggml_tensor* gated;
    ggml_tensor* residual;
    ggml_tensor* decoder_y;
    ggml_tensor* language;
    ggml_tensor* mixed;
    ggml_tensor* projected;
};

// The Korean TZF7 pack uses a stateless two-stage convolution. Context
// contains the six IDs from ko_tdt_context(), oldest first.
inline KoTdtPredictor build_ko_tdt_predictor(ggml_context* graph, ggml_tensor* context, const FindWeight& find) {
    constexpr int width = tdt_width;
    constexpr int half = width / 2;
    constexpr int group = 4;
    constexpr int groups = width / group;
    constexpr int k2 = 4;
    constexpr int k1 = ko_tdt_context_size + 1 - k2;
    if (!graph || !context || context->type != GGML_TYPE_I32 || context->ne[0] != ko_tdt_context_size ||
        context->ne[1] != 1 || context->ne[2] != 1 || context->ne[3] != 1 || !ggml_is_contiguous(context))
        throw std::invalid_argument("invalid TinyASR Korean predictor context");

    auto* emb = frontend_weight(find, "decoder.embedding.weight", {width, tdt_vocabulary, 1, 1});
    auto* conv = frontend_weight(find, "decoder.conv.weight", {k1, group, width, 1});
    auto* rows = ggml_get_rows(graph, emb, context);

    // decoder_conv2_pre: four overlapping windows of three embeddings.
    // Each group reads four adjacent channels. Pack channels inside taps
    // in the same order as Rust's dec_conv_g4.
    auto* windows = ggml_view_4d(graph, rows, group, k1, k2, groups, rows->nb[1], rows->nb[1], group * rows->nb[0], 0);
    windows = ggml_reshape_3d(graph, ggml_cont(graph, windows), group * k1, k2, groups);
    conv = ggml_cont(graph, ggml_permute(graph, conv, 1, 0, 2, 3));
    conv = ggml_reshape_3d(graph, conv, group * k1, group, groups);
    auto* h1 = ggml_mul_mat(graph, conv, windows);
    h1 = ggml_cont(graph, ggml_permute(graph, h1, 0, 2, 1, 3));
    h1 = ggml_relu(graph, ggml_reshape_2d(graph, h1, width, k2));

    auto* dw_w = frontend_weight(find, "decoder.conv2_dw.weight", {k2, 1, width, 1});
    auto* dw_b = frontend_weight(find, "decoder.conv2_dw.bias", {width, 1, 1, 1});
    auto* taps = ggml_cont(graph, ggml_transpose(graph, h1));
    auto* dw = ggml_sum_rows(graph, ggml_mul(graph, taps, ggml_reshape_2d(graph, dw_w, k2, width)));
    dw = ggml_add(graph, ggml_reshape_1d(graph, dw, width), dw_b);

    // decoder_y: the second half of conv2_in gates the first. The scalar
    // residual gate is learned directly and the skip uses the newest h1.
    auto* vg = tdt_projection(graph, dw, find, "decoder.conv2_in", width);
    auto* value = ggml_view_1d(graph, vg, half, 0);
    auto* gate = ggml_view_1d(graph, vg, half, half * vg->nb[0]);
    auto* mid = ggml_mul(graph, value, ggml_silu(graph, gate));
    auto* out = tdt_matrix(find, "decoder.conv2_out.weight", {half, width, 1, 1});
    auto* residual = ggml_mul_mat(graph, out, mid);
    auto* scale = frontend_weight(find, "decoder.conv2_gate.g", {1, 1, 1, 1});
    auto* last = ggml_view_1d(graph, h1, width, (k2 - 1) * h1->nb[1]);
    auto* y = ggml_add(graph, last, ggml_mul(graph, residual, scale));

    // decoder_out adds slot zero of the decoder language table. The
    // separate encoder-side language vector has already been applied.
    auto* lang = frontend_weight(find, "lang_dec.weight", {width, 16, 1, 1});
    auto* language = ggml_view_1d(graph, lang, width, 0);
    auto* mixed = ggml_add(graph, y, language);
    auto* projected = tdt_projection(graph, mixed, find, "joiner.decoder_proj", width);
    return {rows, h1, dw, vg, mid, residual, y, language, mixed, projected};
}

} // namespace core_tinyasr
