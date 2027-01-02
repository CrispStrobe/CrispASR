#pragma once

#include "core/tinyasr_frontend.h"
#include "core/tinyasr_tdt_search.h"

namespace core_tinyasr {

inline constexpr int tdt_width = 512;
inline constexpr int tdt_vocabulary = 3104;

struct TdtPredictor {
    ggml_tensor* convolution;
    ggml_tensor* gates;
    ggml_tensor* hidden;
    ggml_tensor* cell;
    ggml_tensor* mixed;
    ggml_tensor* projected;
};

inline ggml_tensor* tdt_matrix(const FindWeight& find, const std::string& name, std::array<int64_t, 4> shape) {
    auto* tensor = find(name);
    if (!tensor || !ggml_is_contiguous(tensor) ||
        (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 &&
         tensor->type != GGML_TYPE_Q8_0 && tensor->type != GGML_TYPE_Q4_K))
        throw std::invalid_argument("missing or unsupported TinyASR TDT matrix " + name);
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        if (tensor->ne[axis] != shape[axis])
            throw std::invalid_argument("unexpected TinyASR TDT matrix shape " + name);
    }
    return tensor;
}

inline ggml_tensor* tdt_projection(ggml_context* graph, ggml_tensor* input, const FindWeight& find,
                                   const std::string& prefix, int64_t outputs) {
    auto* w = tdt_matrix(find, prefix + ".weight", {input->ne[0], outputs, 1, 1});
    auto* b = frontend_weight(find, prefix + ".bias", {outputs, 1, 1, 1});
    return ggml_add(graph, ggml_mul_mat(graph, w, input), b);
}

// The English preset uses two learned context embeddings and an LSTM.
// Start with a blank and zero state, then reuse the state for a scored prefix
// when adding new nonblank tokens.
inline TdtPredictor build_tdt_predictor(ggml_context* graph, ggml_tensor* history, ggml_tensor* context,
                                        ggml_tensor* hidden, ggml_tensor* cell, const FindWeight& find) {
    constexpr int width = tdt_width;
    constexpr int group = 4;
    constexpr int taps = 2;
    const auto valid_state = [](const ggml_tensor* state) {
        return state && state->type == GGML_TYPE_F32 && state->ne[0] == width && state->ne[1] == 1 &&
               state->ne[2] == 1 && state->ne[3] == 1 && ggml_is_contiguous(state);
    };
    if (!history || history->type != GGML_TYPE_I32 || history->ne[0] < 1 || history->ne[0] > 64 ||
        history->ne[1] != 1 || history->ne[2] != 1 || history->ne[3] != 1 || !context ||
        context->type != GGML_TYPE_I32 || context->ne[0] != taps || context->ne[1] != 1 || context->ne[2] != 1 ||
        context->ne[3] != 1 || !valid_state(hidden) || !valid_state(cell))
        throw std::invalid_argument("invalid TinyASR hybrid predictor geometry");
    const auto weight = [&](const std::string& key, std::array<int64_t, 4> shape) {
        return frontend_weight(find, "decoder." + key, shape);
    };
    auto* emb = weight("embedding.weight", {width, tdt_vocabulary, 1, 1});
    auto* conv = weight("conv.weight", {taps, group, width, 1});
    auto* recent = ggml_get_rows(graph, emb, context);
    recent = ggml_reshape_3d(graph, recent, group, width / group, taps);
    recent = ggml_cont(graph, ggml_permute(graph, recent, 1, 2, 0, 3));
    recent = ggml_reshape_3d(graph, recent, taps * group, 1, width / group);
    conv = ggml_reshape_3d(graph, conv, taps * group, group, width / group);
    auto* convolution = ggml_relu(graph, ggml_reshape_1d(graph, ggml_mul_mat(graph, conv, recent), width));

    auto* wih = tdt_matrix(find, "decoder.lstm.weight_ih_l0", {width, 4 * width, 1, 1});
    auto* whh = tdt_matrix(find, "decoder.lstm.weight_hh_l0", {width, 4 * width, 1, 1});
    auto* bih = weight("lstm.bias_ih_l0", {4 * width, 1, 1, 1});
    auto* bhh = weight("lstm.bias_hh_l0", {4 * width, 1, 1, 1});
    auto* bias = ggml_add(graph, bih, bhh);
    auto* sequence = ggml_get_rows(graph, emb, history);
    ggml_tensor* gates = nullptr;
    for (int64_t row = 0; row < history->ne[0]; ++row) {
        auto* token = ggml_view_1d(graph, sequence, width, row * sequence->nb[1]);
        gates =
            ggml_add(graph, ggml_add(graph, ggml_mul_mat(graph, wih, token), bias), ggml_mul_mat(graph, whh, hidden));
        const auto gate = [&](int n) { return ggml_view_1d(graph, gates, width, n * width * gates->nb[0]); };
        auto* in = ggml_sigmoid(graph, gate(0));
        auto* forget = ggml_sigmoid(graph, gate(1));
        auto* candidate = ggml_tanh(graph, gate(2));
        auto* out = ggml_sigmoid(graph, gate(3));
        cell = ggml_add(graph, ggml_mul(graph, forget, cell), ggml_mul(graph, in, candidate));
        hidden = ggml_mul(graph, out, ggml_tanh(graph, cell));
    }

    auto* recurrent = ggml_mul_mat(graph, tdt_matrix(find, "decoder.lstm_proj.weight", {width, width, 1, 1}), hidden);
    recurrent = ggml_mul(graph, recurrent, weight("lstm_gate_m.g", {1, 1, 1, 1}));
    auto* mixed = ggml_add(graph, convolution, recurrent);
    return {convolution, gates, hidden, cell, mixed, tdt_projection(graph, mixed, find, "joiner.decoder_proj", width)};
}

struct TdtJoiner {
    ggml_tensor* encoder;
    ggml_tensor* tokens;
    ggml_tensor* token_bias;
    ggml_tensor* durations;
    ggml_tensor* duration_bias;
};

inline TdtJoiner prepare_tdt_joiner(ggml_context* graph, ggml_tensor* encoder, ggml_tensor* allowed,
                                    const FindWeight& find) {
    constexpr int width = tdt_width;
    if (!encoder || encoder->type != GGML_TYPE_F32 || encoder->ne[0] != width || encoder->ne[1] < 1 ||
        encoder->ne[2] != 1 || encoder->ne[3] != 1 || !allowed || allowed->type != GGML_TYPE_I32 ||
        allowed->ne[0] < 1 || allowed->ne[0] > tdt_vocabulary || allowed->ne[1] != 1 || allowed->ne[2] != 1 ||
        allowed->ne[3] != 1)
        throw std::invalid_argument("invalid TinyASR TDT joiner geometry");
    auto* token_w = tdt_matrix(find, "joiner.output_linear.weight", {width, tdt_vocabulary, 1, 1});
    auto* token_b = frontend_weight(find, "joiner.output_linear.bias", {tdt_vocabulary, 1, 1, 1});
    auto* cropped_w = ggml_get_rows(graph, token_w, allowed);
    auto* cropped_b = ggml_get_rows(graph, ggml_reshape_2d(graph, token_b, 1, tdt_vocabulary), allowed);
    auto* duration_w = tdt_matrix(find, "joiner.duration_linear.weight", {width, tdt_durations, 1, 1});
    auto* duration_b = frontend_weight(find, "joiner.duration_linear.bias", {tdt_durations, 1, 1, 1});
    return {tdt_projection(graph, encoder, find, "joiner.encoder_proj", width), cropped_w,
            ggml_reshape_1d(graph, cropped_b, allowed->ne[0]), duration_w, duration_b};
}

inline std::array<ggml_tensor*, 3> build_tdt_logits(ggml_context* graph, const TdtJoiner& joiner,
                                                    ggml_tensor* projected) {
    auto* hidden = ggml_tanh(graph, ggml_add(graph, joiner.encoder, projected));
    auto* tokens = ggml_add(graph, ggml_mul_mat(graph, joiner.tokens, hidden), joiner.token_bias);
    auto* durations = ggml_add(graph, ggml_mul_mat(graph, joiner.durations, hidden), joiner.duration_bias);
    return {hidden, tokens, durations};
}

} // namespace core_tinyasr
