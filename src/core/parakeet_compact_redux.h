#pragma once

#include "gguf.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace core_parakeet_redux {

// Deliberately validate the initial Redux profile, not arbitrary transcribe.cpp architectures.
inline constexpr int layers = 24, width = 1024, heads = 8, ffn = 4096, kernel = 9, channels = 256;
inline constexpr int hidden = 640, vocab = 8193, durations = 5;
inline constexpr int rate = 16000, mels = 128, fft = 512, win = 400, hop = 160;

struct Weight {
    const char* external;
    const char* native;
    ggml_type type;
    int64_t shape[4];
};

inline constexpr auto f32 = GGML_TYPE_F32, q8 = GGML_TYPE_Q8_0, tq = GGML_TYPE_TQ1_G128;

template <class Visit>
bool visit_weights(Visit&& visit) {
    constexpr Weight top[] = {
        {"enc.pre_encode.conv.0.weight", "encoder.pre.conv.0.weight", f32, {3, 3, 1, channels}},
        {"enc.pre_encode.conv.2.weight", "encoder.pre.conv.2.weight", f32, {3, 3, 1, channels}},
        {"enc.pre_encode.conv.3.weight", "encoder.pre.conv.3.weight", f32, {1, 1, channels, channels}},
        {"enc.pre_encode.conv.5.weight", "encoder.pre.conv.5.weight", f32, {3, 3, 1, channels}},
        {"enc.pre_encode.conv.6.weight", "encoder.pre.conv.6.weight", f32, {1, 1, channels, channels}},
        {"enc.pre_encode.out.weight", "encoder.pre.out.weight", q8, {4096, width, 1, 1}},
        {"enc.pre_encode.out.bias", "encoder.pre.out.bias", f32, {width, 1, 1, 1}},
        {"pred.embed.weight", "decoder.embed.weight", q8, {hidden, vocab, 1, 1}},
        {"joint.enc.weight", nullptr, q8, {width, hidden, 1, 1}},
        {"joint.enc.bias", nullptr, f32, {hidden, 1, 1, 1}},
        {"joint.pred.weight", nullptr, q8, {hidden, hidden, 1, 1}},
        {"joint.pred.bias", nullptr, f32, {hidden, 1, 1, 1}},
        {"joint.out.weight", nullptr, q8, {hidden, vocab + durations, 1, 1}},
        {"joint.out.bias", nullptr, f32, {vocab + durations, 1, 1, 1}},
    };
    for (const auto& w : top)
        if (!visit(w.external, w.native ? w.native : w.external, w.type, w.shape))
            return false;
    constexpr int convs[] = {0, 2, 3, 5, 6};
    constexpr int64_t conv_bias[] = {channels, 1, 1, 1};
    for (int conv : convs) {
        const auto suffix = "conv." + std::to_string(conv) + ".bias";
        if (!visit("enc.pre_encode." + suffix, "encoder.pre." + suffix, f32, conv_bias))
            return false;
    }

    constexpr Weight block[] = {
        {"ff1.linear1.weight", nullptr, tq, {width, ffn, 1, 1}},
        {"ff1.linear2.weight", nullptr, tq, {ffn, width, 1, 1}},
        {"ff2.linear1.weight", nullptr, tq, {width, ffn, 1, 1}},
        {"ff2.linear2.weight", nullptr, tq, {ffn, width, 1, 1}},
        {"attn.linear_q.weight", "attn.q.weight", tq, {width, width, 1, 1}},
        {"attn.linear_k.weight", "attn.k.weight", tq, {width, width, 1, 1}},
        {"attn.linear_v.weight", "attn.v.weight", tq, {width, width, 1, 1}},
        {"attn.linear_out.weight", "attn.out.weight", tq, {width, width, 1, 1}},
        {"attn.linear_pos.weight", "attn.pos.weight", tq, {width, width, 1, 1}},
        {"attn.pos_bias_u", nullptr, f32, {width / heads, heads, 1, 1}},
        {"attn.pos_bias_v", nullptr, f32, {width / heads, heads, 1, 1}},
        {"conv.pointwise1.weight", "conv.pw1.weight", tq, {width, 2 * width, 1, 1}},
        {"conv.pointwise2.weight", "conv.pw2.weight", tq, {width, width, 1, 1}},
        {"conv.depthwise.weight", "conv.dw.weight", f32, {kernel, 1, width, 1}},
    };
    constexpr const char* norms[] = {"norm_ff1", "norm_attn", "norm_conv", "norm_ff2", "norm_out", "conv.bn"};
    constexpr int64_t vector_shape[] = {width, 1, 1, 1};
    for (int i = 0; i < layers; ++i) {
        const auto index = std::to_string(i) + ".";
        const auto external = "enc.blocks." + index, native = "encoder.layers." + index;
        for (const auto& w : block)
            if (!visit(external + w.external, native + (w.native ? w.native : w.external), w.type, w.shape))
                return false;
        for (const auto* norm : norms)
            for (const auto* field : {".weight", ".bias"})
                if (!visit(external + norm + field, native + norm + field, f32, vector_shape))
                    return false;
        for (const auto* suffix : {"conv.bn.running_mean", "conv.bn.running_var"})
            if (!visit(external + suffix, native + suffix, f32, vector_shape))
                return false;
    }

    constexpr int64_t matrix[] = {hidden, 4 * hidden, 1, 1};
    constexpr int64_t bias[] = {4 * hidden, 1, 1, 1};
    for (int i = 0; i < 2; ++i) {
        const auto index = std::to_string(i) + ".";
        const auto external = "pred.lstm." + index, native = "decoder.lstm." + index;
        if (!visit(external + "Wx", native + "w_ih", q8, matrix) ||
            !visit(external + "Wh", native + "w_hh", q8, matrix) ||
            !visit(external + "bias", native + "b_ih", f32, bias))
            return false;
    }
    return true;
}

inline bool matches(const gguf_context* ctx) {
    const auto str_is = [&](const char* key, const char* expected) {
        const int64_t i = gguf_find_key(ctx, key);
        return i >= 0 && gguf_get_kv_type(ctx, i) == GGUF_TYPE_STRING &&
               std::strcmp(gguf_get_val_str(ctx, i), expected) == 0;
    };
    if (!str_is("general.architecture", "parakeet") || !str_is("stt.variant", "tdt-0.6b-redux") ||
        !str_is("stt.frontend.type", "mel") || !str_is("tokenizer.ggml.model", "bpe") ||
        !str_is("stt.parakeet.head_kind", "tdt") || !str_is("stt.frontend.window", "hann") ||
        !str_is("stt.frontend.normalize", "per_feature") || !str_is("stt.parakeet.joint.activation", "relu") ||
        !str_is("stt.parakeet.encoder.att_context_style", "regular") ||
        !str_is("stt.parakeet.encoder.conv_norm_type", "batch_norm") || gguf_get_n_tensors(ctx) != 697)
        return false;

    // Refuse hybrid metadata rather than letting native CrispASR overrides reinterpret the validated foreign profile.
    for (int64_t i = 0; i < gguf_get_n_kv(ctx); ++i) {
        const char* key = gguf_get_key(ctx, i);
        if (std::strncmp(key, "parakeet.", 9) == 0 || std::strncmp(key, "haas.", 5) == 0)
            return false;
    }

    constexpr struct { const char* key; uint32_t value; } integers[] = {
        {"stt.parakeet.encoder.n_layers", layers}, {"stt.parakeet.encoder.d_model", width},
        {"stt.parakeet.encoder.n_heads", heads}, {"stt.parakeet.encoder.d_ff", ffn},
        {"stt.parakeet.encoder.conv_kernel", kernel}, {"stt.parakeet.encoder.subsampling_factor", 8},
        {"stt.parakeet.encoder.subsampling_channels", channels},
        {"stt.parakeet.predictor.hidden", hidden}, {"stt.parakeet.predictor.n_layers", 2},
        {"stt.parakeet.predictor.vocab", vocab}, {"tokenizer.ggml.blank_token_id", vocab - 1},
        {"stt.parakeet.joint.hidden", hidden}, {"stt.parakeet.joint.num_extra_outputs", durations},
        {"stt.parakeet.tdt.max_symbols", 10}, {"stt.frontend.sample_rate", rate},
        {"stt.frontend.num_mels", mels}, {"stt.frontend.n_fft", fft},
        {"stt.frontend.win_length", win}, {"stt.frontend.hop_length", hop},
    };
    for (const auto& kv : integers) {
        const int64_t i = gguf_find_key(ctx, kv.key);
        if (i < 0 || gguf_get_kv_type(ctx, i) != GGUF_TYPE_UINT32 || gguf_get_val_u32(ctx, i) != kv.value)
            return false;
    }
    for (const char* key : {"stt.parakeet.encoder.xscaling", "stt.parakeet.encoder.use_bias"}) {
        const int64_t i = gguf_find_key(ctx, key);
        if (i < 0 || gguf_get_kv_type(ctx, i) != GGUF_TYPE_BOOL || gguf_get_val_bool(ctx, i))
            return false;
    }
    constexpr struct {
        const char* key;
        int32_t value;
    } contexts[] = {
        {"stt.parakeet.encoder.att_context_left", -1},
        {"stt.parakeet.encoder.att_context_right", -1},
        {"stt.parakeet.encoder.conv_context_left", (kernel - 1) / 2},
        {"stt.parakeet.encoder.conv_context_right", (kernel - 1) / 2},
    };
    for (const auto& kv : contexts) {
        const int64_t i = gguf_find_key(ctx, kv.key);
        if (i < 0 || gguf_get_kv_type(ctx, i) != GGUF_TYPE_INT32 || gguf_get_val_i32(ctx, i) != kv.value)
            return false;
    }
    constexpr struct {
        const char* key;
        float value;
    } floats[] = {
        {"stt.frontend.pre_emphasis", 0.97f},
        {"stt.frontend.f_min", 0.0f},
        {"stt.frontend.f_max", rate / 2.0f},
    };
    for (const auto& kv : floats) {
        const int64_t i = gguf_find_key(ctx, kv.key);
        if (i < 0 || gguf_get_kv_type(ctx, i) != GGUF_TYPE_FLOAT32 || gguf_get_val_f32(ctx, i) != kv.value)
            return false;
    }
    const int64_t tokens = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    if (tokens < 0 || gguf_get_kv_type(ctx, tokens) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(ctx, tokens) != GGUF_TYPE_STRING || gguf_get_arr_n(ctx, tokens) != vocab)
        return false;
    const int64_t td = gguf_find_key(ctx, "stt.parakeet.tdt.durations");
    if (td < 0 || gguf_get_kv_type(ctx, td) != GGUF_TYPE_ARRAY || gguf_get_arr_n(ctx, td) != durations)
        return false;
    const auto type = gguf_get_arr_type(ctx, td);
    if (type != GGUF_TYPE_INT32 && type != GGUF_TYPE_UINT32)
        return false;
    constexpr uint32_t expected[] = {0, 1, 2, 3, 4};
    if (std::memcmp(gguf_get_arr_data(ctx, td), expected, sizeof(expected)) != 0)
        return false;

    return visit_weights([&](const std::string& name, const std::string&, ggml_type type, const int64_t* shape) {
        const int64_t i = gguf_find_tensor(ctx, name.c_str());
        return i >= 0 && gguf_get_tensor_type(ctx, i) == type &&
               std::equal(shape, shape + 4, gguf_get_tensor_ne(ctx, i));
    });
}

} // namespace core_parakeet_redux
