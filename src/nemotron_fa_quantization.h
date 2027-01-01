#pragma once

#include <string_view>

namespace nemotron_fa {

// Versioned candidate recipe: no row fallback, no adapter or head quantization.
// GGML dimensions are input width first, unlike Safetensors/PyTorch.
inline constexpr const char* encoder_quantization_key = "nemotron-fa-reference.encoder_quantization";
inline constexpr const char* encoder_q8_recipe = "encoder-q8_0-v1";
inline constexpr const char* encoder_q4_recipe = "encoder-q4_k-v1";
inline constexpr int encoder_quant_matrix_count = 32 * 4;

struct encoder_matrix_shape {
    int in = 0;
    int out = 0;
};

inline encoder_matrix_shape encoder_quant_matrix(std::string_view name) {
    constexpr std::string_view prefix = "enc.layers.";
    if (name.substr(0, prefix.size()) != prefix)
        return {};
    name.remove_prefix(prefix.size());
    const auto dot = name.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot > 2 || (dot > 1 && name[0] == '0'))
        return {};
    int layer = 0;
    for (char c : name.substr(0, dot)) {
        if (c < '0' || c > '9')
            return {};
        layer = 10 * layer + c - '0';
    }
    if (layer >= 32)
        return {};
    const auto leaf = name.substr(dot + 1);
    if (leaf == "attn.w_qkv.weight")
        return {1280, 3840};
    if (leaf == "attn.out_proj.weight")
        return {1280, 1280};
    if (leaf == "ffn.net.0.weight")
        return {1280, 5120};
    if (leaf == "ffn.net.3.weight")
        return {5120, 1280};
    return {};
}

} // namespace nemotron_fa
