// src/core/hifigan.h -- Shared HiFi-GAN vocoder primitive for ggml graphs.
//
// Converts mel spectrograms to PCM waveforms using the standard HiFi-GAN
// architecture: conv_pre -> (upsample + MRF resblocks) x N -> conv_post.
//
// Used by:
//   - SpeechT5 TTS  (section 132) -- 80-bin mel, rates [4,4,4,4], 16 kHz
//   - FastPitch      (section 133) -- 80-bin mel, rates [8,8,2,2], 22 kHz
//
// Architecture:
//   1. Optional normalize: x = (x - mean) / scale
//   2. conv_pre: Conv1d(mel_dim, upsample_initial_ch, k=7, s=1, p=3)
//   3. For each upsample stage i:
//        h = LeakyReLU(h, slope)
//        h = ConvTranspose1d(ch_i, ch_{i+1}, k=K_i, s=R_i, p=(K-R)/2)
//        res = sum of resblocks / num_kernels
//      Each resblock has num_dilations sub-blocks:
//        for d in dilations:
//          residual = h
//          h = LeakyReLU(h, slope) -> Conv1d(ch, ch, k, d=d, p=d*(k-1)/2)
//          h = LeakyReLU(h, slope) -> Conv1d(ch, ch, k, d=1, p=(k-1)/2)
//          h = h + residual
//   4. h = LeakyReLU(h, final slope)
//   5. h = Conv1d(ch_last, 1, k=7, s=1, p=3)
//   6. h = tanh(h)
//
// All weight-norm is pre-fused in the GGUF tensors. Convolutions use
// ggml_conv_1d (stride-1 dilated) and ggml_conv_transpose_1d (upsampling), with activations as (T, C). A caller that
// passes a usable PackedConvs gets tiled convolutions on (C, T) activations instead: twice as fast on a CPU.
// Weight tensor layout: GGUF stores (out_ch, in_ch, kernel) = ggml (ne0=kernel,
// ne1=in_ch, ne2=out_ch) which is what ggml_conv_1d expects.

#pragma once

#include "conv.h"
#include "core/cpu_conv1d_op.h"
#include "core/cpu_leaky_relu.h"
#include "core/dac_decoder.h" // core_dac::fastconv_cache (shared FASTCONV)
#include "ggml.h"

#include <cassert>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace core_hifigan {

// ── Hyperparameters (read from GGUF KV) ────────────────────────────

struct hparams {
    int model_in_dim = 80;
    int upsample_initial_ch = 512;
    float leaky_relu_slope = 0.1f;
    // Before conv_post. HiFi-GAN calls leaky_relu(x) there without its slope, which is PyTorch's
    // default. A wrong one adds a constant offset and changes the level; the words stay readable.
    float final_leaky_relu_slope = 0.01f;
    bool normalize_before = true;

    std::vector<int> upsample_rates;                       // e.g. [4,4,4,4]
    std::vector<int> upsample_kernel_sizes;                // e.g. [8,8,8,8]
    std::vector<int> resblock_kernel_sizes;                // e.g. [3,7,11]
    std::vector<std::vector<int>> resblock_dilation_sizes; // e.g. [[1,3,5],[1,3,5],[1,3,5]]

    int num_upsamples() const { return (int)upsample_rates.size(); }
    int num_kernels() const { return (int)resblock_kernel_sizes.size(); }

    // Channel count after upsample stage i (0-indexed).
    int channels_at(int i) const { return upsample_initial_ch >> (i + 1); }
};

// ── Tensor name lookup helper ──────────────────────────────────────

static inline ggml_tensor* T(const std::map<std::string, ggml_tensor*>& m, const std::string& name) {
    auto it = m.find(name);
    return (it != m.end()) ? it->second : nullptr;
}

// ── LeakyReLU for ggml (alpha < 1) ──────────────────────────────

static inline ggml_tensor* leaky_relu(ggml_context* ctx, ggml_tensor* x, float slope, bool on_cpu) {
    // LeakyReLU(x) = max(x, slope * x) = x * (x > 0 ? 1 : slope)
    return core_cpu_leaky_relu::leaky_relu(ctx, x, slope, on_cpu);
}

// ── Conv1d helper (stride=1, with dilation + padding) ──────────────
//
// weight: (out_ch, in_ch, kernel) stored as ggml (kernel, in_ch, out_ch)
// bias:   (out_ch,) or nullptr
// Input x: (in_ch, T)
// Output:  (out_ch, T') where T' depends on padding.

static inline ggml_tensor* conv1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias, int stride,
                                  int padding, int dilation) {
    // ggml_conv_1d signature: (a=weight, b=input, stride, padding, dilation)
    // Input x: (T, C_in), output y: (T_out, C_out)
    ggml_tensor* y = ggml_conv_1d(ctx, weight, x, stride, padding, dilation);
    if (bias) {
        // bias is (C_out,). Reshape to (1, C_out) for broadcast over T (ne[0]).
        ggml_tensor* b = ggml_reshape_2d(ctx, bias, 1, (int)bias->ne[0]);
        y = ggml_add(ctx, y, b);
    }
    return y;
}

// FASTCONV overload (docs/perf-sweep/PLAN.md): use the baked-F32 kernel from the
// shared cache so the fork's per-graph F16→F32 cast becomes a no-op. Time-major
// layout here (x is (T,C_in)) so the k=1→matmul trick doesn't apply, but killing
// the cast is the main win. `fc == nullptr`/disabled → identical to the legacy
// path above (clean A/B gate). Used by the HiFi-GAN family (fastpitch, speecht5,
// bananamind); each bakes its vocoder conv kernels and passes &fc.
static inline ggml_tensor* conv1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias, int stride,
                                  int padding, int dilation, const core_dac::fastconv_cache* fc) {
    ggml_tensor* w = (fc && fc->enabled) ? fc->get(weight) : weight;
    ggml_tensor* y = ggml_conv_1d(ctx, w, x, stride, padding, dilation);
    if (bias) {
        ggml_tensor* b = ggml_reshape_2d(ctx, bias, 1, (int)bias->ne[0]);
        y = ggml_add(ctx, y, b);
    }
    return y;
}

// ── ConvTranspose1d helper ─────────────────────────────────────────
//
// weight: (in_ch, out_ch, kernel) stored as ggml (kernel, out_ch, in_ch)
// w_perm: (in_ch, kernel*out_ch) pre-permuted weight for decomposed path,
//         or nullptr to use the old ggml_conv_transpose_1d path.
// For ggml_conv_transpose_1d: (a=weight, b=input, stride, padding, dilation)
// PyTorch padding = (kernel - stride) / 2

static inline ggml_tensor* conv_transpose_1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight,
                                             ggml_tensor* w_perm, ggml_tensor* bias, int stride, int padding) {
    if (w_perm) {
        // The HiFi-GAN forward() pipeline is time-major: every ggml_conv_1d here
        // produces (T, C) (ne0=time, ne1=channel). The decomposed transpose-conv
        // must therefore use the time-first variant — convt1d_decomp (channel-major)
        // would mul_mat w_perm[IC,K*OC] against x whose ne0 is T, not IC, and abort
        // on the shape check. Symmetric crop matches the old conv_transpose path.
        const int K = (int)weight->ne[0];
        return core_convt::convt1d_decomp_tf(ctx, x, w_perm, bias, stride, K, padding, padding);
    }
    // Old path — stable, works on CPU without the col2im op.
    ggml_tensor* y = ggml_conv_transpose_1d(ctx, weight, x, stride, 0 /*p0*/, 1);
    // Trim padding from both ends: crop from [padding .. T_out - padding]
    if (padding > 0) {
        int64_t T_out = y->ne[0];
        int64_t C_out = y->ne[1];
        int64_t T_trimmed = T_out - 2 * padding;
        // Use ggml_view_2d to crop the time dimension
        y = ggml_view_2d(ctx, y, T_trimmed, C_out,
                         y->nb[1],                        // row stride (bytes per row)
                         padding * ggml_element_size(y)); // offset: skip first 'padding' elements
        y = ggml_cont(ctx, y);
    }
    if (bias) {
        ggml_tensor* b = ggml_reshape_2d(ctx, bias, 1, (int)bias->ne[0]);
        y = ggml_add(ctx, y, b);
    }
    return y;
}

// ── Resblock forward ──────────────────────────────────────────────
//
// One HiFi-GAN resblock: num_dilations sub-blocks, each with 2 conv layers.
//   for d in dilations:
//     residual = x
//     x = LeakyReLU(x) -> Conv1d(x, k, d) -> LeakyReLU -> Conv1d(x, k, 1)
//     x = x + residual
//
// x is (T, C), or (C, T) if `convs` is given and usable.

static inline ggml_tensor* resblock_forward(ggml_context* ctx, ggml_tensor* x,
                                            const std::map<std::string, ggml_tensor*>& tensors,
                                            const std::string& prefix, int kernel_size,
                                            const std::vector<int>& dilations, float slope,
                                            const core_dac::fastconv_cache* fc = nullptr,
                                            core_cpu_conv1d::PackedConvs* convs = nullptr) {
    const bool tiled = convs && convs->usable();
    const auto conv = [&](ggml_tensor* in, ggml_tensor* w, ggml_tensor* b, int pad, int dilation) {
        return tiled ? convs->conv1d(ctx, in, w, b, pad, dilation) : conv1d(ctx, in, w, b, 1, pad, dilation, fc);
    };
    for (int d = 0; d < (int)dilations.size(); d++) {
        ggml_tensor* residual = x;

        // First conv: dilated
        x = leaky_relu(ctx, x, slope, tiled);
        std::string c1w = prefix + ".convs1." + std::to_string(d) + ".weight";
        std::string c1b = prefix + ".convs1." + std::to_string(d) + ".bias";
        int pad1 = dilations[d] * (kernel_size - 1) / 2;
        x = conv(x, T(tensors, c1w), T(tensors, c1b), pad1, dilations[d]);

        // Second conv: dilation=1
        x = leaky_relu(ctx, x, slope, tiled);
        std::string c2w = prefix + ".convs2." + std::to_string(d) + ".weight";
        std::string c2b = prefix + ".convs2." + std::to_string(d) + ".bias";
        int pad2 = (kernel_size - 1) / 2;
        x = conv(x, T(tensors, c2w), T(tensors, c2b), pad2, 1);

        // Residual connection
        x = ggml_add(ctx, x, residual);
    }
    return x;
}

// ── FASTCONV kernel collection ─────────────────────────────────────
//
// Every conv kernel that forward() routes through conv1d(), i.e. exactly the set
// a fastconv_cache should bake. The ups.* kernels are deliberately EXCLUDED:
// they go through conv_transpose_1d, which the cache does not serve, so baking
// them would allocate F32 copies nothing ever reads.
//
// Usage (per backend, at vocoder load):
//   ctx->voc_fc.bake(backend, core_hifigan::collect_fastconv_kernels(tensors, "voc", hp), on);
//   ... core_hifigan::forward(g, mel, tensors, "voc", hp, ups_w_perm, &ctx->voc_fc);

static inline std::vector<ggml_tensor*> collect_fastconv_kernels(const std::map<std::string, ggml_tensor*>& tensors,
                                                                 const std::string& prefix, const hparams& hp) {
    std::vector<ggml_tensor*> out;
    out.push_back(T(tensors, prefix + ".conv_pre.weight"));
    out.push_back(T(tensors, prefix + ".conv_post.weight"));

    for (int i = 0; i < hp.num_upsamples(); i++) {
        for (int j = 0; j < hp.num_kernels(); j++) {
            const int rb_idx = i * hp.num_kernels() + j;
            const std::string rb_prefix = prefix + ".resblocks." + std::to_string(rb_idx);
            const std::vector<int>& dils = (j < (int)hp.resblock_dilation_sizes.size()) ? hp.resblock_dilation_sizes[j]
                                                                                        : hp.resblock_dilation_sizes[0];
            for (int d = 0; d < (int)dils.size(); d++) {
                out.push_back(T(tensors, rb_prefix + ".convs1." + std::to_string(d) + ".weight"));
                out.push_back(T(tensors, rb_prefix + ".convs2." + std::to_string(d) + ".weight"));
            }
        }
    }
    return out; // nulls / non-F16 are skipped by fastconv_cache::bake()
}

// ── Full HiFi-GAN forward pass ──────────────────────────────────

// Build the ggml graph for HiFi-GAN vocoder inference.
//
// mel: (num_mel_bins, T_mel) F32, transposed mel spectrogram (channels-first)
//      The caller is responsible for transposing from (T, mel_bins) if needed.
// tensors: map of GGUF tensor name -> ggml_tensor*
// prefix: tensor name prefix (e.g. "voc" for "voc.conv_pre.weight")
// hp: hyperparameters
// ups_w_perm: pre-permuted upsample weights [IC, K*OC] for each stage,
//             or empty to use the old conv_transpose_1d path. When
//             provided, must have hp.num_upsamples() elements (nullptr
//             entries fall back to the old path for that stage).
// convs: tiled convolutions for graphs on a CPU. Used if usable().
//
// Returns: (1, T_audio) F32, mono waveform in [-1, 1].

static inline ggml_tensor* forward(ggml_context* ctx, ggml_tensor* mel,
                                   const std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix,
                                   const hparams& hp, const std::vector<ggml_tensor*>& ups_w_perm = {},
                                   const core_dac::fastconv_cache* fc = nullptr,
                                   core_cpu_conv1d::PackedConvs* convs = nullptr) {
    const bool tiled = convs && convs->usable();
    ggml_tensor* x = mel;

    // Optional normalization: (mel - mean) / scale
    // Input x is (T, C) in ggml convention. mean/scale are (C,).
    if (hp.normalize_before) {
        ggml_tensor* mean = T(tensors, prefix + ".mean");
        ggml_tensor* scale = T(tensors, prefix + ".scale");
        if (mean && scale) {
            // Reshape to (1, C) so it broadcasts over T (ne[0]):
            // sub((T, C), (1, C)) → 1 divides T ✓, C == C ✓
            ggml_tensor* m = ggml_repeat(ctx, ggml_reshape_2d(ctx, mean, 1, (int)mean->ne[0]), x);
            ggml_tensor* s = ggml_repeat(ctx, ggml_reshape_2d(ctx, scale, 1, (int)scale->ne[0]), x);
            x = ggml_div(ctx, ggml_sub(ctx, x, m), s);
        }
    }

    // conv_pre: Conv1d(mel_dim, init_ch, k=7, s=1, p=3)
    ggml_tensor* pre_w = T(tensors, prefix + ".conv_pre.weight");
    ggml_tensor* pre_b = T(tensors, prefix + ".conv_pre.bias");
    if (tiled)
        x = convs->conv1d(ctx, ggml_cont(ctx, ggml_transpose(ctx, x)), pre_w, pre_b, 3); // (C, T) from here on
    else
        x = conv1d(ctx, x, pre_w, pre_b, 1, 3, 1, fc);

    // Upsample stages
    for (int i = 0; i < hp.num_upsamples(); i++) {
        x = leaky_relu(ctx, x, hp.leaky_relu_slope, tiled);

        int rate = hp.upsample_rates[i];
        int ksize = hp.upsample_kernel_sizes[i];
        int pad = (ksize - rate) / 2;

        std::string ups_w = prefix + ".ups." + std::to_string(i) + ".weight";
        std::string ups_b = prefix + ".ups." + std::to_string(i) + ".bias";
        ggml_tensor* wp = (i < (int)ups_w_perm.size()) ? ups_w_perm[i] : nullptr;
        if (tiled && convs->can_transpose(T(tensors, ups_w), rate)) {
            x = convs->conv_transpose_1d(ctx, x, T(tensors, ups_w), T(tensors, ups_b), rate, pad, pad);
        } else if (tiled && wp) {
            x = core_convt::convt1d_decomp(ctx, x, wp, T(tensors, ups_b), rate, ksize, pad, pad);
        } else {
            if (tiled)
                x = ggml_cont(ctx, ggml_transpose(ctx, x));
            x = conv_transpose_1d(ctx, x, T(tensors, ups_w), wp, T(tensors, ups_b), rate, pad);
            if (tiled)
                x = ggml_cont(ctx, ggml_transpose(ctx, x));
        }

        // MRF: sum of resblocks / num_kernels
        ggml_tensor* res_sum = nullptr;
        for (int j = 0; j < hp.num_kernels(); j++) {
            int rb_idx = i * hp.num_kernels() + j;
            std::string rb_prefix = prefix + ".resblocks." + std::to_string(rb_idx);
            int rb_kernel = hp.resblock_kernel_sizes[j];
            const std::vector<int>& rb_dilations = (j < (int)hp.resblock_dilation_sizes.size())
                                                       ? hp.resblock_dilation_sizes[j]
                                                       : hp.resblock_dilation_sizes[0];

            ggml_tensor* rb_out =
                resblock_forward(ctx, x, tensors, rb_prefix, rb_kernel, rb_dilations, hp.leaky_relu_slope, fc, convs);
            if (res_sum == nullptr) {
                res_sum = rb_out;
            } else {
                res_sum = ggml_add(ctx, res_sum, rb_out);
            }
        }
        // Average
        x = ggml_scale(ctx, res_sum, 1.0f / hp.num_kernels());
    }

    // Final activation + conv_post + tanh
    x = leaky_relu(ctx, x, hp.final_leaky_relu_slope, tiled);
    if (tiled)
        x = ggml_cont(ctx, ggml_transpose(ctx, x));
    x = conv1d(ctx, x, T(tensors, prefix + ".conv_post.weight"), T(tensors, prefix + ".conv_post.bias"), 1, 3, 1, fc);
    x = ggml_tanh(ctx, x);

    return x;
}

} // namespace core_hifigan
