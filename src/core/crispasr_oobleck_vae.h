// core/crispasr_oobleck_vae.h — ACE-Step 1.5 Turbo AutoencoderOobleck 1D Audio
// VAE decoder primitives & exact reference implementation (`acestep-vae`, MIT).
//
// Matches `ACE-Step/Ace-Step1.5` (`19671f406d603126926c1b7e2adc169acbcade22`):
//   - audio_channels = 2 (stereo), sampling_rate = 48000 Hz
//   - decoder_input_channels = 64, decoder_channels = 128
//   - channel_multiples = [1, 2, 4, 8, 16]
//   - downsampling_ratios = [2, 4, 4, 6, 10] (upsample order: [10, 6, 4, 4, 2],
//     total hop = 1920 -> 25 Hz latent frame rate)
//   - Snake1d activation (logscale=true): y = x + sin^2(exp(alpha)*x) / (exp(beta) + 1e-9)
//   - ConvTranspose1d(k=2*stride, stride=stride, padding=ceil(stride/2))
//   - 3 dilated residual units per block (dilations 1, 3, 9; k=7 then k=1)
//
// Zero external dependencies beyond C++17 standard headers; provides the exact
// math contract and shape/config metadata for the ggml graph port.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace core_oobleck_vae {

struct OobleckVaeConfig {
    int audio_channels = 2;
    int sampling_rate = 48000;
    int decoder_channels = 128;
    int decoder_input_channels = 64;
    std::vector<int> channel_multiples = {1, 2, 4, 8, 16};
    std::vector<int> downsampling_ratios = {2, 4, 4, 6, 10};

    int total_hop() const {
        int hop = 1;
        for (int r : downsampling_ratios)
            hop *= r;
        return hop;
    }

    // Decoder upsampling strides (reverse of downsampling_ratios).
    std::vector<int> upsampling_strides() const {
        return std::vector<int>(downsampling_ratios.rbegin(), downsampling_ratios.rend());
    }
};

// Channel-first 1D tensor `[C, T]`.
struct Tensor1D {
    int channels = 0;
    int length = 0;
    std::vector<float> data;

    Tensor1D() = default;
    Tensor1D(int c, int t, float fill = 0.0f) : channels(c), length(t), data((size_t)c * (size_t)t, fill) {}

    float& at(int c, int t) { return data[(size_t)c * (size_t)length + (size_t)t]; }
    float at(int c, int t) const { return data[(size_t)c * (size_t)length + (size_t)t]; }
};

struct Conv1dWeights {
    int out_ch = 0;
    int in_ch = 0;
    int kernel = 0;
    // Folded weight [out_ch, in_ch, kernel] (weight_norm folded at GGUF conversion).
    std::vector<float> weight;
    std::vector<float> bias; // optional: empty when no bias (e.g. decoder.conv2)
};

struct ConvTranspose1dWeights {
    int in_ch = 0;
    int out_ch = 0;
    int kernel = 0;
    // Folded weight [in_ch, out_ch, kernel] (PyTorch ConvTranspose1d layout).
    std::vector<float> weight;
    std::vector<float> bias;
};

struct Snake1dParams {
    std::vector<float> alpha; // [C]
    std::vector<float> beta;  // [C]
    bool logscale = true;
};

struct ResidualUnitWeights {
    int dilation = 1;
    Snake1dParams snake1;
    Conv1dWeights conv1; // k=7, pad=3*dilation
    Snake1dParams snake2;
    Conv1dWeights conv2; // k=1, pad=0
};

struct DecoderBlockWeights {
    int stride = 1;
    Snake1dParams snake1;
    ConvTranspose1dWeights conv_t1; // k=2*stride, stride=stride, pad=ceil(stride/2)
    ResidualUnitWeights res_unit1;  // dilation = 1
    ResidualUnitWeights res_unit2;  // dilation = 3
    ResidualUnitWeights res_unit3;  // dilation = 9
};

struct OobleckDecoderWeights {
    OobleckVaeConfig cfg;
    Conv1dWeights conv1; // [in_lat -> C_top, k=7]
    std::vector<DecoderBlockWeights> blocks;
    Snake1dParams final_snake;
    Conv1dWeights conv2; // [C_base -> audio_channels, k=7, no bias]
};

// Snake1d activation matching diffusers AutoencoderOobleck:
//   y = x + (1 / (b + 1e-9)) * sin^2(a * x)
// where a = exp(alpha), b = exp(beta) when logscale == true.
inline Tensor1D apply_snake1d(const Tensor1D& x, const Snake1dParams& p) {
    Tensor1D y(x.channels, x.length);
    for (int c = 0; c < x.channels; ++c) {
        const double a = p.logscale ? std::exp((double)p.alpha[(size_t)c]) : (double)p.alpha[(size_t)c];
        const double b = p.logscale ? std::exp((double)p.beta[(size_t)c]) : (double)p.beta[(size_t)c];
        const double inv_b = 1.0 / (b + 1e-9);
        for (int t = 0; t < x.length; ++t) {
            const double v = (double)x.at(c, t);
            const double s = std::sin(a * v);
            y.at(c, t) = (float)(v + inv_b * s * s);
        }
    }
    return y;
}

inline Tensor1D apply_conv1d(const Tensor1D& x, const Conv1dWeights& w, int pad, int dilation = 1) {
    const int t_out = x.length + 2 * pad - dilation * (w.kernel - 1);
    Tensor1D y(w.out_ch, t_out, 0.0f);
    for (int oc = 0; oc < w.out_ch; ++oc) {
        const double b = w.bias.empty() ? 0.0 : (double)w.bias[(size_t)oc];
        for (int to = 0; to < t_out; ++to) {
            double acc = b;
            for (int ic = 0; ic < w.in_ch; ++ic) {
                const size_t w_base = ((size_t)oc * (size_t)w.in_ch + (size_t)ic) * (size_t)w.kernel;
                for (int k = 0; k < w.kernel; ++k) {
                    const int ti = to - pad + k * dilation;
                    if (ti >= 0 && ti < x.length) {
                        acc += (double)w.weight[w_base + (size_t)k] * (double)x.at(ic, ti);
                    }
                }
            }
            y.at(oc, to) = (float)acc;
        }
    }
    return y;
}

// ConvTranspose1d matching PyTorch / diffusers AutoencoderOobleck:
//   padding = ceil(stride / 2) = (stride + 1) / 2
//   t_out = (t_in - 1) * stride - 2 * pad + kernel
inline Tensor1D apply_conv_transpose1d(const Tensor1D& x, const ConvTranspose1dWeights& w, int stride) {
    const int pad = (stride + 1) / 2;
    const int t_out = (x.length - 1) * stride - 2 * pad + w.kernel;
    Tensor1D y(w.out_ch, t_out, 0.0f);
    for (int oc = 0; oc < w.out_ch; ++oc) {
        const float b = w.bias.empty() ? 0.0f : w.bias[(size_t)oc];
        for (int to = 0; to < t_out; ++to)
            y.at(oc, to) = b;
    }
    for (int ic = 0; ic < w.in_ch; ++ic) {
        for (int ti = 0; ti < x.length; ++ti) {
            const double xv = (double)x.at(ic, ti);
            for (int oc = 0; oc < w.out_ch; ++oc) {
                const size_t w_base = ((size_t)ic * (size_t)w.out_ch + (size_t)oc) * (size_t)w.kernel;
                for (int k = 0; k < w.kernel; ++k) {
                    const int to = ti * stride + k - pad;
                    if (to >= 0 && to < t_out) {
                        y.at(oc, to) += (float)(xv * (double)w.weight[w_base + (size_t)k]);
                    }
                }
            }
        }
    }
    return y;
}

inline Tensor1D apply_residual_unit(const Tensor1D& x, const ResidualUnitWeights& ru) {
    Tensor1D h = apply_snake1d(x, ru.snake1);
    const int pad = ((ru.conv1.kernel - 1) * ru.dilation) / 2;
    h = apply_conv1d(h, ru.conv1, pad, ru.dilation);
    h = apply_snake1d(h, ru.snake2);
    h = apply_conv1d(h, ru.conv2, 0, 1);
    Tensor1D out(x.channels, x.length);
    for (size_t i = 0; i < x.data.size(); ++i)
        out.data[i] = x.data[i] + h.data[i];
    return out;
}

// Decode latent `[decoder_input_channels, T_lat]` -> `[audio_channels, T_lat * total_hop()]`.
// Returns empty Tensor1D if cancelled or invalid.
inline Tensor1D decode_oobleck_latents(const Tensor1D& latent, const OobleckDecoderWeights& dec,
                                       const std::function<bool()>& is_cancelled = nullptr) {
    if (latent.channels != dec.cfg.decoder_input_channels || latent.length <= 0)
        return {};
    if (is_cancelled && is_cancelled())
        return {};

    Tensor1D h = apply_conv1d(latent, dec.conv1, (dec.conv1.kernel - 1) / 2, 1);
    for (const auto& blk : dec.blocks) {
        if (is_cancelled && is_cancelled())
            return {};
        h = apply_snake1d(h, blk.snake1);
        h = apply_conv_transpose1d(h, blk.conv_t1, blk.stride);
        h = apply_residual_unit(h, blk.res_unit1);
        h = apply_residual_unit(h, blk.res_unit2);
        h = apply_residual_unit(h, blk.res_unit3);
    }
    if (is_cancelled && is_cancelled())
        return {};
    h = apply_snake1d(h, dec.final_snake);
    return apply_conv1d(h, dec.conv2, (dec.conv2.kernel - 1) / 2, 1);
}

} // namespace core_oobleck_vae
