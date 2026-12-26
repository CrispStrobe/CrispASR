// core/cpu_convnext.h — CPU ops for ConvNeXt-style 1-D blocks on [C, T] tensors
// (channels contiguous, one row per time step).
//
// ggml_conv_1d_dw wants [T, C]: a depthwise convolution on [C, T] data costs two
// transposes, a padding copy and an im2col that writes the input K times over.
// ggml_gelu_erf calls the scalar erff()
// for every element. In an encoder whose first stages run at the audio sample
// rate those two outweigh the arithmetic. The ops here work on the rows in place.
//
// They are ggml custom ops, so only for graphs that run on the CPU backend.

#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace core_cpu_convnext {

// GELU in its erf form, as ggml_gelu_erf computes it. erf(z) is z * P(z^2) / Q(z^2),
// fitted on |z| <= 4 to a relative 1e-9 and evaluated in double, so it rounds like
// erff(); beyond that erf is +-1 in single precision. A single-precision version was
// off by 1e-6, enough to shift the VibeVoice encoders' output measurably.
// Branch-free and in blocks of constant length, which gcc vectorizes at -O2.
inline void gelu_erf(const float* x, float* y, int64_t n) {
    constexpr double P[7] = {1.128379168145e+00, 1.669030996680e-01,  5.093846094977e-02, 2.956004916655e-03,
                             3.057591328603e-04, -2.886873461765e-07, -4.483993794373e-08};
    constexpr double Q[7] = {1.000000000000e+00, 4.812473929953e-01, 1.055585676590e-01, 1.349138154221e-02,
                             1.039862603067e-03, 4.100005926556e-05, -6.200882801737e-07};
    constexpr int kBlock = 16;
    auto block = [&](const float* in, float* out) {
        for (int i = 0; i < kBlock; i++) {
            float z = in[i] * 0.70710678118654752f;
            z = z < -4.0f ? -4.0f : z;
            z = z > 4.0f ? 4.0f : z;
            const double t = (double)z * z;
            const double p = (((((P[6] * t + P[5]) * t + P[4]) * t + P[3]) * t + P[2]) * t + P[1]) * t + P[0];
            const double q = (((((Q[6] * t + Q[5]) * t + Q[4]) * t + Q[3]) * t + Q[2]) * t + Q[1]) * t + Q[0];
            const float erf = (float)(z * p / q);
            out[i] = 0.5f * in[i] * (1.0f + erf);
        }
    };
    int64_t i = 0;
    for (; i + kBlock <= n; i += kBlock)
        block(x + i, y + i);
    if (i < n) {
        float rest[kBlock] = {};
        std::copy(x + i, x + n, rest);
        block(rest, rest);
        std::copy(rest, rest + (n - i), y + i);
    }
}

// Causal depthwise convolution, rows [t0, t1) of y[t][c] = bias[c] +
// sum_k kernel[c][k] * x[t - (K - 1 - k) * dilation][c]; x is zero before its start.
// `kernel_by_tap` is the kernel as [k][c]; `bias` may be null.
inline void causal_dw_conv(const float* x, const float* kernel_by_tap, const float* bias, float* y, int64_t channels,
                           int64_t taps, int64_t t0, int64_t t1, int64_t dilation = 1) {
    for (int64_t t = t0; t < t1; t++) {
        float* out = y + t * channels;
        if (bias)
            std::copy(bias, bias + channels, out);
        else
            std::fill(out, out + channels, 0.0f);
        for (int64_t k = std::max<int64_t>(0, taps - 1 - t / dilation); k < taps; k++) {
            const float* in = x + (t - (taps - 1 - k) * dilation) * channels;
            const float* w = kernel_by_tap + k * channels;
            for (int64_t c = 0; c < channels; c++)
                out[c] += w[c] * in[c];
        }
    }
}

// The same with the first and the last row repeated beyond the ends: y[t][c] = bias[c] +
// sum_k kernel[c][k] * x[clamp(t - left + k * dilation)][c].
inline void edge_dw_conv(const float* x, const float* kernel_by_tap, const float* bias, float* y, int64_t channels,
                         int64_t taps, int64_t frames, int64_t t0, int64_t t1, int64_t dilation, int64_t left) {
    for (int64_t t = t0; t < t1; t++) {
        float* out = y + t * channels;
        std::copy(bias, bias + channels, out);
        for (int64_t k = 0; k < taps; k++) {
            const int64_t at = std::min(std::max<int64_t>(0, t - left + k * dilation), frames - 1);
            const float* in = x + at * channels;
            const float* w = kernel_by_tap + k * channels;
            for (int64_t c = 0; c < channels; c++)
                out[c] += w[c] * in[c];
        }
    }
}

namespace detail {

inline void thread_range(int64_t n, int ith, int nth, int64_t& begin, int64_t& end) {
    begin = n * ith / nth;
    end = n * (ith + 1) / nth;
}

inline void gelu_erf_op(ggml_tensor* dst, const ggml_tensor* x, int ith, int nth, void*) {
    int64_t begin, end;
    thread_range(ggml_nrows(x), ith, nth, begin, end);
    const int64_t n = x->ne[0];
    gelu_erf((const float*)x->data + begin * n, (float*)dst->data + begin * n, (end - begin) * n);
}

// The kernel [K, 1, C] as [k][c].
inline std::vector<float> kernel_by_tap(const ggml_tensor* kernel, int64_t channels) {
    const int64_t taps = kernel->ne[0];
    std::vector<float> w((size_t)(channels * taps));
    for (int64_t c = 0; c < channels; c++)
        for (int64_t k = 0; k < taps; k++) {
            const int64_t i = c * taps + k;
            w[(size_t)(k * channels + c)] = kernel->type == GGML_TYPE_F16
                                                ? ggml_fp16_to_fp32(((const ggml_fp16_t*)kernel->data)[i])
                                                : ((const float*)kernel->data)[i];
        }
    return w;
}

inline void causal_dw_conv_op(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* kernel,
                              const ggml_tensor* bias, int ith, int nth, void* userdata) {
    const int64_t channels = x->ne[0], taps = kernel->ne[0];
    const std::vector<float> w = kernel_by_tap(kernel, channels);
    int64_t begin, end;
    thread_range(x->ne[1], ith, nth, begin, end);
    causal_dw_conv((const float*)x->data, w.data(), (const float*)bias->data, (float*)dst->data, channels, taps, begin,
                   end, (int64_t)(intptr_t)userdata);
}

inline void edge_dw_conv_op(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* kernel, const ggml_tensor* bias,
                            int ith, int nth, void* userdata) {
    const int64_t channels = x->ne[0], frames = x->ne[1];
    const std::vector<float> w = kernel_by_tap(kernel, channels);
    int64_t begin, end;
    thread_range(frames, ith, nth, begin, end);
    const int32_t packed = (int32_t)(intptr_t)userdata;
    edge_dw_conv((const float*)x->data, w.data(), (const float*)bias->data, (float*)dst->data, channels, kernel->ne[0],
                 frames, begin, end, packed & 0x3ff, packed >> 10);
}

} // namespace detail

inline ggml_tensor* gelu_erf(ggml_context* ctx, ggml_tensor* x) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    return ggml_map_custom1(ctx, x, detail::gelu_erf_op, GGML_N_TASKS_MAX, nullptr);
}

// True when causal_dw_conv() below takes this kernel [K, 1, C] and bias [C].
inline bool dw_conv_supported(const ggml_tensor* kernel, const ggml_tensor* bias) {
    return kernel && bias && (kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_F32) &&
           bias->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel) && ggml_is_contiguous(bias) &&
           ggml_nelements(kernel) == kernel->ne[0] * ggml_nelements(bias);
}

// x [C, T] -> [C, T].
inline ggml_tensor* causal_dw_conv(ggml_context* ctx, ggml_tensor* x, ggml_tensor* kernel, ggml_tensor* bias,
                                   int dilation = 1) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_n_dims(x) <= 2);
    GGML_ASSERT(dw_conv_supported(kernel, bias) && ggml_nelements(bias) == x->ne[0]);
    return ggml_map_custom3(ctx, x, kernel, bias, detail::causal_dw_conv_op, GGML_N_TASKS_MAX,
                            (void*)(intptr_t)dilation);
}

// x [C, T] -> [C, T], the first and the last row repeated beyond the ends, `left` rows of them before the start.
inline ggml_tensor* edge_dw_conv(ggml_context* ctx, ggml_tensor* x, ggml_tensor* kernel, ggml_tensor* bias,
                                 int dilation, int left) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_n_dims(x) <= 2);
    GGML_ASSERT(dw_conv_supported(kernel, bias) && ggml_nelements(bias) == x->ne[0]);
    GGML_ASSERT(dilation > 0 && dilation < 1024 && left >= 0 && left < (1 << 20));
    return ggml_map_custom3(ctx, x, kernel, bias, detail::edge_dw_conv_op, GGML_N_TASKS_MAX,
                            (void*)(intptr_t)(left << 10 | dilation));
}

} // namespace core_cpu_convnext
