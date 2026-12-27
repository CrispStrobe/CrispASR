// cpu_conv_stem.h — the three convolutions in front of the encoder as one CPU operation.
//
//   (conv 3x3 stride 2, bias, GELU) three times, 1 -> C -> C -> C channels
//
// ggml_conv_2d writes its input out nine times first (im2col): 0.35 GB for 25 seconds of audio. Here every thread walks
// along the time axis and keeps the few frames that the next convolution needs, with the channels of one place next to
// each other.
//
// A ggml custom op, so only for graphs that run on the CPU backend.
#pragma once

#include "ggml.h"

#include "core/cpu_packed_conv1d.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace crisp_audio_stem {

// x -> x/2 * erfc(-x / sqrt 2), as ggml_gelu_erf computes it. No calls or branches: compilers vectorize loops over it.
inline float gelu_erf(float x) {
    // log(erfc(z)) + z^2 = log(t) + polynomial in t = 1 / (1 + z/2), Numerical Recipes 6.2
    constexpr float c[] = {0.17087277f,  -0.82215223f, 1.48851587f, -1.13520398f, 0.27886807f,
                           -0.18628806f, 0.09678418f,  0.37409196f, 1.00002368f,  -1.26551223f};
    const float magnitude = x < 0.0f ? -x : x, a = magnitude < 13.0f ? magnitude : 13.0f, h = 0.5f * a;
    const float t = 1.0f / (1.0f + a * (0.5f * 0.70710678118654752440f));
    float p = c[0];
    p = p * t + c[1];
    p = p * t + c[2];
    p = p * t + c[3];
    p = p * t + c[4];
    p = p * t + c[5];
    p = p * t + c[6];
    p = p * t + c[7];
    p = p * t + c[8];
    p = p * t + c[9];
    // exp(v), v <= 0: a power of two times a polynomial
    const float e = p - h * a, v = e > -87.0f ? e : -87.0f;
    const int32_t k = (int32_t)(v * 1.44269504f - 0.5f);
    const float r = (v - (float)k * 0.693359375f) - (float)k * -2.12194440e-4f;
    const float q =
        1.0f +
        r * (1.0f + r * (0.5f + r * (1.6666667e-1f + r * (4.1666667e-2f + r * (8.3333333e-3f + r * 1.3888889e-3f)))));
    const int32_t bits = (k + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof scale);
    const float erfc = t * (q * scale);
    return (x > 0.0f ? x : 0.0f) - h * erfc;
}

namespace detail {

inline void gelu_portable(float* x, std::size_t n) {
    for (std::size_t i = 0; i < n; i++)
        x[i] = gelu_erf(x[i]);
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx2,fma"))) inline void gelu_avx2(float* x, std::size_t n) {
    for (std::size_t i = 0; i < n; i++)
        x[i] = gelu_erf(x[i]);
}
__attribute__((target("avx512f"))) inline void gelu_avx512(float* x, std::size_t n) {
    for (std::size_t i = 0; i < n; i++)
        x[i] = gelu_erf(x[i]);
}
#endif

inline void gelu(float* x, std::size_t n) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    switch (core_cpu_conv1d::best_isa()) {
    case core_cpu_conv1d::Isa::avx512f:
        return gelu_avx512(x, n);
    case core_cpu_conv1d::Isa::avx2:
        return gelu_avx2(x, n);
    default:
        break;
    }
#endif
    gelu_portable(x, n);
}

inline int halved(int n) {
    return (n - 1) / 2 + 1; // kernel 3, stride 2, one zero on both sides
}

inline void to_floats(const ggml_tensor* t, int64_t first, int64_t n, float* out) {
    if (t->type == GGML_TYPE_F16)
        ggml_fp16_to_fp32_row((const ggml_fp16_t*)t->data + first, out, n);
    else
        std::copy_n((const float*)t->data + first, n, out);
}

// Kernels [3 time, 3 bins, in, C] as the weights of a product: 9 * in inputs, ordered by time, bin and channel.
inline void pack(core_cpu_conv1d::PackedConv1d& conv, const ggml_tensor* w, const ggml_tensor* b, int in, int C,
                 int n_threads) {
    conv = {};
    conv.kernel = 1;
    conv.input_channels = 9 * in;
    conv.output_channels = C;
    conv.isa = core_cpu_conv1d::best_isa();
    conv.width = core_cpu_conv1d::isa_width(conv.isa);
    conv.bias.resize((std::size_t)C);
    to_floats(b, 0, C, conv.bias.data());
    conv.weights.resize((std::size_t)C * 9 * in);
    const int W = conv.width;
    core_parallel::for_each_chunk(C / W, n_threads, [&](int begin, int end) {
        std::vector<float> kernel((std::size_t)9 * in);
        for (int out = begin * W; out < end * W; out++) {
            to_floats(w, (int64_t)out * 9 * in, (int64_t)9 * in, kernel.data());
            float* to = conv.weights.data() + (std::size_t)(out / W) * 9 * in * W + out % W;
            for (int c = 0; c < in; c++)
                for (int f = 0; f < 3; f++)
                    for (int t = 0; t < 3; t++)
                        to[(std::size_t)((t * 3 + f) * in + c) * W] = kernel[(std::size_t)((c * 3 + f) * 3 + t)];
        }
    });
}

} // namespace detail

struct ConvStem {
    int channels = 0;
    core_cpu_conv1d::PackedConv1d conv[3]; // the nine places times the channels of the input -> channels

    // Kernels [3 time, 3 bins, in, out] and biases; false if there are no SIMD tiles for this CPU or these weights.
    bool reset(ggml_tensor* const (&weights)[3], ggml_tensor* const (&biases)[3], int n_threads = 1) {
        channels = 0;
        if (core_cpu_conv1d::best_isa() == core_cpu_conv1d::Isa::scalar || !weights[0] || !biases[0])
            return false;
        const int64_t C = ggml_nelements(biases[0]);
        if (C % core_cpu_conv1d::isa_width(core_cpu_conv1d::best_isa()) != 0)
            return false;
        for (int i = 0; i < 3; i++) {
            const ggml_tensor *w = weights[i], *b = biases[i];
            const int64_t in = i == 0 ? 1 : C;
            const auto plain = [](const ggml_tensor* t) {
                return t && t->data && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32) && ggml_is_contiguous(t);
            };
            if (!plain(w) || !plain(b) || ggml_nelements(b) != C || w->ne[0] != 3 || w->ne[1] != 3 || w->ne[2] != in ||
                w->ne[3] != C)
                return false;
            detail::pack(conv[i], w, b, (int)in, (int)C, n_threads);
            conv[i].use_fused();
        }
        channels = (int)C;
        return true;
    }
};

namespace detail {

// The frames [begin, end) of one level: the spectrogram or the output of a convolution, [frame][bin][channel].
struct Walker {
    static constexpr int kPlaces = 64; // places computed together: enough to read the weights rarely, few enough for L2

    const ConvStem& stem;
    const float* mel; // [bin][frame]
    int bins[4], frames[4];
    struct Level {
        std::vector<float> data;
        int begin = 0, end = 0;
    } level[4]; // of the outputs, 1 to 3
    std::vector<float> patches;

    Walker(const ConvStem& s, int mel_bins, int mel_frames) : stem(s), mel(nullptr) {
        bins[0] = mel_bins, frames[0] = mel_frames;
        for (int i = 1; i < 4; i++)
            bins[i] = halved(bins[i - 1]), frames[i] = halved(frames[i - 1]);
    }

    void start(const float* chunk) {
        mel = chunk;
        for (Level& l : level)
            l.begin = l.end = 0;
    }

    // Drops the frames before `begin` and computes those up to `end`.
    const float* require(int i, int begin, int end) {
        Level& l = level[i];
        const std::size_t frame = (std::size_t)bins[i] * stem.channels;
        if (begin >= l.end) {
            l.begin = l.end = begin;
        } else if (begin > l.begin) {
            std::copy(l.data.begin() + (std::ptrdiff_t)((begin - l.begin) * frame),
                      l.data.begin() + (std::ptrdiff_t)((l.end - l.begin) * frame), l.data.begin());
            l.begin = begin;
        }
        if (l.data.size() < (end - l.begin) * frame)
            l.data.resize((end - l.begin) * frame);
        const int step = std::max(1, kPlaces / bins[i]);
        while (l.end < end) {
            const int n = std::min(step, end - l.end);
            float* to = l.data.data() + (l.end - l.begin) * frame;
            compute(i, l.end, n, to);
            l.end += n;
        }
        return l.data.data();
    }

    void compute(int i, int t0, int n, float* to) {
        const int in = i == 1 ? 1 : stem.channels, in_bins = bins[i - 1], in_frames = frames[i - 1];
        const int from_begin = std::max(0, 2 * t0 - 1), from_end = std::min(in_frames, 2 * (t0 + n));
        const float* from = i == 1 ? nullptr : require(i - 1, from_begin, from_end);
        const std::size_t places = (std::size_t)n * bins[i];
        if (patches.size() < places * 9 * in)
            patches.resize(places * 9 * in);
        float* p = patches.data();
        for (int t = t0; t < t0 + n; t++)
            for (int f = 0; f < bins[i]; f++)
                for (int tt = 2 * t - 1; tt <= 2 * t + 1; tt++)
                    for (int ff = 2 * f - 1; ff <= 2 * f + 1; ff++, p += in) {
                        const bool inside = tt >= 0 && tt < in_frames && ff >= 0 && ff < in_bins;
                        if (i == 1)
                            *p = inside ? mel[(std::size_t)ff * in_frames + tt] : 0.0f;
                        else if (inside)
                            std::memcpy(p, from + ((std::size_t)(tt - from_begin) * in_bins + ff) * in,
                                        in * sizeof(float));
                        else
                            std::memset(p, 0, in * sizeof(float));
                    }
        stem.conv[i - 1].run_rows(patches.data(), to, (int)places, 0, (int)places);
        gelu(to, places * stem.channels);
    }
};

// [frames, bins, 1, chunks] -> [bins/8 * C, frames/8, chunks], the bins of one channel next to each other
inline void stem_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const ConvStem& stem = *(const ConvStem*)userdata;
    const ggml_tensor* mel = dst->src[0];
    Walker walker(stem, (int)mel->ne[1], (int)mel->ne[0]);
    const int C = stem.channels, bins = walker.bins[3], frames = walker.frames[3];
    const int64_t total = dst->ne[1] * dst->ne[2];
    const int64_t begin = total * ith / nth, end = total * (ith + 1) / nth;
    const int step = std::max(1, Walker::kPlaces / bins);
    int64_t chunk = -1;
    for (int64_t i = begin; i < end;) {
        const int t = (int)(i % frames), n = (int)std::min<int64_t>(std::min(step, frames - t), end - i);
        if (i / frames != chunk) {
            chunk = i / frames;
            walker.start((const float*)((const char*)mel->data + chunk * mel->nb[3]));
        }
        const float* y = walker.require(3, t, t + n);
        for (int j = 0; j < n; j++) {
            float* to = (float*)((char*)dst->data + chunk * dst->nb[2] + (t + j) * dst->nb[1]);
            for (int f = 0; f < bins; f++, y += C)
                for (int c = 0; c < C; c++)
                    to[c * bins + f] = y[c];
        }
        i += n;
    }
}

} // namespace detail

// mel [frames, bins, 1, chunks] -> [bins/8 * C, frames/8, chunks]. `stem` must live as long as the graph.
inline ggml_tensor* apply(ggml_context* ctx, ggml_tensor* mel, const ConvStem& stem) {
    GGML_ASSERT(mel->type == GGML_TYPE_F32 && mel->ne[2] == 1 && ggml_is_contiguous(mel));
    int bins = (int)mel->ne[1], frames = (int)mel->ne[0];
    for (int i = 0; i < 3; i++)
        bins = detail::halved(bins), frames = detail::halved(frames);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, (int64_t)bins * stem.channels, frames, mel->ne[3], 1, &mel, 1,
                          detail::stem_op, GGML_N_TASKS_MAX, (void*)&stem);
}

} // namespace crisp_audio_stem
