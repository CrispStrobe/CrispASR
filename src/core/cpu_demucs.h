// core/cpu_demucs.h: the U-Net layers of Demucs on the CPU, with the channels of one place next to each other.
//
// The frequency branch treats every band alone except in the convolutions along the frequency axis, so a whole layer runs
// band by band in the cache: gather the K input bands of one output band, 1x1 convolution, GELU, the dilated residual
// convolutions, 1x1 convolution, GLU. As ggml operations every step went through the memory of all bands, and each
// convolution copied its input into patches first. The time branch is one long band; there the threads share the frames.
//
// The convolutions are the tiles of core/cpu_packed_conv1d.h. The operations at the end are ggml custom ops, so only for
// graphs that run on the CPU backend.
#pragma once

#include "ggml.h"

#include "core/cpu_conv2d_op.h"
#include "core/cpu_convnext.h" // gelu_erf
#include "core/cpu_lanes.h"
#include "core/cpu_ops.h"
#include "core/cpu_packed_conv1d.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace core_cpu_demucs {

using core_cpu_conv1d::PackedConv1d;

namespace detail {

template <class V> CRISPASR_LANES_INLINE void sigmoid(V& y, const V& x) {
    // e / (1 + e) of -|x|; from there 1 - that for positive x, without a comparison: (|x| + x) / 2|x| would divide by zero
    V size, e;
    core_cpu_lanes::absolute(size, x);
    const V negative = 0.0f - size;
    core_cpu_lanes::exp_nonpositive(e, negative);
    const V low = e / (1.0f + e);
    y = x < 0.0f ? low : 1.0f - low;
}

struct Glu {
    const float* x;     // [T][2 C]
    float* y;           // [T][C]
    int64_t begin, end; // frames
    int64_t channels;
    const float *mul, *add; // [2 C], applied to x first
    const float* scale;     // [C]: y += scale * GLU, or null: y = GLU
};

template <class V> CRISPASR_LANES_INLINE void glu(const Glu& p) {
    constexpr int64_t W = sizeof(V) / sizeof(float);
    const int64_t C = p.channels;
    for (int64_t t = p.begin; t < p.end; t++) {
        const float* x = p.x + t * 2 * C;
        float* y = p.y + t * C;
        for (int64_t c = 0; c < C; c += W) {
            const int64_t n = std::min(W, C - c), bytes = n * (int64_t)sizeof(float);
            V a, b, m0, m1, a0, a1, s, old, gate;
            if (n == W) {
                core_cpu_lanes::load(a, x + c), core_cpu_lanes::load(b, x + C + c);
                core_cpu_lanes::load(m0, p.mul + c), core_cpu_lanes::load(m1, p.mul + C + c);
                core_cpu_lanes::load(a0, p.add + c), core_cpu_lanes::load(a1, p.add + C + c);
            } else {
                a = b = m0 = m1 = a0 = a1 = V{};
                std::memcpy(&a, x + c, bytes), std::memcpy(&b, x + C + c, bytes);
                std::memcpy(&m0, p.mul + c, bytes), std::memcpy(&m1, p.mul + C + c, bytes);
                std::memcpy(&a0, p.add + c, bytes), std::memcpy(&a1, p.add + C + c, bytes);
            }
            const V gate_in = b * m1 + a1;
            sigmoid(gate, gate_in);
            V out = (a * m0 + a0) * gate;
            if (p.scale) {
                s = old = V{};
                std::memcpy(&s, p.scale + c, bytes), std::memcpy(&old, y + c, bytes);
                out = old + s * out;
            }
            std::memcpy(y + c, &out, bytes);
        }
    }
}

struct Sums {
    const float* x; // [T][stride], of which `channels` count
    int64_t begin, end, channels, stride;
    double mean; // the squares are of x - mean
    double sum, squares;
};

template <class V> CRISPASR_LANES_INLINE void sums(Sums& p) {
    constexpr int64_t W = sizeof(V) / sizeof(float);
    p.sum = p.squares = 0.0;
    const V mean = V{} + (float)p.mean;
    for (int64_t t = p.begin; t < p.end; t++) {
        const float* x = p.x + t * p.stride;
        V sum = V{}, squares = V{};
        for (int64_t c = 0; c < p.channels; c += W) {
            V v = mean;
            std::memcpy(&v, x + c, std::min(W, p.channels - c) * (int64_t)sizeof(float));
            const V d = v - mean;
            sum += d;
            squares += d * d;
        }
        float s[W], q[W];
        std::memcpy(s, &sum, sizeof(V)), std::memcpy(q, &squares, sizeof(V));
        for (int64_t i = 0; i < W; i++)
            p.sum += s[i], p.squares += q[i];
    }
}

inline void glu_any(const Glu& p) {
    glu<core_cpu_lanes::Lanes4>(p);
}
inline void sums_any(Sums& p) {
    sums<core_cpu_lanes::Lanes4>(p);
}
#if CRISPASR_LANES_X86
__attribute__((target("avx2,fma"))) inline void glu_avx2(const Glu& p) {
    glu<core_cpu_lanes::Lanes8>(p);
}
__attribute__((target("avx512f"))) inline void glu_avx512(const Glu& p) {
    glu<core_cpu_lanes::Lanes16>(p);
}
__attribute__((target("avx2,fma"))) inline void sums_avx2(Sums& p) {
    sums<core_cpu_lanes::Lanes8>(p);
}
__attribute__((target("avx512f"))) inline void sums_avx512(Sums& p) {
    sums<core_cpu_lanes::Lanes16>(p);
}
#endif

struct Kernels {
    void (*glu)(const Glu&) = glu_any;
    void (*sums)(Sums&) = sums_any;
};

inline const Kernels& kernels() {
    static const Kernels chosen = [] {
        Kernels k;
#if CRISPASR_LANES_X86
        if (__builtin_cpu_supports("avx512f"))
            k.glu = glu_avx512, k.sums = sums_avx512;
        else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
            k.glu = glu_avx2, k.sums = sums_avx2;
#endif
        return k;
    }();
    return chosen;
}

inline float* room(std::vector<float>& v, int64_t n) {
    if ((int64_t)v.size() < n)
        v.resize((std::size_t)n);
    return v.data();
}

} // namespace detail

// How the frames [0, n) are shared: all in the calling thread, or by `threads`.
struct Serial {
    template <class F> void operator()(int64_t n, F f) const { f((int64_t)0, n); }
};
struct Threads {
    int count = 1;
    template <class F> void operator()(int64_t n, F f) const {
        core_parallel::for_each_chunk((int)n, count, [&](int begin, int end) { f((int64_t)begin, (int64_t)end); });
    }
};

// Work space of one thread.
struct Work {
    std::vector<float> gathered, conv, hidden, wide, padded, mul, add;
    std::vector<double> part;
};

// GroupNorm with one group over [T][channels], as y = x * mul + add with these per channel
template <class Share>
void group_norm(const float* x, int64_t T, int64_t channels, int64_t stride, const std::vector<float>& weight,
                const std::vector<float>& bias, Work& work, Share share) {
    constexpr int64_t kFrames = 256; // sums of so many frames, so that the number of threads does not change the result
    const int64_t blocks = (T + kFrames - 1) / kFrames;
    double mean = 0.0, variance = 0.0;
    for (int pass = 0; pass < 2; pass++) {
        work.part.assign((std::size_t)blocks, 0.0);
        share(blocks, [&](int64_t begin, int64_t end) {
            for (int64_t b = begin; b < end; b++) {
                detail::Sums p{x, b * kFrames, std::min(T, (b + 1) * kFrames), channels, stride, mean, 0.0, 0.0};
                detail::kernels().sums(p);
                work.part[(std::size_t)b] = pass == 0 ? p.sum : p.squares;
            }
        });
        double total = 0.0;
        for (double v : work.part)
            total += v;
        (pass == 0 ? mean : variance) = total / (double)(T * channels);
    }
    const double inverse = 1.0 / std::sqrt(variance + 1e-5);
    work.mul.resize((std::size_t)channels), work.add.resize((std::size_t)channels);
    for (int64_t c = 0; c < channels; c++) {
        const double w = weight.empty() ? 1.0 : weight[(std::size_t)c], b = bias.empty() ? 0.0 : bias[(std::size_t)c];
        work.mul[(std::size_t)c] = (float)(inverse * w);
        work.add[(std::size_t)c] = (float)(b - mean * inverse * w);
    }
}

// Conv1d weights [out][in][K] whose output channels are filled up with zeros to a multiple of 16, for the tiles
inline bool pack_padded(PackedConv1d& conv, const std::vector<float>& w, const std::vector<float>& b, int K, int in,
                        int out, int dilation, int left_padding) {
    if ((int64_t)w.size() != (int64_t)K * in * out || (!b.empty() && (int)b.size() != out))
        return false;
    const int wide = (out + 15) / 16 * 16;
    std::vector<float> to((std::size_t)wide * in * K), bias((std::size_t)wide);
    std::copy(w.begin(), w.end(), to.begin());
    std::copy(b.begin(), b.end(), bias.begin());
    if (!conv.reset(to.data(), bias.data(), K, in, wide, dilation, left_padding))
        return false;
    conv.use_fused();
    return true;
}

// Residual layers: x += scale * GLU(norm(conv(GELU(norm(dilated conv(x))))))
struct ResidualLayer {
    PackedConv1d dilated, up;
    int hidden = 0;
    std::vector<float> norm1_w, norm1_b, norm2_w, norm2_b; // both empty: no norm
    std::vector<float> scale;
    bool norm1 = false, norm2 = false;
};

template <class Share>
void residual(const std::vector<ResidualLayer>& layers, float* x, int64_t T, int64_t C, Work& work, Share share) {
    for (const ResidualLayer& layer : layers) {
        const int64_t H = layer.hidden, wide = layer.dilated.output_channels;
        float* padded = detail::room(work.padded, T * wide);
        float* hidden = detail::room(work.hidden, T * H);
        float* out = detail::room(work.wide, T * 2 * C);
        share(T, [&](int64_t begin, int64_t end) { layer.dilated.run_rows(x, padded, (int)T, (int)begin, (int)end); });
        work.mul.assign((std::size_t)H, 1.0f), work.add.assign((std::size_t)H, 0.0f);
        if (layer.norm1)
            group_norm(padded, T, H, wide, layer.norm1_w, layer.norm1_b, work, share);
        share(T, [&](int64_t begin, int64_t end) {
            for (int64_t t = begin; t < end; t++)
                for (int64_t c = 0; c < H; c++)
                    hidden[t * H + c] = padded[t * wide + c] * work.mul[(std::size_t)c] + work.add[(std::size_t)c];
            core_cpu_convnext::gelu_erf(hidden + begin * H, hidden + begin * H, (end - begin) * H);
            layer.up.run_rows(hidden, out, (int)T, (int)begin, (int)end);
        });
        work.mul.assign((std::size_t)(2 * C), 1.0f), work.add.assign((std::size_t)(2 * C), 0.0f);
        if (layer.norm2)
            group_norm(out, T, 2 * C, 2 * C, layer.norm2_w, layer.norm2_b, work, share);
        share(T, [&](int64_t begin, int64_t end) {
            detail::kernels().glu({out, x, begin, end, C, work.mul.data(), work.add.data(), layer.scale.data()});
        });
    }
}

// y [T][C] = GLU(x [T][2 C])
template <class Share> void glu(const float* x, float* y, int64_t T, int64_t C, Work& work, Share share) {
    work.mul.assign((std::size_t)(2 * C), 1.0f), work.add.assign((std::size_t)(2 * C), 0.0f);
    share(T, [&](int64_t begin, int64_t end) {
        detail::kernels().glu({x, y, begin, end, C, work.mul.data(), work.add.data(), nullptr});
    });
}

// ------------------------------------------------------------------------------------------------------------- encoder

struct Encoder {
    PackedConv1d conv; // the K input places of an output place as channels: [out][K * in]
    PackedConv1d rewrite;
    std::vector<ResidualLayer> layers;
    int K = 0, stride = 1, pad = 0, C_in = 0, C_out = 0;

    int64_t size(int64_t n) const { return (n + 2 * pad - K) / stride + 1; }

    // w [out][in][K]
    bool pack(const std::vector<float>& w, const std::vector<float>& b, int k, int in, int out, int stride_value,
              int pad_value) {
        if ((int64_t)w.size() != (int64_t)k * in * out || out % 16)
            return false;
        std::vector<float> to(w.size());
        for (int64_t o = 0; o < out; o++)
            for (int64_t i = 0; i < in; i++)
                for (int64_t j = 0; j < k; j++)
                    to[(std::size_t)((o * k + j) * in + i)] = w[(std::size_t)((o * in + i) * k + j)];
        K = k, stride = stride_value, pad = pad_value, C_in = in, C_out = out;
        return pack_padded(conv, to, b, 1, k * in, out, 1, 0);
    }

    // y [T][C_out] of the gathered input [T][K * C_in]
    template <class Share> void run(const float* gathered, float* y, int64_t T, Work& work, Share share) const {
        const int64_t C = C_out;
        float* wide = detail::room(work.conv, T * 2 * C);
        share(T, [&](int64_t begin, int64_t end) {
            conv.run_rows(gathered, y, (int)T, (int)begin, (int)end);
            core_cpu_convnext::gelu_erf(y + begin * C, y + begin * C, (end - begin) * C);
        });
        residual(layers, y, T, C, work, share);
        share(T, [&](int64_t begin, int64_t end) { rewrite.run_rows(y, wide, (int)T, (int)begin, (int)end); });
        glu(wide, y, T, C, work, share);
    }

    // The time branch: x [n][C_in], zeros after it, to y [size(n)][C_out]
    void run_time(const float* x, int64_t n, int64_t frames, float* y, Work& work, int threads) const {
        const Threads share{threads};
        const int64_t width = (int64_t)K * C_in;
        float* gathered = detail::room(work.gathered, frames * width);
        share(frames, [&](int64_t begin, int64_t end) {
            for (int64_t t = begin; t < end; t++)
                for (int64_t k = 0; k < K; k++) {
                    const int64_t from = t * stride - pad + k;
                    float* to = gathered + t * width + k * C_in;
                    if (from >= 0 && from < n)
                        std::memcpy(to, x + from * C_in, (std::size_t)C_in * sizeof(float));
                    else
                        std::fill_n(to, C_in, 0.0f);
                }
        });
        run(gathered, y, frames, work, share);
    }
};

// ------------------------------------------------------------------------------------------------------------- decoder

struct Decoder {
    core_cpu_conv2d::PackedConv2d rewrite_2d; // frequency branch
    PackedConv1d rewrite_1d;                  // time branch
    std::vector<ResidualLayer> layers;
    std::vector<PackedConv1d>
        phases; // one per output place after an input place: [out][2 * in], the place before first
    int K = 0, stride = 1, pad = 0, C_in = 0, C_out = 0;
    bool gelu = true; // not after the last layer

    // w [in][out][K], K = 2 * stride
    bool pack(const std::vector<float>& w, const std::vector<float>& b, int k, int in, int out, int stride_value,
              int pad_value, bool with_gelu) {
        if ((int64_t)w.size() != (int64_t)k * in * out || k != 2 * stride_value || pad_value < 0)
            return false;
        K = k, stride = stride_value, pad = pad_value, C_in = in, C_out = out, gelu = with_gelu;
        phases.assign((std::size_t)stride, {});
        std::vector<float> to((std::size_t)out * 2 * in);
        for (int p = 0; p < stride; p++) {
            for (int64_t o = 0; o < out; o++)
                for (int64_t i = 0; i < in; i++) {
                    to[(std::size_t)(o * 2 * in + i)] = w[(std::size_t)((i * out + o) * k + p + stride)];
                    to[(std::size_t)((o * 2 + 1) * in + i)] = w[(std::size_t)((i * out + o) * k + p)];
                }
            if (!pack_padded(phases[(std::size_t)p], to, b, 1, 2 * in, out, 1, 0))
                return false;
        }
        return true;
    }

    // Phase p of `frames` gathered places [frames][2 C_in], every one to y + frame * step
    void run_phase(int p, const float* gathered, int64_t frames, float* y, int64_t step, Work& work) const {
        const PackedConv1d& conv = phases[(std::size_t)p];
        const int64_t wide = conv.output_channels;
        float* out = y;
        if (wide != C_out || step != C_out)
            out = detail::room(work.padded, frames * wide);
        conv.run_rows(gathered, out, (int)frames, 0, (int)frames);
        if (gelu)
            core_cpu_convnext::gelu_erf(out, out, frames * wide);
        if (out != y)
            for (int64_t t = 0; t < frames; t++)
                std::memcpy(y + t * step, out + t * wide, (std::size_t)C_out * sizeof(float));
    }

    // The time branch: x [T][C_in], overwritten, to y [n][C_out]
    void run_time(float* x, int64_t T, float* y, int64_t n, Work& work, int threads) const {
        const Threads share{threads};
        const int64_t C = C_in;
        float* wide = detail::room(work.conv, T * 2 * C);
        share(T, [&](int64_t begin, int64_t end) { rewrite_1d.run_rows(x, wide, (int)T, (int)begin, (int)end); });
        glu(wide, x, T, C, work, share);
        residual(layers, x, T, C, work, share);
        share(T + 1, [&](int64_t begin, int64_t end) {
            Work own;
            constexpr int64_t kFrames = 128;
            for (int64_t from = begin; from < end; from += kFrames) {
                const int64_t frames = std::min(kFrames, end - from);
                float* gathered = detail::room(own.gathered, frames * 2 * C);
                for (int64_t i = 0; i < 2 * frames; i++) { // the places before and at the frame
                    const int64_t place = from + i / 2 - 1 + i % 2;
                    if (place >= 0 && place < T)
                        std::memcpy(gathered + i * C, x + place * C, (std::size_t)C * sizeof(float));
                    else
                        std::fill_n(gathered + i * C, C, 0.0f);
                }
                for (int p = 0; p < stride; p++) {
                    // of the places from * stride + p - pad + i * stride those in [0, n)
                    const int64_t first = from * stride + p - pad;
                    const int64_t skip = first < 0 ? (-first + stride - 1) / stride : 0;
                    const int64_t stop = std::min(frames, n > first ? (n - first + stride - 1) / stride : 0);
                    if (skip < stop)
                        run_phase(p, gathered + skip * 2 * C, stop - skip, y + (first + skip * stride) * C_out,
                                  stride * C_out, own);
                }
            }
        });
    }
};

// ------------------------------------------------------------------------------------------------ operations in a graph

namespace detail {

inline void encoder_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const Encoder& layer = *static_cast<const Encoder*>(userdata);
    const ggml_tensor* x = dst->src[0];
    const int64_t C = layer.C_in, K = layer.K, T = x->ne[1], bands = x->ne[2], out = dst->ne[2];
    Work work;
    for (int64_t band = out * ith / nth; band < out * (ith + 1) / nth; band++) {
        float* gathered = room(work.gathered, T * K * C);
        for (int64_t k = 0; k < K; k++) {
            const int64_t from = band * layer.stride - layer.pad + k;
            const float* row = from >= 0 && from < bands ? (const float*)x->data + from * T * C : nullptr;
            for (int64_t t = 0; t < T; t++)
                if (row)
                    std::memcpy(gathered + (t * K + k) * C, row + t * C, (std::size_t)C * sizeof(float));
                else
                    std::fill_n(gathered + (t * K + k) * C, C, 0.0f);
        }
        layer.run(gathered, (float*)dst->data + band * T * layer.C_out, T, work, Serial{});
    }
}

inline void decoder_rewrite_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const Decoder& layer = *static_cast<const Decoder*>(userdata);
    const ggml_tensor* x = dst->src[0];
    const int64_t C = layer.C_in, T = x->ne[1], bands = x->ne[2];
    Work work;
    for (int64_t band = bands * ith / nth; band < bands * (ith + 1) / nth; band++) {
        float* wide = room(work.conv, T * 2 * C);
        float* y = (float*)dst->data + band * T * C;
        layer.rewrite_2d.run_row((const float*)x->data, T, bands, band, wide, work.gathered);
        glu(wide, y, T, C, work, Serial{});
        residual(layer.layers, y, T, C, work, Serial{});
    }
}

inline void decoder_transposed_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const Decoder& layer = *static_cast<const Decoder*>(userdata);
    const ggml_tensor* x = dst->src[0];
    const int64_t C = layer.C_in, T = x->ne[1], bands = x->ne[2], out = dst->ne[2];
    Work work;
    float* gathered = room(work.gathered, T * 2 * C);
    for (int64_t band = (bands + 1) * ith / nth; band < (bands + 1) * (ith + 1) / nth; band++) {
        for (int64_t before = 0; before < 2; before++) {
            const int64_t from = band - 1 + before;
            const float* row = from >= 0 && from < bands ? (const float*)x->data + from * T * C : nullptr;
            for (int64_t t = 0; t < T; t++)
                if (row)
                    std::memcpy(gathered + (2 * t + before) * C, row + t * C, (std::size_t)C * sizeof(float));
                else
                    std::fill_n(gathered + (2 * t + before) * C, C, 0.0f);
        }
        for (int p = 0; p < layer.stride; p++) {
            const int64_t to = band * layer.stride + p - layer.pad;
            if (to >= 0 && to < out)
                layer.run_phase(p, gathered, T, (float*)dst->data + to * T * layer.C_out, layer.C_out, work);
        }
    }
}

} // namespace detail

// x (C_in, T, bands) F32 -> (C_out, T, size(bands)). The layers must live as long as the graph.
inline ggml_tensor* encode(ggml_context* ctx, ggml_tensor* x, const Encoder& layer) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == layer.C_in);
    ggml_tensor* args[] = {x};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, layer.C_out, x->ne[1], layer.size(x->ne[2]), 1, args, 1,
                          detail::encoder_op, GGML_N_TASKS_MAX, const_cast<Encoder*>(&layer));
}

// x (C_in, T, bands) F32, the skip connection already added -> (C_out, T, (bands - 1) * stride + K - 2 * pad)
inline ggml_tensor* decode(ggml_context* ctx, ggml_tensor* x, const Decoder& layer) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == layer.C_in);
    void* user = const_cast<Decoder*>(&layer);
    ggml_tensor* args[] = {x};
    args[0] = ggml_custom_4d(ctx, GGML_TYPE_F32, layer.C_in, x->ne[1], x->ne[2], 1, args, 1, detail::decoder_rewrite_op,
                             GGML_N_TASKS_MAX, user);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, layer.C_out, x->ne[1],
                          (x->ne[2] - 1) * layer.stride + layer.K - 2 * layer.pad, 1, args, 1,
                          detail::decoder_transposed_op, GGML_N_TASKS_MAX, user);
}

} // namespace core_cpu_demucs
