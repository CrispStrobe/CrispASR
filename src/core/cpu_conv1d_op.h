// core/cpu_conv1d_op.h — the tiled Conv1d of core/cpu_packed_conv1d.h as an operation of a ggml graph.
//
// ggml's own path for x (C, T) transposes x, gathers the inputs of every output frame (IM2COL), multiplies and transposes
// back. The tiles read (C, T) as it is, which halves the time of a HiFi-GAN. A model keeps one PackedConvs next to its
// weights and builds its convolutions with conv1d().
//
// Only for graphs that run on the CPU. CRISPASR_PACKED_CONV=0 restores ggml's path.
#pragma once

#include "core/cpu_ops.h" // core_cpu::to_f32
#include "core/cpu_packed_conv1d.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <thread>
#include <tuple>
#include <vector>

namespace core_cpu_conv1d {

// The packed weights (F32) of one model, made at their first use. Must outlive the graphs.
class PackedConvs {
public:
    bool on_cpu = false; // set it once the backend of the graphs is known

    // Conv1d of x (C_in, T) by w (K, C_in, C_out) with stride 1, `pad` zeros on both sides and the optional bias
    // b (C_out); returns (C_out, T'). On another backend, or without SIMD for this width, ggml's operations.
    ggml_tensor* conv1d(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int pad = 0,
                        int dilation = 1) {
        const int K = (int)w->ne[0], C_out = (int)w->ne[2];
        const bool same = 2 * pad == (K - 1) * dilation; // T' = T
        if (on_cpu && same && enabled() && x->type == GGML_TYPE_F32 && x->ne[2] == 1 && x->ne[3] == 1 &&
            x->ne[0] == w->ne[1] && resolve_isa(best_isa(), C_out) != Isa::scalar) {
            if (!ggml_is_contiguous(x))
                x = ggml_cont(g, x);
            ggml_tensor* args[] = {x};
            return ggml_custom_4d(g, GGML_TYPE_F32, C_out, x->ne[1], 1, 1, args, 1, compute, GGML_N_TASKS_MAX,
                                  packed(w, b, pad, dilation));
        }
        ggml_tensor* y = ggml_conv_1d(g, w, ggml_cont(g, ggml_transpose(g, x)), 1, pad, dilation);
        y = ggml_cont(g, ggml_transpose(g, y));
        return b ? ggml_add(g, y, b) : y;
    }

    // Causal: the zeros all come before x, so (C_out, T) depends on the past only. Null without tiles for this
    // width; a single output channel needs none.
    ggml_tensor* conv1d_causal(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int dilation = 1) {
        const bool one = w->ne[2] == 1 && fits(x, w->ne[1], isa_width(best_isa()));
        if (!one && !fits(x, w->ne[1], w->ne[2]))
            return nullptr;
        return whole(g, x, w->ne[2], packed(w, b, (int)(w->ne[0] - 1) * dilation, dilation),
                     one ? compute_one : compute);
    }

    // Causal ConvTranspose1d of x (C_in, T) by w (K, C_out, C_in): the first stride * T frames, (C_out, stride * T).
    // Null unless K is a multiple of the stride and there are tiles for this width.
    //
    // Output frame stride * t + p sums w[p + stride * j] x[t - j]. Side by side, the `stride` frames of one t are the
    // channels of an ordinary causal convolution with K / stride taps.
    ggml_tensor* conv_transpose1d_causal(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int stride) {
        const int64_t K = w->ne[0], C_out = w->ne[1], C_in = w->ne[2];
        if (stride < 1 || K % stride != 0 || !fits(x, C_in, stride * C_out))
            return nullptr;
        std::unique_ptr<PackedConv1d>& c = convs_[std::make_tuple(w, b, -1, 1, stride)];
        if (!c) {
            const std::unique_ptr<float[]> from = floats(w), to(new float[(size_t)ggml_nelements(w)]);
            const std::vector<float> bias = core_cpu::to_f32(b);
            const int64_t taps = K / stride;
            std::vector<float> biases;
            // Four output channels at a time read neighbouring lines of `from`.
            const auto reorder = [&](int begin, int end) {
                for (int64_t o0 = begin; o0 < end; o0 += 4)
                    for (int64_t i = 0; i < C_in; i++)
                        for (int64_t o = o0; o < std::min<int64_t>(o0 + 4, end); o++)
                            for (int64_t p = 0; p < stride; p++)
                                for (int64_t j = 0; j < taps; j++)
                                    to[(size_t)(((p * C_out + o) * C_in + i) * taps + taps - 1 - j)] =
                                        from[(size_t)((i * C_out + o) * K + p + stride * j)];
            };
            core_parallel::for_each_chunk_work((int)C_out, threads(), (uint64_t)(C_in * K), 1 << 17, reorder);
            for (int p = 0; b && p < stride; p++)
                biases.insert(biases.end(), bias.begin(), bias.end());
            c.reset(new PackedConv1d);
            c->reset(to.get(), b ? biases.data() : nullptr, (int)taps, (int)C_in, (int)(stride * C_out), 1,
                     (int)taps - 1, best_isa(), threads());
            c->use_fused();
        }
        return ggml_reshape_2d(g, whole(g, x, stride * C_out, c.get()), C_out, stride * x->ne[1]);
    }

    // The same without padding and with a stride: (C_out, (T - K) / stride + 1), or null without tiles for this width.
    ggml_tensor* conv1d_strided(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int stride) {
        const int64_t K = w->ne[0], C_out = w->ne[2];
        if (!on_cpu || !enabled() || x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->ne[0] != w->ne[1] || x->ne[1] < K || stride < 1 || resolve_isa(best_isa(), (int)C_out) == Isa::scalar)
            return nullptr;
        if (!ggml_is_contiguous(x))
            x = ggml_cont(g, x);
        PackedConv1d* conv = packed(w, b, 0, 1, stride);
        conv->input_channels = (int)(K * x->ne[0]); // K frames of the input are one row of a matrix product
        conv->kernel = 1;
        ggml_tensor* args[] = {x, ggml_new_tensor_1d(g, GGML_TYPE_I8, stride)}; // the stride is only a size
        return ggml_custom_4d(g, GGML_TYPE_F32, C_out, (x->ne[1] - K) / stride + 1, 1, 1, args, 2, compute_strided,
                              GGML_N_TASKS_MAX, conv);
    }

    // Whether conv1d() uses tiles for most widths. If so, keep activations as (C, T) throughout.
    bool usable() const { return on_cpu && enabled() && best_isa() != Isa::scalar; }

    static bool enabled() {
        static const bool on = [] {
            const char* e = std::getenv("CRISPASR_PACKED_CONV");
            return !(e && *e == '0');
        }();
        return on;
    }

private:
    // For packing the weights. Browsers create threads only in advance.
    static int threads() {
#if defined(__EMSCRIPTEN__)
        return 1;
#else
        return std::max(1, std::min(8, (int)std::thread::hardware_concurrency()));
#endif
    }

    // The values of w (K, a, b) as F32. Not a std::vector: filling 75 MB with zeros first takes longer than this.
    static std::unique_ptr<float[]> floats(const ggml_tensor* w) {
        std::unique_ptr<float[]> v(new float[(size_t)ggml_nelements(w)]);
        const bool half = w->type == GGML_TYPE_F16;
        if ((!half && w->type != GGML_TYPE_F32) || !w->buffer || !ggml_backend_buffer_is_host(w->buffer)) {
            const std::vector<float> values = core_cpu::to_f32(w);
            std::copy(values.begin(), values.end(), v.get());
            return v;
        }
        const int64_t n = w->ne[0] * w->ne[1];
        core_parallel::for_each_chunk_work((int)w->ne[2], threads(), (uint64_t)n, 1 << 17, [&](int begin, int end) {
            const int64_t first = begin * n, count = (end - begin) * n;
            if (half)
                ggml_fp16_to_fp32_row((const ggml_fp16_t*)w->data + first, v.get() + first, count);
            else
                std::memcpy(v.get() + first, (const float*)w->data + first, (size_t)count * sizeof(float));
        });
        return v;
    }

    bool fits(const ggml_tensor* x, int64_t C_in, int64_t C_out) const {
        return on_cpu && enabled() && x->type == GGML_TYPE_F32 && x->ne[2] == 1 && x->ne[3] == 1 && x->ne[0] == C_in &&
               resolve_isa(best_isa(), (int)C_out) != Isa::scalar;
    }

    static ggml_tensor* whole(ggml_context* g, ggml_tensor* x, int64_t C_out, PackedConv1d* conv,
                              ggml_custom_op_t op = compute) {
        ggml_tensor* args[] = {ggml_is_contiguous(x) ? x : ggml_cont(g, x)};
        return ggml_custom_4d(g, GGML_TYPE_F32, C_out, x->ne[1], 1, 1, args, 1, op, GGML_N_TASKS_MAX, conv);
    }

    PackedConv1d* packed(ggml_tensor* w, ggml_tensor* b, int pad, int dilation, int stride = 0) {
        std::unique_ptr<PackedConv1d>& c = convs_[std::make_tuple(w, b, pad, dilation, stride)];
        if (!c) {
            const std::unique_ptr<float[]> weights = floats(w);
            const std::vector<float> bias = core_cpu::to_f32(b);
            c.reset(new PackedConv1d);
            c->reset(weights.get(), b ? bias.data() : nullptr, (int)w->ne[0], (int)w->ne[1], (int)w->ne[2], dilation,
                     pad, best_isa(), threads());
            c->use_fused();
        }
        return c.get();
    }

    static void compute(ggml_tensor* dst, int ith, int nth, void* userdata) {
        const auto* conv = static_cast<const PackedConv1d*>(userdata);
        const ggml_tensor* x = dst->src[0];
        const int64_t T = x->ne[1];
        conv->run_rows((const float*)x->data, (float*)dst->data, (int)T, (int)(T * ith / nth),
                       (int)(T * (ith + 1) / nth));
    }

    // One output channel, as at the end of a vocoder: dot products, with sums of 16 for the compiler to vectorize.
    static void compute_one(ggml_tensor* dst, int ith, int nth, void* userdata) {
        const auto* conv = static_cast<const PackedConv1d*>(userdata);
        const int64_t C = dst->src[0]->ne[0], T = dst->src[0]->ne[1];
        const float* x = (const float*)dst->src[0]->data;
        constexpr int64_t lanes = 16;
        for (int64_t t = T * ith / nth; t < T * (ith + 1) / nth; t++) {
            float sums[lanes] = {}, sum = conv->bias[0];
            for (int64_t k = 0; k < conv->kernel; k++) {
                const int64_t from = t + k * conv->dilation - conv->left_padding;
                if (from < 0 || from >= T)
                    continue;
                const float *in = x + from * C, *w = conv->weights.data() + k * C;
                int64_t c = 0;
                for (; c + lanes <= C; c += lanes)
                    for (int64_t i = 0; i < lanes; i++)
                        sums[i] += in[c + i] * w[c + i];
                for (; c < C; c++)
                    sum += in[c] * w[c];
            }
            for (const float s : sums)
                sum += s;
            ((float*)dst->data)[t] = sum;
        }
    }

    static void compute_strided(ggml_tensor* dst, int ith, int nth, void* userdata) {
        const auto* conv = static_cast<const PackedConv1d*>(userdata);
        const ggml_tensor* x = dst->src[0];
        const int64_t hop = dst->src[1]->ne[0] * x->ne[0], width = conv->input_channels, C_out = dst->ne[0];
        const int64_t begin = dst->ne[1] * ith / nth, end = dst->ne[1] * (ith + 1) / nth;
        constexpr int64_t step = 40; // a multiple of the frames of every tile
        std::vector<float> rows((size_t)(step * width));
        for (int64_t t = begin; t < end; t += step) {
            const int n = (int)std::min(step, end - t);
            for (int64_t i = 0; i < n; i++)
                std::memcpy(rows.data() + i * width, (const float*)x->data + (t + i) * hop, width * sizeof(float));
            conv->run_rows(rows.data(), (float*)dst->data + t * C_out, n, 0, n);
        }
    }

    std::map<std::tuple<ggml_tensor*, ggml_tensor*, int, int, int>, std::unique_ptr<PackedConv1d>> convs_;
};

} // namespace core_cpu_conv1d
