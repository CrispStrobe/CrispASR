// core/cpu_conv1d_op.h — the tiled Conv1d of core/cpu_packed_conv1d.h as an operation of a ggml graph.
//
// ggml's own path for x (C, T) transposes x, gathers the inputs of every output frame (IM2COL), multiplies and transposes
// back. The tiles read (C, T) as it is, which halves the time of a HiFi-GAN. A model keeps one PackedConvs next to its
// weights and builds its convolutions with conv1d().
//
// Only for graphs that run on the CPU. CRISPASR_PACKED_CONV=0 restores ggml's path.
#pragma once

#include "core/cpu_fast_conv1d.h"
#include "core/cpu_grouped_conv1d.h"
#include "core/cpu_ops.h" // core_cpu::to_f32
#include "core/cpu_packed_conv1d.h"
#include "core/parallel_for.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

namespace core_cpu_conv1d {

// The packed weights (F32) of one model, made at their first use. Must outlive the graphs.
class PackedConvs {
public:
    bool on_cpu = false; // set it once the backend of the graphs is known
    int n_threads = 1;   // for packing the weights
    // Long convolutions with fewer multiplications, core/cpu_fast_conv1d.h. The last bits differ from the plain ones:
    // read the speech of a model back before turning it on. CRISPASR_FAST_CONV=0 or 1: off or on for all.
    bool fast = false;

    // Forget the weights, for a model that is loaded again.
    void clear() {
        convs_.clear();
        mono_.clear();
        grouped_.clear();
    }

    // Conv1d of x (C_in, T) by w (K, C_in, C_out) with stride 1, `pad` zeros on both sides and the optional bias
    // b (C_out); returns (C_out, T'). On another backend, or if T' is not T, ggml's operations.
    ggml_tensor* conv1d(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int pad = 0,
                        int dilation = 1) {
        if (2 * pad == (int)(w->ne[0] - 1) * dilation) // T' = T
            if (ggml_tensor* y = tiled(g, x, w, b, pad, dilation))
                return y;
        ggml_tensor* y = ggml_conv_1d(g, w, ggml_cont(g, ggml_transpose(g, x)), 1, pad, dilation);
        y = ggml_cont(g, ggml_transpose(g, y));
        return b ? ggml_add(g, y, b) : y;
    }

    // Only zeros in front, so that no output frame depends on later ones: (C_out, T), or null without tiles.
    ggml_tensor* conv1d_causal(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int dilation = 1) {
        return tiled(g, x, w, b, (int)(w->ne[0] - 1) * dilation, dilation);
    }

    // With a stride: (C_out, (T + 2 * pad - K) / stride + 1), or null without tiles for this width.
    ggml_tensor* conv1d_strided(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int stride,
                                int pad = 0) {
        const int64_t K = w->ne[0], C_out = w->ne[2];
        if (!on_cpu || !enabled() || x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->ne[0] != w->ne[1] || x->ne[1] + 2 * pad < K || stride < 1 || pad < 0 ||
            resolve_isa(conv_isa(), (int)C_out) == Isa::scalar)
            return nullptr;
        if (!ggml_is_contiguous(x))
            x = ggml_cont(g, x);
        PackedConv1d* conv = packed(w, b, 0, 1, stride);
        conv->input_channels = (int)(K * x->ne[0]); // K frames of the input are one row of a matrix product
        conv->kernel = 1;
        ggml_tensor* args[] = {x, ggml_new_tensor_2d(g, GGML_TYPE_I8, stride, pad + 1)}; // only its sizes matter
        return ggml_custom_4d(g, GGML_TYPE_F32, C_out, (x->ne[1] + 2 * pad - K) / stride + 1, 1, 1, args, 2,
                              compute_strided, GGML_N_TASKS_MAX, conv);
    }

    // Padded in front only, as in SEANet (Mimi, EnCodec) without look-ahead: (C_out, T / stride) if the stride divides
    // T. Without tiles, ggml's operations.
    ggml_tensor* conv1d_streaming(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int stride = 1,
                                  int dilation = 1) {
        const int pad = (int)(w->ne[0] - 1) * dilation + 1 - stride;
        ggml_tensor* y = nullptr;
        if (stride == 1)
            y = conv1d_causal(g, x, w, b, dilation);
        else if (dilation == 1)
            y = conv1d_strided(g, pad > 0 ? ggml_pad_ext(g, x, 0, 0, pad, 0, 0, 0, 0, 0) : x, w, b, stride);
        if (y)
            return y;
        x = ggml_cont(g, ggml_transpose(g, x));
        if (pad > 0)
            x = ggml_pad_ext(g, x, pad, 0, 0, 0, 0, 0, 0, 0);
        y = ggml_cont(g, ggml_transpose(g, ggml_conv_1d(g, w, x, stride, 0, dilation)));
        return b ? ggml_add(g, y, b) : y;
    }

    // Grouped, for the position convolution of wav2vec 2.0 and its relatives: x (C, T) by w (K, C / groups, C) with `left`
    // zeros in front, (C, T), or null without tiles for this width of a group.
    ggml_tensor* conv1d_grouped(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int left) {
        const int C = (int)w->ne[2], per_group = (int)w->ne[1];
        if (!usable() || x->type != GGML_TYPE_F32 || x->ne[0] != C || x->ne[2] != 1 || x->ne[3] != 1 ||
            C % per_group != 0 || resolve_isa(conv_isa(), per_group) == Isa::scalar)
            return nullptr;
        if (!ggml_is_contiguous(x))
            x = ggml_cont(g, x);
        std::unique_ptr<PackedGroupedConv1d>& c = grouped_[std::make_tuple(w, b, left)];
        if (!c) {
            c.reset(new PackedGroupedConv1d);
            const std::vector<float> bias = core_cpu::to_f32(b);
            c->reset(core_cpu::to_f32(w).data(), b ? bias.data() : nullptr, (int)w->ne[0], C, C / per_group, left,
                     n_threads);
        }
        ggml_tensor* args[] = {x};
        return ggml_custom_4d(g, GGML_TYPE_F32, C, x->ne[1], 1, 1, args, 1, compute_grouped, GGML_N_TASKS_MAX, c.get());
    }

    // Whether conv_transpose_1d() can do it.
    bool can_transpose(const ggml_tensor* w, int stride) const {
        return on_cpu && enabled() && stride >= 1 && (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) &&
               resolve_isa(conv_isa(), (int)w->ne[1] * stride) != Isa::scalar;
    }

    // Transposed Conv1d of x (C_in, T) by w (K, C_out, C_in): (C_out, (T - 1) * stride + K - crop_left - crop_right).
    // Only if can_transpose(). The `stride` output frames that start at one input frame depend on it and the few before
    // it: a convolution with stride * C_out channels, whose output already lies in memory as (C_out, frames).
    ggml_tensor* conv_transpose_1d(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int stride,
                                   int crop_left, int crop_right) {
        const int64_t K = w->ne[0], C_out = w->ne[1], C_in = w->ne[2];
        const int64_t frames = (x->ne[1] - 1) * stride + K - crop_left - crop_right;
        GGML_ASSERT(can_transpose(w, stride) && x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->ne[0] == C_in);
        GGML_ASSERT(crop_left >= 0 && crop_right >= 0 && frames > 0);
        if (!ggml_is_contiguous(x))
            x = ggml_cont(g, x);
        const int taps = (int)((K + stride - 1) / stride);
        std::unique_ptr<PackedConv1d>& c = convs_[std::make_tuple(w, b, -1, 1, stride)];
        if (!c) {
            const std::vector<float> bias = core_cpu::to_f32(b);
            std::vector<float> biases((size_t)(stride * C_out), 0.0f);
            for (int64_t o = 0; o < stride * C_out && b; o++)
                biases[(size_t)o] = bias[(size_t)(o % C_out)];
            c.reset(new PackedConv1d);
            c->shape(biases.data(), 1, (int)(taps * C_in), (int)(stride * C_out), 1, 0);
            if (K % stride) // the oldest input frame does not reach every phase
                std::fill(c->weights.begin(), c->weights.end(), 0.0f);
            pack_transposed(*c, w, stride, taps);
            c->use_fused();
        }
        const int64_t steps = (crop_left + frames + stride - 1) / stride;
        ggml_tensor* args[] = {x};
        ggml_tensor* y = ggml_custom_4d(g, GGML_TYPE_F32, C_out, steps * stride, 1, 1, args, 1, compute_transposed,
                                        GGML_N_TASKS_MAX, c.get());
        return ggml_view_2d(g, y, C_out, frames, y->nb[1], crop_left * y->nb[1]);
    }

    // `fast`, unless the environment has another opinion
    bool fast_wanted() const {
        static const int forced = [] {
            const char* e = std::getenv("CRISPASR_FAST_CONV");
            return e && *e ? (*e == '0' ? 0 : 1) : -1;
        }();
        return forced < 0 ? fast : forced == 1;
    }

    // Whether conv1d() uses tiles for most widths. If so, keep activations as (C, T) throughout.
    bool usable() const { return on_cpu && enabled() && conv_isa() != Isa::scalar; }

    static bool enabled() {
        static const bool on = [] {
            const char* e = std::getenv("CRISPASR_PACKED_CONV");
            return !(e && *e == '0');
        }();
        return on;
    }

private:
    struct Mono {
        std::vector<float> weights; // C_in values of the first frame, then of the next
        float bias = 0.0f;
        int64_t pad = 0; // zeros in front
    };

    // `left` zeros in front and as many frames out as in, or null
    ggml_tensor* tiled(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int left, int dilation) {
        if (!usable() || x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 || x->ne[0] != w->ne[1])
            return nullptr;
        if (!ggml_is_contiguous(x))
            x = ggml_cont(g, x);
        ggml_tensor* args[] = {x};
        if (w->ne[2] == 1 && dilation == 1)
            return ggml_custom_4d(g, GGML_TYPE_F32, 1, x->ne[1], 1, 1, args, 1, compute_mono, GGML_N_TASKS_MAX,
                                  mono(w, b, left));
        const bool fits = resolve_isa(conv_isa(), (int)w->ne[2]) != Isa::scalar;
        // Operations that read the weights where they are and keep no packed copy
        const bool readable = (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) && ggml_is_contiguous(w) &&
                              (!b || b->type == GGML_TYPE_F16 || b->type == GGML_TYPE_F32);
        ggml_custom_op_t in_place = nullptr;
        if (readable && fast_wanted() &&
            fast_conv1d_pays((int)w->ne[0], (int)w->ne[1], (int)w->ne[2], dilation, x->ne[1]))
            in_place = compute_fast;
#if defined(__wasm_simd128__)
        else if (readable && fits) // memory is scarce in a browser
            in_place = compute_unpacked;
#endif
        if (in_place) {
            ggml_tensor* sizes = ggml_new_tensor_2d(g, GGML_TYPE_I8, dilation, left + 1); // only its sizes matter
            ggml_tensor* from[] = {x, w, sizes, b};
            return ggml_custom_4d(g, GGML_TYPE_F32, w->ne[2], x->ne[1], 1, 1, from, b ? 4 : 3, in_place,
                                  GGML_N_TASKS_MAX, nullptr);
        }
        return ggml_custom_4d(g, GGML_TYPE_F32, w->ne[2], x->ne[1], 1, 1, args, 1, fits ? compute : compute_narrow,
                              GGML_N_TASKS_MAX, packed(w, b, left, dilation));
    }

    static constexpr uint64_t kMinWork = 1 << 16; // weights per thread

    // Any part of a tensor in main memory as F32.
    struct Floats {
        const ggml_tensor* t;
        std::vector<float> all; // of a type other than F16 and F32
        explicit Floats(const ggml_tensor* tensor) : t(tensor) {
            if (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32)
                all = core_cpu::to_f32(t);
        }
        void get(int64_t first, int64_t n, float* to) const {
            if (n <= 0)
                return;
            if (t->type == GGML_TYPE_F16)
                ggml_fp16_to_fp32_row((const ggml_fp16_t*)t->data + first, to, n);
            else
                std::memcpy(to, (all.empty() ? (const float*)t->data : all.data()) + first, (size_t)n * sizeof(float));
        }
    };

    // w (K, C_out, C_in) to the weights of a convolution from `taps` input frames to `stride` output frames.
    void pack_transposed(PackedConv1d& c, const ggml_tensor* w, int stride, int taps) const {
        const int64_t K = w->ne[0], C_out = w->ne[1], C_in = w->ne[2];
        const Floats from(w);
        constexpr int64_t block = 16; // output channels at a time
        core_parallel::for_each_chunk_work(
            (int)((C_out + block - 1) / block), n_threads, (uint64_t)(K * C_in * block), kMinWork,
            [&](int begin, int end) {
                std::vector<float> rows((size_t)(K * block));
                for (int64_t i = 0; i < C_in; i++)
                    for (int64_t first = begin * block; first < std::min(end * block, C_out); first += block) {
                        const int64_t n = std::min(block, C_out - first);
                        from.get(K * (first + C_out * i), K * n, rows.data());
                        for (int64_t k = 0; k < K; k++) { // the oldest input frame first
                            const int64_t phase = k % stride, tap = taps - 1 - k / stride;
                            for (int64_t o = 0; o < n; o++) {
                                const int64_t channel = phase * C_out + first + o, lane = channel % c.width;
                                c.weights[(size_t)((channel - lane) * taps * C_in + (tap * C_in + i) * c.width +
                                                   lane)] = rows[(size_t)(o * K + k)];
                            }
                        }
                    }
            });
    }

    PackedConv1d* packed(ggml_tensor* w, ggml_tensor* b, int pad, int dilation, int stride = 0) {
        std::unique_ptr<PackedConv1d>& c = convs_[std::make_tuple(w, b, pad, dilation, stride)];
        if (!c) {
            std::vector<float> bias = core_cpu::to_f32(b);
            const int K = (int)w->ne[0], C_in = (int)w->ne[1], C_have = (int)w->ne[2];
            int C_out = C_have;
            if (resolve_isa(conv_isa(), C_out) == Isa::scalar) { // channels of zeros up to the width of a tile
                const int width = isa_width(conv_isa());
                C_out = (C_out + width - 1) / width * width;
                if (b)
                    bias.resize((size_t)C_out, 0.0f);
            }
            c.reset(new PackedConv1d);
            c->shape(b ? bias.data() : nullptr, K, C_in, C_out, dilation, pad);
            const Floats from(w);
            const int width = c->width;
            const int64_t channel = (int64_t)K * C_in;
            core_parallel::for_each_chunk_work(
                C_out / width, n_threads, (uint64_t)(channel * width), kMinWork, [&](int begin, int end) {
                    std::vector<float> rows((size_t)(channel * width));
                    for (int block = begin; block < end; block++) {
                        const int first = block * width, have = std::min(width, std::max(0, C_have - first));
                        from.get(first * channel, have * channel, rows.data());
                        std::fill(rows.begin() + have * channel, rows.end(), 0.0f);
                        c->pack_block(first, rows.data());
                    }
                });
            c->use_fused();
        }
        return c.get();
    }

    // One output channel, as at the end of a vocoder: the K frames under the kernel are one row of (C_in, T), so an
    // output is one dot product.
    Mono* mono(ggml_tensor* w, ggml_tensor* b, int left) {
        std::unique_ptr<Mono>& c = mono_[std::make_tuple(w, b, left)];
        if (!c) {
            const int64_t K = w->ne[0], C = w->ne[1];
            const std::vector<float> weights = core_cpu::to_f32(w);
            c.reset(new Mono);
            c->pad = left;
            c->bias = b ? core_cpu::to_f32(b)[0] : 0.0f;
            c->weights.resize((size_t)(K * C));
            for (int64_t i = 0; i < C; i++)
                for (int64_t k = 0; k < K; k++)
                    c->weights[(size_t)(k * C + i)] = weights[(size_t)(i * K + k)];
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

    // The bias of an operation that reads the weights where they are: F32, or F16 converted into `f32`, or null.
    static const float* bias_values(const ggml_tensor* b, std::vector<float>& f32) {
        if (!b || b->type == GGML_TYPE_F32)
            return b ? (const float*)b->data : nullptr;
        f32.resize((size_t)ggml_nelements(b));
        ggml_fp16_to_fp32_row((const ggml_fp16_t*)b->data, f32.data(), (int64_t)f32.size());
        return f32.data();
    }

    static void compute_fast(ggml_tensor* dst, int ith, int nth, void*) {
        const ggml_tensor *x = dst->src[0], *w = dst->src[1];
        std::vector<float> f32;
        conv1d_fast((const float*)x->data, (int)x->ne[1], w, bias_values(dst->src[3], f32), (int)dst->src[2]->ne[1] - 1,
                    (int)dst->src[2]->ne[0], (float*)dst->data, ith, nth);
    }

    static void compute_grouped(ggml_tensor* dst, int ith, int nth, void* userdata) {
        const ggml_tensor* x = dst->src[0];
        const int64_t T = x->ne[1];
        static_cast<const PackedGroupedConv1d*>(userdata)->run_rows((const float*)x->data, (float*)dst->data, (int)T,
                                                                    (int)(T * ith / nth), (int)(T * (ith + 1) / nth));
    }

#if defined(__wasm_simd128__)
    // Packs the weights of one tile's channels at a time, right before it uses them.
    static void compute_unpacked(ggml_tensor* dst, int ith, int nth, void*) {
        const ggml_tensor *x = dst->src[0], *w = dst->src[1];
        const int dilation = (int)dst->src[2]->ne[0], left = (int)dst->src[2]->ne[1] - 1;
        const int K = (int)w->ne[0], C_in = (int)w->ne[1], C_out = (int)w->ne[2], T = (int)x->ne[1];
        constexpr int step = 4 * detail::WasmTile::blocks;
        const int groups = (C_out + step - 1) / step;
        // by channels, where each thread packs only its own, or by frames when these are too few
        const bool by_channels = groups >= 2 * nth;
        const int first = by_channels ? groups * ith / nth : 0, last = by_channels ? groups * (ith + 1) / nth : groups;
        const int begin = by_channels ? 0 : (int)((int64_t)T * ith / nth);
        const int end = by_channels ? T : (int)((int64_t)T * (ith + 1) / nth);
        const size_t kernel_size = (size_t)K * C_in;
        std::vector<float> rows(w->type == GGML_TYPE_F16 ? kernel_size * step : 0), f32;
        const float* bias = bias_values(dst->src[3], f32);
        PackedConv1d conv;
        for (int c = first * step; c < std::min(last * step, C_out); c += step) {
            const int n = std::min(step, C_out - c);
            const float* from = rows.data();
            if (w->type == GGML_TYPE_F16)
                ggml_fp16_to_fp32_row((const ggml_fp16_t*)w->data + c * kernel_size, rows.data(), n * kernel_size);
            else
                from = (const float*)w->data + c * kernel_size;
            conv.reset(from, bias ? bias + c : nullptr, K, C_in, n, dilation, left);
            conv.output_stride = C_out;
            conv.run_rows((const float*)x->data, (float*)dst->data + c, T, begin, end);
        }
    }
#endif

    // More output channels than dst has: compute some frames and copy their first channels.
    static void compute_narrow(ggml_tensor* dst, int ith, int nth, void* userdata) {
        const auto* conv = static_cast<const PackedConv1d*>(userdata);
        const ggml_tensor* x = dst->src[0];
        const int64_t C_in = x->ne[0], T = x->ne[1], C_out = dst->ne[0], width = conv->output_channels;
        const int64_t end = T * (ith + 1) / nth, pad = conv->left_padding;
        constexpr int64_t step = 240; // a multiple of the frames of every tile
        std::vector<float> rows((size_t)((step + pad) * width));
        for (int64_t t = T * ith / nth; t < end; t += step) {
            const int64_t n = std::min(step, end - t), first = std::max<int64_t>(0, t - pad);
            const int64_t frames = std::min(T, t + n + pad) - first;
            conv->run_rows((const float*)x->data + first * C_in, rows.data(), (int)frames, (int)(t - first),
                           (int)(t - first + n));
            for (int64_t i = 0; i < n; i++)
                std::memcpy((float*)dst->data + (t + i) * C_out, rows.data() + (t - first + i) * width,
                            (size_t)C_out * sizeof(float));
        }
    }

    static void compute_mono(ggml_tensor* dst, int ith, int nth, void* userdata) {
        const auto* conv = static_cast<const Mono*>(userdata);
        const ggml_tensor* x = dst->src[0];
        const int64_t C = x->ne[0], T = x->ne[1], K = (int64_t)conv->weights.size() / C;
        for (int64_t t = T * ith / nth; t < T * (ith + 1) / nth; t++) {
            const int64_t first = std::max<int64_t>(0, t - conv->pad), end = std::min(T, t - conv->pad + K);
            const float* a = (const float*)x->data + first * C;
            const float* b = conv->weights.data() + (first - (t - conv->pad)) * C;
            const int64_t n = (end - first) * C;
            constexpr int lanes = 16;
            float sums[lanes] = {};
            int64_t i = 0;
            for (; i + lanes <= n; i += lanes)
                for (int l = 0; l < lanes; l++)
                    sums[l] += a[i + l] * b[i + l];
            float sum = conv->bias;
            for (; i < n; i++)
                sum += a[i] * b[i];
            for (const float s : sums)
                sum += s;
            ((float*)dst->data)[t] = sum;
        }
    }

    // n frames of x (C, T) from `first` on, with zeros outside
    static void copy_frames(const ggml_tensor* x, int64_t first, int64_t n, float* to) {
        const int64_t C = x->ne[0], begin = std::max<int64_t>(first, 0), end = std::min(first + n, x->ne[1]);
        if (begin >= end) {
            std::fill_n(to, n * C, 0.0f);
            return;
        }
        std::fill_n(to, (begin - first) * C, 0.0f);
        std::memcpy(to + (begin - first) * C, (const float*)x->data + begin * C,
                    (size_t)((end - begin) * C) * sizeof(float));
        std::fill_n(to + (end - first) * C, (first + n - end) * C, 0.0f);
    }

    static void compute_strided(ggml_tensor* dst, int ith, int nth, void* userdata) {
        const auto* conv = static_cast<const PackedConv1d*>(userdata);
        const ggml_tensor* x = dst->src[0];
        const int64_t C_in = x->ne[0], width = conv->input_channels, C_out = dst->ne[0];
        const int64_t stride = dst->src[1]->ne[0], pad = dst->src[1]->ne[1] - 1;
        const int64_t begin = dst->ne[1] * ith / nth, end = dst->ne[1] * (ith + 1) / nth;
        constexpr int64_t step = 40; // a multiple of the frames of every tile
        std::vector<float> rows((size_t)(step * width));
        for (int64_t t = begin; t < end; t += step) {
            const int n = (int)std::min(step, end - t);
            for (int64_t i = 0; i < n; i++)
                copy_frames(x, (t + i) * stride - pad, width / C_in, rows.data() + i * width);
            conv->run_rows(rows.data(), (float*)dst->data + t * C_out, n, 0, n);
        }
    }

    static void compute_transposed(ggml_tensor* dst, int ith, int nth, void* userdata) {
        const auto* conv = static_cast<const PackedConv1d*>(userdata);
        const ggml_tensor* x = dst->src[0];
        const int64_t C_in = x->ne[0], taps = conv->input_channels / C_in;
        const int64_t width = conv->output_channels, steps = ggml_nelements(dst) / width;
        const int64_t begin = steps * ith / nth, end = steps * (ith + 1) / nth;
        constexpr int64_t step = 40; // a multiple of the frames of every tile
        std::vector<float> rows((size_t)(step * taps * C_in));
        for (int64_t t = begin; t < end; t += step) {
            const int n = (int)std::min(step, end - t);
            for (int64_t i = 0; i < n; i++)
                copy_frames(x, t + i - taps + 1, taps, rows.data() + i * taps * C_in);
            conv->run_rows(rows.data(), (float*)dst->data + t * width, n, 0, n);
        }
    }

    std::map<std::tuple<ggml_tensor*, ggml_tensor*, int, int, int>, std::unique_ptr<PackedConv1d>> convs_;
    std::map<std::tuple<ggml_tensor*, ggml_tensor*, int>, std::unique_ptr<Mono>> mono_;
    std::map<std::tuple<ggml_tensor*, ggml_tensor*, int>, std::unique_ptr<PackedGroupedConv1d>> grouped_;
};

} // namespace core_cpu_conv1d
