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
            x->ne[0] == w->ne[1] && resolve_isa(conv_isa(), C_out) != Isa::scalar) {
            if (!ggml_is_contiguous(x))
                x = ggml_cont(g, x);
#if defined(__wasm_simd128__)
            // Memory is scarce in a browser: no packed copy of the weights stays.
            if ((w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) && ggml_is_contiguous(w) &&
                (!b || b->type == GGML_TYPE_F32)) {
                ggml_tensor* from[] = {x, w, b};
                return ggml_custom_4d(g, GGML_TYPE_F32, C_out, x->ne[1], 1, 1, from, b ? 3 : 2, compute_unpacked,
                                      GGML_N_TASKS_MAX, (void*)(intptr_t)dilation);
            }
#endif
            ggml_tensor* args[] = {x};
            return ggml_custom_4d(g, GGML_TYPE_F32, C_out, x->ne[1], 1, 1, args, 1, compute, GGML_N_TASKS_MAX,
                                  packed(w, b, pad, dilation));
        }
        ggml_tensor* y = ggml_conv_1d(g, w, ggml_cont(g, ggml_transpose(g, x)), 1, pad, dilation);
        y = ggml_cont(g, ggml_transpose(g, y));
        return b ? ggml_add(g, y, b) : y;
    }

    // The same without padding and with a stride: (C_out, (T - K) / stride + 1), or null without tiles for this width.
    ggml_tensor* conv1d_strided(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int stride) {
        const int64_t K = w->ne[0], C_out = w->ne[2];
        if (!on_cpu || !enabled() || x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->ne[0] != w->ne[1] || x->ne[1] < K || stride < 1 || resolve_isa(conv_isa(), (int)C_out) == Isa::scalar)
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
    bool usable() const { return on_cpu && enabled() && conv_isa() != Isa::scalar; }

    static bool enabled() {
        static const bool on = [] {
            const char* e = std::getenv("CRISPASR_PACKED_CONV");
            return !(e && *e == '0');
        }();
        return on;
    }

private:
    PackedConv1d* packed(ggml_tensor* w, ggml_tensor* b, int pad, int dilation, int stride = 0) {
        std::unique_ptr<PackedConv1d>& c = convs_[std::make_tuple(w, b, pad, dilation, stride)];
        if (!c) {
            const std::vector<float> weights = core_cpu::to_f32(w), bias = core_cpu::to_f32(b);
            c.reset(new PackedConv1d);
            c->reset(weights.data(), b ? bias.data() : nullptr, (int)w->ne[0], (int)w->ne[1], (int)w->ne[2], dilation,
                     pad);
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

#if defined(__wasm_simd128__)
    // Packs the weights of one tile's channels at a time, right before it uses them.
    static void compute_unpacked(ggml_tensor* dst, int ith, int nth, void* dilation) {
        const ggml_tensor *x = dst->src[0], *w = dst->src[1], *b = dst->src[2];
        const int K = (int)w->ne[0], C_in = (int)w->ne[1], C_out = (int)w->ne[2], T = (int)x->ne[1];
        constexpr int step = 4 * detail::WasmTile::blocks;
        const int groups = (C_out + step - 1) / step;
        // by channels, where each thread packs only its own, or by frames when these are too few
        const bool by_channels = groups >= 2 * nth;
        const int first = by_channels ? groups * ith / nth : 0, last = by_channels ? groups * (ith + 1) / nth : groups;
        const int begin = by_channels ? 0 : (int)((int64_t)T * ith / nth);
        const int end = by_channels ? T : (int)((int64_t)T * (ith + 1) / nth);
        const size_t kernel_size = (size_t)K * C_in;
        std::vector<float> rows(w->type == GGML_TYPE_F16 ? kernel_size * step : 0);
        PackedConv1d conv;
        for (int c = first * step; c < std::min(last * step, C_out); c += step) {
            const int n = std::min(step, C_out - c), d = (int)(intptr_t)dilation;
            const float* from = rows.data();
            if (w->type == GGML_TYPE_F16)
                ggml_fp16_to_fp32_row((const ggml_fp16_t*)w->data + c * kernel_size, rows.data(), n * kernel_size);
            else
                from = (const float*)w->data + c * kernel_size;
            conv.reset(from, b ? (const float*)b->data + c : nullptr, K, C_in, n, d, (K - 1) * d / 2);
            conv.output_stride = C_out;
            conv.run_rows((const float*)x->data, (float*)dst->data + c, T, begin, end);
        }
    }
#endif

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
