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

#include <cstdlib>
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
    PackedConv1d* packed(ggml_tensor* w, ggml_tensor* b, int pad, int dilation) {
        std::unique_ptr<PackedConv1d>& c = convs_[std::make_tuple(w, b, pad, dilation)];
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

    std::map<std::tuple<ggml_tensor*, ggml_tensor*, int, int>, std::unique_ptr<PackedConv1d>> convs_;
};

} // namespace core_cpu_conv1d
