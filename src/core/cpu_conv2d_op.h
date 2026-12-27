// core/cpu_conv2d_op.h — Conv2d as one CPU operation on (C, W, H, N) tensors, with the tiles of core/cpu_packed_conv1d.h.
//
// ggml_conv_2d writes all inputs of every output place next to each other first (im2col): nine copies of the activations
// for a 3x3 kernel. Here the channels of one place are neighbours in memory. An output row depends on K_h input rows; side
// by side they are the K_h * C input channels of an ordinary Conv1d along the row. A stride along the row makes the K_w
// places channels as well.
//
// A ggml custom op, so only for graphs that run on the CPU backend.
#pragma once

#include "ggml.h"

#include "core/cpu_ops.h"
#include "core/cpu_packed_conv1d.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace core_cpu_conv2d {

// Pack it once when the model is loaded; after that any number of threads and graphs can use it.
struct PackedConv2d {
    core_cpu_conv1d::PackedConv1d tiles;
    int Kw = 0, Kh = 0, C_in = 0, C_out = 0, stride = 1, pad = 0;

    bool valid() const { return Kw > 0; }

    // w (K_w, K_h, C_in, C_out) as for ggml_conv_2d, any type; b (C_out) or null. The same stride and padding in both
    // directions. False without tiles for this many output channels, or without a CPU that has them.
    bool pack(const ggml_tensor* w, const ggml_tensor* b, int stride_value, int pad_value) {
        using namespace core_cpu_conv1d;
        const int channels = (int)w->ne[3];
        if (resolve_isa(best_isa(), channels) == Isa::scalar || stride_value < 1 || pad_value < 0)
            return false;
        const int64_t kw = w->ne[0], kh = w->ne[1], in = w->ne[2], taps = stride_value == 1 ? kw : 1;
        const std::vector<float> from = core_cpu::to_f32(w), bias = core_cpu::to_f32(b);
        if ((int64_t)from.size() != ggml_nelements(w) || (b && (int64_t)bias.size() != channels))
            return false;
        // [C_out][taps' channels][taps]: with a stride the channels are [kw][kh][C_in], else [kh][C_in]
        std::vector<float> to(from.size());
        const int64_t places = kw / taps, width = places * kh * in;
        for (int64_t o = 0; o < channels; o++)
            for (int64_t i = 0; i < in; i++)
                for (int64_t y = 0; y < kh; y++)
                    for (int64_t x = 0; x < kw; x++) {
                        const int64_t channel = ((places == 1 ? 0 : x) * kh + y) * in + i;
                        to[(size_t)((o * width + channel) * taps + (places == 1 ? x : 0))] =
                            from[(size_t)(((o * in + i) * kh + y) * kw + x)];
                    }
        if (!tiles.reset(to.data(), b ? bias.data() : nullptr, (int)taps, (int)width, channels, 1, 0))
            return false;
        tiles.use_fused();
        Kw = (int)kw, Kh = (int)kh, C_in = (int)in, C_out = channels, stride = stride_value, pad = pad_value;
        return true;
    }

    int64_t size(int64_t n, int K) const { return (n + 2 * pad - K) / stride + 1; }
};

namespace detail {

inline void op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const PackedConv2d& conv = *static_cast<const PackedConv2d*>(userdata);
    const ggml_tensor* x = dst->src[0];
    const int64_t C = conv.C_in, W = x->ne[1], H = x->ne[2], W_out = dst->ne[1], H_out = dst->ne[2];
    const int64_t rows = H_out * dst->ne[3], begin = rows * ith / nth, end = rows * (ith + 1) / nth;
    // The padding goes into the buffer: at the ends of its input the tiles would compute one place at a time.
    const bool strided = conv.stride > 1;
    const int64_t places = strided ? conv.Kw : 1, width = places * conv.Kh * C;
    const int64_t frames = strided ? W_out : W + 2 * conv.pad;
    std::vector<float> in((std::size_t)(frames * width));
    for (int64_t row = begin; row < end; row++) {
        const int64_t top = row % H_out * conv.stride - conv.pad;
        const float* image = (const float*)x->data + row / H_out * H * W * C;
        for (int64_t kh = 0; kh < conv.Kh; kh++) {
            const int64_t h = top + kh;
            const float* line = h >= 0 && h < H ? image + h * W * C : nullptr;
            for (int64_t t = 0; t < frames; t++)
                for (int64_t kw = 0; kw < places; kw++) {
                    float* to = in.data() + t * width + (kw * conv.Kh + kh) * C;
                    const int64_t from = t * conv.stride - conv.pad + kw;
                    if (line && from >= 0 && from < W)
                        std::memcpy(to, line + from * C, (std::size_t)C * sizeof(float));
                    else
                        std::fill_n(to, C, 0.0f);
                }
        }
        conv.tiles.run_rows(in.data(), (float*)dst->data + row * W_out * conv.C_out, (int)frames, 0, (int)W_out);
    }
}

} // namespace detail

// x (C_in, W, H, N) F32 -> (C_out, W', H', N). `conv` must live as long as the graph.
inline ggml_tensor* conv2d(ggml_context* ctx, ggml_tensor* x, const PackedConv2d& conv) {
    GGML_ASSERT(conv.valid() && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == conv.C_in);
    const int64_t W = conv.size(x->ne[1], conv.Kw), H = conv.size(x->ne[2], conv.Kh);
    GGML_ASSERT(W > 0 && H > 0);
    ggml_tensor* args[] = {x};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, conv.C_out, W, H, x->ne[3], args, 1, detail::op, GGML_N_TASKS_MAX,
                          const_cast<PackedConv2d*>(&conv));
}

} // namespace core_cpu_conv2d
