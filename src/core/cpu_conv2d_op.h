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
    int stride_h = 1; // from row to row

    bool valid() const { return Kw > 0; }

    // w [C_out][C_in][K_h][K_w] and b [C_out] or null. The same padding in both directions, and the same stride unless
    // `row_stride` is given. False without tiles for this many output channels, or without a CPU that has them.
    bool pack(const float* w, const float* b, int kw, int kh, int in, int out, int stride_value, int pad_value,
              int row_stride = 0) {
        using namespace core_cpu_conv1d;
        if (resolve_isa(best_isa(), out) == Isa::scalar || stride_value < 1 || pad_value < 0)
            return false;
        // [C_out][channels][taps]: with a stride the channels are [K_w][K_h][C_in], else [K_h][C_in]
        const int64_t taps = stride_value == 1 ? kw : 1, places = kw / taps, width = places * kh * in;
        std::vector<float> to((std::size_t)(out * width * taps));
        for (int64_t o = 0; o < out; o++)
            for (int64_t i = 0; i < in; i++)
                for (int64_t y = 0; y < kh; y++)
                    for (int64_t x = 0; x < kw; x++) {
                        const int64_t channel = ((places == 1 ? 0 : x) * kh + y) * in + i;
                        to[(std::size_t)((o * width + channel) * taps + (places == 1 ? x : 0))] =
                            w[((o * in + i) * kh + y) * kw + x];
                    }
        if (!tiles.reset(to.data(), b, (int)taps, (int)width, out, 1, 0))
            return false;
        tiles.use_fused();
        Kw = kw, Kh = kh, C_in = in, C_out = out, stride = stride_value, pad = pad_value;
        stride_h = row_stride > 0 ? row_stride : stride_value;
        return true;
    }

    // w (K_w, K_h, C_in, C_out) as for ggml_conv_2d, any type; b (C_out) or null
    bool pack(const ggml_tensor* w, const ggml_tensor* b, int stride_value, int pad_value, int row_stride = 0) {
        const std::vector<float> weights = core_cpu::to_f32(w), bias = core_cpu::to_f32(b);
        if ((int64_t)weights.size() != ggml_nelements(w) || (b && (int64_t)bias.size() != w->ne[3]))
            return false;
        return pack(weights.data(), b ? bias.data() : nullptr, (int)w->ne[0], (int)w->ne[1], (int)w->ne[2],
                    (int)w->ne[3], stride_value, pad_value, row_stride);
    }

    int64_t size(int64_t n, int K) const { return (n + 2 * pad - K) / stride + 1; } // places in a row
    int64_t rows(int64_t H) const { return (H + 2 * pad - Kh) / stride_h + 1; }

    // Row `row` of the result, W_out = size(W, Kw) places of C_out channels, from x [H][W][C_in]. `in` is work space.
    void run_row(const float* x, int64_t W, int64_t H, int64_t row, float* out, std::vector<float>& in) const {
        // The padding goes into the buffer: at the ends of its input the tiles would compute one place at a time.
        const bool strided = stride > 1;
        const int64_t C = C_in, W_out = size(W, Kw), places = strided ? Kw : 1, width = places * Kh * C;
        const int64_t frames = strided ? W_out : W + 2 * pad;
        in.resize((std::size_t)(frames * width));
        for (int64_t kh = 0; kh < Kh; kh++) {
            const int64_t h = row * stride_h - pad + kh;
            const float* line = h >= 0 && h < H ? x + h * W * C : nullptr;
            for (int64_t t = 0; t < frames; t++)
                for (int64_t kw = 0; kw < places; kw++) {
                    float* to = in.data() + t * width + (kw * Kh + kh) * C;
                    const int64_t from = t * stride - pad + kw;
                    if (line && from >= 0 && from < W)
                        std::memcpy(to, line + from * C, (std::size_t)C * sizeof(float));
                    else
                        std::fill_n(to, C, 0.0f);
                }
        }
        tiles.run_rows(in.data(), out, (int)frames, 0, (int)W_out);
    }
};

namespace detail {

inline void op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const PackedConv2d& conv = *static_cast<const PackedConv2d*>(userdata);
    const ggml_tensor* x = dst->src[0];
    const int64_t W = x->ne[1], H = x->ne[2], H_out = dst->ne[2], rows = H_out * dst->ne[3];
    std::vector<float> in;
    for (int64_t row = rows * ith / nth; row < rows * (ith + 1) / nth; row++)
        conv.run_row((const float*)x->data + row / H_out * H * W * conv.C_in, W, H, row % H_out,
                     (float*)dst->data + row * dst->ne[1] * conv.C_out, in);
}

} // namespace detail

// x (C_in, W, H, N) F32 -> (C_out, W', H', N). `conv` must live as long as the graph.
inline ggml_tensor* conv2d(ggml_context* ctx, ggml_tensor* x, const PackedConv2d& conv) {
    GGML_ASSERT(conv.valid() && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == conv.C_in);
    const int64_t W = conv.size(x->ne[1], conv.Kw), H = conv.rows(x->ne[2]);
    GGML_ASSERT(W > 0 && H > 0);
    ggml_tensor* args[] = {x};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, conv.C_out, W, H, x->ne[3], args, 1, detail::op, GGML_N_TASKS_MAX,
                          const_cast<PackedConv2d*>(&conv));
}

} // namespace core_cpu_conv2d
