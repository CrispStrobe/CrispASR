// core/cpu_conv_subsampling.h — the convolutions in front of a FastConformer ("dw_striding" by 8) as CPU operations.
//
//   conv 3x3 stride 2 (1 -> C), ReLU, [ depthwise 3x3 stride 2, pointwise (C -> C), ReLU ] twice
//
// Each convolution over places and frames has one zero before and one after, or two before and one after ("causal").
//
// ggml_conv_2d and ggml_conv_2d_dw write their input out nine times first (im2col): five minutes of audio needed two
// buffers of 2.2 GB. Here the channels of one place are next to each other in memory, and every thread computes a few
// frames at a time.
//
// ggml custom ops, so only for graphs that run on the CPU backend. Needs a CPU with tiles in core/cpu_packed_conv1d.h.
#pragma once

#include "ggml.h"

#include "core/cpu_packed_conv1d.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace core_cpu_subsampling {

inline bool available() {
    return core_cpu_conv1d::best_isa() != core_cpu_conv1d::Isa::scalar;
}

inline bool weight_supported(const ggml_tensor* t) {
    return t && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32) && ggml_is_contiguous(t);
}

namespace detail {

inline int halved(int n, int before) {
    return (n + before + 1 - 3) / 2 + 1; // kernel 3, stride 2, `before` zeros in front and one behind
}

inline std::vector<float> values(const ggml_tensor* t) {
    std::vector<float> out((std::size_t)ggml_nelements(t));
    if (t->type == GGML_TYPE_F16)
        ggml_fp16_to_fp32_row((const ggml_fp16_t*)t->data, out.data(), (int64_t)out.size());
    else
        std::copy_n((const float*)t->data, out.size(), out.data());
    return out;
}

// y [n, C] = weights [C][K] applied to x [n, K]
inline bool pack(core_cpu_conv1d::PackedConv1d& conv, const ggml_tensor* weight, const ggml_tensor* bias, int K,
                 int C) {
    if (!conv.reset(values(weight).data(), values(bias).data(), 1, K, C, 1, 0))
        return false;
    conv.use_fused();
    return true;
}

inline void relu(float* x, std::size_t n) {
    for (std::size_t i = 0; i < n; i++)
        x[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

// Depthwise 3x3 with stride 2, then pointwise, then ReLU.
struct Stage {
    int C = 0, before = 1;
    std::vector<float> depthwise; // [9][C]
    std::vector<float> depthwise_bias;
    core_cpu_conv1d::PackedConv1d pointwise;
    std::vector<float> between;

    Stage(const ggml_tensor* dw, const ggml_tensor* dw_bias, const ggml_tensor* pw, const ggml_tensor* pw_bias,
          int before_)
        : C((int)ggml_nelements(dw_bias)), before(before_), depthwise((std::size_t)9 * C),
          depthwise_bias(values(dw_bias)) {
        const std::vector<float> w = values(dw);
        for (int c = 0; c < C; c++)
            for (int k = 0; k < 9; k++)
                depthwise[(std::size_t)k * C + c] = w[(std::size_t)c * 9 + k];
        pack(pointwise, pw, pw_bias, C, C);
    }

    // Frame t of the output [bins/2, C]. `x` holds frames [x_begin, x_begin + ..) of the input [frames][bins][C].
    void frame(const float* x, int x_begin, int frames, int bins, int t, float* y) {
        const int out_bins = halved(bins, before);
        between.resize((std::size_t)out_bins * C);
        for (int f = 0; f < out_bins; f++) {
            float* to = between.data() + (std::size_t)f * C;
            std::copy_n(depthwise_bias.data(), C, to);
            for (int i = 0; i < 3; i++) {
                const int tt = 2 * t - before + i;
                if (tt < 0 || tt >= frames)
                    continue;
                for (int j = 0; j < 3; j++) {
                    const int ff = 2 * f - before + j;
                    if (ff < 0 || ff >= bins)
                        continue;
                    const float* from = x + ((std::size_t)(tt - x_begin) * bins + ff) * C;
                    const float* w = depthwise.data() + (std::size_t)(i * 3 + j) * C;
                    for (int c = 0; c < C; c++)
                        to[c] += w[c] * from[c];
                }
            }
        }
        pointwise.run_rows(between.data(), y, out_bins, 0, out_bins);
        relu(y, (std::size_t)out_bins * C);
    }
};

// mel [bins, frames] -> [C, bins/4, frames/4]
inline void first_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const int before = (int)(intptr_t)userdata;
    const ggml_tensor* mel = dst->src[0];
    const int bins = (int)mel->ne[0], frames = (int)mel->ne[1], C = (int)dst->ne[0];
    const int bins1 = halved(bins, before), frames1 = halved(frames, before);
    core_cpu_conv1d::PackedConv1d conv;
    pack(conv, dst->src[1], dst->src[2], 9, C);
    Stage stage(dst->src[3], dst->src[4], dst->src[5], dst->src[6], before);

    constexpr int step = 8;
    std::vector<float> patches((std::size_t)bins1 * 9), first((std::size_t)(2 * step + 1) * bins1 * C);
    const int begin = (int)(dst->ne[2] * ith / nth), end = (int)(dst->ne[2] * (ith + 1) / nth);
    int have_begin = 0, have_end = 0; // the frames in `first`
    for (int t0 = begin; t0 < end; t0 += step) {
        const int t1 = std::min(end, t0 + step);
        const int need_begin = std::max(0, 2 * t0 - before), need_end = std::min(frames1, 2 * t1 + 1 - before);
        const std::size_t frame = (std::size_t)bins1 * C;
        const int kept = std::max(0, have_end - need_begin);
        if (kept > 0)
            std::copy_n(first.data() + (need_begin - have_begin) * frame, kept * frame, first.data());
        for (int t = need_begin + kept; t < need_end; t++) {
            for (int f = 0; f < bins1; f++)
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        const int tt = 2 * t - before + i, ff = 2 * f - before + j;
                        const bool inside = tt >= 0 && tt < frames && ff >= 0 && ff < bins;
                        patches[(std::size_t)f * 9 + i * 3 + j] =
                            inside ? ((const float*)((const char*)mel->data + tt * mel->nb[1]))[ff] : 0.0f;
                    }
            float* to = first.data() + (t - need_begin) * frame;
            conv.run_rows(patches.data(), to, bins1, 0, bins1);
            relu(to, frame);
        }
        have_begin = need_begin;
        have_end = need_end;
        for (int t = t0; t < t1; t++)
            stage.frame(first.data(), have_begin, frames1, bins1, t, (float*)((char*)dst->data + t * dst->nb[2]));
    }
}

// [C, bins, frames] -> [bins/2 * C, frames/2], the bins of one channel next to each other
inline void second_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const int before = (int)(intptr_t)userdata;
    const ggml_tensor* x = dst->src[0];
    const int C = (int)x->ne[0], bins = (int)x->ne[1], frames = (int)x->ne[2], out_bins = halved(bins, before);
    Stage stage(dst->src[1], dst->src[2], dst->src[3], dst->src[4], before);
    std::vector<float> y((std::size_t)out_bins * C);
    for (int t = (int)(dst->ne[1] * ith / nth); t < (int)(dst->ne[1] * (ith + 1) / nth); t++) {
        stage.frame((const float*)x->data, 0, frames, bins, t, y.data());
        float* to = (float*)((char*)dst->data + t * dst->nb[1]);
        for (int f = 0; f < out_bins; f++)
            for (int c = 0; c < C; c++)
                to[c * out_bins + f] = y[(std::size_t)f * C + c];
    }
}

} // namespace detail

// True when subsample() takes these weights: five kernels, each followed by its bias.
inline bool supported(ggml_tensor* const (&w)[10]) {
    for (const ggml_tensor* t : w)
        if (!weight_supported(t))
            return false;
    const int64_t C = ggml_nelements(w[1]);
    if (!available() || C % core_cpu_conv1d::isa_width(core_cpu_conv1d::best_isa()) != 0)
        return false;
    for (int i = 0; i < 10; i += 2)
        if (ggml_nelements(w[i + 1]) != C || ggml_nelements(w[i]) != C * (i == 4 || i == 8 ? C : 9))
            return false;
    return true;
}

// mel [bins, frames] -> [bins/8 * C, frames/8]
inline ggml_tensor* subsample(ggml_context* ctx, ggml_tensor* mel, ggml_tensor* const (&w)[10], bool causal = false) {
    GGML_ASSERT(mel->type == GGML_TYPE_F32 && ggml_n_dims(mel) <= 2 && mel->nb[0] == sizeof(float));
    const int64_t C = ggml_nelements(w[1]);
    const int before = causal ? 2 : 1;
    void* const userdata = (void*)(intptr_t)before;
    const auto halved = [&](int64_t n) { return detail::halved((int)n, before); };
    const int bins = halved(halved(mel->ne[0])), frames = halved(halved(mel->ne[1]));
    ggml_tensor* first[] = {mel, w[0], w[1], w[2], w[3], w[4], w[5]};
    ggml_tensor* x =
        ggml_custom_4d(ctx, GGML_TYPE_F32, C, bins, frames, 1, first, 7, detail::first_op, GGML_N_TASKS_MAX, userdata);
    ggml_tensor* second[] = {x, w[6], w[7], w[8], w[9]};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, halved(bins) * C, halved(frames), 1, 1, second, 5, detail::second_op,
                          GGML_N_TASKS_MAX, userdata);
}

} // namespace core_cpu_subsampling
