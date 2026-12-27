// core/cpu_time_pool.h — statistics over the frames of a (C, T) tensor as CPU operations, for speaker embeddings.
//
// ggml reduces along the first dimension only, so a (C, T) graph would have to transpose first. Here each thread takes
// some channels and passes over the frames once or twice. Custom ops: only for graphs that run on the CPU backend.
#pragma once

#include "ggml.h"

#include "core/cpu_softmax.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace core_cpu_time_pool {

constexpr float kMinVariance = 1e-10f;

namespace detail {

constexpr int64_t kBlock = 64; // channels at a time, so that the sums stay in the L1 cache
constexpr int64_t kRun = 32;   // frames whose sum is kept in single precision

inline void channels(const ggml_tensor* x, int ith, int nth, int64_t& begin, int64_t& end) {
    const int64_t blocks = (x->ne[0] + kBlock - 1) / kBlock;
    begin = blocks * ith / nth * kBlock;
    end = std::min(blocks * (ith + 1) / nth * kBlock, x->ne[0]);
}

// Calls add(t, sums) for every frame; the sums of n values have double precision over all frames.
template <typename Add> void sum_frames(int64_t T, int64_t n, double* total, Add add) {
    float sums[2 * kBlock];
    std::fill_n(total, n, 0.0);
    for (int64_t t = 0; t < T;) {
        std::fill_n(sums, n, 0.0f);
        for (const int64_t end = std::min(t + kRun, T); t < end; t++)
            add(t, sums);
        for (int64_t i = 0; i < n; i++)
            total[i] += sums[i];
    }
}

inline void write(double mean, double square, float* to_mean, float* to_std) {
    *to_mean = (float)mean;
    if (to_std)
        *to_std = std::sqrt(std::max((float)(square - mean * mean), kMinVariance));
}

inline void mean_op(ggml_tensor* dst, int ith, int nth, void*) {
    const ggml_tensor* x = dst->src[0];
    const int64_t C = x->ne[0], T = x->ne[1];
    const bool with_std = dst->ne[0] == 2 * C;
    int64_t begin, end;
    channels(x, ith, nth, begin, end);
    double sums[2 * kBlock];
    for (int64_t c0 = begin; c0 < end; c0 += kBlock) {
        const int64_t n = std::min(kBlock, end - c0);
        const float* from = (const float*)x->data + c0;
        float* to = (float*)dst->data + c0;
        sum_frames(T, 2 * kBlock, sums, [&](int64_t t, float* s) {
            const float* row = from + t * C;
            for (int64_t i = 0; i < n; i++)
                s[i] += row[i];
            for (int64_t i = 0; with_std && i < n; i++)
                s[kBlock + i] += row[i] * row[i];
        });
        for (int64_t i = 0; i < n; i++)
            write(sums[i] / (double)T, sums[kBlock + i] / (double)T, to + i, with_std ? to + C + i : nullptr);
    }
}

inline void attentive_op(ggml_tensor* dst, int ith, int nth, void*) {
    const ggml_tensor *x = dst->src[0], *scores = dst->src[1];
    const int64_t C = x->ne[0], T = x->ne[1];
    int64_t begin, end;
    channels(x, ith, nth, begin, end);
    double sums[2 * kBlock], weights[kBlock];
    float top[kBlock];
    std::vector<float> exps((size_t)(kBlock * T));
    for (int64_t c0 = begin; c0 < end; c0 += kBlock) {
        const int64_t n = std::min(kBlock, end - c0);
        const float *from = (const float*)x->data + c0, *score = (const float*)scores->data + c0;
        float* to = (float*)dst->data + c0;
        std::copy_n(score, n, top);
        for (int64_t t = 1; t < T; t++)
            for (int64_t i = 0; i < n; i++)
                top[i] = std::max(top[i], score[t * C + i]);
        sum_frames(T, kBlock, weights, [&](int64_t t, float* s) {
            const float* row = score + t * C;
            float* e = exps.data() + t * kBlock;
            for (int64_t i = 0; i < n; i++)
                e[i] = core_cpu_softmax::exp_nonpositive(row[i] - top[i]);
            for (int64_t i = 0; i < n; i++)
                s[i] += e[i];
        });
        sum_frames(T, 2 * kBlock, sums, [&](int64_t t, float* s) {
            const float *row = from + t * C, *e = exps.data() + t * kBlock;
            for (int64_t i = 0; i < n; i++) {
                const float weighted = e[i] * row[i];
                s[i] += weighted;
                s[kBlock + i] += weighted * row[i];
            }
        });
        for (int64_t i = 0; i < n; i++)
            write(sums[i] / weights[i], sums[kBlock + i] / weights[i], to + i, to + C + i);
    }
}

inline ggml_tensor* rows(const ggml_tensor* x) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[2] * x->ne[3] == 1);
    return const_cast<ggml_tensor*>(x);
}

} // namespace detail

// x (C, T) -> (C): the mean of every channel
inline ggml_tensor* mean(ggml_context* ctx, ggml_tensor* x) {
    ggml_tensor* args[] = {detail::rows(x)};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], 1, 1, 1, args, 1, detail::mean_op, GGML_N_TASKS_MAX, nullptr);
}

// x (C, T) -> (2 * C): the means, then the standard deviations, with variances of at least 1e-10
inline ggml_tensor* mean_std(ggml_context* ctx, ggml_tensor* x) {
    ggml_tensor* args[] = {detail::rows(x)};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 2 * x->ne[0], 1, 1, 1, args, 1, detail::mean_op, GGML_N_TASKS_MAX,
                          nullptr);
}

// The same with every frame of a channel weighted by the softmax over time of `scores` (C, T)
inline ggml_tensor* attentive_mean_std(ggml_context* ctx, ggml_tensor* x, ggml_tensor* scores) {
    GGML_ASSERT(ggml_are_same_shape(x, scores));
    ggml_tensor* args[] = {detail::rows(x), detail::rows(scores)};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 2 * x->ne[0], 1, 1, 1, args, 2, detail::attentive_op, GGML_N_TASKS_MAX,
                          nullptr);
}

} // namespace core_cpu_time_pool
