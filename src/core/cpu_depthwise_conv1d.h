// core/cpu_depthwise_conv1d.h — the depthwise Conv1d of Conformer blocks as one CPU operation on (C, T) tensors.
//
//   y[t][c] = sum_k w[c][k] * x[t - left + k * dilation][c]        with zeros outside x
//
// ggml_conv_2d_dw_direct and ggml_conv_1d_dw want (T, C): a graph transposes twice around them, converts the kernel, and cuts
// off the frames that causal padding adds. Here x stays as it is. 64 channels of some frames at a time are copied together,
// because whole frames of 1,024 channels lie 4 KB apart and would push each other out of the L1 cache.
//
// A ggml custom op, so only for graphs that run on the CPU backend.
#pragma once

#include "ggml.h"

#include "core/cpu_packed_conv1d.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace core_cpu_depthwise {

namespace detail {

constexpr int kLanes = 64; // channels at a time

// One frame of 64 channels: w is K rows of 64, x too, but only every `dilation`-th row counts.
inline void frame_portable(const float* x, const float* w, int K, int dilation, float* y) {
    for (int part = 0; part < kLanes; part += 16) {
        float sum[16] = {};
        for (int k = 0; k < K; k++)
            for (int c = 0; c < 16; c++)
                sum[c] += w[k * kLanes + part + c] * x[k * dilation * kLanes + part + c];
        std::memcpy(y + part, sum, sizeof(sum));
    }
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2,fma"))) inline void frame_avx2(const float* x, const float* w, int K, int dilation,
                                                           float* y) {
    for (int part = 0; part < kLanes; part += 32) {
        const float *a = x + part, *b = w + part;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        for (int k = 0; k < K; k++, a += dilation * kLanes, b += kLanes) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(b), _mm256_loadu_ps(a), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(b + 8), _mm256_loadu_ps(a + 8), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(b + 16), _mm256_loadu_ps(a + 16), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(b + 24), _mm256_loadu_ps(a + 24), s3);
        }
        _mm256_storeu_ps(y + part, s0);
        _mm256_storeu_ps(y + part + 8, s1);
        _mm256_storeu_ps(y + part + 16, s2);
        _mm256_storeu_ps(y + part + 24, s3);
    }
}

__attribute__((target("avx512f"))) inline void frame_avx512(const float* x, const float* w, int K, int dilation,
                                                            float* y) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int k = 0; k < K; k++, x += dilation * kLanes, w += kLanes) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(w), _mm512_loadu_ps(x), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + 16), _mm512_loadu_ps(x + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(w + 32), _mm512_loadu_ps(x + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(w + 48), _mm512_loadu_ps(x + 48), s3);
    }
    _mm512_storeu_ps(y, s0);
    _mm512_storeu_ps(y + 16, s1);
    _mm512_storeu_ps(y + 32, s2);
    _mm512_storeu_ps(y + 48, s3);
}
#endif

using Frame = void (*)(const float*, const float*, int, int, float*);

inline Frame best_frame() {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    if (__builtin_cpu_supports("avx512f"))
        return frame_avx512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return frame_avx2;
#endif
    return frame_portable;
}

inline void op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const ggml_tensor *x = dst->src[0], *w = dst->src[1];
    const int left = (int)((intptr_t)userdata & 0xffff), dilation = (int)((intptr_t)userdata >> 16);
    const int K = (int)w->ne[0], C = (int)x->ne[0], T_in = (int)x->ne[1];
    const int64_t T = dst->ne[1], begin = T * ith / nth, end = T * (ith + 1) / nth;
    if (begin == end)
        return;
    static const Frame frame = best_frame();
    constexpr int step = 64; // frames at a time
    const int before = (K - 1) * dilation;

    // (K, C) -> per 64 channels K rows
    const int parts = (C + kLanes - 1) / kLanes;
    std::vector<float> kernel((std::size_t)parts * K * kLanes, 0.0f), line((std::size_t)K);
    for (int c = 0; c < C; c++) {
        const char* from = (const char*)w->data + (std::size_t)c * K * ggml_type_size(w->type);
        if (w->type == GGML_TYPE_F16)
            ggml_fp16_to_fp32_row((const ggml_fp16_t*)from, line.data(), K);
        else
            std::memcpy(line.data(), from, K * sizeof(float));
        for (int k = 0; k < K; k++)
            kernel[((std::size_t)(c / kLanes) * K + k) * kLanes + c % kLanes] = line[(std::size_t)k];
    }

    std::vector<float> in((std::size_t)(step + before) * kLanes);
    float out[kLanes] = {};
    for (int64_t t0 = begin; t0 < end; t0 += step) {
        const int frames = (int)std::min<int64_t>(step, end - t0);
        for (int part = 0; part < parts; part++) {
            const int c0 = part * kLanes, lanes = std::min(kLanes, C - c0);
            for (int i = 0; i < frames + before; i++) {
                float* to = in.data() + (std::size_t)i * kLanes;
                const int64_t t = t0 - left + i;
                const int have = t >= 0 && t < T_in ? lanes : 0;
                if (have)
                    std::memcpy(to, (const float*)((const char*)x->data + t * x->nb[1]) + c0, have * sizeof(float));
                std::fill(to + have, to + kLanes, 0.0f);
            }
            const float* weights = kernel.data() + (std::size_t)part * K * kLanes;
            for (int i = 0; i < frames; i++) {
                float* to = (float*)((char*)dst->data + (t0 + i) * dst->nb[1]) + c0;
                frame(in.data() + (std::size_t)i * kLanes, weights, K, dilation, lanes == kLanes ? to : out);
                if (lanes < kLanes)
                    std::memcpy(to, out, lanes * sizeof(float));
            }
        }
    }
}

} // namespace detail

inline const char* frame_kernel_name() {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    const auto frame = detail::best_frame();
    if (frame == detail::frame_avx512)
        return "avx512f";
    if (frame == detail::frame_avx2)
        return "avx2_fma";
#endif
    return "portable";
}

inline bool supported(const ggml_tensor* w) {
    return (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16) && ggml_is_contiguous(w);
}

// x (C, T) F32 by w, F32 or F16 with K values for each of the C channels, after `left` and before `right` zeros
// -> (C, T + left + right - (K - 1) * dilation)
inline ggml_tensor* conv1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, int left, int right, int dilation = 1) {
    const int64_t K = w->ne[0], T = x->ne[1] + left + right - (K - 1) * dilation;
    GGML_ASSERT(supported(w) && ggml_nelements(w) == K * x->ne[0] && T > 0 && left >= 0 && right >= 0);
    GGML_ASSERT(left < 0x10000 && dilation >= 1 && dilation < 0x8000);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->ne[2] * x->ne[3] == 1);
    ggml_tensor* args[] = {x, w};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], T, 1, 1, args, 2, detail::op, GGML_N_TASKS_MAX,
                          (void*)((intptr_t)dilation << 16 | left));
}

} // namespace core_cpu_depthwise
