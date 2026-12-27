// core/cpu_snake.h — the Snake activation of BigVGAN-style vocoders as one CPU op on (C, T) tensors.
//
// core_act::snake_alpha builds it from five ggml nodes, and ggml_sin calls the scalar sinf() for every element.
// Near the output of a vocoder that is a fifth of the run time. This is a ggml custom op, so only for graphs that
// run on the CPU backend.

#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#define CRISPASR_CPU_SNAKE_X86 1
#include <immintrin.h>
#else
#define CRISPASR_CPU_SNAKE_X86 0
#endif

namespace core_cpu_snake {

// y = x + sin^2(alpha * x) * inv_alpha for one row of n channels. sin^2 has period pi, so the argument is reduced to
// [-pi/2, pi/2] without tracking a sign. Absolute error of the sine: about 2e-7 for |alpha * x| up to 1000.
// No branches or calls: compilers vectorize it.
inline void snake_portable(const float* x, const float* alpha, const float* inv_alpha, float* y, int64_t n) {
    // pi in parts; k * the first two is exact for |k| < 2^13.
    constexpr float kPiA = 3.140625f, kPiB = 9.67025756835937e-4f, kPiC = 6.2783295e-7f, kInvPi = 0.318309886f;
    for (int64_t c = 0; c < n; c++) {
        const float v = alpha[c] * x[c];
        const float k = (float)(int32_t)(v * kInvPi + (v < 0.0f ? -0.5f : 0.5f));
        const float r = ((v - k * kPiA) - k * kPiB) - k * kPiC;
        const float t = r * r;
        const float s = r + r * t *
                                (-1.6666667e-1f +
                                 t * (8.3333333e-3f + t * (-1.9841270e-4f + t * (2.7557319e-6f + t * -2.5052108e-8f))));
        y[c] = x[c] + s * s * inv_alpha[c];
    }
}

#if CRISPASR_CPU_SNAKE_X86
// The same, chosen at run time: this code is compiled for any x86 CPU, which leaves compilers with four lanes.
__attribute__((target("avx2,fma"))) inline void snake_avx2(const float* x, const float* alpha, const float* inv_alpha,
                                                           float* y, int64_t n) {
    int64_t c = 0;
    for (; c + 8 <= n; c += 8) {
        const __m256 in = _mm256_loadu_ps(x + c);
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(alpha + c), in);
        const __m256 k = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(0.318309886f)), 0x08);
        __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(3.140625f), v);
        r = _mm256_fnmadd_ps(k, _mm256_set1_ps(9.67025756835937e-4f), r);
        r = _mm256_fnmadd_ps(k, _mm256_set1_ps(6.2783295e-7f), r);
        const __m256 t = _mm256_mul_ps(r, r);
        __m256 p = _mm256_fmadd_ps(t, _mm256_set1_ps(-2.5052108e-8f), _mm256_set1_ps(2.7557319e-6f));
        p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(-1.9841270e-4f));
        p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(8.3333333e-3f));
        p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(-1.6666667e-1f));
        const __m256 sine = _mm256_fmadd_ps(_mm256_mul_ps(r, t), p, r);
        _mm256_storeu_ps(y + c, _mm256_fmadd_ps(_mm256_mul_ps(sine, sine), _mm256_loadu_ps(inv_alpha + c), in));
    }
    snake_portable(x + c, alpha + c, inv_alpha + c, y + c, n - c);
}

__attribute__((target("avx512f"))) inline void snake_avx512(const float* x, const float* alpha, const float* inv_alpha,
                                                            float* y, int64_t n) {
    for (int64_t c = 0; c < n; c += 16) {
        const __mmask16 m = n - c >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << (n - c)) - 1);
        const __m512 in = _mm512_maskz_loadu_ps(m, x + c);
        const __m512 v = _mm512_mul_ps(_mm512_maskz_loadu_ps(m, alpha + c), in);
        const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(v, _mm512_set1_ps(0.318309886f)), 0x08);
        __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(3.140625f), v);
        r = _mm512_fnmadd_ps(k, _mm512_set1_ps(9.67025756835937e-4f), r);
        r = _mm512_fnmadd_ps(k, _mm512_set1_ps(6.2783295e-7f), r);
        const __m512 t = _mm512_mul_ps(r, r);
        __m512 p = _mm512_fmadd_ps(t, _mm512_set1_ps(-2.5052108e-8f), _mm512_set1_ps(2.7557319e-6f));
        p = _mm512_fmadd_ps(t, p, _mm512_set1_ps(-1.9841270e-4f));
        p = _mm512_fmadd_ps(t, p, _mm512_set1_ps(8.3333333e-3f));
        p = _mm512_fmadd_ps(t, p, _mm512_set1_ps(-1.6666667e-1f));
        const __m512 sine = _mm512_fmadd_ps(_mm512_mul_ps(r, t), p, r);
        _mm512_mask_storeu_ps(y + c, m,
                              _mm512_fmadd_ps(_mm512_mul_ps(sine, sine), _mm512_maskz_loadu_ps(m, inv_alpha + c), in));
    }
}
#endif

inline void snake(const float* x, const float* alpha, const float* inv_alpha, float* y, int64_t n) {
    static const auto form = [] {
#if CRISPASR_CPU_SNAKE_X86
        if (__builtin_cpu_supports("avx512f"))
            return snake_avx512;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
            return snake_avx2;
#endif
        return snake_portable;
    }();
    form(x, alpha, inv_alpha, y, n);
}

namespace detail {
inline std::vector<float> to_floats(const ggml_tensor* t, int64_t n) {
    std::vector<float> v((size_t)n);
    if (t->type == GGML_TYPE_F16)
        ggml_fp16_to_fp32_row((const ggml_fp16_t*)t->data, v.data(), n);
    else
        std::memcpy(v.data(), t->data, (size_t)n * sizeof(float));
    return v;
}

inline void snake_op(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* alpha, int ith, int nth, void*) {
    const int64_t n = x->ne[0], rows = ggml_nrows(x);
    const std::vector<float> a = to_floats(alpha, n);
    std::vector<float> inv((size_t)n);
    for (int64_t c = 0; c < n; c++)
        inv[c] = a[c] != 0.0f ? 1.0f / a[c] : 0.0f; // the limit for alpha = 0 is y = x
    for (int64_t t = rows * ith / nth; t < rows * (ith + 1) / nth; t++)
        snake((const float*)x->data + t * n, a.data(), inv.data(), (float*)dst->data + t * n, n);
}

// y = x + sin^2(e^alpha x) / e^beta
inline void snake_beta_op(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* alpha, const ggml_tensor* beta,
                          int ith, int nth, void*) {
    const int64_t n = x->ne[0], rows = ggml_nrows(x);
    std::vector<float> a = to_floats(alpha, n), inv = to_floats(beta, n);
    for (int64_t c = 0; c < n; c++) {
        a[c] = std::exp(a[c]);
        inv[c] = std::exp(-inv[c]);
    }
    for (int64_t t = rows * ith / nth; t < rows * (ith + 1) / nth; t++)
        snake((const float*)x->data + t * n, a.data(), inv.data(), (float*)dst->data + t * n, n);
}

constexpr int kTaps = 12;

// y = the weighted sum of six rows
inline void fir6(const float* const x[6], const float w[6], float* y, int64_t n) {
    const float *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *x4 = x[4], *x5 = x[5];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5];
    for (int64_t c = 0; c < n; c++)
        y[c] = w0 * x0[c] + w1 * x1[c] + w2 * x2[c] + w3 * x3[c] + w4 * x4[c] + w5 * x5[c];
}

// Where the window of 12 taps lies. Causal: up to the current sample, with zeros before the start when going up.
// Centered: half a window ahead, with the first and the last sample repeated.
inline void alias_free_op(ggml_tensor* dst, int ith, int nth, void* centered_flag) {
    const bool centered = centered_flag != nullptr;
    const ggml_tensor* x = dst->src[0];
    const int64_t n = x->ne[0], T = x->ne[1];
    const int64_t begin = T * ith / nth, end = T * (ith + 1) / nth;
    if (begin >= end)
        return;
    std::vector<float> alpha = to_floats(dst->src[1], n), inv_beta = to_floats(dst->src[2], n);
    for (int64_t c = 0; c < n; c++) {
        alpha[c] = std::exp(alpha[c]);
        inv_beta[c] = std::exp(-inv_beta[c]);
    }
    const std::vector<float> up = to_floats(dst->src[3], kTaps), down = to_floats(dst->src[4], kTaps);
    // Every other sample of the zero-stuffed signal is 0, so an output row has six terms.
    float up_even[6], up_odd[6], down_even[6], down_odd[6];
    for (int j = 0; j < 6; j++) {
        up_even[j] = 2.0f * up[centered ? 11 - 2 * j : 2 * j + 1]; // centered: a transposed convolution
        up_odd[j] = 2.0f * up[centered ? 10 - 2 * j : 2 * j];
        down_even[j] = down[2 * j];
        down_odd[j] = down[2 * j + 1];
    }
    const int64_t first_even = centered ? -3 : -5, first_odd = centered ? -2 : -5; // of the six input rows
    const int64_t ahead = centered ? 6 : 0;                                        // rows at the doubled rate after 2t

    // The last 12 rows at the doubled rate, row i in ring[i % 12], and three rows to work in.
    std::vector<float> scratch((size_t)n * (kTaps + 3), 0.0f);
    float* const zeros = scratch.data() + kTaps * n;
    float* const tmp = zeros + n;
    float* const tmp2 = tmp + n;
    auto ring = [&](int64_t i) { return scratch.data() + (i % kTaps) * n; };
    auto clamp = [](int64_t i, int64_t size) { return std::min(std::max<int64_t>(i, 0), size - 1); };
    auto activate = [&](int64_t i) { // row i >= 0 at the doubled rate
        const float* rows[6];
        for (int j = 0; j < 6; j++) {
            const int64_t t = i / 2 + (i % 2 ? first_odd : first_even) + j;
            rows[j] = t < 0 && !centered ? zeros : (const float*)x->data + clamp(t, T) * n;
        }
        fir6(rows, i % 2 ? up_odd : up_even, tmp, n);
        snake(tmp, alpha.data(), inv_beta.data(), ring(i), n);
    };
    int64_t next = std::max<int64_t>(0, 2 * begin + ahead - (kTaps - 1));
    for (int64_t t = begin; t < end; t++) {
        const int64_t last = 2 * t + ahead;
        for (; next <= std::min(last, 2 * T - 1); next++)
            activate(next);
        const float *even[6], *odd[6]; // the rows last - 11 .. last
        for (int j = 0; j < 6; j++) {
            even[j] = ring(clamp(last - 11 + 2 * j, 2 * T));
            odd[j] = ring(clamp(last - 10 + 2 * j, 2 * T));
        }
        float* y = (float*)dst->data + t * n;
        fir6(even, down_even, y, n);
        fir6(odd, down_odd, tmp2, n);
        for (int64_t c = 0; c < n; c++)
            y[c] += tmp2[c];
    }
}
} // namespace detail

// x (C, T) F32; alpha: C values, F16 or F32. As core_act::snake_alpha.
inline ggml_tensor* snake_alpha(ggml_context* ctx, ggml_tensor* x, ggml_tensor* alpha) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT((alpha->type == GGML_TYPE_F16 || alpha->type == GGML_TYPE_F32) && ggml_is_contiguous(alpha));
    GGML_ASSERT(ggml_nelements(alpha) == x->ne[0]);
    return ggml_map_custom2(ctx, x, alpha, detail::snake_op, GGML_N_TASKS_MAX, nullptr);
}

// x (C, T) F32; alpha, beta: C values, F16 or F32. As core_act::snake_beta.
inline ggml_tensor* snake_beta(ggml_context* ctx, ggml_tensor* x, ggml_tensor* alpha, ggml_tensor* beta) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    for (const ggml_tensor* t : {alpha, beta}) {
        GGML_ASSERT((t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32) && ggml_is_contiguous(t));
        GGML_ASSERT(ggml_nelements(t) == x->ne[0]);
    }
    return ggml_map_custom3(ctx, x, alpha, beta, detail::snake_beta_op, GGML_N_TASKS_MAX, nullptr);
}

// Alias-free SnakeBeta of BigVGAN v2 (Activation1d) on x (C, T) F32: up 2x with 12 taps, x + sin^2(e^alpha x) / e^beta,
// down 2x with 12 taps. Not centered is the causal version. alpha, beta: C values; the filters: 12 values, the same for
// all channels; F16 or F32.
inline ggml_tensor* alias_free(ggml_context* ctx, ggml_tensor* x, ggml_tensor* alpha, ggml_tensor* beta,
                               ggml_tensor* up_filter, ggml_tensor* down_filter, bool centered) {
    static int flag;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_is_matrix(x));
    GGML_ASSERT(ggml_nelements(alpha) == x->ne[0] && ggml_nelements(beta) == x->ne[0]);
    GGML_ASSERT(ggml_nelements(up_filter) >= detail::kTaps && ggml_nelements(down_filter) >= detail::kTaps);
    ggml_tensor* args[5] = {x, alpha, beta, up_filter, down_filter};
    for (int i = 1; i < 5; i++)
        GGML_ASSERT((args[i]->type == GGML_TYPE_F16 || args[i]->type == GGML_TYPE_F32) && ggml_is_contiguous(args[i]));
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], 1, 1, args, 5, detail::alias_free_op,
                          GGML_N_TASKS_MAX, centered ? &flag : nullptr);
}

} // namespace core_cpu_snake
