// core/cpu_softmax.h — softmax of a row of attention scores, for hand-written CPU attention.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#define CRISPASR_CPU_SOFTMAX_X86 1
#include <immintrin.h>
#else
#define CRISPASR_CPU_SOFTMAX_X86 0
#endif

namespace core_cpu_softmax {

// exp(x) for x <= 0, as differences to a maximum are: 0 below -87 (single precision ends there), else a relative error of
// a few 1e-7. No calls: compilers vectorize loops over it.
inline float exp_nonpositive(float x) {
    constexpr float kLn2A = 0.693359375f, kLn2B = -2.12194440e-4f, kInvLn2 = 1.44269504f;
    const float v = x > -87.0f ? x : -87.0f;
    const int32_t k = (int32_t)(v * kInvLn2 - 0.5f);
    const float r = (v - (float)k * kLn2A) - (float)k * kLn2B;
    const float p =
        1.0f +
        r * (1.0f + r * (0.5f + r * (1.6666667e-1f + r * (4.1666667e-2f + r * (8.3333333e-3f + r * 1.3888889e-3f)))));
    const int32_t bits = (k + 127) << 23; // 2^k
    float scale;
    std::memcpy(&scale, &bits, sizeof scale);
    return x > -87.0f ? p * scale : 0.0f;
}

namespace detail {

inline void softmax_portable(float* s, int64_t n) {
    // Sums in lanes: compilers may not reorder a plain float sum into vectors.
    constexpr int64_t kLanes = 16;
    const int64_t whole = n / kLanes * kLanes;
    float peak[kLanes], sum[kLanes] = {};
    std::fill(peak, peak + kLanes, s[0]);
    for (int64_t i = 0; i < whole; i += kLanes)
        for (int64_t l = 0; l < kLanes; l++)
            peak[l] = s[i + l] > peak[l] ? s[i + l] : peak[l];
    float top = *std::max_element(peak, peak + kLanes);
    for (int64_t i = whole; i < n; i++)
        top = std::max(top, s[i]);

    for (int64_t i = 0; i < whole; i += kLanes)
        for (int64_t l = 0; l < kLanes; l++) {
            const float e = exp_nonpositive(s[i + l] - top);
            s[i + l] = e;
            sum[l] += e;
        }
    double total = 0.0;
    for (int64_t i = whole; i < n; i++) {
        s[i] = exp_nonpositive(s[i] - top);
        total += s[i];
    }
    for (const float v : sum)
        total += v;
    const float inv = (float)(1.0 / total);
    for (int64_t i = 0; i < n; i++)
        s[i] *= inv;
}

// src/ is not compiled for the CPU of the machine: the wide forms are chosen at run time.
#if CRISPASR_CPU_SOFTMAX_X86
#define CRISPASR_EXP_COEFFICIENTS                                                                                      \
    { 1.3888889e-3f, 8.3333333e-3f, 4.1666667e-2f, 1.6666667e-1f, 0.5f, 1.0f, 1.0f }

__attribute__((target("avx2,fma"))) inline __m256 exp_nonpositive_avx2(__m256 x) {
    constexpr float c[] = CRISPASR_EXP_COEFFICIENTS;
    const __m256 low = _mm256_set1_ps(-87.0f), in_range = _mm256_cmp_ps(x, low, _CMP_GT_OQ);
    const __m256 v = _mm256_max_ps(x, low);
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(1.44269504f)), 0x08); // to nearest, quiet
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), v);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(c[0]);
    for (int i = 1; i < 7; i++)
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c[i]));
    const __m256i bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(bits)), in_range);
}

__attribute__((target("avx2,fma"))) inline void softmax_avx2(float* s, int64_t n) {
    const int64_t whole = n / 8 * 8;
    __m256 peak = _mm256_set1_ps(s[0]), sum = _mm256_setzero_ps();
    for (int64_t i = 0; i < whole; i += 8)
        peak = _mm256_max_ps(peak, _mm256_loadu_ps(s + i));
    float lanes[8];
    _mm256_storeu_ps(lanes, peak);
    float top = *std::max_element(lanes, lanes + 8);
    for (int64_t i = whole; i < n; i++)
        top = std::max(top, s[i]);
    for (int64_t i = 0; i < whole; i += 8) {
        const __m256 e = exp_nonpositive_avx2(_mm256_sub_ps(_mm256_loadu_ps(s + i), _mm256_set1_ps(top)));
        _mm256_storeu_ps(s + i, e);
        sum = _mm256_add_ps(sum, e);
    }
    double total = 0.0;
    for (int64_t i = whole; i < n; i++) {
        s[i] = exp_nonpositive(s[i] - top);
        total += s[i];
    }
    _mm256_storeu_ps(lanes, sum);
    for (const float v : lanes)
        total += v;
    const float inv = (float)(1.0 / total);
    for (int64_t i = 0; i < whole; i += 8)
        _mm256_storeu_ps(s + i, _mm256_mul_ps(_mm256_loadu_ps(s + i), _mm256_set1_ps(inv)));
    for (int64_t i = whole; i < n; i++)
        s[i] *= inv;
}

__attribute__((target("avx512f"))) inline __m512 exp_nonpositive_avx512(__m512 x) {
    constexpr float c[] = CRISPASR_EXP_COEFFICIENTS;
    const __m512 low = _mm512_set1_ps(-87.0f);
    const __mmask16 in_range = _mm512_cmp_ps_mask(x, low, _CMP_GT_OQ);
    const __m512 v = _mm512_max_ps(x, low);
    const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(v, _mm512_set1_ps(1.44269504f)), 0x08);
    __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693359375f), v);
    r = _mm512_fnmadd_ps(k, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(c[0]);
    for (int i = 1; i < 7; i++)
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c[i]));
    return _mm512_maskz_scalef_ps(in_range, p, k);
}

__attribute__((target("avx512f"))) inline void softmax_avx512(float* s, int64_t n) {
    const auto mask = [&](int64_t i) { return n - i >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << (n - i)) - 1); };
    __m512 peak = _mm512_set1_ps(s[0]), sum = _mm512_setzero_ps();
    for (int64_t i = 0; i < n; i += 16)
        peak = _mm512_mask_max_ps(peak, mask(i), peak, _mm512_maskz_loadu_ps(mask(i), s + i));
    float lanes[16];
    _mm512_storeu_ps(lanes, peak);
    const __m512 top = _mm512_set1_ps(*std::max_element(lanes, lanes + 16));
    for (int64_t i = 0; i < n; i += 16) {
        const __m512 e = exp_nonpositive_avx512(_mm512_sub_ps(_mm512_maskz_loadu_ps(mask(i), s + i), top));
        _mm512_mask_storeu_ps(s + i, mask(i), e);
        sum = _mm512_mask_add_ps(sum, mask(i), sum, e);
    }
    _mm512_storeu_ps(lanes, sum);
    double total = 0.0;
    for (const float v : lanes)
        total += v;
    const __m512 inv = _mm512_set1_ps((float)(1.0 / total));
    for (int64_t i = 0; i < n; i += 16)
        _mm512_mask_storeu_ps(s + i, mask(i), _mm512_mul_ps(_mm512_maskz_loadu_ps(mask(i), s + i), inv));
}
#undef CRISPASR_EXP_COEFFICIENTS
#endif

} // namespace detail

// s = softmax(s), n > 0
inline void softmax(float* s, int64_t n) {
    static const auto form = [] {
#if CRISPASR_CPU_SOFTMAX_X86
        if (__builtin_cpu_supports("avx512f"))
            return detail::softmax_avx512;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
            return detail::softmax_avx2;
#endif
        return detail::softmax_portable;
    }();
    form(s, n);
}

} // namespace core_cpu_softmax
