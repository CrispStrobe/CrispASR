// core/cpu_gelu.h — GELU in its tanh form for hand-written CPU loops (the erf form is in core/cpu_convnext.h).
#pragma once

#include "core/cpu_softmax.h"

#include <cmath>
#include <cstdint>

namespace core_cpu_gelu {
namespace detail {

// 0.5 * (1 + tanh(z)) is 1 / (1 + exp(-2z)); with e = exp(-|2z|) that is 1 / (1 + e) or e / (1 + e).
constexpr float kScale = 2.0f * 0.7978845608028654f; // 2 * sqrt(2 / pi)
constexpr float kCube = 0.044715f;

inline void gelu_tanh_portable(const float* x, float* y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        const float v = x[i];
        const float z = kScale * (v + kCube * v * v * v);
        const float e = core_cpu_softmax::exp_nonpositive(-std::fabs(z));
        y[i] = v * (z >= 0.0f ? 1.0f : e) / (1.0f + e);
    }
}

#if CRISPASR_CPU_SOFTMAX_X86
__attribute__((target("avx2,fma"))) inline void gelu_tanh_avx2(const float* x, float* y, int64_t n) {
    const __m256 one = _mm256_set1_ps(1.0f), sign = _mm256_set1_ps(-0.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 square = _mm256_mul_ps(v, v);
        const __m256 z = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(kScale), v),
                                       _mm256_fmadd_ps(square, _mm256_set1_ps(kCube), one));
        const __m256 e = core_cpu_softmax::detail::exp_nonpositive_avx2(_mm256_or_ps(z, sign));
        const __m256 top = _mm256_blendv_ps(one, e, z); // e where z is negative
        _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_mul_ps(v, top), _mm256_add_ps(one, e)));
    }
    gelu_tanh_portable(x + i, y + i, n - i);
}

__attribute__((target("avx512f"))) inline void gelu_tanh_avx512(const float* x, float* y, int64_t n) {
    const __m512 one = _mm512_set1_ps(1.0f);
    for (int64_t i = 0; i < n; i += 16) {
        const __mmask16 mask = n - i >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << (n - i)) - 1);
        const __m512 v = _mm512_maskz_loadu_ps(mask, x + i);
        const __m512 square = _mm512_mul_ps(v, v);
        const __m512 z = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(kScale), v),
                                       _mm512_fmadd_ps(square, _mm512_set1_ps(kCube), one));
        const __m512 e =
            core_cpu_softmax::detail::exp_nonpositive_avx512(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_abs_ps(z)));
        const __m512 top = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(z, _mm512_setzero_ps(), _CMP_LT_OQ), one, e);
        _mm512_mask_storeu_ps(y + i, mask, _mm512_div_ps(_mm512_mul_ps(v, top), _mm512_add_ps(one, e)));
    }
}
#endif

} // namespace detail

// y = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))), within 1e-6 * max(1, |x|); y may be x
inline void gelu_tanh(const float* x, float* y, int64_t n) {
    static const auto form = [] {
#if CRISPASR_CPU_SOFTMAX_X86
        if (__builtin_cpu_supports("avx512f"))
            return detail::gelu_tanh_avx512;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
            return detail::gelu_tanh_avx2;
#endif
        return detail::gelu_tanh_portable;
    }();
    form(x, y, n);
}

} // namespace core_cpu_gelu
