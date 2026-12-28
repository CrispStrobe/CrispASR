// core/packed_linear_f16.h — y = b + W·x on the CPU with half-precision weights, for matrices of many megabytes.
//
// core/packed_linear.h keeps its weights in 32 bits and adds without fusing, for results identical to a plain loop. A
// matrix larger than the cache is then limited by reading it: here half as many bytes are read, and once for up to four
// inputs. 13088 x 640: 0.6 ms for one or four inputs, against 1.2 ms (one thread, AVX-512).
//
// Needs AVX-512F, or AVX2 with FMA and F16C, or 64-bit ARM; available() says so at run time.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define CORE_LINEAR_F16_X86 1
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#define CORE_LINEAR_F16_NEON 1
#endif

namespace core_linear_f16 {

#if defined(CORE_LINEAR_F16_X86)
// CPUID leaf 1, ECX bit 29. __builtin_cpu_supports("f16c") is unknown to clang before 16.
inline bool has_f16c() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & (1u << 29)) != 0;
}
#endif

// Outputs per block: 16 with AVX-512, 8 with AVX2, 4 on ARM, 0 if this CPU has none of them.
inline int best_width() {
#if defined(CORE_LINEAR_F16_X86)
    if (__builtin_cpu_supports("avx512f"))
        return 16;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && has_f16c())
        return 8;
    return 0;
#elif defined(CORE_LINEAR_F16_NEON)
    return 4;
#else
    return 0;
#endif
}

struct Matrix {
    int n_in = 0, n_out = 0, width = 0, n_blocks = 0;
    std::vector<uint16_t> w; // [block][n_in][width]
    std::vector<float> b;    // [n_blocks * width]

    // `rows` [n_out][n_in] as IEEE half precision, `bias` [n_out]. `width_` for tests.
    bool reset(const uint16_t* rows, const float* bias, int n_out_, int n_in_, int width_ = best_width()) {
        if (!rows || !bias || n_out_ <= 0 || n_in_ <= 0 || width_ <= 0)
            return false;
        n_in = n_in_;
        n_out = n_out_;
        width = width_;
        n_blocks = (n_out + width - 1) / width;
        w.assign((std::size_t)n_blocks * n_in * width, 0);
        b.assign((std::size_t)n_blocks * width, 0.0f);
        std::copy_n(bias, n_out, b.data());
        for (int o = 0; o < n_out; o++) {
            const uint16_t* from = rows + (std::size_t)o * n_in;
            uint16_t* to = w.data() + (std::size_t)(o / width) * n_in * width + o % width;
            for (int k = 0; k < n_in; k++)
                to[(std::size_t)k * width] = from[k];
        }
        return true;
    }
};

namespace detail {

// NB blocks for NC inputs; sums [NC][NB * width] go to `y`, rows of `ldy`.
#if defined(CORE_LINEAR_F16_X86)
template <int NB, int NC>
__attribute__((target("avx512f"))) inline void tile16(const uint16_t* w, std::size_t block, const float* b, int n_in,
                                                      const float* x, std::size_t ldx, float* y, std::size_t ldy) {
    __m512 sum[NC][NB];
    for (int c = 0; c < NC; c++)
        for (int j = 0; j < NB; j++)
            sum[c][j] = _mm512_loadu_ps(b + 16 * j);
    for (int k = 0; k < n_in; k++) {
        __m512 v[NB];
        for (int j = 0; j < NB; j++)
            v[j] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w + j * block + (std::size_t)k * 16)));
        for (int c = 0; c < NC; c++) {
            const __m512 in = _mm512_set1_ps(x[c * ldx + k]);
            for (int j = 0; j < NB; j++)
                sum[c][j] = _mm512_fmadd_ps(v[j], in, sum[c][j]);
        }
    }
    for (int c = 0; c < NC; c++)
        for (int j = 0; j < NB; j++)
            _mm512_storeu_ps(y + c * ldy + 16 * j, sum[c][j]);
}

template <int NB, int NC>
__attribute__((target("avx2,fma,f16c"))) inline void tile8(const uint16_t* w, std::size_t block, const float* b,
                                                           int n_in, const float* x, std::size_t ldx, float* y,
                                                           std::size_t ldy) {
    __m256 sum[NC][NB];
    for (int c = 0; c < NC; c++)
        for (int j = 0; j < NB; j++)
            sum[c][j] = _mm256_loadu_ps(b + 8 * j);
    for (int k = 0; k < n_in; k++) {
        __m256 v[NB];
        for (int j = 0; j < NB; j++)
            v[j] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + j * block + (std::size_t)k * 8)));
        for (int c = 0; c < NC; c++) {
            const __m256 in = _mm256_set1_ps(x[c * ldx + k]);
            for (int j = 0; j < NB; j++)
                sum[c][j] = _mm256_fmadd_ps(v[j], in, sum[c][j]);
        }
    }
    for (int c = 0; c < NC; c++)
        for (int j = 0; j < NB; j++)
            _mm256_storeu_ps(y + c * ldy + 8 * j, sum[c][j]);
}
#elif defined(CORE_LINEAR_F16_NEON)
template <int NB, int NC>
inline void tile4(const uint16_t* w, std::size_t block, const float* b, int n_in, const float* x, std::size_t ldx,
                  float* y, std::size_t ldy) {
    float32x4_t sum[NC][NB];
    for (int c = 0; c < NC; c++)
        for (int j = 0; j < NB; j++)
            sum[c][j] = vld1q_f32(b + 4 * j);
    for (int k = 0; k < n_in; k++) {
        float32x4_t v[NB];
        for (int j = 0; j < NB; j++)
            v[j] = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w + j * block + (std::size_t)k * 4)));
        for (int c = 0; c < NC; c++) {
            const float in = x[c * ldx + k];
            for (int j = 0; j < NB; j++)
                sum[c][j] = vfmaq_n_f32(sum[c][j], v[j], in);
        }
    }
    for (int c = 0; c < NC; c++)
        for (int j = 0; j < NB; j++)
            vst1q_f32(y + c * ldy + 4 * j, sum[c][j]);
}
#endif

template <int NB, int NC>
inline void tile(const Matrix& m, int block, const float* x, std::size_t ldx, float* y, std::size_t ldy) {
    const std::size_t size = (std::size_t)m.n_in * m.width;
    const uint16_t* w = m.w.data() + block * size;
    const float* b = m.b.data() + (std::size_t)block * m.width;
    float whole[NC * NB * 16]; // for the last block, which may have more places than outputs
    const int first = block * m.width, n = std::min(NB * m.width, m.n_out - first);
    const bool fits = n == NB * m.width;
    float* to = fits ? y + first : whole;
    const std::size_t step = fits ? ldy : (std::size_t)NB * 16;
#if defined(CORE_LINEAR_F16_X86)
    if (m.width == 16)
        tile16<NB, NC>(w, size, b, m.n_in, x, ldx, to, step);
    else
        tile8<NB, NC>(w, size, b, m.n_in, x, ldx, to, step);
#elif defined(CORE_LINEAR_F16_NEON)
    tile4<NB, NC>(w, size, b, m.n_in, x, ldx, to, step);
#else
    (void)w, (void)b, (void)x, (void)ldx, (void)to, (void)step;
#endif
    if (!fits)
        for (int c = 0; c < NC; c++)
            std::copy_n(whole + c * step, n, y + c * ldy + first);
}

template <int NB, int NC>
inline void blocks(const Matrix& m, int begin, int end, const float* x, std::size_t ldx, float* y, std::size_t ldy) {
    for (; begin + NB <= end; begin += NB)
        tile<NB, NC>(m, begin, x, ldx, y, ldy);
    for (; begin < end; begin++)
        tile<1, NC>(m, begin, x, ldx, y, ldy);
}

} // namespace detail

// y[c] = b + W·x[c] for `n` inputs in rows of `ldx`, outputs in rows of `ldy`; only the blocks [begin, end).
inline void run(const Matrix& m, const float* x, std::size_t ldx, int n, float* y, std::size_t ldy, int begin,
                int end) {
    int c = 0;
    // As many sums at once as fit into the registers: 32 with AVX-512 and on ARM, 16 with AVX2.
    for (; c + 4 <= n; c += 4)
        if (m.width == 8)
            detail::blocks<2, 4>(m, begin, end, x + c * ldx, ldx, y + c * ldy, ldy);
        else
            detail::blocks<4, 4>(m, begin, end, x + c * ldx, ldx, y + c * ldy, ldy);
    for (; c < n; c++)
        if (m.width == 8)
            detail::blocks<6, 1>(m, begin, end, x + c * ldx, ldx, y + c * ldy, ldy);
        else
            detail::blocks<8, 1>(m, begin, end, x + c * ldx, ldx, y + c * ldy, ldy);
}

} // namespace core_linear_f16

#undef CORE_LINEAR_F16_X86
#undef CORE_LINEAR_F16_NEON
