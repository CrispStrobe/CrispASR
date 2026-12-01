// src/core/packed_linear.h — y = b + W·x on the host CPU, SIMD, with the
// plain scalar loop's exact rounding.
//
// For the small per-step GEMVs of transducer decoders (gigaam: RNN-T joint,
// prediction-network LSTM, encoder projection, CTC head) that run outside
// the ggml graph. The reference loop is
//
//     float s = b[o];
//     for (int k = 0; k < n_in; k++) s += W[o][k] * x[k];
//
// i.e. one sequential, unfused multiply-then-add chain per output. The
// kernels here keep that chain: weights are packed so that one SIMD lane is
// one OUTPUT row ([block][k][lane], the layout of core_cpu_conv1d), every
// lane accumulates its own k = 0..n_in-1 in order, and multiply and add stay
// separate instructions (contraction is switched off for the kernels). The
// result is bit-identical to the scalar loop compiled without contraction —
// on every ISA, any thread count, any column tiling — so swapping the loop
// for this kernel cannot move an argmax. The speed comes from computing
// 16 / 8 / 4 outputs per instruction (AVX-512 / AVX2 / NEON), keeping several
// independent chains in flight, reusing each weight load across up to four
// input columns, and splitting output blocks (or columns) across threads.
//
// The ISA is picked at run time (core_cpu_conv1d::best_isa), so a baseline
// x86-64 build still uses AVX2 / AVX-512 where the CPU has them; rows past
// n_out (padding to the lane width) are zero and never stored.
#pragma once

#include "core/cpu_packed_conv1d.h" // Isa, best_isa, isa_width, isa_name
#include "core/parallel_for.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CORE_PACKED_LINEAR_X86 1
#else
#define CORE_PACKED_LINEAR_X86 0
#endif

#if defined(__aarch64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define CORE_PACKED_LINEAR_NEON 1
#else
#define CORE_PACKED_LINEAR_NEON 0
#endif

namespace core_packed_linear {

using Isa = core_cpu_conv1d::Isa;
using core_cpu_conv1d::best_isa;
using core_cpu_conv1d::isa_available;
using core_cpu_conv1d::isa_name;
using core_cpu_conv1d::isa_width;

// Below this many multiply-adds per worker a step stays on the calling
// thread: an OpenMP fork/join costs a few microseconds.
constexpr uint64_t min_work_per_thread = 65536;

struct PackedLinear {
    int n_in = 0;
    int n_out = 0;
    int width = 1;    // outputs per block (= SIMD lanes)
    int n_blocks = 0; // ceil(n_out / width)
    Isa isa = Isa::scalar;
    std::vector<float> w; // [block][n_in][width]
    std::vector<float> b; // [n_blocks * width]

    // Pack a row-major [n_out][n_in] matrix and its [n_out] bias (may be null
    // = zeros). With Isa::scalar the packed layout IS row-major.
    bool reset(const float* w_rows, const float* bias, int n_out_, int n_in_, Isa requested = best_isa()) {
        if (!w_rows || n_out_ <= 0 || n_in_ <= 0)
            return false;
        isa = isa_available(requested) ? requested : Isa::scalar;
        width = isa_width(isa);
        n_in = n_in_;
        n_out = n_out_;
        n_blocks = (n_out + width - 1) / width;
        w.assign((size_t)n_blocks * n_in * width, 0.0f);
        b.assign((size_t)n_blocks * width, 0.0f);
        if (bias)
            std::memcpy(b.data(), bias, (size_t)n_out * sizeof(float));
        for (int o = 0; o < n_out; ++o) {
            const int blk = o / width, lane = o % width;
            const float* src = w_rows + (size_t)o * n_in;
            float* dst = w.data() + (size_t)blk * n_in * width + lane;
            for (int k = 0; k < n_in; ++k)
                dst[(size_t)k * width] = src[k];
        }
        return true;
    }

    bool valid() const { return n_in > 0 && n_out > 0 && w.size() == (size_t)n_blocks * n_in * width; }

    // Row-major view of the weights (only when isa == scalar).
    const float* rows() const { return isa == Isa::scalar ? w.data() : nullptr; }
};

namespace detail {

#if defined(__clang__)
#define CORE_PACKED_LINEAR_NO_CONTRACT
#define CORE_PACKED_LINEAR_CLANG_NO_CONTRACT _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#define CORE_PACKED_LINEAR_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#define CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
#else
#define CORE_PACKED_LINEAR_NO_CONTRACT
#define CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
#endif

// Store `n` (<= W) lanes of a block, clipping the padding rows.
inline void store_lanes(float* dst, const float* lanes, int n) {
    std::memcpy(dst, lanes, (size_t)n * sizeof(float));
}

// ---- scalar (width 1: row-major) ----------------------------------------

template <int NB, int NC>
CORE_PACKED_LINEAR_NO_CONTRACT inline void tile_scalar(const PackedLinear& L, int blk, const float* x, size_t ldx,
                                                       float* y, size_t ldy) {
    CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
    float acc[NC][NB];
    for (int c = 0; c < NC; ++c)
        for (int j = 0; j < NB; ++j)
            acc[c][j] = L.b[(size_t)blk + j];
    const float* w0 = L.w.data() + (size_t)blk * L.n_in;
    for (int k = 0; k < L.n_in; ++k) {
        for (int c = 0; c < NC; ++c) {
            const float xv = x[(size_t)c * ldx + k];
            for (int j = 0; j < NB; ++j)
                acc[c][j] += w0[(size_t)j * L.n_in + k] * xv;
        }
    }
    for (int c = 0; c < NC; ++c)
        for (int j = 0; j < NB; ++j)
            y[(size_t)c * ldy + blk + j] = acc[c][j];
}

template <int NB>
CORE_PACKED_LINEAR_NO_CONTRACT inline void dual_scalar(const PackedLinear& A, const PackedLinear& B, int blk,
                                                       const float* x, const float* h, float* y) {
    CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
    float s[NB];
    for (int j = 0; j < NB; ++j)
        s[j] = A.b[(size_t)blk + j];
    const float* wa = A.w.data() + (size_t)blk * A.n_in;
    const float* wb = B.w.data() + (size_t)blk * B.n_in;
    for (int k = 0; k < A.n_in; ++k)
        for (int j = 0; j < NB; ++j)
            s[j] += wa[(size_t)j * A.n_in + k] * x[k] + wb[(size_t)j * B.n_in + k] * h[k];
    for (int j = 0; j < NB; ++j)
        y[blk + j] = s[j];
}

// ---- x86 ------------------------------------------------------------------

#if CORE_PACKED_LINEAR_X86
#define CORE_PACKED_LINEAR_TARGET_AVX2 __attribute__((target("avx2")))
#define CORE_PACKED_LINEAR_TARGET_AVX512 __attribute__((target("avx512f")))

template <int NB, int NC>
CORE_PACKED_LINEAR_TARGET_AVX512 CORE_PACKED_LINEAR_NO_CONTRACT inline void tile_avx512(const PackedLinear& L, int blk,
                                                                                        const float* x, size_t ldx,
                                                                                        float* y, size_t ldy) {
    CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
    constexpr int W = 16;
    const size_t bs = (size_t)L.n_in * W;
    const float* w0 = L.w.data() + (size_t)blk * bs;
    __m512 acc[NC][NB];
    for (int c = 0; c < NC; ++c)
        for (int j = 0; j < NB; ++j)
            acc[c][j] = _mm512_loadu_ps(L.b.data() + (size_t)(blk + j) * W);
    for (int k = 0; k < L.n_in; ++k) {
        __m512 wv[NB];
        for (int j = 0; j < NB; ++j)
            wv[j] = _mm512_loadu_ps(w0 + (size_t)j * bs + (size_t)k * W);
        for (int c = 0; c < NC; ++c) {
            const __m512 xv = _mm512_set1_ps(x[(size_t)c * ldx + k]);
            for (int j = 0; j < NB; ++j)
                acc[c][j] = _mm512_add_ps(acc[c][j], _mm512_mul_ps(wv[j], xv));
        }
    }
    for (int c = 0; c < NC; ++c) {
        for (int j = 0; j < NB; ++j) {
            const int o = (blk + j) * W;
            float* dst = y + (size_t)c * ldy + o;
            if (o + W <= L.n_out) {
                _mm512_storeu_ps(dst, acc[c][j]);
            } else {
                alignas(64) float lanes[W];
                _mm512_storeu_ps(lanes, acc[c][j]);
                store_lanes(dst, lanes, L.n_out - o);
            }
        }
    }
}

template <int NB>
CORE_PACKED_LINEAR_TARGET_AVX512 CORE_PACKED_LINEAR_NO_CONTRACT inline void dual_avx512(const PackedLinear& A,
                                                                                        const PackedLinear& B, int blk,
                                                                                        const float* x, const float* h,
                                                                                        float* y) {
    CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
    constexpr int W = 16;
    const size_t bs = (size_t)A.n_in * W;
    const float* wa = A.w.data() + (size_t)blk * bs;
    const float* wb = B.w.data() + (size_t)blk * bs;
    __m512 s[NB];
    for (int j = 0; j < NB; ++j)
        s[j] = _mm512_loadu_ps(A.b.data() + (size_t)(blk + j) * W);
    for (int k = 0; k < A.n_in; ++k) {
        const __m512 xv = _mm512_set1_ps(x[k]);
        const __m512 hv = _mm512_set1_ps(h[k]);
        for (int j = 0; j < NB; ++j) {
            const __m512 p = _mm512_mul_ps(_mm512_loadu_ps(wa + (size_t)j * bs + (size_t)k * W), xv);
            const __m512 q = _mm512_mul_ps(_mm512_loadu_ps(wb + (size_t)j * bs + (size_t)k * W), hv);
            s[j] = _mm512_add_ps(s[j], _mm512_add_ps(p, q));
        }
    }
    for (int j = 0; j < NB; ++j) {
        const int o = (blk + j) * W;
        if (o + W <= A.n_out) {
            _mm512_storeu_ps(y + o, s[j]);
        } else {
            alignas(64) float lanes[W];
            _mm512_storeu_ps(lanes, s[j]);
            store_lanes(y + o, lanes, A.n_out - o);
        }
    }
}

template <int NB, int NC>
CORE_PACKED_LINEAR_TARGET_AVX2 CORE_PACKED_LINEAR_NO_CONTRACT inline void tile_avx2(const PackedLinear& L, int blk,
                                                                                    const float* x, size_t ldx,
                                                                                    float* y, size_t ldy) {
    CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
    constexpr int W = 8;
    const size_t bs = (size_t)L.n_in * W;
    const float* w0 = L.w.data() + (size_t)blk * bs;
    __m256 acc[NC][NB];
    for (int c = 0; c < NC; ++c)
        for (int j = 0; j < NB; ++j)
            acc[c][j] = _mm256_loadu_ps(L.b.data() + (size_t)(blk + j) * W);
    for (int k = 0; k < L.n_in; ++k) {
        __m256 wv[NB];
        for (int j = 0; j < NB; ++j)
            wv[j] = _mm256_loadu_ps(w0 + (size_t)j * bs + (size_t)k * W);
        for (int c = 0; c < NC; ++c) {
            const __m256 xv = _mm256_set1_ps(x[(size_t)c * ldx + k]);
            for (int j = 0; j < NB; ++j)
                acc[c][j] = _mm256_add_ps(acc[c][j], _mm256_mul_ps(wv[j], xv));
        }
    }
    for (int c = 0; c < NC; ++c) {
        for (int j = 0; j < NB; ++j) {
            const int o = (blk + j) * W;
            float* dst = y + (size_t)c * ldy + o;
            if (o + W <= L.n_out) {
                _mm256_storeu_ps(dst, acc[c][j]);
            } else {
                alignas(32) float lanes[W];
                _mm256_storeu_ps(lanes, acc[c][j]);
                store_lanes(dst, lanes, L.n_out - o);
            }
        }
    }
}

template <int NB>
CORE_PACKED_LINEAR_TARGET_AVX2 CORE_PACKED_LINEAR_NO_CONTRACT inline void dual_avx2(const PackedLinear& A,
                                                                                    const PackedLinear& B, int blk,
                                                                                    const float* x, const float* h,
                                                                                    float* y) {
    CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
    constexpr int W = 8;
    const size_t bs = (size_t)A.n_in * W;
    const float* wa = A.w.data() + (size_t)blk * bs;
    const float* wb = B.w.data() + (size_t)blk * bs;
    __m256 s[NB];
    for (int j = 0; j < NB; ++j)
        s[j] = _mm256_loadu_ps(A.b.data() + (size_t)(blk + j) * W);
    for (int k = 0; k < A.n_in; ++k) {
        const __m256 xv = _mm256_set1_ps(x[k]);
        const __m256 hv = _mm256_set1_ps(h[k]);
        for (int j = 0; j < NB; ++j) {
            const __m256 p = _mm256_mul_ps(_mm256_loadu_ps(wa + (size_t)j * bs + (size_t)k * W), xv);
            const __m256 q = _mm256_mul_ps(_mm256_loadu_ps(wb + (size_t)j * bs + (size_t)k * W), hv);
            s[j] = _mm256_add_ps(s[j], _mm256_add_ps(p, q));
        }
    }
    for (int j = 0; j < NB; ++j) {
        const int o = (blk + j) * W;
        if (o + W <= A.n_out) {
            _mm256_storeu_ps(y + o, s[j]);
        } else {
            alignas(32) float lanes[W];
            _mm256_storeu_ps(lanes, s[j]);
            store_lanes(y + o, lanes, A.n_out - o);
        }
    }
}
#endif // CORE_PACKED_LINEAR_X86

// ---- NEON -----------------------------------------------------------------

#if CORE_PACKED_LINEAR_NEON
template <int NB, int NC>
CORE_PACKED_LINEAR_NO_CONTRACT inline void tile_neon(const PackedLinear& L, int blk, const float* x, size_t ldx,
                                                     float* y, size_t ldy) {
    CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
    constexpr int W = 4;
    const size_t bs = (size_t)L.n_in * W;
    const float* w0 = L.w.data() + (size_t)blk * bs;
    float32x4_t acc[NC][NB];
    for (int c = 0; c < NC; ++c)
        for (int j = 0; j < NB; ++j)
            acc[c][j] = vld1q_f32(L.b.data() + (size_t)(blk + j) * W);
    for (int k = 0; k < L.n_in; ++k) {
        float32x4_t wv[NB];
        for (int j = 0; j < NB; ++j)
            wv[j] = vld1q_f32(w0 + (size_t)j * bs + (size_t)k * W);
        for (int c = 0; c < NC; ++c) {
            const float32x4_t xv = vdupq_n_f32(x[(size_t)c * ldx + k]);
            for (int j = 0; j < NB; ++j)
                acc[c][j] = vaddq_f32(acc[c][j], vmulq_f32(wv[j], xv));
        }
    }
    for (int c = 0; c < NC; ++c) {
        for (int j = 0; j < NB; ++j) {
            const int o = (blk + j) * W;
            float* dst = y + (size_t)c * ldy + o;
            if (o + W <= L.n_out) {
                vst1q_f32(dst, acc[c][j]);
            } else {
                float lanes[W];
                vst1q_f32(lanes, acc[c][j]);
                store_lanes(dst, lanes, L.n_out - o);
            }
        }
    }
}

template <int NB>
CORE_PACKED_LINEAR_NO_CONTRACT inline void dual_neon(const PackedLinear& A, const PackedLinear& B, int blk,
                                                     const float* x, const float* h, float* y) {
    CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
    constexpr int W = 4;
    const size_t bs = (size_t)A.n_in * W;
    const float* wa = A.w.data() + (size_t)blk * bs;
    const float* wb = B.w.data() + (size_t)blk * bs;
    float32x4_t s[NB];
    for (int j = 0; j < NB; ++j)
        s[j] = vld1q_f32(A.b.data() + (size_t)(blk + j) * W);
    for (int k = 0; k < A.n_in; ++k) {
        const float32x4_t xv = vdupq_n_f32(x[k]);
        const float32x4_t hv = vdupq_n_f32(h[k]);
        for (int j = 0; j < NB; ++j) {
            const float32x4_t p = vmulq_f32(vld1q_f32(wa + (size_t)j * bs + (size_t)k * W), xv);
            const float32x4_t q = vmulq_f32(vld1q_f32(wb + (size_t)j * bs + (size_t)k * W), hv);
            s[j] = vaddq_f32(s[j], vaddq_f32(p, q));
        }
    }
    for (int j = 0; j < NB; ++j) {
        const int o = (blk + j) * W;
        if (o + W <= A.n_out) {
            vst1q_f32(y + o, s[j]);
        } else {
            float lanes[W];
            vst1q_f32(lanes, s[j]);
            store_lanes(y + o, lanes, A.n_out - o);
        }
    }
}
#endif // CORE_PACKED_LINEAR_NEON

// One (NB blocks) x (NC columns) tile on the layer's ISA. The scalar layout
// has one output per block, so `blk` there is an output row.
template <int NB, int NC>
inline void tile(const PackedLinear& L, int blk, const float* x, size_t ldx, float* y, size_t ldy) {
    switch (L.isa) {
#if CORE_PACKED_LINEAR_X86
    case Isa::avx512f:
        tile_avx512<NB, NC>(L, blk, x, ldx, y, ldy);
        return;
    case Isa::avx2:
        tile_avx2<NB, NC>(L, blk, x, ldx, y, ldy);
        return;
#endif
#if CORE_PACKED_LINEAR_NEON
    case Isa::neon:
        tile_neon<NB, NC>(L, blk, x, ldx, y, ldy);
        return;
#endif
    default:
        tile_scalar<NB, NC>(L, blk, x, ldx, y, ldy);
        return;
    }
}

template <int NB>
inline void dual(const PackedLinear& A, const PackedLinear& B, int blk, const float* x, const float* h, float* y) {
    switch (A.isa) {
#if CORE_PACKED_LINEAR_X86
    case Isa::avx512f:
        dual_avx512<NB>(A, B, blk, x, h, y);
        return;
    case Isa::avx2:
        dual_avx2<NB>(A, B, blk, x, h, y);
        return;
#endif
#if CORE_PACKED_LINEAR_NEON
    case Isa::neon:
        dual_neon<NB>(A, B, blk, x, h, y);
        return;
#endif
    default:
        dual_scalar<NB>(A, B, blk, x, h, y);
        return;
    }
}

// All columns of a block range, NB=4 blocks per pass for one column (four
// independent chains hide the add latency), 2 blocks x 4 columns otherwise.
template <int NC>
inline void blocks_cols(const PackedLinear& L, int blk0, int blk1, const float* x, size_t ldx, float* y, size_t ldy) {
    constexpr int NB = NC == 1 ? 4 : 2;
    int blk = blk0;
    for (; blk + NB <= blk1; blk += NB)
        tile<NB, NC>(L, blk, x, ldx, y, ldy);
    for (; blk < blk1; ++blk)
        tile<1, NC>(L, blk, x, ldx, y, ldy);
}

#undef CORE_PACKED_LINEAR_TARGET_AVX2
#undef CORE_PACKED_LINEAR_TARGET_AVX512
#undef CORE_PACKED_LINEAR_CLANG_NO_CONTRACT
#undef CORE_PACKED_LINEAR_NO_CONTRACT

} // namespace detail

// y[c][o] = b[o] + sum_k W[o][k] * x[c][k] for c in [0, n_cols), output
// blocks [blk0, blk1) only. x rows are ldx apart, y rows ldy apart (>= n_out).
inline void run_blocks(const PackedLinear& L, const float* x, size_t ldx, int n_cols, float* y, size_t ldy, int blk0,
                       int blk1) {
    assert(L.valid() && blk0 >= 0 && blk0 <= blk1 && blk1 <= L.n_blocks);
    int c = 0;
    for (; c + 4 <= n_cols; c += 4)
        detail::blocks_cols<4>(L, blk0, blk1, x + (size_t)c * ldx, ldx, y + (size_t)c * ldy, ldy);
    for (; c + 2 <= n_cols; c += 2)
        detail::blocks_cols<2>(L, blk0, blk1, x + (size_t)c * ldx, ldx, y + (size_t)c * ldy, ldy);
    for (; c < n_cols; ++c)
        detail::blocks_cols<1>(L, blk0, blk1, x + (size_t)c * ldx, ldx, y + (size_t)c * ldy, ldy);
}

// Whole layer on up to n_threads threads: a few columns split by output
// block, many columns by column (each worker then streams all weights once
// per four columns).
inline void run(const PackedLinear& L, const float* x, size_t ldx, int n_cols, float* y, size_t ldy,
                int n_threads = 1) {
    if (n_cols <= 0)
        return;
    const uint64_t block_work = (uint64_t)L.n_in * L.width;
    if (n_cols <= 8) {
        core_parallel::for_each_chunk_work(L.n_blocks, n_threads, block_work * n_cols, min_work_per_thread,
                                           [&](int b0, int b1) { run_blocks(L, x, ldx, n_cols, y, ldy, b0, b1); });
        return;
    }
    core_parallel::for_each_chunk_work(
        n_cols, n_threads, block_work * L.n_blocks, min_work_per_thread, [&](int c0, int c1) {
            run_blocks(L, x + (size_t)c0 * ldx, ldx, c1 - c0, y + (size_t)c0 * ldy, ldy, 0, L.n_blocks);
        });
}

// Paired layer for an LSTM gate pre-activation with the PyTorch-order loop
//     s = b[o];  for k: s += A[o][k] * x[k] + B[o][k] * h[k];
// A and B must share shape and ISA; A's bias is the combined bias.
inline void run_dual_blocks(const PackedLinear& A, const PackedLinear& B, const float* x, const float* h, float* y,
                            int blk0, int blk1) {
    assert(A.valid() && B.valid() && A.isa == B.isa && A.n_in == B.n_in && A.n_out == B.n_out);
    int blk = blk0;
    for (; blk + 4 <= blk1; blk += 4)
        detail::dual<4>(A, B, blk, x, h, y);
    for (; blk < blk1; ++blk)
        detail::dual<1>(A, B, blk, x, h, y);
}

inline void run_dual(const PackedLinear& A, const PackedLinear& B, const float* x, const float* h, float* y,
                     int n_threads = 1) {
    core_parallel::for_each_chunk_work(A.n_blocks, n_threads, (uint64_t)2 * A.n_in * A.width, min_work_per_thread,
                                       [&](int b0, int b1) { run_dual_blocks(A, B, x, h, y, b0, b1); });
}

} // namespace core_packed_linear

#undef CORE_PACKED_LINEAR_X86
#undef CORE_PACKED_LINEAR_NEON
