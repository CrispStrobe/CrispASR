// core/cpu_gemm.h — matrix product of F32 matrices in main memory.
//
// C[M,N] = alpha * op(A)[M,K] * op(B)[K,N], all row-major, the arguments in the order of cblas_sgemm. Apple's Accelerate
// where the including file is built with it, else the tiles of core/cpu_packed_conv1d.h: AVX-512, AVX2 or NEON, on all
// cores if the product is large. Every value adds its K products one by one in F32 like the plain loop, with fused
// multiply-adds where the CPU has them: the bits of `s = 0; for k: s = fma(a, b, s)`, twice as fast as without.
//
// available() is false on other CPUs; callers keep their loops for these.
#pragma once

#if defined(HAVE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

#include "core/cpu_packed_conv1d.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace core_cpu_gemm {

static inline bool available() {
#if defined(HAVE_ACCELERATE)
    return true;
#else
    return core_cpu_conv1d::best_isa() != core_cpu_conv1d::Isa::scalar;
#endif
}

namespace detail {

// Packs op(B) and multiplies it with the rows of op(A). `transposed` writes C[N,M] instead.
static inline void tiles(bool trans_a, bool trans_b, int M, int N, int K, float alpha, const float* A, int lda,
                         const float* B, int ldb, float* C, int ldc, bool transposed, int n_threads) {
    core_cpu_conv1d::PackedConv1d b; // N output channels, K input channels, one tap
    b.isa = core_cpu_conv1d::best_isa();
    b.width = core_cpu_conv1d::isa_width(b.isa);
    b.use_fused();
    const int W = b.width;
    const int columns = (N + W - 1) / W * W; // the last block is filled up with zeros
    b.kernel = 1;
    b.input_channels = K;
    b.output_channels = columns;
    b.weights.assign((std::size_t)K * columns, 0.0f);
    b.bias.assign((std::size_t)columns, 0.0f);

    const std::uint64_t min_work = 1u << 22; // multiply-adds that are worth a thread
    core_parallel::for_each_chunk_work(columns / W, n_threads, (std::uint64_t)K * W * 8, min_work, [&](int j0, int j1) {
        for (int j = j0; j < j1; j++) {
            float* w = b.weights.data() + (std::size_t)j * K * W;
            const int lanes = std::min(W, N - j * W);
            for (int k = 0; k < K; k++)
                for (int l = 0; l < lanes; l++)
                    w[(std::size_t)k * W + l] =
                        trans_b ? B[(std::size_t)(j * W + l) * ldb + k] : B[(std::size_t)k * ldb + j * W + l];
        }
    });

    const bool rows_ready = !trans_a && lda == K;
    const bool direct = !transposed && columns == N && ldc == N;
    core_parallel::for_each_chunk_work(M, n_threads, (std::uint64_t)K * columns, min_work, [&](int m0, int m1) {
        constexpr int step = 40; // a multiple of the frames of every tile
        std::vector<float> a, c;
        if (!rows_ready)
            a.resize((std::size_t)step * K);
        if (!direct)
            c.resize((std::size_t)step * columns);
        for (int m = m0; m < m1; m += step) {
            const int rows = std::min(step, m1 - m);
            const float* in = A + (std::size_t)m * K;
            if (!rows_ready) {
                for (int r = 0; r < rows; r++) {
                    float* to = a.data() + (std::size_t)r * K;
                    if (!trans_a) {
                        std::memcpy(to, A + (std::size_t)(m + r) * lda, (std::size_t)K * sizeof(float));
                        continue;
                    }
                    for (int k = 0; k < K; k++)
                        to[k] = A[(std::size_t)k * lda + m + r];
                }
                in = a.data();
            }
            float* out = direct ? C + (std::size_t)m * N : c.data();
            b.run_rows(in, out, rows, 0, rows);
            if (direct && alpha == 1.0f)
                continue;
            for (int r = 0; r < rows; r++) {
                const float* from = out + (std::size_t)r * columns;
                if (transposed) {
                    for (int n = 0; n < N; n++)
                        C[(std::size_t)n * ldc + m + r] = alpha * from[n];
                } else {
                    float* to = C + (std::size_t)(m + r) * ldc;
                    for (int n = 0; n < N; n++)
                        to[n] = alpha * from[n];
                }
            }
        }
    });
}

} // namespace detail

// The tiles, also for builds with Accelerate (tests). n_threads <= 0: as many as are useful.
static inline void run_tiles(bool trans_a, bool trans_b, int M, int N, int K, float alpha, const float* A, int lda,
                             const float* B, int ldb, float* C, int ldc, int n_threads = 0) {
    if (M <= 0 || N <= 0)
        return;
    if (K <= 0) {
        for (int m = 0; m < M; m++)
            std::fill_n(C + (std::size_t)m * ldc, N, 0.0f);
        return;
    }
    // One side is packed. With few rows and a large B that is A: C^T = op(B)^T * op(A)^T, the same sums. To pack a value
    // takes about as long as `pack` multiply-adds of the tiles; lanes that are filled up are lost.
    constexpr double pack = 16;
    const int W = core_cpu_conv1d::isa_width(core_cpu_conv1d::best_isa());
    const auto cost = [&](double rows, int packed) { return (rows + pack) * ((packed + W - 1) / W * W); };
    if (cost(M, N) <= cost(N, M))
        detail::tiles(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, C, ldc, false, n_threads);
    else
        detail::tiles(!trans_b, !trans_a, N, M, K, alpha, B, ldb, A, lda, C, ldc, true, n_threads);
}

// For callers that checked available(). Accelerate chooses its threads itself.
static inline void run(bool trans_a, bool trans_b, int M, int N, int K, float alpha, const float* A, int lda,
                       const float* B, int ldb, float* C, int ldc, int n_threads) {
#if defined(HAVE_ACCELERATE)
    cblas_sgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans, M, N, K, alpha,
                A, lda, B, ldb, 0.0f, C, ldc);
    (void)n_threads;
#else
    run_tiles(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, C, ldc, n_threads);
#endif
}

} // namespace core_cpu_gemm
