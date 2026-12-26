// core_cpu_gemm (the matrix product of the models without a ggml graph) against the plain loop with the same
// kind of multiply-add, bit for bit.

#include "core/cpu_gemm.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct shape {
    int M, N, K;
};

// Rows and columns that end inside a tile, one row, one column, and enough work for several threads
const shape shapes[] = {{1, 1, 1},   {1, 48, 7},  {3, 47, 5},   {5, 17, 33},    {8, 48, 64},
                        {41, 1, 12}, {40, 96, 9}, {83, 49, 31}, {130, 257, 80}, {300, 256, 192}, {1, 300, 40}, {4, 512, 64}, {512, 4, 64}};

std::vector<float> noise(size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (float& x : v)
        x = d(rng);
    return v;
}

} // namespace

TEST_CASE("cpu_gemm: the bits of the plain loop for every shape, order and stride", "[unit][core][cpu_gemm]") {
    const bool fused = core_cpu_conv1d::fused_available(core_cpu_conv1d::best_isa());
    for (const shape& s : shapes)
        for (const bool ta : {false, true})
            for (const bool tb : {false, true})
                for (const int gap : {0, 3})
                    for (const float alpha : {1.0f, 0.125f}) {
                        INFO("M " << s.M << " N " << s.N << " K " << s.K << " A^T " << ta << " B^T " << tb << " gap "
                                  << gap << " alpha " << alpha);
                        const int lda = (ta ? s.M : s.K) + gap, ldb = (tb ? s.K : s.N) + gap, ldc = s.N + gap;
                        const auto A = noise((size_t)lda * (ta ? s.K : s.M), 1);
                        const auto B = noise((size_t)ldb * (tb ? s.N : s.K), 2);
                        std::vector<float> want((size_t)ldc * s.M, 7.0f), got = want;
                        for (int m = 0; m < s.M; m++)
                            for (int n = 0; n < s.N; n++) {
                                float sum = 0;
                                for (int k = 0; k < s.K; k++) {
                                    const float a = A[ta ? (size_t)k * lda + m : (size_t)m * lda + k];
                                    const float b = B[tb ? (size_t)n * ldb + k : (size_t)k * ldb + n];
                                    sum = fused ? std::fma(a, b, sum) : sum + a * b;
                                }
                                want[(size_t)m * ldc + n] = alpha * sum;
                            }
                        for (const int threads : {1, 3}) {
                            std::fill(got.begin(), got.end(), 7.0f);
                            core_cpu_gemm::run_tiles(ta, tb, s.M, s.N, s.K, alpha, A.data(), lda, B.data(), ldb,
                                                     got.data(), ldc, threads);
                            CHECK(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0);
                        }
                    }
}

TEST_CASE("cpu_gemm: an empty sum is zero, an empty product writes nothing", "[unit][core][cpu_gemm]") {
    float a = 1, b = 1, c[2] = {5, 5};
    core_cpu_gemm::run_tiles(false, false, 1, 2, 0, 1.0f, &a, 1, &b, 2, c, 2);
    CHECK(c[0] == 0.0f);
    CHECK(c[1] == 0.0f);
    c[0] = 5;
    core_cpu_gemm::run_tiles(false, false, 0, 2, 1, 1.0f, &a, 1, &b, 2, c, 2);
    CHECK(c[0] == 5.0f);
}
