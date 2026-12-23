// wasm_matmul.cpp - matrix products with WASM SIMD128 for browser builds.
//
// On wasm32 ggml computes every product of a row and a column on its own. This
// computes four rows at once for Q8_0 weights and for F32 x F32. ggml already
// asks llamafile_sgemm() for such help and has no WASM kernel there, so the
// browser targets are linked with --wrap=llamafile_sgemm (see
// cmake/WasmMatmul.cmake) and ggml itself stays unchanged.
//
// Default off: CRISPASR_WASM_MATMUL=1 enables it. While it is off, every
// call goes to ggml's own llamafile_sgemm(), which declines, and ggml continues
// as before.
//
// Nothing is kept between calls. Caching the rearranged weights by their
// address would be a little faster, but gives wrong results after a model is
// freed and another one is loaded at the same address, or when a graph writes
// to a Q8_0 tensor.
//
// Mirrored in CrispASR and CrispEmbed, apart from the name of the variable;
// keep the two copies in sync.

#include "core/env_gate.h"

#include "ggml-cpu-impl.h"
#include "ggml.h"
#include "llamafile/sgemm.h"

extern "C" bool __real_llamafile_sgemm(const struct ggml_compute_params* params, int64_t m, int64_t n, int64_t k,
                                       const void* A, int64_t lda, const void* B, int64_t ldb, void* C, int64_t ldc,
                                       int Atype, int Btype, int Ctype);

#if defined(__wasm_simd128__)

#include "simd-mappings.h"

#include <wasm_simd128.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int kRows = 4;
constexpr int kBlock = 32; // QK8_0

struct block {
    ggml_fp16_t d;
    int8_t qs[kBlock];
};
static_assert(sizeof(block) == sizeof(ggml_fp16_t) + kBlock, "must match block_q8_0");

// The columns of one call: values widened to 16 bits, and one scale per block.
struct columns {
    std::vector<int16_t> values;
    std::vector<float> scales;

    void fill(const block* b, int64_t ldb, int64_t n, int64_t blocks) {
        values.resize(n * blocks * kBlock);
        scales.resize(n * blocks);
        int16_t* to = values.data();
        float* scale = scales.data();
        for (int64_t j = 0; j < n; j++) {
            for (int64_t l = 0; l < blocks; l++, to += kBlock) {
                const block& from = b[j * ldb + l];
                for (int i = 0; i < kBlock; i += 8) {
                    wasm_v128_store(to + i, wasm_i16x8_load8x8(from.qs + i));
                }
                *scale++ = GGML_CPU_FP16_TO_FP32(from.d);
            }
        }
    }
};

// Four rows side by side: of each block first two values of every row, then the
// next two, and so on, as wasm_i32x4_dot_i16x8 wants them.
struct rows4 {
    std::vector<int8_t> values;
    std::vector<float> scales;

    void fill(const block* a, int64_t lda, int64_t blocks) {
        values.resize(blocks * kRows * kBlock);
        scales.resize(blocks * kRows);
        int8_t* to = values.data();
        for (int64_t l = 0; l < blocks; l++) {
            for (int r = 0; r < kRows; r++) {
                scales[l * kRows + r] = GGML_CPU_FP16_TO_FP32(a[r * lda + l].d);
            }
            for (int i = 0; i < kBlock; i += 16, to += 64) {
                const v128_t r0 = wasm_v128_load(a[l].qs + i);
                const v128_t r1 = wasm_v128_load(a[lda + l].qs + i);
                const v128_t r2 = wasm_v128_load(a[2 * lda + l].qs + i);
                const v128_t r3 = wasm_v128_load(a[3 * lda + l].qs + i);
                const v128_t lo01 = wasm_i16x8_shuffle(r0, r1, 0, 8, 1, 9, 2, 10, 3, 11);
                const v128_t hi01 = wasm_i16x8_shuffle(r0, r1, 4, 12, 5, 13, 6, 14, 7, 15);
                const v128_t lo23 = wasm_i16x8_shuffle(r2, r3, 0, 8, 1, 9, 2, 10, 3, 11);
                const v128_t hi23 = wasm_i16x8_shuffle(r2, r3, 4, 12, 5, 13, 6, 14, 7, 15);
                wasm_v128_store(to, wasm_i32x4_shuffle(lo01, lo23, 0, 4, 1, 5));
                wasm_v128_store(to + 16, wasm_i32x4_shuffle(lo01, lo23, 2, 6, 3, 7));
                wasm_v128_store(to + 32, wasm_i32x4_shuffle(hi01, hi23, 0, 4, 1, 5));
                wasm_v128_store(to + 48, wasm_i32x4_shuffle(hi01, hi23, 2, 6, 3, 7));
            }
        }
    }
};

// Four rows, laid side by side, with N columns.
template <int N>
void q8_side_by_side(const rows4& rows, const int16_t* b, const float* sb, int64_t blocks, float* c, int64_t ldc) {
    const int8_t* a = rows.values.data();
    const float* sa = rows.scales.data();
    v128_t sum[N];
    for (int n = 0; n < N; n++) {
        sum[n] = wasm_f32x4_splat(0);
    }
    for (int64_t l = 0; l < blocks; l++, a += kRows * kBlock) {
        v128_t part[N];
        for (int n = 0; n < N; n++) {
            part[n] = wasm_i32x4_splat(0);
        }
        for (int i = 0; i < kBlock / 2; i++) {
            const v128_t va = wasm_i16x8_load8x8(a + 8 * i);
            for (int n = 0; n < N; n++) {
                const v128_t vb = wasm_v128_load32_splat(b + (n * blocks + l) * kBlock + 2 * i);
                part[n] = wasm_i32x4_add(part[n], wasm_i32x4_dot_i16x8(va, vb));
            }
        }
        const v128_t scale = wasm_v128_load(sa + l * kRows);
        for (int n = 0; n < N; n++) {
            const v128_t both = wasm_f32x4_mul(scale, wasm_f32x4_splat(sb[n * blocks + l]));
            sum[n] = wasm_f32x4_add(sum[n], wasm_f32x4_mul(wasm_f32x4_convert_i32x4(part[n]), both));
        }
    }
    for (int n = 0; n < N; n++) {
        wasm_v128_store(c + n * ldc, sum[n]);
    }
}

// One row with one column.
float q8_row(const block* a, const int16_t* b, const float* sb, int64_t blocks) {
    v128_t sum = wasm_f32x4_splat(0);
    for (int64_t l = 0; l < blocks; l++, a++, b += kBlock) {
        v128_t part = wasm_i32x4_splat(0);
        for (int i = 0; i < kBlock; i += 8) {
            part = wasm_i32x4_add(part, wasm_i32x4_dot_i16x8(wasm_v128_load(b + i), wasm_i16x8_load8x8(a->qs + i)));
        }
        const v128_t both = wasm_f32x4_splat(GGML_CPU_FP16_TO_FP32(a->d) * sb[l]);
        sum = wasm_f32x4_add(sum, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(part), both));
    }
    return wasm_f32x4_extract_lane(sum, 0) + wasm_f32x4_extract_lane(sum, 1) + wasm_f32x4_extract_lane(sum, 2) +
           wasm_f32x4_extract_lane(sum, 3);
}

void q8_matmul(int ith, int nth, int64_t m, int64_t n, int64_t blocks, const block* a, int64_t lda, const block* b,
               int64_t ldb, float* c, int64_t ldc) {
    static thread_local columns cols;
    static thread_local rows4 rows;

    // Laying rows side by side pays from three columns on. For fewer, one row
    // after the other also reads large weights in the order of their memory.
    const int64_t groups = n < 3 ? 0 : m / kRows;
    const int64_t rest = m - groups * kRows;
    const int64_t first = groups * ith / nth, last = groups * (ith + 1) / nth;
    const int64_t first_row = groups * kRows + rest * ith / nth, last_row = groups * kRows + rest * (ith + 1) / nth;
    if (first == last && first_row == last_row) {
        return;
    }
    cols.fill(b, ldb, n, blocks);
    const int16_t* vb = cols.values.data();
    const float* sb = cols.scales.data();
    const int64_t size = blocks * kBlock;

    for (int64_t g = first; g < last; g++) {
        const block* from = a + g * kRows * lda;
        float* to = c + g * kRows;
        rows.fill(from, lda, blocks);
        int64_t j = 0;
        for (; j + 4 <= n; j += 4) {
            q8_side_by_side<4>(rows, vb + j * size, sb + j * blocks, blocks, to + j * ldc, ldc);
        }
        switch (n - j) {
        case 3:
            q8_side_by_side<3>(rows, vb + j * size, sb + j * blocks, blocks, to + j * ldc, ldc);
            break;
        case 2:
            q8_side_by_side<2>(rows, vb + j * size, sb + j * blocks, blocks, to + j * ldc, ldc);
            break;
        case 1:
            q8_side_by_side<1>(rows, vb + j * size, sb + j * blocks, blocks, to + j * ldc, ldc);
            break;
        }
    }
    for (int64_t i = first_row; i < last_row; i++) {
        for (int64_t j = 0; j < n; j++) {
            c[j * ldc + i] = q8_row(a + i * lda, vb + j * size, sb + j * blocks, blocks);
        }
    }
}

// R rows with N columns of F32.
template <int R, int N>
void f32_tile(int64_t k, const float* a, int64_t lda, const float* b, int64_t ldb, float* c, int64_t ldc) {
    v128_t sum[R][N];
    for (int r = 0; r < R; r++) {
        for (int n = 0; n < N; n++) {
            sum[r][n] = wasm_f32x4_splat(0);
        }
    }
    int64_t l = 0;
    for (; l + 4 <= k; l += 4) {
        for (int n = 0; n < N; n++) {
            const v128_t vb = wasm_v128_load(b + n * ldb + l);
            for (int r = 0; r < R; r++) {
                sum[r][n] = wasm_f32x4_add(sum[r][n], wasm_f32x4_mul(wasm_v128_load(a + r * lda + l), vb));
            }
        }
    }
    for (int r = 0; r < R; r++) {
        for (int n = 0; n < N; n++) {
            const v128_t v = sum[r][n];
            float s = wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) + wasm_f32x4_extract_lane(v, 2) +
                      wasm_f32x4_extract_lane(v, 3);
            for (int64_t i = l; i < k; i++) {
                s += a[r * lda + i] * b[n * ldb + i];
            }
            c[n * ldc + r] = s;
        }
    }
}

void f32_matmul(int ith, int nth, int64_t m, int64_t n, int64_t k, const float* a, int64_t lda, const float* b,
                int64_t ldb, float* c, int64_t ldc) {
    const int64_t last = n * (ith + 1) / nth;
    for (int64_t j = n * ith / nth; j < last;) {
        const bool two = j + 2 <= last;
        const float* vb = b + j * ldb;
        float* to = c + j * ldc;
        int64_t i = 0;
        for (; i + 4 <= m; i += 4) {
            if (two) {
                f32_tile<4, 2>(k, a + i * lda, lda, vb, ldb, to + i, ldc);
            } else {
                f32_tile<4, 1>(k, a + i * lda, lda, vb, ldb, to + i, ldc);
            }
        }
        for (; i < m; i++) {
            if (two) {
                f32_tile<1, 2>(k, a + i * lda, lda, vb, ldb, to + i, ldc);
            } else {
                f32_tile<1, 1>(k, a + i * lda, lda, vb, ldb, to + i, ldc);
            }
        }
        j += two ? 2 : 1;
    }
}

} // namespace

#endif // __wasm_simd128__

extern "C" bool __wrap_llamafile_sgemm(const struct ggml_compute_params* params, int64_t m, int64_t n, int64_t k,
                                       const void* A, int64_t lda, const void* B, int64_t ldb, void* C, int64_t ldc,
                                       int Atype, int Btype, int Ctype) {
#if defined(__wasm_simd128__)
    // Four rows at a time for Q8_0 and F32 matrix products in browser builds.
    static const bool enabled = core_env::on("CRISPASR_WASM_MATMUL");
    if (enabled && Ctype == GGML_TYPE_F32) {
        if (Atype == GGML_TYPE_Q8_0 && Btype == GGML_TYPE_Q8_0) {
            q8_matmul(params->ith, params->nth, m, n, k, static_cast<const block*>(A), lda,
                      static_cast<const block*>(B), ldb, static_cast<float*>(C), ldc);
            return true;
        }
        if (Atype == GGML_TYPE_F32 && Btype == GGML_TYPE_F32) {
            f32_matmul(params->ith, params->nth, m, n, k, static_cast<const float*>(A), lda,
                       static_cast<const float*>(B), ldb, static_cast<float*>(C), ldc);
            return true;
        }
    }
#endif
    return __real_llamafile_sgemm(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype);
}
