// SPDX-License-Identifier: MIT
// Linux-only diagnostic: isolate the dispatched plain Q8_0 llamafile GEMM
// without changing the product, its ggml pin, or global VNNI dispatch.
#include "ggml.h"
#include <atomic>
#include <cstdio>

struct ggml_compute_params;

extern "C" bool __real_llamafile_sgemm_avx512vnni(const ggml_compute_params* params, int64_t m, int64_t n, int64_t k,
                                                  const void* a, int64_t lda, const void* b, int64_t ldb, void* c,
                                                  int64_t ldc, int atype, int btype, int ctype);

extern "C" bool __wrap_llamafile_sgemm_avx512vnni(const ggml_compute_params* params, int64_t m, int64_t n, int64_t k,
                                                  const void* a, int64_t lda, const void* b, int64_t ldb, void* c,
                                                  int64_t ldc, int atype, int btype, int ctype) {
    if (atype == GGML_TYPE_Q8_0 && btype == GGML_TYPE_Q8_0 && ctype == GGML_TYPE_F32) {
        // The normal caller falls back to native vec_dot. Do not modify the
        // packed/tiled kernels, F16, AVX2, or other dispatched types.
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true))
            std::fprintf(stderr, "GRANITE_DIAG_VNNI_Q8_SGEMM_FALLBACK\n");
        return false;
    }
    return __real_llamafile_sgemm_avx512vnni(params, m, n, k, a, lda, b, ldb, c, ldc, atype, btype, ctype);
}
