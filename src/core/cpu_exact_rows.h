// src/core/cpu_exact_rows.h: how many activation rows a CPU mat-mul may take
// at once while each row still rounds as it does alone.
//
// Speculative verification checks several drafted tokens in one pass, and its
// scores must equal one-token greedy decoding bit for bit. ggml's repacked
// kernels switch from GEMV to GEMM at four rows. Whether the two round alike
// depends on the ggml build, the ISA and the weight type, so this asks the
// loaded weights themselves instead of keeping a list.
#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace core_cpu_exact_rows {

// Rows that ggml's packed kernels still take one at a time.
constexpr int kSafeRows = 3;
// Rows per block once blocks are known to match. The kernels gain nothing from
// more, and below 32 no BLAS backend claims the mat-mul.
constexpr int kBlockRows = 16;

// Runs w * x for `rows` rows in one call. Empty on failure.
inline std::vector<float> mul_rows(ggml_backend_t backend, ggml_tensor* w, const float* x, int rows) {
    std::vector<float> out;
    ggml_init_params ip = {4 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true};
    ggml_context* g = ggml_init(ip);
    if (!g)
        return out;
    ggml_tensor* in = ggml_new_tensor_2d(g, GGML_TYPE_F32, w->ne[0], rows);
    ggml_tensor* y = ggml_mul_mat(g, w, in);
    ggml_cgraph* gf = ggml_new_graph_custom(g, 8, false);
    ggml_build_forward_expand(gf, y);
    if (ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, backend)) {
        ggml_backend_tensor_set(in, x, 0, ggml_nbytes(in));
        if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            out.resize((size_t)ggml_nelements(y));
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_free(g);
    return out;
}

// True when every row of a `rows`-row block has the same bits as that row alone,
// for each 2-D weight. Null weights are skipped. The default of 15 rows takes the
// kernels through their 8, 4 and single-row parts. One row less is tried too: ARM
// CPUs with i8mm multiply plain Q8_0 and Q4_0 weights by two rows at once, but only
// if the count is even, and round differently then.
inline bool blocks_match(ggml_backend_t backend, const std::vector<ggml_tensor*>& weights, int rows = 15) {
    bool any = false;
    for (ggml_tensor* w : weights) {
        if (!w)
            continue;
        const size_t n = (size_t)w->ne[0], m = (size_t)w->ne[1];
        std::vector<float> x(n * rows);
        uint32_t state = 0x9e3779b9u;
        for (float& v : x) { // spread over several magnitudes, both signs
            state = state * 1664525u + 1013904223u;
            const float u = (float)(int32_t)state / 2147483648.0f;
            v = u * u * u * 4.0f;
        }
        const auto block = mul_rows(backend, w, x.data(), rows);
        const auto less = mul_rows(backend, w, x.data(), std::max(1, rows - 1));
        if (block.size() != m * rows || less.empty() ||
            std::memcmp(less.data(), block.data(), less.size() * sizeof(float)) != 0)
            return false;
        for (int i = 0; i < rows; i++) {
            const auto one = mul_rows(backend, w, x.data() + (size_t)i * n, 1);
            if (one.size() != m || std::memcmp(one.data(), block.data() + (size_t)i * m, m * sizeof(float)) != 0)
                return false;
        }
        any = true;
    }
    return any;
}

// Most rows one verification block may hold. `env` = 1..32 overrides the check,
// for measurements.
inline int block_rows(ggml_backend_t backend, const std::vector<ggml_tensor*>& weights, const char* env) {
    if (const char* v = std::getenv(env); v && *v)
        return std::max(1, std::min(32, std::atoi(v)));
    if (blocks_match(backend, weights))
        return kBlockRows;
    // Unpacked F16 and F32 weights can differ at two rows already.
    return blocks_match(backend, weights, kSafeRows) ? kSafeRows : 1;
}

} // namespace core_cpu_exact_rows
