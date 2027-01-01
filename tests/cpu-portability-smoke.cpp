// Standalone model-free probe for a built ggml-cpu. Example (Linux):
// c++ -Iggml/include tests/cpu-portability-smoke.cpp -L<build>/src \
//     -Wl,-rpath,<absolute-build>/src -lggml-cpu -lggml-base -o cpu-portability-smoke
// Run normally and with GGML_REPACK_X86_LEVEL=0. CPU masking/emulation is a
// separate platform qualification; the environment switch alone is not that.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>

int main() {
    if (!ggml_cpu_has_avx2() || ggml_cpu_has_avx512() || ggml_cpu_has_avx_vnni()) {
        std::fputs("FAIL: expected fixed AVX2 compiled baseline\n", stderr);
        return 1;
    }
    auto backend = ggml_backend_cpu_init();
    if (!backend) {
        return 2;
    }
    ggml_backend_free(backend);
    auto * ctx = ggml_init({16 * 1024 * 1024, nullptr, false});
    if (!ctx) {
        return 3;
    }
    constexpr int k = 128, m = 32, n = 16;
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * av = static_cast<float *>(a->data);
    auto * bv = static_cast<float *>(b->data);
    for (int i = 0; i < k*m; ++i) { av[i] = float(i % 23 - 11) / 32; }
    for (int i = 0; i < k*n; ++i) { bv[i] = float(i % 19 - 9) / 16; }
    auto * product = ggml_mul_mat(ctx, a, b);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, product);
    if (ggml_graph_compute_with_ctx(ctx, graph, 2) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return 4;
    }
    const auto * actual = static_cast<float *>(product->data);
    double max_error = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double reference = 0;
            for (int t = 0; t < k; ++t) { reference += double(av[i*k+t]) * bv[j*k+t]; }
            const double error = std::abs(actual[j*m+i] - reference);
            if (!std::isfinite(actual[j*m+i]) || error > 1e-5) {
                ggml_free(ctx);
                return 5;
            }
            if (error > max_error) { max_error = error; }
        }
    }
    std::printf("PASS: CPU init and %d matmul outputs, max_abs_error=%.9g\n", m*n, max_error);
    ggml_free(ctx);
    return 0;
}
