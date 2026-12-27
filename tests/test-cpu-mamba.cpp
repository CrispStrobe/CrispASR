// test-cpu-mamba.cpp: core/cpu_mamba.h against the formulas in double precision.
#include "core/cpu_mamba.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <random>

static double silu(double x) {
    return x / (1.0 + std::exp(-x));
}

int main() {
    if (!core_cpu_mamba::available()) {
        printf("no SIMD kernels for this CPU, nothing to test\n");
        return 0;
    }
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    // channels, steps, sequences, states, taps, rank, threads, F16 weights
    const int cases[][8] = {{128, 50, 3, 16, 4, 5, 4, 0}, {64, 1, 1, 16, 4, 1, 1, 1},  {70, 9, 2, 7, 3, 4, 3, 0},
                            {5, 30, 4, 1, 1, 2, 2, 1},    {200, 2, 1, 16, 4, 8, 5, 0}, {256, 120, 1, 16, 4, 16, 2, 1}};
    double worst = 0.0;
    for (const auto& k : cases) {
        const int I = k[0], L = k[1], S = k[2], N = k[3], K = k[4], R = k[5];
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, k[6]);
        ggml_context* g = ggml_init({(size_t)64 << 20, nullptr, true});
        ggml_tensor* xz = ggml_new_tensor_3d(g, GGML_TYPE_F32, 2 * I, L, S);
        ggml_tensor* dt = ggml_new_tensor_3d(g, GGML_TYPE_F32, I, L, S);
        ggml_tensor* bc = ggml_new_tensor_3d(g, GGML_TYPE_F32, R + 2 * N, L, S);
        ggml_tensor* w = ggml_new_tensor_3d(g, k[7] ? GGML_TYPE_F16 : GGML_TYPE_F32, K, 1, I);
        ggml_tensor* b = ggml_new_tensor_1d(g, GGML_TYPE_F32, I);
        ggml_tensor* a = ggml_new_tensor_2d(g, GGML_TYPE_F32, N, I);
        ggml_tensor* d = ggml_new_tensor_1d(g, GGML_TYPE_F32, I);
        ggml_tensor* u = core_cpu_mamba::conv_silu(g, xz, w, b);
        ggml_tensor* y = core_cpu_mamba::scan_gated(g, u, dt, xz, bc, a, d);
        ggml_cgraph* gf = ggml_new_graph(g);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(g, backend);
        const auto fill = [&](ggml_tensor* t, float scale) {
            for (int64_t i = 0; i < ggml_nelements(t); i++) {
                const float v = scale * normal(rng);
                if (t->type == GGML_TYPE_F16)
                    ((ggml_fp16_t*)t->data)[i] = ggml_fp32_to_fp16(v);
                else
                    ((float*)t->data)[i] = v;
            }
        };
        for (ggml_tensor* t : {xz, bc, w, b, a, d})
            fill(t, 1.0f);
        fill(dt, 6.0f); // from very small to large steps
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS)
            return 1;
        const auto at = [](const ggml_tensor* t, int64_t i) { return (double)core_cpu_mamba::detail::value(t, i); };
        double error_u = 0, error_y = 0, largest_u = 1e-3, largest_y = 1e-3;
        std::vector<double> state((size_t)N);
        for (int s = 0; s < S; s++)
            for (int c = 0; c < I; c++) {
                std::fill(state.begin(), state.end(), 0.0);
                for (int t = 0; t < L; t++) {
                    const int64_t row = (int64_t)s * L + t;
                    double sum = at(b, c);
                    for (int j = 0; j < K; j++)
                        if (t - K + 1 + j >= 0)
                            sum += at(w, (int64_t)c * K + j) * at(xz, (row - K + 1 + j) * 2 * I + c);
                    const double got = at(u, row * I + c);
                    error_u = std::max(error_u, got == got ? std::fabs(silu(sum) - got) : 1e9);
                    largest_u = std::max(largest_u, std::fabs(got));
                    // from here on with the operation's own x, for the error of the scan alone
                    const double step = std::log1p(std::exp(at(dt, row * I + c)));
                    double out = got * at(d, c);
                    for (int n = 0; n < N; n++) {
                        double& h = state[(size_t)n];
                        h = h * std::exp(-step * std::exp(at(a, (int64_t)c * N + n))) +
                            got * step * at(bc, row * (R + 2 * N) + R + n);
                        out += h * at(bc, row * (R + 2 * N) + R + N + n);
                    }
                    out *= silu(at(xz, row * 2 * I + I + c));
                    const double y_got = at(y, row * I + c);
                    error_y = std::max(error_y, y_got == y_got ? std::fabs(out - y_got) : 1e9);
                    largest_y = std::max(largest_y, std::fabs(out));
                }
            }
        worst = std::max({worst, error_u / largest_u, error_y / largest_y});
        ggml_backend_buffer_free(buffer);
        ggml_free(g);
        ggml_backend_free(backend);
        if (worst > 1e-6) {
            printf("FAIL: %d channels, %d steps: %g of %g, %g of %g\n", I, L, error_u, largest_u, error_y, largest_y);
            return 1;
        }
    }
    printf("PASS, largest error %.2g\n", worst);
    return 0;
}
