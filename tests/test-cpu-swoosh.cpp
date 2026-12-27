// test-cpu-swoosh.cpp: core/cpu_swoosh.h against the formula in double precision, at lengths that do not fill a vector.
#include "core/cpu_swoosh.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    double worst = 0;
    for (const auto* s : {&core_cpu_swoosh::kLeft, &core_cpu_swoosh::kRight})
        for (const int n : {1, 15, 16, 17, 2403}) {
            ggml_backend_t backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(backend, 3);
            ggml_context* g = ggml_init({ggml_graph_overhead() + 16 * ggml_tensor_overhead(), nullptr, true});
            ggml_tensor* x = ggml_new_tensor_1d(g, GGML_TYPE_F32, n);
            ggml_tensor* y = core_cpu_swoosh::swoosh(g, x, *s);
            ggml_cgraph* gf = ggml_new_graph(g);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(g, backend);
            for (int i = 0; i < n; i++)
                ((float*)x->data)[i] = n == 1 ? 0.3f : -120.0f + 240.0f * (float)i / (float)(n - 1);
            ggml_backend_graph_compute(backend, gf);
            for (int i = 0; i < n; i++) {
                const double v = ((const float*)x->data)[i], z = v - s->offset;
                const double expected = (z > 0 ? z : 0) + std::log1p(std::exp(-std::fabs(z))) - 0.08 * v - s->shift;
                worst = std::max(worst, std::fabs(((const float*)y->data)[i] - expected) / (1.0 + std::fabs(expected)));
            }
            ggml_backend_buffer_free(buffer);
            ggml_free(g);
            ggml_backend_free(backend);
        }
    printf("max difference %.2e\n", worst);
    return worst < 1e-6 ? 0 : 1;
}
