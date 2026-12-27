// core/cpu_time_pool.h against plain loops in double precision.
#include "core/cpu_time_pool.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static float worst = 0;

static void near(const char* what, int C, int T, float got, double want) {
    const float error = (float)(std::fabs(got - want) / std::max(1.0, std::fabs(want)));
    worst = std::max(worst, error);
    if (!(error < 1e-5f)) {
        std::printf("FAIL %s C=%d T=%d: %g instead of %g\n", what, C, T, got, want);
        std::exit(1);
    }
}

static void run(ggml_backend_t backend, int C, int T, bool constant) {
    std::mt19937 rng((unsigned)(C * 1000 + T));
    std::normal_distribution<float> normal(0.3f, 1.0f);
    ggml_context* g = ggml_init({1 << 20, nullptr, true});
    ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, C, T);
    ggml_tensor* scores = ggml_new_tensor_2d(g, GGML_TYPE_F32, C, T);
    ggml_tensor* outs[] = {core_cpu_time_pool::mean(g, x), core_cpu_time_pool::mean_std(g, x),
                           core_cpu_time_pool::attentive_mean_std(g, x, scores)};
    ggml_cgraph* graph = ggml_new_graph(g);
    for (ggml_tensor* out : outs)
        ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(g, backend);
    float *xs = (float*)x->data, *ss = (float*)scores->data;
    for (int i = 0; i < C * T; i++) {
        xs[i] = constant ? 1.5f : normal(rng);
        ss[i] = 8.0f * normal(rng) - (i % 7 == 0 ? 200.0f : 0.0f); // some weights are 0 in single precision
    }
    ggml_backend_graph_compute(backend, graph);
    const float *mean = (float*)outs[0]->data, *plain = (float*)outs[1]->data, *attentive = (float*)outs[2]->data;
    for (int c = 0; c < C; c++) {
        double top = -1e30, m = 0, m2 = 0, w = 0, a = 0, a2 = 0;
        for (int t = 0; t < T; t++)
            top = std::max(top, (double)ss[t * C + c]);
        for (int t = 0; t < T; t++) {
            const double v = xs[t * C + c], e = std::exp(ss[t * C + c] - top);
            m += v / T;
            m2 += v * v / T;
            w += e;
            a += e * v;
            a2 += e * v * v;
        }
        a /= w;
        a2 /= w;
        const auto variance = [](double square, double average) { return std::max(square - average * average, 1e-10); };
        near("mean", C, T, mean[c], m);
        near("mean of mean_std", C, T, plain[c], m);
        near("attentive mean", C, T, attentive[c], a);
        // A small deviation is the root of a difference of two numbers near one: compare the squares.
        near("deviation", C, T, plain[C + c] * plain[C + c], variance(m2, m));
        near("attentive deviation", C, T, attentive[C + c] * attentive[C + c], variance(a2, a));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(g);
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    for (int threads : {1, 3, 4}) {
        ggml_backend_cpu_set_n_threads(backend, threads);
        for (int C : {1, 63, 64, 65, 192, 1000})
            for (int T : {1, 2, 31, 32, 33, 700})
                for (bool constant : {false, true})
                    run(backend, C, T, constant);
    }
    ggml_backend_free(backend);
    std::printf("PASS, largest error %.2g\n", worst);
    return 0;
}
