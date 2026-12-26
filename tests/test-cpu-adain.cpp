// core/cpu_adain.h against its definition in double precision.

#include "core/cpu_adain.h"
#include "core/ggml_cpu_backend.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

TEST_CASE("adain op: normalizes each channel over time, any threads", "[unit][core][cpu_adain]") {
    for (const int C : {1, 24, 128, 200})
        for (const int T : {1, 7, 1000})
            for (const int threads : {1, 3}) {
                INFO("C " << C << " T " << T << " threads " << threads);
                std::mt19937 rng(5);
                std::normal_distribution<float> d;
                std::vector<float> x((size_t)C * T), style((size_t)2 * C), y(x.size());
                for (size_t i = 0; i < x.size(); i++)
                    x[i] = d(rng) * 3.0f + (float)(i % C); // a mean per channel far from zero
                for (float& v : style)
                    v = d(rng);

                ggml_backend_t cpu = core_cpu_backend::init(threads);
                ggml_context* g = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
                ggml_tensor* tx = ggml_new_tensor_2d(g, GGML_TYPE_F32, C, T);
                ggml_tensor* ts = ggml_new_tensor_2d(g, GGML_TYPE_F32, 2 * C, 1);
                ggml_tensor* ty = core_cpu_adain::adain(g, tx, ts);
                ggml_cgraph* gf = ggml_new_graph(g);
                ggml_build_forward_expand(gf, ty);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, cpu);
                ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
                ggml_backend_tensor_set(ts, style.data(), 0, ggml_nbytes(ts));
                REQUIRE(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(ty, y.data(), 0, ggml_nbytes(ty));
                ggml_backend_buffer_free(buf);
                ggml_free(g);
                ggml_backend_free(cpu);

                double worst = 0.0;
                for (int c = 0; c < C; c++) {
                    double mean = 0.0, var = 0.0;
                    for (int t = 0; t < T; t++)
                        mean += x[(size_t)t * C + c] / (double)T;
                    for (int t = 0; t < T; t++)
                        var += std::pow(x[(size_t)t * C + c] - mean, 2) / T;
                    for (int t = 0; t < T; t++) {
                        const double want =
                            (1.0 + style[c]) * (x[(size_t)t * C + c] - mean) / std::sqrt(var + 1e-5) + style[C + c];
                        worst = std::max(worst, std::fabs(want - y[(size_t)t * C + c]));
                    }
                }
                CHECK(worst < 1e-3); // T = 1: rounding of the mean is divided by sqrt(eps)
            }
}
