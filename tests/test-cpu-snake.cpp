// core/cpu_snake.h against the definition in double precision, and against the five-node graph it replaces.
#include <catch2/catch_test_macros.hpp>

#include "core/activation.h"
#include "core/cpu_snake.h"
#include "core/ggml_cpu_backend.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

TEST_CASE("Snake activation matches its definition", "[unit][snake]") {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f), ua(0.05f, 8.0f);
    const int n = 4099; // not a multiple of any vector width
    std::vector<float> x(n), a(n), inv(n), y(n);
    for (const float range : {1.0f, 30.0f, 120.0f}) {
        for (int i = 0; i < n; i++) {
            x[i] = ux(rng) * range;
            a[i] = ua(rng) * (i % 5 == 0 ? -1.0f : 1.0f);
            inv[i] = 1.0f / a[i];
        }
        x[0] = 0.0f;
        core_cpu_snake::snake(x.data(), a.data(), inv.data(), y.data(), n);
        REQUIRE(y[0] == 0.0f);
        double worst = 0.0;
        for (int i = 0; i < n; i++) {
            const double v = (double)(a[i] * x[i]); // the graph rounds the product too
            const double want = x[i] + std::sin(v) * std::sin(v) / a[i];
            worst = std::max(worst, std::fabs(y[i] - want) / (1.0 / std::fabs(a[i]) + std::fabs(x[i])));
        }
        CAPTURE(range, worst);
        REQUIRE(worst < 5e-7);
    }
}

TEST_CASE("Snake op matches the graph of ggml nodes", "[unit][snake]") {
    const int C = 13, T = 57;
    ggml_context* g = ggml_init({(size_t)4 << 20, nullptr, false});
    ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, C, T);
    ggml_tensor* alpha = ggml_new_tensor_3d(g, GGML_TYPE_F16, 1, C, 1);
    std::mt19937 rng(9);
    std::normal_distribution<float> nd;
    for (int i = 0; i < C * T; i++)
        ((float*)x->data)[i] = 5.0f * nd(rng);
    for (int i = 0; i < C; i++)
        ((ggml_fp16_t*)alpha->data)[i] = ggml_fp32_to_fp16(0.2f + 0.4f * (float)i);
    ggml_tensor* want = core_act::snake_alpha(g, x, alpha);
    ggml_tensor* one = core_cpu_snake::snake_alpha(g, x, alpha);
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, want);
    ggml_build_forward_expand(gf, one);
    core_cpu_backend::compute(g, gf, 3);
    REQUIRE(ggml_are_same_shape(want, one));
    for (int i = 0; i < C * T; i++) {
        CAPTURE(i);
        const float w = ((float*)want->data)[i];
        REQUIRE(std::fabs(((float*)one->data)[i] - w) <= 4e-6f + 1e-6f * std::fabs(w));
    }
    ggml_free(g);
}
