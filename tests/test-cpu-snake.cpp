// core/cpu_snake.h and the 1-D convolution of core/conv_channels_first.h against their definitions, and the snake
// against the five-node graph it replaces.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "core/activation.h"
#include "core/conv_channels_first.h"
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

TEST_CASE("SnakeBeta op matches the graph of ggml nodes", "[unit][snake]") {
    const int C = 13, T = 57;
    ggml_context* g = ggml_init({(size_t)4 << 20, nullptr, false});
    ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, C, T);
    ggml_tensor* alpha = ggml_new_tensor_1d(g, GGML_TYPE_F32, C);
    ggml_tensor* beta = ggml_new_tensor_1d(g, GGML_TYPE_F32, C);
    std::mt19937 rng(9);
    std::normal_distribution<float> nd;
    for (ggml_tensor* t : {x, alpha, beta})
        for (int64_t i = 0; i < ggml_nelements(t); i++)
            ((float*)t->data)[i] = (t == x ? 5.0f : 1.0f) * nd(rng);
    ggml_tensor* want = core_act::snake_beta(g, x, alpha, beta);
    ggml_tensor* one = core_cpu_snake::snake_beta(g, x, alpha, beta);
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, want);
    ggml_build_forward_expand(gf, one);
    core_cpu_backend::compute(g, gf, 3);
    REQUIRE(ggml_are_same_shape(want, one));
    for (int i = 0; i < C * T; i++) {
        const float amplitude = std::exp(-((float*)beta->data)[i % C]);
        CAPTURE(i, amplitude);
        const float w = ((float*)want->data)[i];
        REQUIRE(std::fabs(((float*)one->data)[i] - w) <= 1e-5f * amplitude + 1e-6f * std::fabs(w));
    }
    ggml_free(g);
}

TEST_CASE("Alias-free snake op: up 2x, SnakeBeta, down 2x", "[unit][snake]") {
    const bool centered = GENERATE(false, true);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    for (const int T : {1, 2, 5, 6, 40}) {
        const int C = 7, K = 12;
        ggml_context* g = ggml_init({(size_t)2 << 20, nullptr, false});
        ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, C, T);
        ggml_tensor* alpha = ggml_new_tensor_1d(g, GGML_TYPE_F32, C);
        ggml_tensor* beta = ggml_new_tensor_1d(g, GGML_TYPE_F32, C);
        ggml_tensor* up = ggml_new_tensor_3d(g, GGML_TYPE_F32, K, 1, 1);
        ggml_tensor* down = ggml_new_tensor_3d(g, GGML_TYPE_F32, K, 1, 1);
        for (ggml_tensor* t : {x, alpha, beta, up, down})
            for (int64_t i = 0; i < ggml_nelements(t); i++)
                ((float*)t->data)[i] = (t == up || t == down ? 0.3f : 1.0f) * nd(rng);
        ggml_tensor* y = core_cpu_snake::alias_free(g, x, alpha, beta, up, down, centered);
        ggml_cgraph* gf = ggml_new_graph(g);
        ggml_build_forward_expand(gf, y);
        core_cpu_backend::compute(g, gf, 3); // T = 1 and 2 leave threads without a row
        for (int c = 0; c < C; c++) {
            const double a = std::exp((double)((float*)alpha->data)[c]), b = std::exp((double)((float*)beta->data)[c]);
            std::vector<double> s(2 * T, 0.0);
            for (int n = 0; n < 2 * T; n++) {
                for (int k = 0; k < K; k++) {
                    // m: in the signal with a zero after every sample. Centered is a transposed convolution, which
                    // adds the kernel at every sample, after 5 repeated ones and without the first 15 results.
                    const int m = centered ? n + 15 - k - 10 : n - (K - 1) + k;
                    if (m % 2 == 0 && (centered || m >= 0))
                        s[n] += 2.0 * ((float*)up->data)[k] *
                                ((float*)x->data)[std::min(std::max(m / 2, 0), T - 1) * C + c];
                }
                s[n] += std::sin(a * s[n]) * std::sin(a * s[n]) / b;
            }
            for (int t = 0; t < T; t++) {
                double want = 0.0;
                for (int k = 0; k < K; k++)
                    want += (double)((float*)down->data)[k] *
                            s[std::min(std::max(0, 2 * t - (centered ? 5 : K - 1) + k), 2 * T - 1)];
                CAPTURE(centered, T, c, t);
                REQUIRE(std::fabs(((float*)y->data)[t * C + c] - want) < 2e-4 * (1.0 + std::fabs(want)));
            }
        }
        ggml_free(g);
    }
}

TEST_CASE("Channels-first 1-D convolution matches its definition", "[unit][snake]") {
    std::mt19937 rng(6);
    std::normal_distribution<float> nd;
    const int C = 5, O = 3;
    struct Case {
        int K, dilation, pad, T;
        ggml_type type;
    };
    for (const Case& k : {Case{1, 1, 0, 4, GGML_TYPE_F32}, Case{7, 3, 9, 30, GGML_TYPE_F32},
                          Case{7, 3, 18, 30, GGML_TYPE_F16}, Case{5, 2, 8, 2, GGML_TYPE_F16}}) {
        ggml_context* g = ggml_init({(size_t)2 << 20, nullptr, false});
        ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, C, k.T);
        ggml_tensor* w = ggml_new_tensor_3d(g, k.type, k.K, C, O);
        for (int i = 0; i < C * k.T; i++)
            ((float*)x->data)[i] = nd(rng);
        std::vector<float> weight((size_t)k.K * C * O);
        for (size_t i = 0; i < weight.size(); i++) {
            weight[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(nd(rng)));
            if (k.type == GGML_TYPE_F16)
                ((ggml_fp16_t*)w->data)[i] = ggml_fp32_to_fp16(weight[i]);
            else
                ((float*)w->data)[i] = weight[i];
        }
        ggml_tensor* y = core_conv_cf::conv_1d(g, w, x, k.dilation, k.pad);
        ggml_cgraph* gf = ggml_new_graph(g);
        ggml_build_forward_expand(gf, y);
        core_cpu_backend::compute(g, gf, 3);
        REQUIRE(y->ne[0] == O);
        REQUIRE(y->ne[1] == k.T);
        for (int t = 0; t < k.T; t++) {
            for (int o = 0; o < O; o++) {
                double want = 0.0;
                for (int c = 0; c < C; c++) {
                    for (int i = 0; i < k.K; i++) {
                        const int from = t - k.pad + i * k.dilation;
                        if (from >= 0 && from < k.T)
                            want += (double)weight[(size_t)(o * C + c) * k.K + i] * ((float*)x->data)[from * C + c];
                    }
                }
                CAPTURE(k.K, k.dilation, k.pad, t, o);
                REQUIRE(std::fabs(((float*)y->data)[t * O + o] - want) < 1e-4);
            }
        }
        ggml_free(g);
    }
}
