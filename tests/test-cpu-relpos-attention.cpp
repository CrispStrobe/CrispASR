// core/cpu_relpos_attention.h against the formula in double precision, core/cpu_conv_subsampling.h against ggml.
#include <catch2/catch_test_macros.hpp>

#include "core/fastconformer.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

TEST_CASE("attention with relative positions", "[unit][core][cpu_relpos_attention]") {
    if (!core_cpu_relpos::available())
        SKIP("no SIMD tiles for this CPU");
    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    for (const auto [T, heads, D, threads, with_mask, plain] : {std::array{1, 2, 16, 1, 0, 0},
                                                                {7, 4, 24, 4, 0, 0},
                                                                {41, 8, 16, 3, 1, 0},
                                                                {100, 3, 20, 4, 1, 0},
                                                                {133, 8, 32, 5, 0, 0},
                                                                {1, 1, 8, 2, 0, 1},
                                                                {41, 8, 16, 3, 1, 1},
                                                                {133, 3, 20, 4, 0, 1}}) {
        CAPTURE(T, heads, D, threads, with_mask, plain);
        const int d = heads * D;
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, threads);
        ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
        // q, k and v as three parts of one projection, like the models that fuse them
        ggml_tensor* qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * d, T);
        ggml_tensor* r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 2 * T - 1);
        ggml_tensor* u = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, heads);
        ggml_tensor* v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, heads);
        ggml_tensor* mask = with_mask ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, T) : nullptr;
        // Named copies: clang before 16 does not let a lambda capture structured bindings.
        const auto part = [&, D = D, heads = heads, T = T](int i) {
            return ggml_view_3d(ctx, qkv, D, heads, T, D * sizeof(float), qkv->nb[1], (size_t)i * d * sizeof(float));
        };
        ggml_tensor* q = ggml_view_2d(ctx, qkv, d, T, qkv->nb[1], 0);
        ggml_tensor* out = plain ? core_cpu_relpos::plain_attention(ctx, q, part(1), part(2), mask)
                                 : core_cpu_relpos::attention(ctx, q, part(1), part(2), r, u, v, mask);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        REQUIRE(buffer != nullptr);

        const auto fill = [&](ggml_tensor* t) {
            std::vector<float> values((size_t)ggml_nelements(t));
            for (float& f : values)
                f = normal(rng);
            ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
            return values;
        };
        const std::vector<float> x = fill(qkv), rv = fill(r), uv = fill(u), vv = fill(v);
        std::vector<float> m((size_t)T * T, 0.0f);
        if (mask) {
            for (int q = 0; q < T; q++)
                for (int k = 0; k < T; k++)
                    m[(size_t)q * T + k] = std::abs(q - k) > 9 ? -1e9f : 0.0f;
            ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
        }
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> got((size_t)ggml_nelements(out));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

        double worst = 0.0;
        std::vector<double> s((size_t)T);
        for (int h = 0; h < heads; h++)
            for (int q = 0; q < T; q++) {
                for (int k = 0; k < T; k++) {
                    double sum = 0.0;
                    for (int c = 0; c < D; c++) {
                        const double from = x[(size_t)q * 3 * d + h * D + c];
                        const double key = x[(size_t)k * 3 * d + d + h * D + c];
                        if (plain) {
                            sum += from * key;
                            continue;
                        }
                        sum += (from + uv[h * D + c]) * key;
                        sum += (from + vv[h * D + c]) * rv[(size_t)(T - 1 - q + k) * d + h * D + c];
                    }
                    s[(size_t)k] = sum / std::sqrt((double)D) + m[(size_t)q * T + k];
                }
                const double top = *std::max_element(s.begin(), s.end());
                double total = 0.0;
                for (double& e : s)
                    total += e = std::exp(e - top);
                for (int c = 0; c < D; c++) {
                    double want = 0.0;
                    for (int k = 0; k < T; k++)
                        want += s[(size_t)k] / total * x[(size_t)k * 3 * d + 2 * d + h * D + c];
                    worst = std::max(worst, std::fabs(got[(size_t)q * d + h * D + c] - want));
                }
            }
        CHECK(worst < 1e-5);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}

TEST_CASE("the convolutions in front of a FastConformer", "[unit][core][cpu_relpos_attention]") {
    if (!core_cpu_subsampling::available())
        SKIP("no SIMD tiles for this CPU");
    constexpr int C = 32, d = 8;
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    for (const auto [bins, frames, threads] :
         {std::array{80, 1, 2}, {80, 7, 4}, {80, 100, 3}, {128, 333, 4}, {80, 1001, 1}, {17, 40, 2}}) {
        CAPTURE(bins, frames, threads);
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, threads);
        ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true});
        ggml_tensor* mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bins, frames);
        core_conformer::PreEncodeWeights w;
        const auto bias = [&] { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C); };
        w.conv0_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 1, C);
        w.conv2_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 1, C);
        w.conv3_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1, 1, C, C);
        w.conv5_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 1, C);
        w.conv6_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1, 1, C, C);
        w.conv0_b = bias(), w.conv2_b = bias(), w.conv3_b = bias(), w.conv5_b = bias(), w.conv6_b = bias();
        const int bins8 = ((bins - 1) / 2 / 2) / 2 + 1; // three times (n - 1) / 2 + 1
        w.out_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bins8 * C, d);
        w.out_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
        int T0 = 0, T1 = 0;
        ggml_tensor* graph = core_conformer::build_pre_encode(ctx, mel, w, C, &T0);
        ggml_tensor* ops = core_conformer::build_pre_encode(ctx, mel, w, C, &T1, nullptr, nullptr, nullptr, true);
        REQUIRE(ops->src[0]->src[1]->op == GGML_OP_CUSTOM);
        CHECK(T0 == T1);
        REQUIRE(ggml_are_same_shape(graph, ops));
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, graph);
        ggml_build_forward_expand(gf, ops);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        REQUIRE(buffer != nullptr);
        for (ggml_tensor* t : {mel, w.conv0_w, w.conv0_b, w.conv2_w, w.conv2_b, w.conv3_w, w.conv3_b, w.conv5_w,
                               w.conv5_b, w.conv6_w, w.conv6_b, w.out_w, w.out_b}) {
            std::vector<float> values((size_t)ggml_nelements(t));
            for (float& f : values)
                f = normal(rng) * (ggml_nelements(t) > 1000 && t != mel ? 0.1f : 1.0f);
            if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> half(values.size());
                ggml_fp32_to_fp16_row(values.data(), half.data(), (int64_t)half.size());
                ggml_backend_tensor_set(t, half.data(), 0, ggml_nbytes(t));
            } else {
                ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
            }
        }
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> want((size_t)ggml_nelements(graph)), got(want.size());
        ggml_backend_tensor_get(graph, want.data(), 0, ggml_nbytes(graph));
        ggml_backend_tensor_get(ops, got.data(), 0, ggml_nbytes(ops));
        double worst = 0.0, largest = 0.0;
        for (size_t i = 0; i < want.size(); i++) {
            worst = std::max(worst, (double)std::fabs(want[i] - got[i]));
            largest = std::max(largest, (double)std::fabs(want[i]));
        }
        CHECK(worst < 1e-5 * largest);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}
