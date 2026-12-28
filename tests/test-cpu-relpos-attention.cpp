// core/cpu_relpos_attention.h and core/cpu_depthwise_conv1d.h against the formula in double precision,
// core/cpu_conv_subsampling.h against ggml.
#include <catch2/catch_test_macros.hpp>

#include "core/cpu_depthwise_conv1d.h"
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
        // Clang before 16 cannot capture structured bindings by reference
        const auto part = [&, T = T, heads = heads, D = D](int i) {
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

TEST_CASE("attention of a batch, with other keys than queries", "[unit][core][cpu_relpos_attention]") {
    if (!core_cpu_relpos::available())
        SKIP("no SIMD tiles for this CPU");
    std::mt19937 rng(4);
    std::normal_distribution<float> normal;
    for (const auto [n, T, heads, D, B, threads] :
         {std::array{1, 1, 1, 8, 1, 1}, {88, 50, 4, 16, 3, 4}, {5, 97, 2, 20, 6, 3}, {41, 41, 3, 24, 2, 5}}) {
        CAPTURE(n, T, heads, D, B, threads);
        const int d = heads * D;
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, threads);
        ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
        ggml_tensor* q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, n, B);
        ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, heads, T, B);
        ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, heads, T, B);
        ggml_tensor* out = core_cpu_relpos::batched_attention(ctx, q, k, v);
        REQUIRE(ggml_are_same_shape(out, q));
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        REQUIRE(buffer != nullptr);
        for (ggml_tensor* t : {q, k, v})
            for (int64_t i = 0; i < ggml_nelements(t); i++)
                ((float*)t->data)[i] = normal(rng);
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        const auto at = [](ggml_tensor* t, int64_t i) { return (double)((float*)t->data)[i]; };
        double worst = 0;
        std::vector<double> score((size_t)T);
        for (int b = 0; b < B; b++)
            for (int h = 0; h < heads; h++)
                for (int i = 0; i < n; i++) {
                    double sum = 0;
                    for (int j = 0; j < T; j++) {
                        double s = 0;
                        for (int e = 0; e < D; e++)
                            s += at(q, (b * n + i) * d + h * D + e) * at(k, (b * T + j) * d + h * D + e);
                        sum += score[(size_t)j] = std::exp(s / std::sqrt((double)D));
                    }
                    for (int e = 0; e < D; e++) {
                        double want = 0;
                        for (int j = 0; j < T; j++)
                            want += score[(size_t)j] / sum * at(v, (b * T + j) * d + h * D + e);
                        worst = std::max(worst, std::fabs(want - at(out, (b * n + i) * d + h * D + e)));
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

TEST_CASE("input convolutions of a streaming FastConformer (two zeros before, one after)", "[unit][core]") {
    if (!core_cpu_subsampling::available())
        SKIP("no SIMD tiles for this CPU");
    constexpr int C = 32;
    std::mt19937 rng(6);
    std::normal_distribution<float> normal;
    for (const auto [bins, frames, threads] :
         {std::array{128, 1, 2}, {128, 2, 1}, {128, 16, 4}, {128, 17, 3}, {128, 333, 4}, {17, 112, 2}}) {
        CAPTURE(bins, frames, threads);
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, threads);
        ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true});
        ggml_tensor* mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bins, frames);
        ggml_tensor* w[10];
        for (int i = 0; i < 10; i += 2) {
            const bool pointwise = i == 4 || i == 8;
            w[i] = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, pointwise ? 1 : 3, pointwise ? 1 : 3, pointwise ? C : 1, C);
            w[i + 1] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
        }
        const auto bias = [&](int i) { return ggml_reshape_4d(ctx, w[i], 1, 1, C, 1); };
        const auto pad = [&](ggml_tensor* x) { return ggml_pad_ext(ctx, x, 2, 1, 2, 1, 0, 0, 0, 0); };
        ggml_tensor* x = ggml_conv_2d(ctx, w[0], pad(mel), 2, 2, 0, 0, 1, 1);
        x = ggml_relu(ctx, ggml_add(ctx, x, bias(1)));
        for (const int i : {2, 6}) {
            x = ggml_add(ctx, ggml_conv_2d_dw(ctx, w[i], pad(x), 2, 2, 0, 0, 1, 1), bias(i + 1));
            x = ggml_relu(ctx, ggml_add(ctx, ggml_conv_2d(ctx, w[i + 2], x, 1, 1, 0, 0, 1, 1), bias(i + 3)));
        }
        const int64_t out_bins = x->ne[0], T = x->ne[1];
        ggml_tensor* graph = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3)), out_bins * C, T);
        ggml_tensor* ops = core_cpu_subsampling::subsample(ctx, mel, w, /*causal=*/true);
        REQUIRE(ggml_are_same_shape(graph, ops));
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, graph);
        ggml_build_forward_expand(gf, ops);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        REQUIRE(buffer != nullptr);
        const auto fill = [&](ggml_tensor* t, float scale) {
            std::vector<float> values((size_t)ggml_nelements(t));
            for (float& f : values)
                f = normal(rng) * scale;
            if (t->type == GGML_TYPE_F16)
                ggml_fp32_to_fp16_row(values.data(), (ggml_fp16_t*)t->data, (int64_t)values.size());
            else
                ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
        };
        fill(mel, 1.0f);
        for (ggml_tensor* t : w)
            fill(t, 0.2f);
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        double worst = 0.0, largest = 0.0;
        for (int64_t i = 0; i < ggml_nelements(graph); i++) {
            const float want = ((const float*)graph->data)[i];
            worst = std::max(worst, (double)std::fabs(want - ((const float*)ops->data)[i]));
            largest = std::max(largest, (double)std::fabs(want));
        }
        CHECK(largest > 0.1);
        CHECK(worst < 1e-5 * largest);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}

TEST_CASE("attention with clipped distances", "[unit][core][cpu_relpos_attention]") {
    if (!core_cpu_relpos::available())
        SKIP("no SIMD tiles for this CPU");
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    for (const auto [T, heads, D, left, right, threads, with_values] :
         {std::array{1, 2, 16, 3, 2, 1, 0},
          {5, 2, 16, 64, 8, 2, 0}, // all distances inside the table
          {97, 3, 20, 6, 2, 4, 0},
          {130, 4, 24, 64, 8, 3, 0},
          {50, 2, 8, 0, 0, 5, 0},
          {1, 2, 16, 11, 11, 1, 1},
          {7, 2, 96, 11, 11, 3, 1},
          {130, 2, 96, 11, 11, 4, 1},
          {83, 3, 20, 5, 2, 2, 1}}) {
        CAPTURE(T, heads, D, left, right, threads, with_values);
        const int d = heads * D;
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, threads);
        ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
        ggml_tensor* q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, T);
        ggml_tensor* k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, heads, T);
        ggml_tensor* v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, heads, T);
        ggml_tensor* table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, left + 1 + right);
        ggml_tensor* value_table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, left + 1 + right);
        ggml_tensor* out =
            core_cpu_relpos::clipped_attention(ctx, q, k, v, table, left, with_values ? value_table : nullptr);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        REQUIRE(buffer != nullptr);
        for (ggml_tensor* t : {q, k, v, table, value_table})
            for (int64_t i = 0; i < ggml_nelements(t); i++)
                ((float*)t->data)[i] = normal(rng);
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        const auto at = [&](ggml_tensor* t, int64_t i) { return (double)((float*)t->data)[i]; };
        double worst = 0;
        std::vector<double> score((size_t)T);
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < T; i++) {
                double sum = 0;
                for (int j = 0; j < T; j++) {
                    const int c = std::max(-left, std::min(right, j - i)) + left;
                    double s = 0;
                    for (int e = 0; e < D; e++)
                        s += at(q, i * d + h * D + e) * (at(k, j * d + h * D + e) + at(table, c * D + e));
                    sum += score[(size_t)j] = std::exp(s / std::sqrt((double)D));
                }
                for (int e = 0; e < D; e++) {
                    double want = 0;
                    for (int j = 0; j < T; j++) {
                        const int c = std::max(-left, std::min(right, j - i)) + left;
                        want += score[(size_t)j] / sum *
                                (at(v, j * d + h * D + e) + (with_values ? at(value_table, c * D + e) : 0.0));
                    }
                    worst = std::max(worst, std::fabs(want - at(out, i * d + h * D + e)));
                }
            }
        CHECK(worst < 2e-5);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}

TEST_CASE("depthwise convolution over frames", "[unit][core][cpu_depthwise_conv1d]") {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    for (const auto [C, T, K, left, right, threads, half, dilation] :
         {std::array{1, 1, 1, 0, 0, 1, 0, 1},
          {64, 40, 9, 4, 4, 2, 1, 1},
          {100, 131, 31, 30, 0, 3, 1, 1},
          {256, 70, 9, 8, 8, 4, 0, 1},
          {130, 12, 33, 16, 16, 5, 0, 1}, // longer than the input
          {65, 200, 5, 0, 0, 4, 1, 1},
          {128, 300, 7, 27, 27, 4, 1, 9},
          {70, 20, 7, 18, 0, 3, 0, 3}}) {
        CAPTURE(C, T, K, left, right, threads, half, dilation);
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, threads);
        ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
        ggml_tensor* w = ggml_new_tensor_3d(ctx, half ? GGML_TYPE_F16 : GGML_TYPE_F32, K, 1, C);
        ggml_tensor* out = core_cpu_depthwise::conv1d(ctx, x, w, left, right, dilation);
        REQUIRE(out->ne[1] == T + left + right - (K - 1) * dilation);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        REQUIRE(buffer != nullptr);
        for (int64_t i = 0; i < ggml_nelements(x); i++)
            ((float*)x->data)[i] = normal(rng);
        std::vector<float> weights((size_t)K * C);
        for (size_t i = 0; i < weights.size(); i++) {
            weights[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(normal(rng)));
            if (half)
                ((ggml_fp16_t*)w->data)[i] = ggml_fp32_to_fp16(weights[i]);
            else
                ((float*)w->data)[i] = weights[i];
        }
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        double worst = 0;
        for (int t = 0; t < (int)out->ne[1]; t++)
            for (int c = 0; c < C; c++) {
                double want = 0;
                for (int k = 0; k < K; k++) {
                    const int at = t - left + k * dilation;
                    if (at >= 0 && at < T)
                        want += (double)weights[(size_t)c * K + k] * ((float*)x->data)[at * C + c];
                }
                worst = std::max(worst, std::fabs(want - ((float*)out->data)[t * C + c]));
            }
        CHECK(worst < 1e-5);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}
