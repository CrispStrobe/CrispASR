// core_cpu_conv1d::PackedConvs (the tiled convolution as a graph operation) against ggml's own path on (C, T) tensors.

#include "core/cpu_conv1d_op.h"
#include "core/dac_decoder.h"
#include "core/ggml_cpu_backend.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct shape {
    int K, C_in, C_out, T, dilation;
    bool bias;
};

} // namespace

TEST_CASE("packed conv op: values of ggml_conv_1d, any threads, padding at both ends", "[unit][core][cpu_conv1d_op]") {
    // C_out 48 fills whole tiles, 40 and 20 use narrower vectors, 29 uses part of one, 1 is a
    // dot product unless dilated; T shorter than the kernel's reach
    for (const shape s : {shape{7, 80, 48, 50, 1, true}, shape{11, 16, 40, 200, 5, true},
                          shape{3, 32, 20, 33, 3, false}, shape{1, 24, 16, 17, 1, true}, shape{11, 8, 16, 9, 5, true},
                          shape{7, 16, 1, 64, 1, false}, shape{3, 12, 29, 21, 1, true}, shape{7, 48, 1, 1500, 1, true},
                          shape{5, 8, 3, 3, 9, true}, shape{7, 13, 1, 5, 1, true}, shape{7, 13, 1, 50, 3, true}})
        for (const int threads : {1, 3}) {
            INFO("K " << s.K << " C " << s.C_in << "->" << s.C_out << " T " << s.T << " d " << s.dilation << " threads "
                      << threads);
            ggml_backend_t cpu = core_cpu_backend::init(threads);
            ggml_context* wg = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
            ggml_tensor* w = ggml_new_tensor_3d(wg, GGML_TYPE_F16, s.K, s.C_in, s.C_out);
            ggml_tensor* b = s.bias ? ggml_new_tensor_1d(wg, GGML_TYPE_F32, s.C_out) : nullptr;
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wg, cpu);
            std::mt19937 rng(3);
            std::normal_distribution<float> d;
            std::vector<ggml_fp16_t> wv((size_t)ggml_nelements(w));
            for (auto& v : wv)
                v = ggml_fp32_to_fp16(d(rng));
            ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));
            std::vector<float> bv((size_t)s.C_out), xv((size_t)s.C_in * s.T);
            for (float& v : bv)
                v = d(rng);
            for (float& v : xv)
                v = d(rng);
            if (b)
                ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));

            std::vector<float> result[2];
            for (const bool packed : {false, true}) {
                core_cpu_conv1d::PackedConvs convs;
                convs.on_cpu = packed;
                ggml_context* g = ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true});
                ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, s.C_in, s.T);
                ggml_set_input(x);
                ggml_tensor* y = convs.conv1d(g, x, w, b, (s.K - 1) * s.dilation / 2, s.dilation);
                CHECK((y->op == GGML_OP_CUSTOM) == convs.usable()); // any number of output channels
                REQUIRE(y->ne[0] == s.C_out);
                REQUIRE(y->ne[1] == s.T);
                ggml_cgraph* gf = ggml_new_graph(g);
                ggml_build_forward_expand(gf, y);
                ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
                REQUIRE(ggml_gallocr_alloc_graph(alloc, gf));
                ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
                REQUIRE(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
                result[packed].resize((size_t)ggml_nelements(y));
                ggml_backend_tensor_get(y, result[packed].data(), 0, ggml_nbytes(y));
                ggml_gallocr_free(alloc);
                ggml_free(g);
            }
            float worst = 0;
            for (size_t i = 0; i < result[0].size(); i++)
                worst = std::max(worst, std::fabs(result[0][i] - result[1][i]));
            CHECK(worst < 1e-4f); // of sums around 10 to 30
            ggml_backend_buffer_free(wbuf);
            ggml_free(wg);
            ggml_backend_free(cpu);
        }
}

TEST_CASE("packed conv op with a stride: values of ggml_conv_1d", "[unit][core][cpu_conv1d_op]") {
    core_cpu_conv1d::PackedConvs convs;
    convs.on_cpu = true;
    if (!convs.usable())
        SKIP("no SIMD tiles for this CPU");
    std::mt19937 rng(4);
    std::normal_distribution<float> d;
    const auto fill = [&](ggml_tensor* t) {
        std::vector<float> v((size_t)ggml_nelements(t));
        for (float& f : v)
            f = d(rng);
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    };
    for (const auto [K, C_in, C_out, T, stride, pad] : {std::array{10, 1, 64, 4000, 5, 0},
                                                        {3, 64, 32, 799, 2, 0},
                                                        {2, 16, 48, 2, 2, 0},
                                                        {4, 24, 16, 90, 3, 0},
                                                        {1, 8, 16, 41, 1, 0},
                                                        {16, 8, 16, 163, 8, 4},
                                                        {10, 8, 16, 3, 5, 5}})
        for (const int threads : {1, 4}) {
            CAPTURE(K, C_in, C_out, T, stride, pad, threads);
            ggml_backend_t cpu = core_cpu_backend::init(threads);
            ggml_context* g = ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true});
            ggml_tensor* w = ggml_new_tensor_3d(g, GGML_TYPE_F32, K, C_in, C_out);
            ggml_tensor* b = ggml_new_tensor_1d(g, GGML_TYPE_F32, C_out);
            ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, C_in, T);
            ggml_backend_buffer_t inputs = ggml_backend_alloc_ctx_tensors(g, cpu);
            fill(w), fill(b), fill(x);
            core_cpu_conv1d::PackedConvs fresh; // keyed by addresses, which the next round reuses
            fresh.on_cpu = true;
            ggml_tensor* y = fresh.conv1d_strided(g, x, w, b, stride, pad);
            REQUIRE(y);
            ggml_tensor* z = ggml_conv_1d(g, w, ggml_cont(g, ggml_transpose(g, x)), stride, pad, 1);
            z = ggml_add(g, ggml_cont(g, ggml_transpose(g, z)), b);
            REQUIRE(ggml_are_same_shape(y, z));
            ggml_cgraph* gf = ggml_new_graph(g);
            ggml_build_forward_expand(gf, y);
            ggml_build_forward_expand(gf, z);
            ggml_backend_buffer_t results = ggml_backend_alloc_ctx_tensors(g, cpu);
            REQUIRE(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
            float worst = 0;
            for (int64_t i = 0; i < ggml_nelements(y); i++)
                worst = std::max(worst, std::fabs(((float*)y->data)[i] - ((float*)z->data)[i]));
            CHECK(worst < 1e-4f);
            CHECK(fresh.conv1d_strided(g, ggml_view_2d(g, x, C_in, 0, x->nb[1], 0), w, b, stride) == nullptr);
            ggml_backend_buffer_free(results);
            ggml_backend_buffer_free(inputs);
            ggml_free(g);
            ggml_backend_free(cpu);
        }
}

TEST_CASE("packed transposed conv op: values of ggml_conv_transpose_1d", "[unit][core][cpu_conv1d_op]") {
    if (core_cpu_conv1d::best_isa() == core_cpu_conv1d::Isa::scalar)
        SKIP("no SIMD tiles for this CPU");
    std::mt19937 rng(6);
    std::normal_distribution<float> d;
    // K a multiple of the stride or not, below it, one frame; crops as in DAC, causal and none
    for (const auto [K, C_in, C_out, T, stride, left, right] : {std::array{16, 24, 16, 37, 8, 4, 4},
                                                                {4, 48, 24, 200, 2, 1, 1},
                                                                {10, 8, 16, 21, 5, 3, 3},
                                                                {7, 8, 16, 5, 3, 0, 4},
                                                                {16, 12, 8, 1, 8, 0, 0},
                                                                {3, 8, 8, 19, 4, 1, 0}})
        for (const int threads : {1, 4}) {
            CAPTURE(K, C_in, C_out, T, stride, left, right, threads);
            ggml_backend_t cpu = core_cpu_backend::init(threads);
            ggml_context* g = ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true});
            ggml_tensor* w = ggml_new_tensor_3d(g, GGML_TYPE_F32, K, C_out, C_in);
            ggml_tensor* b = ggml_new_tensor_1d(g, GGML_TYPE_F32, C_out);
            ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, C_in, T);
            ggml_backend_buffer_t inputs = ggml_backend_alloc_ctx_tensors(g, cpu);
            for (ggml_tensor* t : {w, b, x})
                for (int64_t i = 0; i < ggml_nelements(t); i++)
                    ((float*)t->data)[i] = d(rng);
            core_cpu_conv1d::PackedConvs convs;
            convs.on_cpu = true;
            REQUIRE(convs.can_transpose(w, stride));
            ggml_tensor* y = convs.conv_transpose_1d(g, x, w, b, stride, left, right);
            CHECK(ggml_is_contiguous(y));
            REQUIRE(y->ne[0] == C_out);
            REQUIRE(y->ne[1] == (T - 1) * stride + K - left - right);
            y = ggml_cont(g, y);
            ggml_cgraph* gf = ggml_new_graph(g);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t results = ggml_backend_alloc_ctx_tensors(g, cpu);
            REQUIRE(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
            std::vector<double> want((size_t)((T - 1) * stride + K) * C_out, 0.0);
            for (int t = 0; t < T; t++)
                for (int k = 0; k < K; k++)
                    for (int o = 0; o < C_out; o++)
                        for (int i = 0; i < C_in; i++)
                            want[(size_t)(t * stride + k) * C_out + o] +=
                                (double)((float*)x->data)[t * C_in + i] * ((float*)w->data)[k + K * (o + C_out * i)];
            double worst = 0;
            for (int64_t t = 0; t < y->ne[1]; t++)
                for (int o = 0; o < C_out; o++)
                    worst = std::max(worst, std::fabs(want[(size_t)(t + left) * C_out + o] + ((float*)b->data)[o] -
                                                      ((float*)y->data)[t * C_out + o]));
            CHECK(worst < 2e-5);
            ggml_backend_buffer_free(results);
            ggml_backend_buffer_free(inputs);
            ggml_free(g);
            ggml_backend_free(cpu);
        }
}

TEST_CASE("DAC decoder: the operations of a CPU give the waveform of the ggml graph", "[unit][core][cpu_conv1d_op]") {
    ggml_backend_t cpu = core_cpu_backend::init(3);
    core_dac::fastconv_cache fc;
    fc.cpu.on_cpu = true;
    if (!fc.cpu.usable()) {
        ggml_backend_free(cpu);
        SKIP("no SIMD tiles for this CPU");
    }
    core_dac::DacWeights w;
    w.config.n_decoder_blocks = 2;
    const int strides[] = {5, 4}, widths[] = {64, 32, 16}, T = 12; // the odd stride loses a sample, as in PyTorch
    std::copy(strides, strides + 2, w.config.upsampling_ratios);
    ggml_context* g = ggml_init({ggml_tensor_overhead() * 512 + ggml_graph_overhead(), nullptr, true});
    std::vector<ggml_tensor*> weights;
    const auto make = [&](ggml_type type, int a, int b, int c) {
        weights.push_back(ggml_new_tensor_3d(g, type, a, b, c));
        return weights.back();
    };
    const auto conv = [&](ggml_tensor*& kernel, ggml_tensor*& bias, int K, int C_in, int C_out) {
        kernel = make(GGML_TYPE_F16, K, C_in, C_out);
        bias = make(GGML_TYPE_F32, C_out, 1, 1);
    };
    conv(w.in_conv_w, w.in_conv_b, 7, 24, widths[0]);
    std::vector<ggml_tensor*> alphas;
    const auto alpha = [&](int C) {
        alphas.push_back(make(GGML_TYPE_F16, 1, C, 1));
        return alphas.back();
    };
    for (int b = 0; b < 2; b++) {
        auto& block = w.blocks[b];
        const int C = widths[b + 1];
        block.snake_alpha = alpha(widths[b]);
        block.up_w = make(GGML_TYPE_F16, 2 * strides[b], C, widths[b]);
        block.up_b = make(GGML_TYPE_F32, C, 1, 1);
        for (auto& unit : block.res) {
            unit.alpha0 = alpha(C), unit.alpha1 = alpha(C);
            conv(unit.conv0_w, unit.conv0_b, 7, C, C);
            conv(unit.conv1_w, unit.conv1_b, 1, C, C);
        }
    }
    w.out_snake_alpha = alpha(widths[2]);
    conv(w.out_conv_w, w.out_conv_b, 7, widths[2], 1);
    ggml_tensor* x = make(GGML_TYPE_F32, 24, T, 1);
    ggml_backend_buffer_t inputs = ggml_backend_alloc_ctx_tensors(g, cpu);
    std::mt19937 rng(8);
    std::normal_distribution<float> d;
    for (ggml_tensor* t : weights) {
        const bool is_alpha = std::find(alphas.begin(), alphas.end(), t) != alphas.end();
        const float quiet = t == w.out_conv_w || t == w.out_conv_b ? 0.05f : 1.0f; // tanh() would hide differences
        const float scale = t == x ? 1.0f : quiet / std::sqrt((float)(t->ne[0] * t->ne[1]));
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            const float v = is_alpha ? 0.5f + std::fabs(d(rng)) : scale * d(rng);
            if (t->type == GGML_TYPE_F16)
                ((ggml_fp16_t*)t->data)[i] = ggml_fp32_to_fp16(v);
            else
                ((float*)t->data)[i] = v;
        }
    }
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_tensor* want = core_dac::build_decode_features_graph(g, w, x, gf);
    const int nodes = ggml_graph_n_nodes(gf);
    ggml_tensor* got = core_dac::build_decode_features_graph(g, w, x, gf, &fc);
    CHECK(ggml_graph_n_nodes(gf) - nodes < nodes / 2);
    ggml_backend_buffer_t results = ggml_backend_alloc_ctx_tensors(g, cpu);
    REQUIRE(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_nelements(want) == (T * 5 - 1) * 4);
    REQUIRE(ggml_are_same_shape(want, got));
    float worst = 0, loudest = 0;
    for (int64_t i = 0; i < ggml_nelements(want); i++) {
        worst = std::max(worst, std::fabs(((float*)want->data)[i] - ((float*)got->data)[i]));
        loudest = std::max(loudest, std::fabs(((float*)want->data)[i]));
    }
    CAPTURE(worst, loudest);
    CHECK(loudest > 0.1f);
    CHECK(loudest < 0.9f);
    CHECK(worst < 1.0f / 32768); // one step of 16 bits
    ggml_backend_buffer_free(results);
    ggml_backend_buffer_free(inputs);
    ggml_free(g);
    ggml_backend_free(cpu);
}

TEST_CASE("packed conv op, causal: the first frames of ggml_conv_1d with all zeros in front",
          "[unit][core][cpu_conv1d_op]") {
    core_cpu_conv1d::PackedConvs convs;
    convs.on_cpu = true;
    if (!convs.usable())
        SKIP("no SIMD tiles for this CPU");
    struct shape {
        int K, C_in, C_out, T, dilation;
    };
    for (const shape s : {shape{3, 32, 48, 300, 5}, shape{11, 24, 24, 77, 3}, shape{7, 24, 1, 500, 1},
                          shape{11, 16, 16, 9, 5}, shape{1, 8, 40, 6, 1}}) {
        CAPTURE(s.K, s.C_in, s.C_out, s.T, s.dilation);
        ggml_backend_t cpu = core_cpu_backend::init(3);
        ggml_context* g = ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true});
        ggml_tensor* w = ggml_new_tensor_3d(g, GGML_TYPE_F16, s.K, s.C_in, s.C_out);
        ggml_tensor* b = ggml_new_tensor_1d(g, GGML_TYPE_F32, s.C_out);
        ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, s.C_in, s.T);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(g, cpu); // before the convolution reads w
        std::mt19937 rng(9);
        std::normal_distribution<float> d;
        for (int64_t i = 0; i < ggml_nelements(w); i++)
            ((ggml_fp16_t*)w->data)[i] = ggml_fp32_to_fp16(d(rng));
        for (ggml_tensor* t : {b, x})
            for (int64_t i = 0; i < ggml_nelements(t); i++)
                ((float*)t->data)[i] = d(rng);
        ggml_tensor* y = convs.conv1d_causal(g, x, w, b, s.dilation);
        REQUIRE(y != nullptr);
        ggml_tensor* want =
            ggml_conv_1d(g, w, ggml_cont(g, ggml_transpose(g, x)), 1, (s.K - 1) * s.dilation, s.dilation); // (T', C)
        want = ggml_add(g, ggml_cont(g, ggml_transpose(g, want)), b);
        ggml_cgraph* gf = ggml_new_graph(g);
        ggml_build_forward_expand(gf, y);
        ggml_build_forward_expand(gf, want);
        ggml_backend_buffer_t rest = ggml_backend_alloc_ctx_tensors(g, cpu);
        REQUIRE(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        float worst = 0;
        for (int64_t i = 0; i < ggml_nelements(y); i++)
            worst = std::max(worst, std::fabs(((float*)y->data)[i] - ((float*)want->data)[i]));
        CHECK(worst < 1e-4f);
        convs.clear();
        ggml_backend_buffer_free(rest);
        ggml_backend_buffer_free(buffer);
        ggml_free(g);
        ggml_backend_free(cpu);
    }
}
