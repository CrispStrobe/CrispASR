// core_cpu_conv1d::PackedConvs (the tiled convolution as a graph operation) against ggml's own path on (C, T) tensors.

#include "core/cpu_conv1d_op.h"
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
    // C_out 48 fills whole tiles, 40 and 20 use narrower vectors, 1 and 29 fall back; T shorter than the kernel's reach
    for (const shape s : {shape{7, 80, 48, 50, 1, true}, shape{11, 16, 40, 200, 5, true},
                          shape{3, 32, 20, 33, 3, false}, shape{1, 24, 16, 17, 1, true}, shape{11, 8, 16, 9, 5, true},
                          shape{7, 16, 1, 64, 1, false}, shape{3, 12, 29, 21, 1, true}})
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
                const bool simd = core_cpu_conv1d::best_isa() != core_cpu_conv1d::Isa::scalar && s.C_out % 4 == 0;
                if (!packed || s.C_out % 4 != 0)
                    CHECK(y->op != GGML_OP_CUSTOM);
                else if (simd && s.C_out % 8 == 0)
                    CHECK(y->op == GGML_OP_CUSTOM);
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
    for (const auto [K, C_in, C_out, T, stride] : {std::array{10, 1, 64, 4000, 5},
                                                   {3, 64, 32, 799, 2},
                                                   {2, 16, 48, 2, 2},
                                                   {4, 24, 16, 90, 3},
                                                   {1, 8, 16, 41, 1}})
        for (const int threads : {1, 4}) {
            CAPTURE(K, C_in, C_out, T, stride, threads);
            ggml_backend_t cpu = core_cpu_backend::init(threads);
            ggml_context* g = ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true});
            ggml_tensor* w = ggml_new_tensor_3d(g, GGML_TYPE_F32, K, C_in, C_out);
            ggml_tensor* b = ggml_new_tensor_1d(g, GGML_TYPE_F32, C_out);
            ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, C_in, T);
            ggml_backend_buffer_t inputs = ggml_backend_alloc_ctx_tensors(g, cpu);
            fill(w), fill(b), fill(x);
            core_cpu_conv1d::PackedConvs fresh; // keyed by addresses, which the next round reuses
            fresh.on_cpu = true;
            ggml_tensor* y = fresh.conv1d_strided(g, x, w, b, stride);
            REQUIRE(y);
            ggml_tensor* z = ggml_conv_1d(g, w, ggml_cont(g, ggml_transpose(g, x)), stride, 0, 1);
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

TEST_CASE("packed causal conv ops: values of ggml's convolutions, past frames only", "[unit][core][cpu_conv1d_op]") {
    core_cpu_conv1d::PackedConvs probe;
    probe.on_cpu = true;
    if (!probe.usable())
        SKIP("no SIMD tiles for this CPU");
    std::mt19937 rng(6);
    std::normal_distribution<float> d;
    const auto fill = [&](ggml_tensor* t) {
        std::vector<float> v((size_t)ggml_nelements(t));
        for (float& f : v)
            f = d(rng);
        std::vector<ggml_fp16_t> h(v.size());
        ggml_fp32_to_fp16_row(v.data(), h.data(), (int64_t)v.size());
        ggml_backend_tensor_set(t, t->type == GGML_TYPE_F16 ? (void*)h.data() : v.data(), 0, ggml_nbytes(t));
    };
    // step > 0: a transposed convolution with this stride, else an ordinary one with the dilation -step
    for (const auto [K, C_in, C_out, T, step] : {std::array{7, 24, 48, 40, -1},
                                                 {7, 16, 32, 30, -9},
                                                 {7, 16, 16, 5, -3},
                                                 {1, 20, 32, 9, -1},
                                                 {7, 37, 1, 40, -2},
                                                 {16, 24, 16, 11, 8},
                                                 {6, 8, 16, 7, 3},
                                                 {2, 16, 32, 1, 2},
                                                 {4, 160, 256, 21, 4}})
        for (const int threads : {1, 4}) {
            CAPTURE(K, C_in, C_out, T, step, threads);
            const bool up = step > 0;
            const int out = up ? T * step : T;
            ggml_backend_t cpu = core_cpu_backend::init(threads);
            ggml_context* g = ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true});
            ggml_tensor* w = up ? ggml_new_tensor_3d(g, GGML_TYPE_F16, K, C_out, C_in)
                                : ggml_new_tensor_3d(g, GGML_TYPE_F16, K, C_in, C_out);
            ggml_tensor* b = ggml_new_tensor_1d(g, GGML_TYPE_F32, C_out);
            ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, C_in, T);
            ggml_backend_buffer_t inputs = ggml_backend_alloc_ctx_tensors(g, cpu);
            fill(w), fill(b), fill(x);
            core_cpu_conv1d::PackedConvs convs;
            CHECK(convs.conv1d_causal(g, x, w, b) == nullptr); // not told that the graph runs on a CPU
            convs.on_cpu = true;
            ggml_tensor* y =
                up ? convs.conv_transpose1d_causal(g, x, w, b, step) : convs.conv1d_causal(g, x, w, b, -step);
            REQUIRE(y);
            ggml_tensor* z = ggml_cont(g, ggml_transpose(g, x));
            z = up ? ggml_conv_transpose_1d(g, w, z, step, 0, 1) : ggml_conv_1d(g, w, z, 1, (K - 1) * -step, -step);
            z = ggml_view_2d(g, z, out, C_out, z->nb[1], 0);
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
            CHECK(convs.conv_transpose1d_causal(g, x, w, b, K + 1) == nullptr); // K is no multiple of the stride
            ggml_backend_buffer_free(results);
            ggml_backend_buffer_free(inputs);
            ggml_free(g);
            ggml_backend_free(cpu);
        }
}
