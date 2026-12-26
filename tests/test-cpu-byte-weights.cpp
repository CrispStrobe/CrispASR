// core/cpu_byte_weights.h: the kernels against the plain loop, the rounding against its bound, the rewritten graph.

#include <catch2/catch_test_macros.hpp>

#include "core/cpu_byte_weights.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace bw = core_cpu_byte_weights;

namespace {

std::vector<float> noise(size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (float& x : v)
        x = d(rng);
    return v;
}

std::vector<bw::Isa> isas() {
    std::vector<bw::Isa> all{bw::Isa::none};
#if CRISPASR_CPU_BYTE_WEIGHTS_X86
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        all.push_back(bw::Isa::avx2);
    if (__builtin_cpu_supports("avx512f"))
        all.push_back(bw::Isa::avx512);
#endif
    return all;
}

} // namespace

TEST_CASE("byte weights: every kernel is within the rounding of the weights", "[unit][cpu]") {
    ggml_context* ctx = ggml_init({64u << 20, nullptr, false});
    for (const int inputs : {32, 96, 512})
        for (const int outputs : {1, 16, 37})
            for (const int cols : {1, 2, 3, 4, 7, 35}) {
                ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, inputs, outputs);
                const std::vector<float> values = noise((size_t)inputs * outputs, inputs + outputs);
                std::copy(values.begin(), values.end(), (float*)w->data);
                std::fill_n((float*)w->data, 32, 0.0f); // a group without a scale
                const std::vector<float> x = noise((size_t)inputs * cols, cols);
                for (const bw::Isa isa : isas()) {
                    bw::Matrix m;
                    m.pack(w, 2, isa);
                    std::vector<float> y((size_t)outputs * cols, NAN);
                    m.run(x.data(), y.data(), cols, 0, m.panels());
                    bool good = true;
                    for (int c = 0; c < cols; c++)
                        for (int o = 0; o < outputs; o++) {
                            double exact = 0, bound = 1e-4;
                            for (int b = 0; b < inputs; b += bw::kCols) {
                                double largest = 0, sum = 0;
                                for (int k = b; k < b + bw::kCols; k++) {
                                    const double v = ((const float*)w->data)[o * inputs + k];
                                    largest = std::max(largest, std::fabs(v));
                                    sum += std::fabs(x[(size_t)c * inputs + k]);
                                    exact += v * x[(size_t)c * inputs + k];
                                }
                                bound += sum * largest / 127 * 0.5001; // each value is off by half a step at most
                            }
                            good = good && std::fabs(y[(size_t)c * outputs + o] - exact) <= bound;
                        }
                    INFO("isa " << (int)isa << " inputs " << inputs << " outputs " << outputs << " cols " << cols);
                    CHECK(good);
                }
            }
    ggml_free(ctx);
}

TEST_CASE("byte weights: both ways to pack give the same block", "[unit][cpu]") {
    if (bw::best_isa() == bw::Isa::none)
        SKIP("no kernel for this CPU");
    std::vector<float> x = noise(40 * bw::kRows, 9);
    std::fill_n(x.begin() + 80, 40, 0.0f);
    bw::Block a, b;
    bw::detail::pack_plain(x.data(), 40, a);
    bw::detail::pack_simd(x.data(), 40, b);
    CHECK(std::equal(a.q, a.q + sizeof(a.q), b.q));
    CHECK(std::equal(a.scale, a.scale + bw::kRows, b.scale));
}

TEST_CASE("byte weights: a graph is rewritten where a matrix was added", "[unit][cpu]") {
    if (!bw::Weights::enabled())
        SKIP("no kernel for this CPU");
    ggml_context* ctx = ggml_init({16u << 20, nullptr, false});
    ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 48);
    ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 48, 64);
    ggml_tensor* odd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 48, 8);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 5);
    const std::vector<float> va = noise(64 * 48, 1), vb = noise(48 * 64, 2), vx = noise(64 * 5, 3);
    ggml_fp32_to_fp16_row(va.data(), (ggml_fp16_t*)a->data, 64 * 48);
    std::copy(vb.begin(), vb.end(), (float*)b->data);
    std::copy(vx.begin(), vx.end(), (float*)x->data);

    bw::Weights weights;
    weights.add(a, 2);
    weights.add(a, 2);
    weights.add(odd, 2); // 48 is no multiple of 32
    weights.add(nullptr, 2);
    CHECK(weights.size() == 1);

    std::vector<std::vector<float>> results;
    for (const bool rewrite : {false, true}) {
        ggml_tensor* h = ggml_mul_mat(ctx, a, x);
        ggml_set_name(h, "h");
        ggml_tensor* y = ggml_mul_mat(ctx, b, h);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        if (rewrite)
            weights.apply(gf);
        CHECK((h->op == GGML_OP_CUSTOM) == rewrite);
        CHECK(y->op == GGML_OP_MUL_MAT);
        CHECK(std::string(h->name) == "h");
        REQUIRE(ggml_graph_compute_with_ctx(ctx, gf, 3) == GGML_STATUS_SUCCESS);
        results.emplace_back((const float*)y->data, (const float*)y->data + ggml_nelements(y));
    }
    ggml_tensor* wide = ggml_mul_mat(ctx, a, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, bw::Weights::kMostVectors + 1));
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, wide);
    weights.apply(gf);
    CHECK(wide->op == GGML_OP_MUL_MAT);

    double error = 0, power = 0;
    for (size_t i = 0; i < results[0].size(); i++) {
        error += std::pow(results[1][i] - results[0][i], 2);
        power += std::pow(results[0][i], 2);
    }
    CHECK(error > 0);
    CHECK(error < 1e-4 * power);
    ggml_free(ctx);
}
