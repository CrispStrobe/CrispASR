// core/cpu_fast_conv1d.h against the plain sum in double precision.

#include "core/cpu_conv1d_op.h"
#include "core/cpu_fast_conv1d.h"
#include "core/ggml_cpu_backend.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace core_cpu_conv1d;

namespace {
struct problem {
    int K, C_in, C_out, T, dilation, left;
    std::vector<float> x, w, b;
    std::vector<ggml_fp16_t> half;
    ggml_tensor weights{};

    problem(int K_, int C_in_, int C_out_, int T_, int dilation_, int left_, ggml_type type)
        : K(K_), C_in(C_in_), C_out(C_out_), T(T_), dilation(dilation_), left(left_), x((size_t)(C_in * T)),
          w((size_t)(K * C_in * C_out)), b((size_t)C_out) {
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> values(-1.0f, 1.0f);
        for (std::vector<float>* v : {&x, &w, &b})
            for (float& f : *v)
                f = values(rng);
        weights.type = type;
        weights.data = w.data();
        if (type == GGML_TYPE_F16) {
            half.resize(w.size());
            ggml_fp32_to_fp16_row(w.data(), half.data(), (int64_t)w.size());
            ggml_fp16_to_fp32_row(half.data(), w.data(), (int64_t)w.size());
            weights.data = half.data();
        }
        const int64_t ne[4] = {K, C_in, C_out, 1};
        std::copy(ne, ne + 4, weights.ne);
    }

    double exact(int t, int o) const {
        double sum = b[(size_t)o];
        for (int k = 0; k < K; k++) {
            const int u = t + k * dilation - left;
            for (int i = 0; u >= 0 && u < T && i < C_in; i++)
                sum += (double)w[(size_t)((o * C_in + i) * K + k)] * x[(size_t)(u * C_in + i)];
        }
        return sum;
    }
};
} // namespace

TEST_CASE("fast Conv1d: every kernel, dilation, padding and width", "[unit][core][cpu_conv1d]") {
    for (int K = 3; K <= 12; K++)
        for (const int dilation : {1, 3, 5}) {
            const int reach = (K - 1) * dilation;
            for (const int left : {0, reach / 2, reach}) // the last: causal
                for (const int C_out : {20, 48, 64}) {
                    // 97 frames: not a multiple of any block; 1300: more than one piece of the input
                    const int T = K % 4 == 3 && C_out == 20 ? 1300 : 97;
                    const problem p(K, 33, C_out, T, dilation, left, K % 2 ? GGML_TYPE_F16 : GGML_TYPE_F32);
                    std::vector<float> y((size_t)(T * C_out) + 1, 7.0f);
                    conv1d_fast(p.x.data(), T, &p.weights, p.b.data(), left, dilation, y.data(), 0, 1);
                    double worst = 0.0;
                    for (int t = 0; t < T; t += T > 200 && t > 20 && t < T - 40 ? 7 : 1)
                        for (int o = 0; o < C_out; o++)
                            worst = std::max(worst, std::fabs(y[(size_t)(t * C_out + o)] - p.exact(t, o)));
                    INFO("K " << K << " dilation " << dilation << " left " << left << " C_out " << C_out);
                    // The sums are of size sqrt(K * 33 / 9), 3.3 to 6.6. Over 60 seeds the worst was off by 3.7e-4 with
                    // each of AVX-512, AVX2 and WebAssembly.
                    CHECK(worst < 1.5e-3);
                    CHECK(y.back() == 7.0f); // nothing behind the end
                }
        }
}

TEST_CASE("fast Conv1d: the same bits with any number of threads", "[unit][core][cpu_conv1d]") {
    for (const int K : {3, 7, 11}) {
        const problem p(K, 64, 64, 700, 3, (K - 1) * 3 / 2, GGML_TYPE_F16);
        std::vector<float> one(700 * 64), more(700 * 64);
        conv1d_fast(p.x.data(), p.T, &p.weights, nullptr, p.left, 3, one.data(), 0, 1);
        for (int i = 0; i < 5; i++)
            conv1d_fast(p.x.data(), p.T, &p.weights, nullptr, p.left, 3, more.data(), i, 5);
        CHECK(std::memcmp(one.data(), more.data(), one.size() * sizeof(float)) == 0);
    }
}

TEST_CASE("fast Conv1d: the same bits with kept weights", "[unit][core][cpu_conv1d]") {
    for (const int K : {3, 4, 6, 7, 8, 11, 12})
        for (const int C_out :
             {16, 20, 48, 64, 100}) // the last group of channels is full, part of one or part of a vector
            for (const int dilation : {1, 3}) {
                INFO("K " << K << " C_out " << C_out << " dilation " << dilation);
                const problem p(K, 33, C_out, 300, dilation, (K - 1) * dilation / 2,
                                K % 2 ? GGML_TYPE_F16 : GGML_TYPE_F32);
                std::vector<float> each((size_t)(300 * C_out)), kept(each.size() + 1, 7.0f);
                conv1d_fast(p.x.data(), p.T, &p.weights, p.b.data(), p.left, dilation, each.data(), 0, 1);
                for (const int threads : {1, 3}) {
                    const FastWeights weights(&p.weights, dilation, threads);
                    for (int i = 0; i < 3; i++)
                        conv1d_fast(p.x.data(), p.T, &p.weights, p.b.data(), p.left, dilation, kept.data(), i, 3,
                                    &weights);
                    CHECK(std::memcmp(each.data(), kept.data(), each.size() * sizeof(float)) == 0);
                    CHECK(kept.back() == 7.0f);
                }
            }
}

TEST_CASE("PackedConvs: fast only if asked for", "[unit][core][cpu_conv1d]") {
    if (conv_isa() == Isa::scalar)
        SKIP("no tiles on this CPU");
    problem p(11, 256, 64, 4000, 1, 5, GGML_TYPE_F16);
    ggml_backend_t cpu = core_cpu_backend::init(2);
    ggml_context* g = ggml_init({(size_t)1 << 20, nullptr, true});
    ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, p.C_in, p.T);
    ggml_tensor* w = ggml_new_tensor_3d(g, GGML_TYPE_F16, p.K, p.C_in, p.C_out);
    ggml_tensor* b = ggml_new_tensor_1d(g, GGML_TYPE_F32, p.C_out);
    ggml_tensor* b_half = ggml_new_tensor_1d(g, GGML_TYPE_F16, p.C_out);
    ggml_backend_buffer_t weights = ggml_backend_alloc_ctx_tensors(g, cpu);
    ggml_backend_tensor_set(x, p.x.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(w, p.half.data(), 0, ggml_nbytes(w));
    std::vector<ggml_fp16_t> half_bias(p.b.size()); // the bias of some files is F16
    ggml_fp32_to_fp16_row(p.b.data(), half_bias.data(), p.C_out);
    ggml_fp16_to_fp32_row(half_bias.data(), p.b.data(), p.C_out);
    ggml_backend_tensor_set(b, p.b.data(), 0, ggml_nbytes(b));
    ggml_backend_tensor_set(b_half, half_bias.data(), 0, ggml_nbytes(b_half));

    PackedConvs convs;
    convs.on_cpu = true;
    ggml_tensor* plain = convs.conv1d(g, x, w, b, 5);
    convs.fast = true;
    ggml_tensor* fast = convs.conv1d(g, x, w, b, 5);
    ggml_tensor* fast_half = convs.conv1d(g, x, w, b_half, 5);
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, plain);
    ggml_build_forward_expand(gf, fast);
    ggml_build_forward_expand(gf, fast_half);
    ggml_backend_buffer_t results = ggml_backend_alloc_ctx_tensors(g, cpu);
    REQUIRE(ggml_are_same_shape(plain, fast));
    REQUIRE(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> direct((size_t)ggml_nelements(fast));
    conv1d_fast(p.x.data(), p.T, &p.weights, p.b.data(), 5, 1, direct.data(), 0, 1);
    CHECK(std::memcmp(direct.data(), fast->data, ggml_nbytes(fast)) == 0);
    CHECK(std::memcmp(direct.data(), fast_half->data, ggml_nbytes(fast)) == 0);
    float worst = 0.0f;
    for (size_t i = 0; i < direct.size(); i++)
        worst = std::max(worst, std::fabs(direct[i] - ((const float*)plain->data)[i]));
    CHECK(worst > 0.0f);  // another computation
    CHECK(worst < 1e-2f); // sums of size 18; measured 2.8e-3
    ggml_backend_buffer_free(results);
    ggml_backend_buffer_free(weights);
    ggml_free(g);
    ggml_backend_free(cpu);
}
