// core/cpu_lstm.h against PyTorch's definition of nn.LSTM in double precision.

#include "core/cpu_lstm.h"
#include "core/ggml_cpu_backend.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

static std::vector<double> reference(const std::vector<float>& x, const std::vector<float>& w_ih,
                                     const std::vector<float>& w_hh, const std::vector<float>& b_ih,
                                     const std::vector<float>& b_hh, int in, int H, int T, bool reverse) {
    auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    std::vector<double> h((size_t)H, 0.0), c = h, out((size_t)H * T), gates((size_t)4 * H);
    for (int i = 0; i < T; i++) {
        const int t = reverse ? T - 1 - i : i;
        for (int o = 0; o < 4 * H; o++) {
            gates[o] = (double)b_ih[o] + b_hh[o];
            for (int k = 0; k < in; k++)
                gates[o] += (double)w_ih[o * in + k] * x[t * in + k];
            for (int k = 0; k < H; k++)
                gates[o] += (double)w_hh[o * H + k] * h[k];
        }
        for (int u = 0; u < H; u++) {
            c[u] = sigmoid(gates[H + u]) * c[u] + sigmoid(gates[u]) * std::tanh(gates[2 * H + u]);
            h[u] = sigmoid(gates[3 * H + u]) * std::tanh(c[u]);
            out[t * H + u] = h[u];
        }
    }
    return out;
}

TEST_CASE("the gates' functions", "[unit][lstm]") {
    double worst = 0;
    for (int i = -200000; i <= 200000; i++) {
        const float x = (float)i * 0.0005f;
        worst = std::max(worst, std::fabs(core_cpu_lstm::detail::tanh(x) - std::tanh((double)x)));
        worst = std::max(worst, std::fabs(core_cpu_lstm::detail::sigmoid(x) - 1.0 / (1.0 + std::exp(-(double)x))));
    }
    CHECK(worst < 2.5e-7);
}

TEST_CASE("an LSTM layer follows its definition", "[unit][lstm]") {
    if (core_packed_linear::best_isa() == core_packed_linear::Isa::scalar)
        SKIP("no SIMD kernels here");
    std::mt19937 rng(3);
    std::normal_distribution<float> normal(0.0f, 0.3f);
    const int in = 7;
    for (int H : {1, 5, 16, 37, 130})
        for (int T : {1, 2, 50})
            for (bool reverse : {false, true})
                for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16})
                    for (int threads : {1, 4}) {
                        CAPTURE(H, T, reverse, threads, ggml_type_name(type));
                        ggml_context_ptr ctx(
                            ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true}));
                        ggml_context* g = ctx.get();
                        ggml_tensor* t[] = {
                            ggml_new_tensor_2d(g, GGML_TYPE_F32, in, T), ggml_new_tensor_2d(g, type, in, 4 * H),
                            ggml_new_tensor_2d(g, type, H, 4 * H), ggml_new_tensor_1d(g, GGML_TYPE_F32, 4 * H),
                            ggml_new_tensor_1d(g, GGML_TYPE_F32, 4 * H)};
                        ggml_backend_ptr backend(core_cpu_backend::init(threads));
                        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(g, backend.get()));
                        std::vector<float> v[5];
                        for (int i = 0; i < 5; i++) {
                            v[i].resize((size_t)ggml_nelements(t[i]));
                            const float scale = i == 2 ? 3.0f / std::sqrt((float)H) : 1.0f; // else it amplifies errors
                            std::generate(v[i].begin(), v[i].end(), [&] { return scale * normal(rng); });
                            if (t[i]->type == GGML_TYPE_F16) {
                                std::vector<ggml_fp16_t> half(v[i].size());
                                ggml_fp32_to_fp16_row(v[i].data(), half.data(), (int64_t)half.size());
                                ggml_fp16_to_fp32_row(half.data(), v[i].data(), (int64_t)half.size());
                                ggml_backend_tensor_set(t[i], half.data(), 0, ggml_nbytes(t[i]));
                            } else {
                                ggml_backend_tensor_set(t[i], v[i].data(), 0, ggml_nbytes(t[i]));
                            }
                        }
                        core_cpu_lstm::PackedLstms lstms;
                        REQUIRE(lstms.forward(g, t[0], t[1], t[2], t[3], t[4]) == nullptr); // not on the CPU
                        lstms.on_cpu = true;
                        ggml_tensor* y = lstms.forward(g, t[0], t[1], t[2], t[3], t[4], reverse);
                        REQUIRE(y);
                        ggml_set_output(y);
                        ggml_cgraph* gf = ggml_new_graph(g);
                        ggml_build_forward_expand(gf, y);
                        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
                        REQUIRE(ggml_gallocr_alloc_graph(alloc.get(), gf));
                        const auto expected = reference(v[0], v[1], v[2], v[3], v[4], in, H, T, reverse);
                        std::vector<float> actual(expected.size());
                        for (int run = 0; run < 2; run++) { // the state starts at zero every time
                            REQUIRE(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);
                            ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
                            double worst = 0;
                            for (size_t i = 0; i < actual.size(); i++)
                                worst = std::max(worst, std::fabs(actual[i] - expected[i]));
                            CHECK(worst < 2e-6);
                        }
                    }
}
