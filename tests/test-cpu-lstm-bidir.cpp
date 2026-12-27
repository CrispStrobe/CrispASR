// core_cpu_lstm_bidir::lstm_bidir() (all steps in one node) against the unrolled graph of core/lstm.h.

#include "core/cpu_lstm_bidir.h"
#include "core/ggml_cpu_backend.h"
#include "core/lstm.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

TEST_CASE("exp, sigmoid and tanh of the LSTM", "[unit][core][cpu_lstm]") {
    using namespace core_cpu_lstm_bidir::detail;
    double worst_exp = 0, worst_sigmoid = 0, worst_tanh = 0;
    for (float x = -86.0f; x < 86.0f; x += 0.0037f) {
        const double exact = std::exp((double)x);
        worst_exp = std::max(worst_exp, std::fabs(exp_of(x) / exact - 1.0));
        worst_sigmoid = std::max(worst_sigmoid, std::fabs(sigmoid(x) - exact / (1.0 + exact)));
        worst_tanh = std::max(worst_tanh, std::fabs(tanh_of(x) - std::tanh((double)x)));
    }
    CHECK(worst_exp < 2e-7);
    CHECK(worst_sigmoid < 2e-7);
    CHECK(worst_tanh < 3e-7);
    CHECK(tanh_of(1e6f) == 1.0f);
    CHECK(tanh_of(-1e6f) == -1.0f);
    CHECK(sigmoid(1e6f) == 1.0f);
    CHECK(sigmoid(-1e6f) < 1e-37f);
}

TEST_CASE("bidirectional LSTM in one node: values of the unrolled graph", "[unit][core][cpu_lstm]") {
    struct shape {
        int in, H, T;
        ggml_type type;
    };
    // H = 5 fills no vector; T = 1 has no step before it
    for (const shape s : {shape{24, 32, 40, GGML_TYPE_F16}, shape{7, 5, 9, GGML_TYPE_F32},
                          shape{16, 64, 1, GGML_TYPE_F16}, shape{64, 64, 30, GGML_TYPE_Q8_0}})
        for (const int threads : {1, 2, 3}) {
            INFO("in " << s.in << " H " << s.H << " T " << s.T << " type " << ggml_type_name(s.type) << " threads "
                       << threads);
            std::mt19937 rng(7);
            std::uniform_real_distribution<float> values(-1.0f, 1.0f);
            const auto fill = [&](ggml_tensor* t, float scale) {
                std::vector<float> v((size_t)ggml_nelements(t));
                for (float& x : v)
                    x = scale * values(rng);
                if (t->type == GGML_TYPE_F32) {
                    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                    return;
                }
                std::vector<uint8_t> raw(ggml_nbytes(t));
                ggml_quantize_chunk(t->type, v.data(), raw.data(), 0, t->ne[1], t->ne[0], nullptr);
                ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
            };
            ggml_backend_t cpu = core_cpu_backend::init(threads);
            ggml_context* g = ggml_init({(size_t)1 << 20, nullptr, true});
            ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, s.in, s.T);
            ggml_tensor* w[2][4];
            for (auto& direction : w) {
                direction[0] = ggml_new_tensor_2d(g, s.type, s.in, 4 * s.H);
                direction[1] = ggml_new_tensor_2d(g, s.type, s.H, 4 * s.H);
                direction[2] = ggml_new_tensor_1d(g, GGML_TYPE_F32, 4 * s.H);
                direction[3] = ggml_new_tensor_1d(g, GGML_TYPE_F32, 4 * s.H);
            }
            ggml_cgraph* gf = ggml_new_graph_custom(g, (size_t)core_lstm::bidir_max_nodes(s.T) + 64, false);
            // With 8-bit weights ggml rounds the state to 8 bits too. The one node does not, so its measure is the
            // unrolled graph with the same weights as F32.
            ggml_tensor* hidden[2];
            for (int d = 0; d < 2; d++)
                hidden[d] = ggml_new_tensor_2d(g, GGML_TYPE_F32, s.H, 4 * s.H);
            ggml_tensor* unrolled = core_lstm::lstm_bidir(g, gf, x, w[0][0], hidden[0], w[0][2], w[0][3], w[1][0],
                                                          hidden[1], w[1][2], w[1][3], s.H);
            ggml_tensor* one = core_cpu_lstm_bidir::lstm_bidir(g, x, w[0][0], w[0][1], w[0][2], w[0][3], w[1][0],
                                                               w[1][1], w[1][2], w[1][3]);
            REQUIRE(ggml_are_same_shape(unrolled, one));
            ggml_build_forward_expand(gf, unrolled);
            ggml_build_forward_expand(gf, one);
            ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(g, cpu); // no memory is used twice
            REQUIRE(buffer);
            fill(x, 1.0f);
            for (auto& direction : w)
                for (ggml_tensor* t : direction) // a larger recurrence amplifies the rounding from step to step
                    fill(t, t == direction[1] ? 1.5f / std::sqrt((float)s.H) : 1.0f);
            for (int d = 0; d < 2; d++)
                ggml_backend_tensor_set(hidden[d], core_cpu::to_f32(w[d][1]).data(), 0, ggml_nbytes(hidden[d]));
            REQUIRE(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
            const float *a = (const float*)unrolled->data, *b = (const float*)one->data;
            float worst = 0.0f, largest = 0.0f;
            for (int64_t i = 0; i < ggml_nelements(one); i++) {
                worst = std::max(worst, std::fabs(a[i] - b[i]));
                largest = std::max(largest, std::fabs(a[i]));
            }
            CHECK(largest > 0.1f);
            CAPTURE(worst);
            CHECK(worst < 2e-6f);
            ggml_backend_buffer_free(buffer);
            ggml_free(g);
            ggml_backend_free(cpu);
        }
}
