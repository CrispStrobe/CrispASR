// core/windowed_attention.h against ggml_flash_attn_ext() with one mask of all frames.

#include "core/ggml_cpu_backend.h"
#include "core/windowed_attention.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

static double worst_difference(int64_t T, int64_t window) {
    constexpr int64_t head = 24, heads = 3;
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true}));
    ggml_context* g = ctx.get();
    ggml_tensor* in[3];
    for (auto*& t : in) {
        t = ggml_new_tensor_3d(g, GGML_TYPE_F32, head, T, heads);
        ggml_set_input(t);
    }
    ggml_tensor* full = ggml_new_tensor_2d(g, GGML_TYPE_F16, T, T);
    ggml_set_input(full);
    ggml_tensor* mask = core_windowed_attention::new_mask(g, T, window);
    const float scale = 1.0f / std::sqrt((float)head);
    ggml_tensor* expected = ggml_flash_attn_ext(g, in[0], in[1], in[2], full, scale, 0.0f, 0.0f);
    ggml_tensor* actual = ggml_cont(g, core_windowed_attention::attention(g, in[0], in[1], in[2], mask, scale));
    ggml_set_output(expected);
    ggml_set_output(actual);
    REQUIRE(actual->ne[0] == head * heads);
    REQUIRE(actual->ne[1] == T);

    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, expected);
    ggml_build_forward_expand(gf, actual);
    ggml_backend_ptr backend(core_cpu_backend::init(3));
    ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
    REQUIRE(ggml_gallocr_alloc_graph(alloc.get(), gf));

    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> data((size_t)ggml_nelements(in[0]));
    for (auto* t : in) {
        std::generate(data.begin(), data.end(), [&] { return normal(rng); });
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
    std::vector<ggml_fp16_t> m((size_t)(T * T));
    for (int64_t q = 0; q < T; q++)
        for (int64_t k = 0; k < T; k++)
            m[q * T + k] = ggml_fp32_to_fp16(k <= q && q - k < window ? 0.0f : -INFINITY);
    ggml_backend_tensor_set(full, m.data(), 0, ggml_nbytes(full));
    core_windowed_attention::set_mask(mask, window);
    REQUIRE(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);

    std::vector<float> a(data.size()), b(data.size());
    ggml_backend_tensor_get(expected, a.data(), 0, ggml_nbytes(expected));
    ggml_backend_tensor_get(actual, b.data(), 0, ggml_nbytes(actual));
    double worst = 0;
    for (size_t i = 0; i < a.size(); i++)
        worst = std::max(worst, std::isfinite(b[i]) ? (double)std::fabs(a[i] - b[i]) : 1e9);
    return worst;
}

TEST_CASE("attention in blocks is attention with a window", "[unit][attention]") {
    for (int64_t T : {1, 2, 15, 16, 17, 31, 32, 33, 47, 100, 161})
        for (int64_t window : {1, 2, 16, 25, 200}) {
            CAPTURE(T, window);
            CHECK(worst_difference(T, window) < 2e-5);
        }
}
