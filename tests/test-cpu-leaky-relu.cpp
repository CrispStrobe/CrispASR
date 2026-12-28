// core/cpu_leaky_relu.h against ggml_leaky_relu(): the same bits, with any number of threads.

#include "core/cpu_leaky_relu.h"
#include "core/ggml_cpu_backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

TEST_CASE("leaky_relu gives ggml's bits with any number of threads", "[unit][leaky-relu]") {
    for (const float slope : {0.1f, 0.01f, 0.0f, -0.5f}) {
        ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, false}));
        ggml_tensor* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 37, 11);
        for (int i = 0; i < 37 * 11; i++)
            ((float*)x->data)[i] = (float)(i - 200) * 0.0531f;
        ((float*)x->data)[3] = -0.0f;
        ((float*)x->data)[4] = -INFINITY;
        ((float*)x->data)[5] = INFINITY;
        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        ggml_tensor* expected = ggml_leaky_relu(ctx.get(), x, slope, false);
        ggml_tensor* y = core_cpu_leaky_relu::leaky_relu(ctx.get(), x, slope, /*on_cpu=*/true);
        REQUIRE(y->op == GGML_OP_MAP_CUSTOM1);
        ggml_build_forward_expand(gf, expected);
        ggml_build_forward_expand(gf, y);
        for (const int threads : {1, 3, 4}) {
            std::fill_n((float*)y->data, ggml_nelements(y), 1e9f);
            REQUIRE(ggml_graph_compute_with_ctx(ctx.get(), gf, threads) == GGML_STATUS_SUCCESS);
            CAPTURE(slope, threads);
            CHECK(std::memcmp(y->data, expected->data, ggml_nbytes(y)) == 0);
        }
    }
}

TEST_CASE("leaky_relu leaves other backends and views with gaps to ggml", "[unit][leaky-relu]") {
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, false}));
    ggml_tensor* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);
    CHECK(core_cpu_leaky_relu::leaky_relu(ctx.get(), x, 0.1f, /*on_cpu=*/false)->op == GGML_OP_LEAKY_RELU);
    ggml_tensor* part = ggml_view_2d(ctx.get(), x, 5, 4, x->nb[1], 0);
    CHECK(core_cpu_leaky_relu::leaky_relu(ctx.get(), part, 0.1f, /*on_cpu=*/true)->op == GGML_OP_LEAKY_RELU);
}
