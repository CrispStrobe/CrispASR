// core/cpu_mish.h against x * tanh(softplus(x)) in double precision.

#include "core/cpu_mish.h"
#include "core/ggml_cpu_backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

static double reference(double x) {
    return x * std::tanh(std::log1p(std::exp(x)));
}

TEST_CASE("mish follows its definition", "[unit][mish]") {
    std::vector<float> x;
    for (int i = -40000; i <= 40000; i++)
        x.push_back((float)i * 0.001f);
    std::vector<float> y(x.size());
    core_cpu_mish::mish(x.data(), y.data(), (int64_t)x.size());
    double worst = 0;
    for (size_t i = 0; i < x.size(); i++)
        worst = std::max(worst, std::fabs(y[i] - reference(x[i])) / std::max(1.0, std::fabs((double)x[i])));
    CHECK(worst < 2e-7);

    const float far[4] = {-1e30f, -200.0f, 200.0f, 1e30f};
    float out[4];
    core_cpu_mish::mish(far, out, 4);
    CHECK(std::fabs(out[1]) < 1e-30f);
    CHECK(out[2] == 200.0f);
    CHECK(out[3] == 1e30f);
    CHECK(std::isfinite(out[0]));
}

TEST_CASE("the mish op covers every element with any number of threads", "[unit][mish]") {
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, false}));
    ggml_tensor* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 37, 11);
    for (int i = 0; i < 37 * 11; i++)
        ((float*)x->data)[i] = (float)(i - 200) * 0.05f;
    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_tensor* y = core_cpu_mish::mish(ctx.get(), x);
    ggml_build_forward_expand(gf, y);
    for (int threads : {1, 3, 4}) {
        std::fill_n((float*)y->data, ggml_nelements(y), 1e9f);
        REQUIRE(ggml_graph_compute_with_ctx(ctx.get(), gf, threads) == GGML_STATUS_SUCCESS);
        double worst = 0;
        for (int i = 0; i < 37 * 11; i++)
            worst = std::max(worst, std::fabs(((float*)y->data)[i] - reference(((float*)x->data)[i])));
        CAPTURE(threads);
        CHECK(worst < 2e-6);
    }
}
