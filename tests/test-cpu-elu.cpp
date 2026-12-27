// core/cpu_elu.h against expm1() in double precision.

#include "core/cpu_elu.h"
#include "core/ggml_cpu_backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

static double reference(double x) {
    return x > 0 ? x : std::expm1(x);
}

TEST_CASE("elu follows its definition", "[unit][elu]") {
    std::vector<float> x;
    for (int i = -100000; i <= 5000; i++)
        x.push_back((float)i * 0.001f);
    for (float v = -1.0f; v < -1e-30f; v *= 0.7f)
        x.push_back(v);
    std::vector<float> y(x.size());
    core_cpu_elu::elu(x.data(), y.data(), (int64_t)x.size());
    double worst = 0; // relative, so near zero too
    for (size_t i = 0; i < x.size(); i++)
        if (x[i] != 0.0f)
            worst = std::max(worst, std::fabs(y[i] / reference(x[i]) - 1.0));
    CHECK(worst < 6e-7);

    const float special[6] = {0.0f, -1e30f, 1e30f, -INFINITY, INFINITY, NAN};
    float out[6];
    core_cpu_elu::elu(special, out, 6);
    CHECK(out[0] == 0.0f);
    CHECK(out[1] == -1.0f);
    CHECK(out[2] == 1e30f);
    CHECK(out[3] == -1.0f);
    CHECK(out[4] == INFINITY);
    CHECK(std::isnan(out[5]));
}

TEST_CASE("the elu op covers every element with any number of threads", "[unit][elu]") {
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, false}));
    ggml_tensor* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 37, 11);
    for (int i = 0; i < 37 * 11; i++)
        ((float*)x->data)[i] = (float)(i - 200) * 0.05f;
    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_tensor* y = core_cpu_elu::elu(ctx.get(), x);
    ggml_build_forward_expand(gf, y);
    for (int threads : {1, 3, 4}) {
        std::fill_n((float*)y->data, ggml_nelements(y), 1e9f);
        REQUIRE(ggml_graph_compute_with_ctx(ctx.get(), gf, threads) == GGML_STATUS_SUCCESS);
        double worst = 0;
        for (int i = 0; i < 37 * 11; i++)
            worst = std::max(worst, std::fabs(((float*)y->data)[i] - reference(((float*)x->data)[i])));
        CAPTURE(threads);
        CHECK(worst < 5e-7);
    }
}
