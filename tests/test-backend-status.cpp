// test-backend-status.cpp — core_backend::sched_results_valid (#683).
//
// The failure it exists for needs a Metal GPU that runs out of memory, which CI
// does not have. These cases pin the rest: a CPU-only scheduler is never
// probed and reports its results as valid, before and after a real compute,
// and a null scheduler is not valid.

#include <catch2/catch_test_macros.hpp>

#include "core/backend_status.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <vector>

TEST_CASE("backend status: a CPU backend is not Metal", "[backend-status]") {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu);
    REQUIRE_FALSE(core_backend::is_metal(cpu));
    REQUIRE_FALSE(core_backend::is_metal(nullptr));
    ggml_backend_free(cpu);
}

TEST_CASE("backend status: a null scheduler is not valid", "[backend-status]") {
    REQUIRE_FALSE(core_backend::sched_results_valid(nullptr));
}

TEST_CASE("backend status: CPU results stay valid around a compute", "[backend-status]") {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu);
    ggml_backend_t backends[] = {cpu};
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, 64, false, true);
    REQUIRE(sched);
    REQUIRE(core_backend::sched_results_valid(sched)); // nothing computed yet

    ggml_init_params params = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(params);
    REQUIRE(ctx);
    ggml_tensor* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_set_input(a);
    ggml_tensor* y = ggml_scale(ctx, a, 2.0f);
    ggml_set_output(y);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    REQUIRE(ggml_backend_sched_alloc_graph(sched, gf));
    const std::vector<float> in = {1, 2, 3, 4};
    ggml_backend_tensor_set(a, in.data(), 0, in.size() * sizeof(float));
    REQUIRE(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> out(4);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

    REQUIRE(core_backend::sched_results_valid(sched));
    REQUIRE(out == std::vector<float>{2, 4, 6, 8});
    // Calling it again changes nothing: the probe leaves no state behind.
    REQUIRE(core_backend::sched_results_valid(sched));

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}
