// test-gpu-backend-pref.cpp — unit tests for the `--gpu-backend cpu`
// short-circuit in core/gpu_backend_pref.h (CrispEmbed T18 sync) and the
// Metal pipeline-cache cap policy (PLAN #88 follow-up).
//
// Each TEST_CASE runs as its own ctest process (catch_discover_tests), so the
// process-global preference and the once-per-process policy latch are fresh
// per case.
//
// The legacy-arm case doubles as the proof the gate can go red: with
// CRISPASR_GPU_PREF_CPU_LEGACY=1 the helper reproduces the pre-fix behaviour
// (fall through to ggml_backend_init_best), and on any box with a GPU backend
// compiled in that returns a non-CPU backend — exactly what the fix forbids
// by default.

#include "core/gpu_backend_pref.h"
#include "core/backend_validation.h"
#include "core/ggml_cpu_backend.h"
#include "core/metal_pipeline_cache_policy.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include "portable_env.h"

namespace {

// Is any non-CPU device registered? (Statically-linked GPU backends
// self-register; no ggml_backend_load_all() needed for them.)
bool have_gpu_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        enum ggml_backend_dev_type dt = ggml_backend_dev_type(ggml_backend_dev_get(i));
        if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU)
            return true;
    }
    return false;
}

} // namespace

TEST_CASE("gpu-backend-pref: cpu short-circuits to the CPU backend", "[unit]") {
    unsetenv("CRISPASR_GPU_PREF_CPU_LEGACY");
    crispasr_set_gpu_backend_pref("cpu");
    ggml_backend_t b = crispasr_init_gpu_backend(0);
    REQUIRE(b != nullptr);
    // The whole point of the flag: no GPU backend, ever. Pre-fix this
    // returned ggml_backend_init_best() (Metal on Apple Silicon).
    REQUIRE(ggml_backend_is_cpu(b));
    ggml_backend_free(b);
}

TEST_CASE("gpu-backend-pref: legacy gate restores the pre-fix fall-through", "[unit]") {
    setenv("CRISPASR_GPU_PREF_CPU_LEGACY", "1", 1);
    crispasr_set_gpu_backend_pref("cpu");
    ggml_backend_t b = crispasr_init_gpu_backend(0);
    unsetenv("CRISPASR_GPU_PREF_CPU_LEGACY");
    REQUIRE(b != nullptr);
    if (have_gpu_device()) {
        // Red-gate proof: the legacy path is the defect the fix removes.
        REQUIRE(!ggml_backend_is_cpu(b));
    }
    ggml_backend_free(b);
}

TEST_CASE("gpu-backend-pref: CPU_LEGACY=0 still short-circuits (value-parsed)", "[unit]") {
    setenv("CRISPASR_GPU_PREF_CPU_LEGACY", "0", 1);
    crispasr_set_gpu_backend_pref("cpu");
    ggml_backend_t b = crispasr_init_gpu_backend(0);
    unsetenv("CRISPASR_GPU_PREF_CPU_LEGACY");
    REQUIRE(b != nullptr);
    REQUIRE(ggml_backend_is_cpu(b));
    ggml_backend_free(b);
}

TEST_CASE("gpu-backend-pref: empty pref still returns a backend", "[unit]") {
    crispasr_set_gpu_backend_pref("");
    ggml_backend_t b = crispasr_init_gpu_backend(0);
    REQUIRE(b != nullptr);
    ggml_backend_free(b);
}

namespace {

#if defined(__linux__)
// ggml's own threads (Linux) compute with fewer while the machine is busy. Read at the first backend.
[[maybe_unused]] const int exact_threads = setenv("GGML_CPU_TEAM_ADAPT", "0", 1);
#endif

// How many threads `b` really computes with, asked from inside a graph.
int threads_of(ggml_backend_t b) {
    ggml_init_params ip = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    int seen = 0;
    ggml_tensor* y = ggml_map_custom1(
        ctx, x,
        [](ggml_tensor*, const ggml_tensor*, int ith, int nth, void* out) {
            if (ith == 0)
                *static_cast<int*>(out) = nth;
        },
        GGML_N_TASKS_MAX, &seen);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b);
    REQUIRE(buf != nullptr);
    REQUIRE(ggml_backend_graph_compute(b, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return seen;
}

} // namespace

TEST_CASE("gpu-backend-pref: the CPU fallback computes with the threads asked for", "[unit]") {
    crispasr_set_gpu_backend_pref(have_gpu_device() ? "cpu" : "");
    for (int n : {1, 2, 3}) {
        ggml_backend_t b = crispasr_init_gpu_backend(n);
        REQUIRE(ggml_backend_is_cpu(b));
        REQUIRE(threads_of(b) == n);
        ggml_backend_free(b);
    }
}

TEST_CASE("cpu-backend: thread count at the start and for both backends later", "[unit]") {
    ggml_backend_t a = core_cpu_backend::init(3);
    ggml_backend_t b = core_cpu_backend::init(0);
    REQUIRE(threads_of(a) == 3);
    REQUIRE(threads_of(b) == GGML_DEFAULT_N_THREADS);
    core_cpu_backend::set_n_threads_all(2, a, b);
    REQUIRE(threads_of(a) == 2);
    REQUIRE(threads_of(b) == 2);
    core_cpu_backend::set_n_threads_all(0, a, b); // keeps the setting
    REQUIRE(threads_of(a) == 2);
    core_cpu_backend::set_n_threads_all(1, a, nullptr);
    core_cpu_backend::set_n_threads_all(1, nullptr, b);
    REQUIRE(threads_of(a) == 1);
    REQUIRE(threads_of(b) == 1);
    ggml_backend_free(a);
    ggml_backend_free(b);
}

TEST_CASE("metal-pipeline-cache-policy: oversized archive disables the cache", "[unit]") {
#if defined(__APPLE__)
    // Point the policy at a scratch dir holding a 2 MB fake archive with a
    // 1 MB cap; apply() must set ggml's own kill switch and say so.
    std::string dir = "/tmp/crispasr-test-metal-cache";
    std::string cmd = "mkdir -p " + dir;
    REQUIRE(std::system(cmd.c_str()) == 0);
    {
        std::ofstream f(dir + "/Fake_Device.archive", std::ios::binary);
        std::string mb(1024 * 1024, 'x');
        f << mb << mb;
    }
    unsetenv("GGML_METAL_PIPELINE_CACHE_DISABLE");
    setenv("GGML_METAL_PIPELINE_CACHE", dir.c_str(), 1);
    setenv("CRISPASR_METAL_PIPELINE_CACHE_MAX_MB", "1", 1);
    REQUIRE(core_metal_cache::apply());
    const char* dis = std::getenv("GGML_METAL_PIPELINE_CACHE_DISABLE");
    REQUIRE(dis != nullptr);
    REQUIRE(std::string(dis) == "1");
#else
    REQUIRE(!core_metal_cache::apply());
#endif
}

TEST_CASE("metal-pipeline-cache-policy: MAX_MB=0 means uncapped", "[unit]") {
#if defined(__APPLE__)
    std::string dir = "/tmp/crispasr-test-metal-cache";
    std::string cmd = "mkdir -p " + dir;
    REQUIRE(std::system(cmd.c_str()) == 0);
    {
        std::ofstream f(dir + "/Fake_Device.archive", std::ios::binary);
        std::string mb(1024 * 1024, 'x');
        f << mb << mb;
    }
    unsetenv("GGML_METAL_PIPELINE_CACHE_DISABLE");
    setenv("GGML_METAL_PIPELINE_CACHE", dir.c_str(), 1);
    setenv("CRISPASR_METAL_PIPELINE_CACHE_MAX_MB", "0", 1);
    REQUIRE(!core_metal_cache::apply());
    REQUIRE(std::getenv("GGML_METAL_PIPELINE_CACHE_DISABLE") == nullptr);
#endif
}

TEST_CASE("backend-validation: exact CPU selection works without GPU permission", "[unit]") {
    core_backend_validation::Request request("CPU", "0");
    auto backend = core_backend_validation::init(request, false);
    REQUIRE(backend != nullptr);
    REQUIRE(ggml_backend_is_cpu(backend));
    ggml_backend_free(backend);
}

TEST_CASE("backend-validation: absent registry never falls back", "[unit]") {
    core_backend_validation::Request request("crispasr-nonexistent-device", "0");
    REQUIRE(core_backend_validation::init(request, true) == nullptr);
}

TEST_CASE("backend-validation: GPU requirement conflicts with CPU-only request", "[unit]") {
    core_backend_validation::Request request("cann", "0");
    REQUIRE(core_backend_validation::init(request, false) == nullptr);
}

TEST_CASE("backend-validation: invalid and unavailable device ordinals fail", "[unit]") {
    for (const char* ordinal : {"", "-1", "+0", "1x", "2147483648", "99999999999999999999999"}) {
        core_backend_validation::Request request("cpu", ordinal);
        REQUIRE_FALSE(request.valid);
        REQUIRE(core_backend_validation::init(request, false) == nullptr);
    }
    core_backend_validation::Request request("cpu", "1");
    REQUIRE(request.valid);
    REQUIRE(core_backend_validation::init(request, false) == nullptr);
}

TEST_CASE("gpu_or_cpu keeps one CPU backend", "[unit]") {
    crispasr_set_gpu_backend_pref("cpu");
    ggml_backend_t cpu = core_cpu_backend::init(), other = crispasr_init_gpu_backend(2);
    REQUIRE(core_cpu_backend::is_cpu(other));
    REQUIRE(other != cpu); // what made `backend != backend_cpu` read "on a GPU"
    REQUIRE(core_cpu_backend::gpu_or_cpu(other, cpu) == cpu);
    REQUIRE(core_cpu_backend::gpu_or_cpu(nullptr, cpu) == cpu);
    REQUIRE(core_cpu_backend::gpu_or_cpu(cpu, cpu) == cpu);
    ggml_backend_free(cpu);
}
