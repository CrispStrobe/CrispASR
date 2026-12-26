// test-wasm-rounding.cpp: CPU backends of the browser build round 8-bit activations.
//
// ggml's WebAssembly SIMD code cuts the decimals off unless told to round. Run by
// tests/wasm-ci.sh against the libraries of the real build. The weights are all 1 and the
// input is 127, 0.6, 0.6, ...: 0.6 counts as 1 when rounded, as 0 when cut off.
#include "core/ggml_cpu_backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static const int N = 32;

struct product {
    ggml_context* ctx = ggml_init({1 << 20, nullptr, false});
    ggml_tensor* out;
    ggml_cgraph* graph = ggml_new_graph(ctx);

    explicit product(ggml_type type = GGML_TYPE_Q8_0) {
        std::vector<float> w(N, 1.0f), x(N, 0.6f);
        x[0] = 127.0f;
        ggml_tensor* a = ggml_new_tensor_2d(ctx, type, N, 1);
        ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1);
        ggml_quantize_chunk(type, w.data(), a->data, 0, 1, N, nullptr);
        for (int i = 0; i < N; i++)
            ((float*)b->data)[i] = x[i];
        out = ggml_mul_mat(ctx, a, b);
        ggml_build_forward_expand(graph, out);
    }
    ~product() { ggml_free(ctx); }
    float value() const { return *(float*)out->data; }
};

static int failed = 0;

static void check(const char* name, float got, float want) {
    const bool ok = std::fabs(got - want) < 1.0f;
    printf("%s %s: %.1f, expected %.1f\n", ok ? "ok  " : "FAIL", name, got, want);
    failed += !ok;
}

static float on(ggml_backend_t b, ggml_type type = GGML_TYPE_Q8_0) {
    product p(type);
    const bool ok = b && ggml_backend_graph_compute(b, p.graph) == GGML_STATUS_SUCCESS;
    ggml_backend_free(b);
    return ok ? p.value() : -1.0f;
}

int main() {
    const float rounded = 127 + (N - 1), cut = 127;
    // If this one changes, ggml rounds by itself and round_activations() can go.
    check("ggml alone", on(ggml_backend_cpu_init()), cut);
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1})
        check(ggml_type_name(type), on(core_cpu_backend::init(), type), rounded);
    check("round_activations",
          on(core_cpu_backend::round_activations(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr))),
          rounded);
    {
        product p;
        core_cpu_backend::compute(p.ctx, p.graph, 1);
        check("compute", p.value(), rounded);
    }
    {
        product p;
        ggml_cplan plan = core_cpu_backend::plan(p.graph, 1);
        std::vector<uint8_t> work(plan.work_size + 1);
        plan.work_data = work.data();
        core_cpu_backend::compute_planned(p.graph, &plan, 1);
        check("plan", p.value(), rounded);
    }
    return failed != 0;
}
