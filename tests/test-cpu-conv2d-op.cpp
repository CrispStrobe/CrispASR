// core/cpu_conv2d_op.h against ggml_conv_2d.
#include "core/cpu_conv2d_op.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct Case {
    int Kw, Kh, C_in, C_out, stride, pad, W, H, N;
    ggml_type type;
    bool bias;
    int stride_h = 0; // 0: `stride`
};

static float worst = 0;

static void run(ggml_backend_t backend, const Case& c) {
    std::mt19937 rng((unsigned)(c.C_in * 1000 + c.W));
    std::uniform_real_distribution<float> values(-1.0f, 1.0f);
    ggml_context* g = ggml_init({1 << 20, nullptr, true});
    ggml_tensor* w = ggml_new_tensor_4d(g, c.type, c.Kw, c.Kh, c.C_in, c.C_out);
    ggml_tensor* b = ggml_new_tensor_1d(g, GGML_TYPE_F32, c.C_out);
    ggml_tensor* x = ggml_new_tensor_4d(g, GGML_TYPE_F32, c.C_in, c.W, c.H, c.N);
    ggml_backend_buffer_t weights = ggml_backend_alloc_ctx_tensors(g, backend);
    for (int64_t i = 0; i < ggml_nelements(w); i++) {
        const float v = values(rng);
        if (c.type == GGML_TYPE_F16)
            ((ggml_fp16_t*)w->data)[i] = ggml_fp32_to_fp16(v);
        else
            ((float*)w->data)[i] = v;
    }
    for (int i = 0; i < c.C_out; i++)
        ((float*)b->data)[i] = values(rng);
    for (int64_t i = 0; i < ggml_nelements(x); i++)
        ((float*)x->data)[i] = values(rng);

    core_cpu_conv2d::PackedConv2d conv;
    const bool tiles =
        core_cpu_conv1d::resolve_isa(core_cpu_conv1d::best_isa(), c.C_out) != core_cpu_conv1d::Isa::scalar;
    if (conv.pack(w, c.bias ? b : nullptr, c.stride, c.pad, c.stride_h) != tiles || conv.valid() != tiles) {
        std::printf("FAIL pack() with %d channels\n", c.C_out);
        std::exit(1);
    }
    if (tiles) {
        ggml_context* g2 = ggml_init({1 << 20, nullptr, true});
        ggml_tensor* got = core_cpu_conv2d::conv2d(g2, x, conv);
        ggml_tensor* want = ggml_cont(g2, ggml_permute(g2, x, 2, 0, 1, 3)); // (W, H, C, N)
        want = ggml_conv_2d(g2, w, want, c.stride, c.stride_h ? c.stride_h : c.stride, c.pad, c.pad, 1, 1);
        if (c.bias)
            want = ggml_add(g2, want, ggml_reshape_4d(g2, b, 1, 1, c.C_out, 1));
        want = ggml_cont(g2, ggml_permute(g2, want, 1, 2, 0, 3));
        ggml_cgraph* graph = ggml_new_graph(g2);
        ggml_build_forward_expand(graph, got);
        ggml_build_forward_expand(graph, want);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(g2, backend);
        ggml_backend_graph_compute(backend, graph);
        float error = ggml_are_same_shape(got, want) ? 0.0f : 1.0f, largest = 1.0f;
        for (int64_t i = 0; error < 1.0f && i < ggml_nelements(got); i++) {
            error = std::max(error, std::fabs(((float*)got->data)[i] - ((float*)want->data)[i]));
            largest = std::max(largest, std::fabs(((float*)want->data)[i]));
        }
        worst = std::max(worst, error / largest);
        if (!(error / largest < 1e-5f)) {
            std::printf("FAIL %dx%d %d->%d stride %d,%d pad %d, %dx%dx%d: %g\n", c.Kw, c.Kh, c.C_in, c.C_out, c.stride,
                        c.stride_h, c.pad, c.W, c.H, c.N, error / largest);
            std::exit(1);
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(g2);
    }
    ggml_backend_buffer_free(weights);
    ggml_free(g);
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    for (int threads : {1, 4}) {
        ggml_backend_cpu_set_n_threads(backend, threads);
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32})
            for (int W : {1, 2, 3, 6, 15, 23, 64})
                for (int H : {1, 2, 5, 10}) {
                    run(backend, {3, 3, 1, 32, 1, 1, W, H, 1, type, true});
                    run(backend, {3, 3, 16, 32, 2, 1, W, H, 3, type, true});
                    run(backend, {3, 3, 32, 64, 1, 1, W, H, 2, type, false});
                    run(backend, {1, 1, 32, 128, 2, 0, W, H, 2, type, true});
                    run(backend, {3, 3, 32, 32, 1, 1, W, H, 2, type, true, 2});
                    run(backend, {1, 1, 32, 16, 1, 0, W, H, 1, type, false, 2});
                    run(backend, {1, 1, 7, 8, 1, 0, W, H, 1, type, true});
                    run(backend, {5, 3, 8, 40, 1, 2, W, H, 1, type, true});
                    if (W >= 3 && H >= 3)
                        run(backend, {3, 3, 8, 16, 1, 0, W, H, 1, type, true});
                    run(backend, {3, 3, 4, 7, 1, 1, W, H, 1, type, true}); // no tiles
                }
    }
    ggml_backend_free(backend);
    std::printf("PASS, largest error %.2g\n", worst);
    return 0;
}
