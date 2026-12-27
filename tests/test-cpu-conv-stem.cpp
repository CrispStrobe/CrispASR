// The three convolutions of crisp_audio as one CPU operation, against ggml's; its GELU against double precision.
#include "../crisp_audio/src/cpu_conv_stem.h"

#include "core/ggml_cpu_backend.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

bool check_gelu() {
    std::vector<float> x;
    for (int i = -4000; i <= 4000; i++)
        x.push_back((float)i * 0.005f);
    x.insert(x.end(), {-1e30f, -90.0f, -1e-20f, 0.0f, 1e-20f, 90.0f, 1e30f});
    std::vector<float> y = x;
    crisp_audio_stem::detail::gelu(y.data(), y.size());
    double worst = 0;
    for (size_t i = 0; i < x.size(); i++) {
        const double want = 0.5 * x[i] * std::erfc(-(double)x[i] / std::sqrt(2.0));
        worst = std::max(worst, std::fabs(y[i] - want) / std::max(1.0, std::fabs((double)x[i])));
    }
    std::printf("cpu-conv-stem: gelu off by at most %.1e\n", worst);
    return worst < 5e-7;
}

bool check_stem(int C, int frames, int bins, int chunks, int threads, ggml_type type) {
    ggml_backend_t cpu = core_cpu_backend::init();
    core_cpu_backend::set_n_threads(cpu, threads);
    ggml_context* g = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* mel = ggml_new_tensor_4d(g, GGML_TYPE_F32, frames, bins, 1, chunks);
    ggml_tensor *w[3], *b[3], *x = mel;
    for (int i = 0; i < 3; i++) {
        w[i] = ggml_new_tensor_4d(g, type, 3, 3, i ? C : 1, C);
        b[i] = ggml_new_tensor_1d(g, GGML_TYPE_F32, C);
        x = ggml_add(g, ggml_conv_2d(g, w[i], x, 2, 2, 1, 1, 1, 1), ggml_reshape_4d(g, b[i], 1, 1, C, 1));
        x = ggml_gelu_erf(g, x);
    }
    const int64_t out_frames = x->ne[0], out_bins = x->ne[1];
    ggml_tensor* want = ggml_cont(g, ggml_permute(g, x, 2, 0, 1, 3));
    want = ggml_reshape_3d(g, want, out_bins * C, out_frames, chunks);

    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    crisp_audio_stem::ConvStem stem;
    stem.channels = C; // for the shape; the weights follow below
    ggml_tensor* got = crisp_audio_stem::apply(g, mel, stem);
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, want);
    ggml_build_forward_expand(gf, got);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, cpu);
    const auto fill = [&](ggml_tensor* t, float scale) {
        std::vector<float> v((size_t)ggml_nelements(t));
        for (float& f : v)
            f = normal(rng) * scale;
        if (t->type == GGML_TYPE_F16)
            ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t*)t->data, (int64_t)v.size());
        else
            std::copy(v.begin(), v.end(), (float*)t->data);
    };
    fill(mel, 1.0f);
    for (int i = 0; i < 3; i++) {
        fill(w[i], 1.0f / std::sqrt(9.0f * (i ? C : 1)));
        fill(b[i], 0.1f);
    }
    bool ok = stem.reset(w, b) && ggml_are_same_shape(want, got) &&
              ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS;
    double worst = 0, largest = 0;
    for (int64_t i = 0; ok && i < ggml_nelements(want); i++) {
        const double a = ((const float*)want->data)[i], c = ((const float*)got->data)[i];
        worst = std::max(worst, std::fabs(a - c));
        largest = std::max(largest, std::fabs(a));
    }
    ok = ok && worst < 5e-6 * largest; // false for NaN too
    std::printf("cpu-conv-stem: %d channels, %d x %d x %d, %d threads: off by %.1e of %.2f%s\n", C, frames, bins,
                chunks, threads, worst, largest, ok ? "" : "  FAILED");
    ggml_backend_buffer_free(buf);
    ggml_free(g);
    ggml_backend_free(cpu);
    return ok;
}

} // namespace

int main() {
    if (core_cpu_conv1d::best_isa() == core_cpu_conv1d::Isa::scalar) {
        std::puts("cpu-conv-stem: no SIMD tiles for this CPU");
        return 0;
    }
    bool ok = check_gelu();
    ok &= check_stem(32, 100, 128, 5, 4, GGML_TYPE_F16); // chunks shared between threads
    ok &= check_stem(48, 100, 80, 1, 3, GGML_TYPE_F32);
    ok &= check_stem(16, 1, 8, 2, 2, GGML_TYPE_F16);
    ok &= check_stem(16, 333, 17, 2, 5, GGML_TYPE_F32);
    ok &= check_stem(16, 9, 1024, 1, 1, GGML_TYPE_F16); // more bins than are computed at a time
    ok &= check_stem(16, 4, 16, 1, 7, GGML_TYPE_F16);   // fewer frames than threads
    return ok ? 0 : 1;
}
