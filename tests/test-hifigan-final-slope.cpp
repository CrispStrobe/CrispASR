// The activation before HiFi-GAN's last convolution: PyTorch's default slope of 0.01 unless the model says
// otherwise, and never the 0.1 of the other layers (it shifts the waveform and changes its level).
#include "core/ggml_cpu_backend.h"
#include "core/hifigan.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <vector>

// No upsampling stage: conv_pre and conv_post pass the signal through, so only the activation is left.
static float run(ggml_backend_t backend, const core_hifigan::hparams& hp, float input) {
    ggml_context* g = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* w = ggml_new_tensor_3d(g, GGML_TYPE_F16, 7, 1, 1);
    ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, 9, 1);
    ggml_tensor* y = core_hifigan::forward(g, x, {{"voc.conv_pre.weight", w}, {"voc.conv_post.weight", w}}, "voc", hp);
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, backend);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), one = ggml_fp32_to_fp16(1.0f);
    const ggml_fp16_t kernel[7] = {zero, zero, zero, one, zero, zero, zero};
    ggml_backend_tensor_set(w, kernel, 0, sizeof(kernel));
    const std::vector<float> in(9, input);
    ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
    ggml_backend_graph_compute(backend, gf);
    float out = 0.0f;
    ggml_backend_tensor_get(y, &out, 4 * sizeof(float), sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(g);
    return out;
}

int main() {
    ggml_backend_t backend = core_cpu_backend::init();
    core_hifigan::hparams hp;
    hp.normalize_before = false;
    hp.upsample_rates.clear();
    int failures = 0;
    const auto expect = [&](const char* what, float got, float want) {
        if (std::fabs(got - want) > 1e-5f) {
            std::printf("%s: %g, expected %g\n", what, got, want);
            failures++;
        }
    };
    expect("positive", run(backend, hp, 0.5f), std::tanh(0.5f));
    expect("negative", run(backend, hp, -2.0f), std::tanh(-0.02f));
    hp.final_leaky_relu_slope = 0.1f;
    expect("negative, slope of the model", run(backend, hp, -2.0f), std::tanh(-0.2f));
    ggml_backend_free(backend);
    if (failures == 0)
        std::printf("ok\n");
    return failures != 0;
}
