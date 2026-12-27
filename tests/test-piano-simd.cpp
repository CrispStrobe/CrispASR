// test-piano-simd.cpp: piano transcription's SIMD path against its plain loops, with random weights.
#include "../src/piano_transcription.cpp"

#include <random>

static std::mt19937 rng(1);
static ggml_tensor* tensor(ggml_context* ctx, float scale, float offset, int64_t a, int64_t b = 1, int64_t c = 1,
                           int64_t d = 1) {
    ggml_tensor* t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c, d);
    std::normal_distribution<float> normal(0.0f, scale);
    for (int64_t i = 0; i < ggml_nelements(t); i++)
        ((float*)t->data)[i] = offset + normal(rng);
    return t;
}
static piano_bn_weights batch_norm(ggml_context* ctx, int64_t C) {
    piano_bn_weights bn;
    bn.weight = tensor(ctx, 0.1f, 1.0f, C);
    bn.bias = tensor(ctx, 0.2f, 0.0f, C);
    bn.running_mean = tensor(ctx, 0.2f, 0.0f, C);
    bn.running_var = tensor(ctx, 0.05f, 1.0f, C);
    return bn;
}

int main() {
    const int n_mels = 37, T = 7, H = 256, in_fc5 = 128 * (n_mels / 16);
    ggml_context* ctx = ggml_init({(size_t)64 << 20, nullptr, false});
    piano_acoustic_model model;
    const int channels[] = {1, 48, 64, 96, 128};
    for (int i = 0; i < 4; i++) {
        piano_conv_block& b = model.conv_blocks[i];
        const int in = channels[i], out = channels[i + 1];
        b.conv1_w = tensor(ctx, 0.5f / std::sqrt((float)in), 0.0f, 3, 3, in, out);
        b.conv2_w = tensor(ctx, 0.5f / std::sqrt((float)out), 0.0f, 3, 3, out, out);
        b.bn1 = batch_norm(ctx, out);
        b.bn2 = batch_norm(ctx, out);
    }
    model.fc5_w = tensor(ctx, 0.05f, 0.0f, in_fc5, 768);
    model.bn5 = batch_norm(ctx, 768);
    for (int i = 0; i < 2; i++) {
        piano_gru_layer& g = model.gru[i];
        const int in = i ? 2 * H : 768;
        g.weight_ih = tensor(ctx, 0.05f, 0.0f, in, 3 * H), g.weight_ih_r = tensor(ctx, 0.05f, 0.0f, in, 3 * H);
        g.weight_hh = tensor(ctx, 0.05f, 0.0f, H, 3 * H), g.weight_hh_r = tensor(ctx, 0.05f, 0.0f, H, 3 * H);
        g.bias_ih = tensor(ctx, 0.1f, 0.0f, 3 * H), g.bias_ih_r = tensor(ctx, 0.1f, 0.0f, 3 * H);
        g.bias_hh = tensor(ctx, 0.1f, 0.0f, 3 * H), g.bias_hh_r = tensor(ctx, 0.1f, 0.0f, 3 * H);
    }
    model.fc_w = tensor(ctx, 0.2f, 0.0f, 2 * H, 88);
    model.fc_b = tensor(ctx, 0.2f, 0.0f, 88);
    const ggml_tensor* mel = tensor(ctx, 1.0f, 0.0f, n_mels, T);

    std::vector<float> stages[2][4];
    for (int fast = 0; fast < 2; fast++) {
        if (fast && !piano_fast_enabled()) {
            printf("no SIMD kernels on this CPU, nothing to compare\n");
            ggml_free(ctx);
            return 0;
        }
        if (fast && !pack_acoustic(model, 3)) {
            printf("FAIL: weights not packed\n");
            return 1;
        }
        auto& s = stages[fast];
        piano_acoustic_taps taps;
        taps.conv_block_output = &s[0], taps.fc5_output = &s[1], taps.gru_output = &s[2];
        s[3] = acoustic_model_forward((const float*)mel->data, T, n_mels, model, H, &taps);
    }
    int failures = 0;
    for (int i = 0; i < 4; i++) {
        const std::vector<float>&a = stages[0][i], &b = stages[1][i];
        float error = a.size() == b.size() ? 0.0f : 1.0f, largest = 1e-6f;
        for (size_t k = 0; k < a.size() && k < b.size(); k++) {
            error = std::max(error, std::fabs(a[k] - b[k]));
            largest = std::max(largest, std::fabs(a[k]));
        }
        const bool ok = error <= 1e-5f * largest && largest > 0.1f;
        failures += !ok;
        printf("%s stage %d: %zu values up to %g, largest error %g\n", ok ? "ok  " : "FAIL", i, a.size(), largest,
               error);
    }
    ggml_free(ctx);
    return failures ? 1 : 0;
}
