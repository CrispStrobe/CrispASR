// The encoders of a reference voice, with random weights: CAM++ on tiles against its plain loops, and the voice encoder
// of Chatterbox against an LSTM written out here.
#include "chatterbox_campplus.h"
#include "chatterbox_ve.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

static std::mt19937 rng(1);

// Tensors that get their values once the buffer is there.
struct Weights {
    ggml_context* g = ggml_init({ggml_tensor_overhead() * 2048, nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<std::function<void()>> fill;

    ggml_tensor* add(std::vector<int64_t> ne, float mean, float spread, bool f16 = false) {
        ggml_tensor* t = ggml_new_tensor(g, f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, (int)ne.size(), ne.data());
        fill.push_back([=] {
            std::uniform_real_distribution<float> values(mean - spread, mean + spread);
            for (int64_t i = 0; i < ggml_nelements(t); i++) {
                const float v = values(rng);
                if (f16)
                    ((ggml_fp16_t*)t->data)[i] = ggml_fp32_to_fp16(v);
                else
                    ((float*)t->data)[i] = v;
            }
        });
        return t;
    }
    // ne = (kernel..., C_in, C_out), scaled so that the activations keep their size
    ggml_tensor* conv(std::vector<int64_t> ne) {
        int64_t inputs = 1;
        for (size_t i = 0; i + 1 < ne.size(); i++)
            inputs *= ne[i];
        return add(ne, 0.0f, 2.0f / std::sqrt((float)inputs), true);
    }
    void allocate(ggml_backend_t backend) {
        buffer = ggml_backend_alloc_ctx_tensors(g, backend);
        for (auto& f : fill)
            f();
    }
    ~Weights() {
        ggml_backend_buffer_free(buffer);
        ggml_free(g);
    }
};

static float difference(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size())
        return INFINITY;
    float error = 0.0f, largest = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            return INFINITY;
        error = std::max(error, std::fabs(a[i] - b[i]));
        largest = std::max(largest, std::fabs(a[i]));
    }
    return largest > 0.0f ? error / largest : INFINITY;
}

// `folded`: like CosyVoice 3's file, where the last BatchNorm has become a bias of transit3
static cb_campplus_model campplus(Weights& w, bool folded, int emb_dim) {
    cb_campplus_model m;
    auto bn = [&](int64_t C, ggml_tensor*& weight, ggml_tensor*& bias, ggml_tensor*& mean, ggml_tensor*& var) {
        weight = w.add({C}, 1.0f, 0.3f);
        bias = w.add({C}, 0.0f, 0.3f);
        mean = w.add({C}, 0.0f, 0.3f);
        var = w.add({C}, 1.0f, 0.5f);
    };
    auto& h = m.head;
    h.conv1_w = w.conv({3, 3, 1, 32});
    bn(32, h.bn1_w, h.bn1_b, h.bn1_m, h.bn1_v);
    h.conv2_w = w.conv({3, 3, 32, 32});
    h.conv2_b = w.add({32}, 0.0f, 0.2f);
    bn(32, h.bn2_w, h.bn2_b, h.bn2_m, h.bn2_v);
    for (auto* layer : {&h.layer1, &h.layer2})
        for (int i = 0; i < 2; i++) {
            cb_campplus_resblock b;
            b.stride = i == 0 ? 2 : 1;
            b.conv1_w = w.conv({3, 3, 32, 32});
            bn(32, b.bn1_w, b.bn1_b, b.bn1_m, b.bn1_v);
            b.conv2_w = w.conv({3, 3, 32, 32});
            bn(32, b.bn2_w, b.bn2_b, b.bn2_m, b.bn2_v);
            if (i == 0) {
                b.sc_w = w.conv({1, 1, 32, 32});
                bn(32, b.sc_bn_w, b.sc_bn_b, b.sc_bn_m, b.sc_bn_v);
            }
            layer->push_back(b);
        }
    m.tdnn.lin_w = w.conv({5, 320, 128});
    bn(128, m.tdnn.bn_w, m.tdnn.bn_b, m.tdnn.bn_m, m.tdnn.bn_v);
    int64_t C = 128;
    cb_campplus_dense_block* blocks[] = {&m.block1, &m.block2, &m.block3};
    cb_campplus_unit* transits[] = {&m.transit1, &m.transit2, &m.transit3};
    for (int s = 0; s < 3; s++) {
        blocks[s]->num_layers = s == 0 ? 12 : s == 1 ? 24 : 16;
        blocks[s]->dilation = s == 0 ? 1 : 2;
        for (int i = 0; i < blocks[s]->num_layers; i++, C += 32) {
            cb_campplus_dense_layer l;
            bn(C, l.nonl1_bn_w, l.nonl1_bn_b, l.nonl1_bn_m, l.nonl1_bn_v);
            l.l1_w = w.conv({1, C, 128});
            bn(128, l.nonl2_bn_w, l.nonl2_bn_b, l.nonl2_bn_m, l.nonl2_bn_v);
            l.cam_ll_w = w.conv({3, 128, 32});
            l.cam_l1_w = w.conv({1, 128, 64});
            l.cam_l1_b = w.add({64}, 0.0f, 0.2f);
            l.cam_l2_w = w.conv({1, 64, 32});
            l.cam_l2_b = w.add({32}, 0.0f, 0.2f);
            blocks[s]->layers.push_back(l);
        }
        bn(C, transits[s]->bn_w, transits[s]->bn_b, transits[s]->bn_m, transits[s]->bn_v);
        transits[s]->lin_w = w.conv({1, C, C / 2});
        C /= 2;
    }
    if (folded)
        m.transit3.lin_b = w.add({C}, 0.0f, 0.3f);
    else
        bn(C, m.out_nl.bn_w, m.out_nl.bn_b, m.out_nl.bn_m, m.out_nl.bn_v);
    m.dense.lin_w = w.conv({1, 1024, emb_dim});
    m.dense.bn_m = w.add({emb_dim}, 0.0f, 0.3f); // without weight and bias
    m.dense.bn_v = w.add({emb_dim}, 1.0f, 0.5f);
    return m;
}

static bool test_campplus(ggml_backend_t backend, bool folded, int emb_dim) {
    Weights w;
    const cb_campplus_model m = campplus(w, folded, emb_dim);
    w.allocate(backend);
    chatterbox_campplus::cb_campplus_runtime plain, tiles;
    plain.plain_loops = true;
    bool ok = true;
    for (const int T : {1, 2, 7, 199, 202}) {
        std::normal_distribution<float> values(0.0f, 1.0f);
        std::vector<float> x((size_t)T * 80);
        for (float& v : x)
            v = values(rng);
        const auto tail =
            folded ? campplus_segpool::tail_divisor::kernel_size : campplus_segpool::tail_divisor::window_width;
        const float floor = folded ? 0.01f : 0.0f;
        const auto want = chatterbox_campplus::compute_xvector(m, plain, x.data(), T, floor, tail);
        for (const int threads : {1, 3}) {
            tiles.n_threads = threads;
            const auto got = chatterbox_campplus::compute_xvector(m, tiles, x.data(), T, floor, tail);
            const float error = difference(want, got);
            const bool fine = (int)got.size() == emb_dim && error < 2e-5f;
            std::printf("%s CAM++ %d%s, %d frames, %d threads: %.2g\n", fine ? "ok  " : "FAIL", emb_dim,
                        folded ? " folded" : "", T, threads, error);
            ok &= fine;
        }
    }
    return ok;
}

static bool test_voice_encoder(ggml_backend_t backend) {
    const int H = 256, mels = 40, frames = 160, step = 77;
    Weights w;
    cb_ve_model m;
    for (int l = 0; l < 3; l++) {
        const int in = l == 0 ? mels : H;
        m.lstm_ih_w[l] = w.add({in, 4 * H}, 0.0f, 1.5f / std::sqrt((float)in));
        m.lstm_hh_w[l] = w.add({H, 4 * H}, 0.0f, 1.5f / std::sqrt((float)H));
        m.lstm_ih_b[l] = w.add({4 * H}, 0.0f, 0.2f);
        m.lstm_hh_b[l] = w.add({4 * H}, 0.0f, 0.2f);
    }
    m.proj_w = w.add({H, H}, 0.0f, 0.2f);
    m.proj_b = w.add({H}, 0.0f, 0.1f);
    w.allocate(backend);

    bool ok = true;
    for (const int T : {50, 160, 700}) {
        std::uniform_real_distribution<float> values(0.0f, 1.0f);
        std::vector<float> mel((size_t)T * mels);
        for (float& v : mel)
            v = values(rng);
        std::vector<uint8_t> meta;
        int n = 0;
        const auto one = chatterbox_ve::compute_partial_embeds(m, nullptr, meta, mel.data(), T, n, 1);
        const auto many = chatterbox_ve::compute_partial_embeds(m, nullptr, meta, mel.data(), T, n, 3);
        std::vector<float> want;
        for (int p = 0; p < n; p++) {
            std::vector<float> x((size_t)frames * mels, 0.0f);
            for (int t = 0; t < frames && p * step + t < T; t++)
                std::copy_n(&mel[(size_t)(p * step + t) * mels], mels, &x[(size_t)t * mels]);
            for (int l = 0; l < 3; l++) {
                const int in = l == 0 ? mels : H;
                const float *wi = (float*)m.lstm_ih_w[l]->data, *wh = (float*)m.lstm_hh_w[l]->data;
                const float *bi = (float*)m.lstm_ih_b[l]->data, *bh = (float*)m.lstm_hh_b[l]->data;
                std::vector<float> y((size_t)frames * H), h((size_t)H, 0.0f), c((size_t)H, 0.0f), gate((size_t)4 * H);
                for (int t = 0; t < frames; t++) {
                    for (int j = 0; j < 4 * H; j++) {
                        float a = bi[j], b = bh[j];
                        for (int k = 0; k < in; k++)
                            a += wi[j * in + k] * x[(size_t)t * in + k];
                        for (int k = 0; k < H; k++)
                            b += wh[j * H + k] * h[(size_t)k];
                        gate[(size_t)j] = a + b;
                    }
                    auto sigmoid = [&](int j) { return 1.0f / (1.0f + std::exp(-gate[(size_t)j])); };
                    for (int k = 0; k < H; k++) {
                        c[(size_t)k] =
                            sigmoid(H + k) * c[(size_t)k] + sigmoid(k) * std::tanh(gate[(size_t)(2 * H + k)]);
                        h[(size_t)k] = sigmoid(3 * H + k) * std::tanh(c[(size_t)k]);
                    }
                    std::copy(h.begin(), h.end(), &y[(size_t)t * H]);
                }
                x = y;
            }
            std::vector<float> e((size_t)H);
            double square = 0.0;
            for (int j = 0; j < H; j++) {
                float s = ((float*)m.proj_b->data)[j];
                for (int k = 0; k < H; k++)
                    s += ((float*)m.proj_w->data)[j * H + k] * x[(size_t)(frames - 1) * H + k];
                e[(size_t)j] = std::max(s, 0.0f);
                square += (double)e[(size_t)j] * (double)e[(size_t)j];
            }
            for (float v : e)
                want.push_back((float)(v / std::sqrt(square)));
        }
        const float error = difference(want, one);
        const bool fine = error < 1e-5f && one == many;
        std::printf("%s voice encoder, %d frames in %d windows: %.2g\n", fine ? "ok  " : "FAIL", T, n, error);
        ok &= fine;
    }
    return ok;
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    bool ok = test_campplus(backend, false, 192);
    ok &= test_campplus(backend, true, 512);
    ok &= test_voice_encoder(backend);
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
