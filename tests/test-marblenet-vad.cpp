// test-marblenet-vad.cpp: MarbleNet VAD against a plain calculation of the same network, and what every VAD does with a
// file it cannot use.
//
// Without a model: a small network with random weights in the published GGUF layout. The calculation here follows NeMo's
// FilterbankFeatures and JasperBlock, without ggml or an FFT.
//
// With CRISPASR_MODEL_MARBLENET_VAD=<marblenet-vad-r2.gguf>: samples/jfk.wav against the original weights in PyTorch.

#include <catch2/catch_test_macros.hpp>

#include "crispasr_vad.h"
#include "marblenet_vad.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using vec = std::vector<float>;
using context_ptr = std::unique_ptr<marblenet_vad_context, void (*)(marblenet_vad_context*)>;

struct TempDir {
    fs::path path;
    TempDir() : path(fs::temp_directory_path() / ("marblenet-" + std::to_string(std::random_device{}()))) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

constexpr int kMels = 4, kFft = 32, kWin = 20, kHop = 8, kFreqs = kFft / 2 + 1;

struct Block {
    int filters, kernel, stride, dilation, repeat;
    bool residual, separable;
};
const Block kBlocks[] = {
    {8, 3, 2, 1, 1, false, true},
    {6, 5, 1, 1, 2, true, true},
    {8, 3, 1, 2, 1, false, true},
    {8, 1, 1, 1, 1, false, false},
};

// Writes the model and returns its weights by name.
std::map<std::string, vec> write_model(const std::string& path, bool with_eps = true) {
    std::map<std::string, vec> weights;
    gguf_context* f = gguf_init_empty();
    ggml_context* ctx = ggml_init({1024 * 1024, nullptr, false});
    std::mt19937 rng(7);
    auto tensor = [&](const std::string& name, std::vector<int64_t> ne, float mean, float dev) {
        ggml_tensor* t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int)ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        std::normal_distribution<float> dist(mean, dev);
        std::generate_n((float*)t->data, ggml_nelements(t), [&] { return dist(rng); });
        if (name == "mel_filters")
            std::for_each_n((float*)t->data, ggml_nelements(t), [](float& v) { v = std::fabs(v); });
        weights[name] = vec((float*)t->data, (float*)t->data + ggml_nelements(t));
        gguf_add_tensor(f, t);
    };
    gguf_set_val_str(f, "general.architecture", "marblenet_vad");
    gguf_set_val_u32(f, "marblenet.n_mels", kMels);
    gguf_set_val_u32(f, "marblenet.n_fft", kFft);
    gguf_set_val_u32(f, "marblenet.win_length", kWin);
    gguf_set_val_u32(f, "marblenet.hop_length", kHop);
    gguf_set_val_u32(f, "marblenet.n_blocks", (uint32_t)std::size(kBlocks));
    if (with_eps)
        gguf_set_val_f32(f, "marblenet.batch_norm_eps", 1e-3f);
    tensor("mel_filters", {kFreqs, kMels}, 0.0f, 0.3f);
    tensor("mel_window", {kWin}, 0.5f, 0.2f);
    int in = kMels;
    for (int i = 0; i < (int)std::size(kBlocks); i++) {
        const Block& b = kBlocks[i];
        const std::string kv = "marblenet.block." + std::to_string(i) + ".", enc = "enc." + std::to_string(i) + ".";
        gguf_set_val_u32(f, (kv + "filters").c_str(), b.filters);
        gguf_set_val_u32(f, (kv + "kernel").c_str(), b.kernel);
        gguf_set_val_u32(f, (kv + "stride").c_str(), b.stride);
        gguf_set_val_u32(f, (kv + "dilation").c_str(), b.dilation);
        gguf_set_val_u32(f, (kv + "repeat").c_str(), b.repeat);
        gguf_set_val_u32(f, (kv + "residual").c_str(), b.residual);
        gguf_set_val_u32(f, (kv + "separable").c_str(), b.separable);
        int c = in;
        for (int s = 0; s < b.repeat; s++) {
            const std::string sub = enc + "sub." + std::to_string(s) + ".";
            if (b.separable)
                tensor(sub + "dw.weight", {b.kernel, 1, c}, 0.0f, 0.5f);
            tensor(sub + "pw.weight", {1, c, b.filters}, 0.0f, 0.5f);
            tensor(sub + "pw.bias", {b.filters}, 0.0f, 0.3f);
            c = b.filters;
        }
        if (b.residual) {
            tensor(enc + "res.weight", {1, in, b.filters}, 0.0f, 0.5f);
            tensor(enc + "res.bias", {b.filters}, 0.0f, 0.3f);
        }
        in = b.filters;
    }
    tensor("decoder.weight", {in, 2}, 0.0f, 0.3f);
    tensor("decoder.bias", {2}, 0.0f, 0.3f);
    REQUIRE(gguf_write_to_file(f, path.c_str(), false));
    gguf_free(f);
    ggml_free(ctx);
    return weights;
}

using channels = std::vector<vec>; // [channel][frame]

channels depthwise(const channels& x, const vec& w, const Block& b) {
    const int T = (int)x[0].size(), pad = b.dilation * (b.kernel - 1) / 2;
    channels y(x.size(), vec((size_t)(T - 1) / b.stride + 1));
    for (size_t c = 0; c < x.size(); c++)
        for (int t = 0; t < (int)y[c].size(); t++)
            for (int k = 0; k < b.kernel; k++) {
                const int at = t * b.stride - pad + k * b.dilation;
                if (at >= 0 && at < T)
                    y[c][t] += w[c * b.kernel + k] * x[c][at];
            }
    return y;
}

channels linear(const channels& x, const vec& w, const vec& bias) {
    channels y(bias.size(), vec(x[0].size()));
    for (size_t o = 0; o < bias.size(); o++)
        for (size_t t = 0; t < x[0].size(); t++) {
            y[o][t] = bias[o];
            for (size_t c = 0; c < x.size(); c++)
                y[o][t] += w[o * x.size() + c] * x[c][t];
        }
    return y;
}

void relu(channels& x) {
    for (vec& c : x)
        for (float& v : c)
            v = std::max(v, 0.0f);
}

vec reference(std::map<std::string, vec>& w, const vec& pcm) {
    const int T = (int)pcm.size() / kHop;
    channels h(kMels, vec(T));
    for (int t = 0; t < T; t++)
        for (int m = 0; m < kMels; m++) {
            double sum = 0.0;
            for (int f = 0; f < kFreqs; f++) {
                double re = 0.0, im = 0.0;
                for (int i = 0; i < kWin; i++) { // the window's middle is at sample t * kHop
                    const int at = t * kHop - kWin / 2 + i;
                    if (at < 0 || at >= (int)pcm.size())
                        continue;
                    const double v = (pcm[at] - (at ? 0.97 * pcm[at - 1] : 0.0)) * w["mel_window"][i];
                    re += v * std::cos(2.0 * 3.14159265358979 * f * i / kFft);
                    im += v * std::sin(2.0 * 3.14159265358979 * f * i / kFft);
                }
                sum += (re * re + im * im) * w["mel_filters"][m * kFreqs + f];
            }
            h[m][t] = (float)std::log(sum + std::pow(2.0, -24));
        }
    for (int i = 0; i < (int)std::size(kBlocks); i++) {
        const Block& b = kBlocks[i];
        const std::string enc = "enc." + std::to_string(i) + ".";
        const channels in = h;
        for (int s = 0; s < b.repeat; s++) {
            const std::string sub = enc + "sub." + std::to_string(s) + ".";
            if (s)
                relu(h);
            if (b.separable)
                h = depthwise(h, w[sub + "dw.weight"], b);
            h = linear(h, w[sub + "pw.weight"], w[sub + "pw.bias"]);
        }
        if (b.residual) {
            const channels res = linear(in, w[enc + "res.weight"], w[enc + "res.bias"]);
            for (size_t c = 0; c < h.size(); c++)
                for (size_t t = 0; t < h[c].size(); t++)
                    h[c][t] += res[c][t];
        }
        relu(h);
    }
    const channels logits = linear(h, w["decoder.weight"], w["decoder.bias"]);
    vec p(logits[0].size());
    for (size_t t = 0; t < p.size(); t++)
        p[t] = 1.0f / (1.0f + std::exp(logits[0][t] - logits[1][t]));
    return p;
}

} // namespace

TEST_CASE("marblenet: a small network against a plain calculation", "[unit][marblenet-vad]") {
    TempDir dir;
    const std::string path = (dir.path / "marblenet.gguf").string();
    auto weights = write_model(path);
    const context_ptr ctx(marblenet_vad_init(path.c_str()), marblenet_vad_free);
    REQUIRE(ctx);
    std::mt19937 rng(8);
    std::normal_distribution<float> noise(0.0f, 0.1f);
    for (const int n : {kHop, 5 * kHop + 3, 400}) {
        vec pcm((size_t)n);
        for (int i = 0; i < n; i++)
            pcm[i] = noise(rng) + 0.4f * std::sin(0.3f * i);
        const vec want = reference(weights, pcm);
        const float* p = nullptr;
        INFO(n << " samples");
        REQUIRE(marblenet_vad_probs(ctx.get(), pcm.data(), n, &p) == (int)want.size());
        float worst = 0.0f;
        for (size_t t = 0; t < want.size(); t++)
            worst = std::max(worst, std::fabs(p[t] - want[t]));
        CHECK(worst < 2e-3f); // the depthwise kernels are F16
        const auto [lo, hi] = std::minmax_element(want.begin(), want.end());
        if (n == 400)
            CHECK(*hi - *lo > 0.1f); // not a constant
    }
    const float* p = nullptr;
    const vec less(kHop - 1);
    CHECK(marblenet_vad_probs(ctx.get(), less.data(), (int)less.size(), &p) == 0);
}

TEST_CASE("marblenet: files with the wrong BatchNorm are refused", "[unit][marblenet-vad]") {
    TempDir dir;
    const std::string path = (dir.path / "marblenet.gguf").string();
    write_model(path, false);
    CHECK(marblenet_vad_init(path.c_str()) == nullptr);
}

TEST_CASE("vad: every detector reports a file it cannot use", "[unit][marblenet-vad]") {
    TempDir dir;
    const vec pcm(16000, 0.0f);
    const std::string whole = (dir.path / "whole.gguf").string();
    write_model(whole);
    // One name per detector: they are told apart by it.
    for (const char* name :
         {"marblenet-vad.gguf", "firered-vad.gguf", "whisper-vad-asmr.gguf", "euphon-vad-r.gguf", "ggml-silero.bin"}) {
        for (const char* kind : {"missing", "zeros", "cut off"}) {
            const fs::path path = dir.path / name;
            fs::remove(path);
            if (kind == std::string("zeros")) {
                std::ofstream(path, std::ios::binary) << std::string(4096, '\0');
            } else if (kind == std::string("cut off")) {
                fs::copy_file(whole, path);
                fs::resize_file(path, fs::file_size(path) - 200);
            }
            INFO(name << ", " << kind);
            bool failed = false;
            const auto slices =
                crispasr_compute_vad_slices(pcm.data(), (int)pcm.size(), 16000, path.string().c_str(), {}, &failed);
            CHECK(failed);
            CHECK(slices.empty());
        }
    }
    crispasr_vad_free_cache();
}

TEST_CASE("marblenet: jfk.wav against the original model", "[live][marblenet-vad]") {
    const char* path = std::getenv("CRISPASR_MODEL_MARBLENET_VAD");
    if (!path || !*path)
        SKIP("set CRISPASR_MODEL_MARBLENET_VAD to run");
    const context_ptr ctx(marblenet_vad_init(path), marblenet_vad_free);
    REQUIRE(ctx);
    std::ifstream f(CRISPASR_SOURCE_DIR "/samples/jfk.wav", std::ios::binary);
    const std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t header = raw.size() - 2 * 176000;
    vec pcm(176000);
    for (size_t i = 0; i < pcm.size(); i++)
        pcm[i] = (float)(int16_t)((uint8_t)raw[header + 2 * i] | (uint8_t)raw[header + 2 * i + 1] << 8) / 32768.0f;
    const float* p = nullptr;
    REQUIRE(marblenet_vad_probs(ctx.get(), pcm.data(), (int)pcm.size(), &p) == 550);
    // Every 25th frame.
    const float want[] = {0.0171f, 0.9938f, 0.9982f, 0.9974f, 0.9516f, 0.0176f, 0.0216f, 0.9811f,
                          0.9595f, 0.1669f, 0.0473f, 0.9969f, 0.9991f, 0.9989f, 0.9980f, 0.9590f,
                          0.2694f, 0.9896f, 0.9985f, 0.9986f, 0.9960f, 0.8355f};
    for (size_t i = 0; i < std::size(want); i++) {
        INFO("frame " << 25 * i);
        CHECK(std::fabs(p[25 * i] - want[i]) < 0.01f);
    }
}
