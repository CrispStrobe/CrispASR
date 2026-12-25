// test-euphon-vadr.cpp — Euphon VAD-R (issue #764).
//
// Without a model: a small network with random weights in the published GGUF
// layout. Its speech probabilities mean nothing, but the state must carry over
// exactly: any way of cutting the audio into calls gives the same result.
//
// With CRISPASR_MODEL_EUPHON_VADR=<euphon-vad-r-f32.gguf or -q8_0.gguf>: the
// speech probabilities of samples/jfk.wav against the original ONNX model.

#include <catch2/catch_test_macros.hpp>

#include "crispasr.h"
#include "crispasr_vad.h"
#include "euphon_vadr.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kHop = EUPHON_VADR_HOP;
constexpr int kD = 16, kHeads = 2, kWindow = 9, kMem = 4, kWidth = 24;

using model_ptr = std::unique_ptr<euphon_vadr_model, void (*)(euphon_vadr_model*)>;
using stream_ptr = std::unique_ptr<euphon_vadr_stream, void (*)(euphon_vadr_stream*)>;

model_ptr open_model(const std::string& path) {
    return model_ptr(euphon_vadr_init(path.c_str()), euphon_vadr_free);
}
stream_ptr open_stream(const model_ptr& m) {
    return stream_ptr(euphon_vadr_stream_new(m.get()), euphon_vadr_stream_free);
}

struct TempFile {
    std::string path;
    explicit TempFile(const std::string& name)
        : path((std::filesystem::temp_directory_path() / (std::to_string(std::random_device{}()) + "-" + name))
                   .string()) {}
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void write_tiny_model(const std::string& path, const char* arch = "euphon-vad-r", int kv_out = 2 * kD) {
    gguf_context* f = gguf_init_empty();
    ggml_context* ctx = ggml_init({4 * 1024 * 1024, nullptr, false});
    gguf_set_val_str(f, "general.architecture", arch);
    gguf_set_val_u32(f, "euphon-vad-r.d_model", kD);
    gguf_set_val_u32(f, "euphon-vad-r.n_heads", kHeads);
    gguf_set_val_u32(f, "euphon-vad-r.n_channel_layers", 2);
    gguf_set_val_u32(f, "euphon-vad-r.n_cross_layers", 1);
    gguf_set_val_u32(f, "euphon-vad-r.window", kWindow);
    gguf_set_val_u32(f, "euphon-vad-r.memory_dim", kMem);
    const float taus[2] = {0.1f, 2.0f};
    gguf_set_arr_data(f, "euphon-vad-r.memory_taus_s", GGUF_TYPE_FLOAT32, taus, 2);

    std::mt19937 rng(764);
    auto tensor = [&](const std::string& name, int64_t ne0, int64_t ne1, float mean, float dev) {
        ggml_tensor* t =
            ne1 == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        std::normal_distribution<float> dist(mean, dev);
        std::generate_n((float*)t->data, ggml_nelements(t), [&] { return dist(rng); });
        gguf_add_tensor(f, t);
    };
    auto linear = [&](const std::string& n, int in, int out, float gain = 1.0f) {
        // [in, 1] is written as one dimension, as a converter may do.
        tensor(n + ".weight", in, out, 0.0f, gain / std::sqrt((float)in));
        tensor(n + ".bias", out, 1, 0.0f, 0.1f);
    };
    auto norm = [&](const std::string& n) {
        tensor(n + ".weight", kD, 1, 1.0f, 0.1f);
        tensor(n + ".bias", kD, 1, 0.0f, 0.1f);
    };
    auto attention = [&](const std::string& n) {
        linear(n + ".q", kD, kD, 2.0f);
        linear(n + ".kv", kD, kv_out, 2.0f);
        linear(n + ".o", kD, kD);
    };
    auto ff = [&](const std::string& n) {
        linear(n + ".net.0", kD, kWidth);
        linear(n + ".net.3", kWidth, kD);
    };
    linear("in_proj.0", 163, kD, 4.0f);
    linear("in_proj.2", kD, kD);
    tensor("channel_emb", kD, 2, 0.0f, 0.3f);
    for (const std::string n : {"channel_layers.0.", "channel_layers.1."}) {
        norm(n + "ln1");
        attention(n + "att");
        norm(n + "ln2");
        ff(n + "ff");
    }
    linear("mem_in", 2 * kD, kMem);
    linear("mem_out", 2 * kMem, kD);
    for (const char* n : {"ln_s", "ln_q", "ln_kv", "ln_f"})
        norm(std::string("cross_layers.0.") + n);
    attention("cross_layers.0.self_att");
    attention("cross_layers.0.cross_att");
    ff("cross_layers.0.ff");
    norm("ln_out");
    linear("heads.vad", kD, 1, 12.0f);

    const bool written = gguf_write_to_file(f, path.c_str(), /*only_meta=*/false);
    gguf_free(f);
    ggml_free(ctx);
    REQUIRE(written);
}

// Tone bursts and noise of changing level.
std::vector<float> test_audio(int n_samples) {
    std::mt19937 rng(1);
    std::normal_distribution<float> noise;
    std::vector<float> x((size_t)n_samples);
    for (int i = 0; i < n_samples; i++) {
        const float t = (float)i / 16000.0f;
        const bool on = std::fmod(t, 1.7f) < 0.8f;
        x[(size_t)i] = (on ? 0.3f * std::sin(6.2831853f * (140.0f + 40.0f * std::floor(t)) * t) : 0.0f) +
                       0.01f * (1.0f + std::sin(t)) * noise(rng);
    }
    return x;
}

float largest_difference(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        REQUIRE(std::isfinite(a[i]));
        d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

std::vector<float> read_wav16(const std::string& path) { // mono PCM16 with a 44-byte header or more
    std::ifstream f(path, std::ios::binary);
    std::string s((std::istreambuf_iterator<char>(f)), {});
    const size_t data = s.find("data");
    REQUIRE(data != std::string::npos);
    std::vector<float> x;
    for (size_t i = data + 8; i + 1 < s.size(); i += 2)
        x.push_back((float)(int16_t)((uint8_t)s[i] | (uint8_t)s[i + 1] << 8) / 32768.0f);
    return x;
}

} // namespace

TEST_CASE("euphon: the cut into calls does not change the probabilities", "[unit][euphon-vadr]") {
    TempFile file("euphon-tiny.gguf");
    write_tiny_model(file.path);
    const model_ptr model = open_model(file.path);
    REQUIRE(model);

    const int n = 300; // more than one graph holds, and many times the window
    const std::vector<float> x = test_audio(n * kHop);
    std::vector<float> whole((size_t)n);
    const stream_ptr a = open_stream(model);
    REQUIRE(euphon_vadr_stream_push(a.get(), x.data(), n, 2, whole.data()) == 0);
    const auto range = std::minmax_element(whole.begin(), whole.end());
    REQUIRE(*range.second - *range.first > 0.5f); // the comparison below can fail

    std::vector<float> single((size_t)n), uneven((size_t)n);
    const stream_ptr b = open_stream(model), c = open_stream(model); // interleaved: their states are apart
    int at = 0;
    for (int i = 0; i < n; i++) {
        REQUIRE(euphon_vadr_stream_push(b.get(), &x[(size_t)i * kHop], 1, 1, &single[(size_t)i]) == 0);
        const int k = std::min(1 + i * 5 % 13, n - at);
        REQUIRE(euphon_vadr_stream_push(c.get(), &x[(size_t)std::min(at, n - 1) * kHop], k, 1,
                                        &uneven[(size_t)std::min(at, n - 1)]) == 0);
        at += k;
    }
    REQUIRE(at == n);
    CHECK(largest_difference(whole, single) < 1e-4f);
    CHECK(largest_difference(whole, uneven) < 1e-4f);

    euphon_vadr_stream_reset(a.get());
    std::vector<float> again((size_t)n);
    REQUIRE(euphon_vadr_stream_push(a.get(), x.data(), n, 2, again.data()) == 0);
    CHECK(largest_difference(whole, again) < 1e-6f);
}

TEST_CASE("euphon: a live stream gets the slices of the whole recording", "[unit][euphon-vadr]") {
    TempFile file("Euphon-tiny.gguf");
    write_tiny_model(file.path);
    CHECK(crispasr_vad_model_is_euphon(file.path));
    CHECK_FALSE(crispasr_vad_model_is_euphon("/models/euphon/ggml-silero-v6.3.0.bin"));

    const std::vector<float> x = test_audio(16000 * 12);
    crispasr_vad_options opts;
    opts.min_speech_duration_ms = 60;
    opts.chunk_seconds = 0;
    opts.n_threads = 1;
    opts.post_merge_policy = crispasr_vad_post_merge_policy::streaming_json; // keep the short gaps apart
    bool failed = true;
    const auto want = crispasr_compute_vad_slices(x.data(), (int)x.size(), 16000, file.path.c_str(), opts, &failed);
    REQUIRE_FALSE(failed);
    REQUIRE(want.size() > 1);

    std::unique_ptr<crispasr_stream_vad, void (*)(crispasr_stream_vad*)> st(crispasr_stream_vad_new(),
                                                                            crispasr_stream_vad_free);
    std::vector<crispasr_audio_slice> got;
    for (size_t end = 0; end < x.size();) {
        end = std::min(end + 5000, x.size()); // not a whole number of frames
        REQUIRE(crispasr_stream_vad_slices(st.get(), x.data(), (int)end, 0, 0, 16000, file.path.c_str(), opts, got));
    }
    REQUIRE(got.size() == want.size());
    for (size_t i = 0; i < got.size(); i++) {
        CHECK(got[i].start == want[i].start);
        CHECK(got[i].end == want[i].end);
    }

    float* spans = nullptr;
    const int n =
        crispasr_vad_slices(file.path.c_str(), x.data(), (int)x.size(), 16000, 0.0f, 60, 0, 0, 0.0f, 1, &spans);
    CHECK(n > 0);
    crispasr_vad_free(spans);
    crispasr_vad_free_cache();
}

TEST_CASE("euphon: unusable files are reported", "[unit][euphon-vadr]") {
    const std::vector<float> x = test_audio(16000);
    float* spans = nullptr;
    TempFile missing("euphon-missing.gguf");
    CHECK(crispasr_vad_slices(missing.path.c_str(), x.data(), (int)x.size(), 16000, 0, 0, 0, 0, 0, 1, &spans) == -3);

    std::unique_ptr<crispasr_stream_vad, void (*)(crispasr_stream_vad*)> st(crispasr_stream_vad_new(),
                                                                            crispasr_stream_vad_free);
    std::vector<crispasr_audio_slice> got;
    CHECK_FALSE(
        crispasr_stream_vad_slices(st.get(), x.data(), (int)x.size(), 0, 0, 16000, missing.path.c_str(), {}, got));

    TempFile other("euphon-arch.gguf"), shape("euphon-shape.gguf");
    write_tiny_model(other.path, "llama");
    CHECK_FALSE(open_model(other.path));
    write_tiny_model(shape.path, "euphon-vad-r", kD);
    CHECK_FALSE(open_model(shape.path));
}

TEST_CASE("euphon: jfk.wav against the original model", "[live][euphon-vadr]") {
    const char* path = std::getenv("CRISPASR_MODEL_EUPHON_VADR");
    if (!path || !*path)
        SKIP("set CRISPASR_MODEL_EUPHON_VADR to a published Euphon VAD-R GGUF");
    const model_ptr model = open_model(path);
    REQUIRE(model);
    const std::vector<float> x = read_wav16(std::string(CRISPASR_SOURCE_DIR) + "/samples/jfk.wav");
    std::vector<float> p(x.size() / kHop);
    const stream_ptr st = open_stream(model);
    REQUIRE(euphon_vadr_stream_push(st.get(), x.data(), (int)p.size(), 2, p.data()) == 0);

    // euphon-vad-r.onnx (fp32) of tetiai/euphon-vad-r, the agent silent, every 25th frame.
    const float want[] = {0.008613f, 0.998365f, 0.995336f, 0.998801f, 0.990922f, 0.039316f, 0.007168f, 0.988098f,
                          0.432154f, 0.054052f, 0.035970f, 0.971568f, 0.964872f, 0.998975f, 0.883173f, 0.976463f,
                          0.018078f, 0.992971f, 0.999815f, 0.999579f, 0.995382f, 0.313694f};
    const bool f32 = std::string(path).find("f32") != std::string::npos;
    for (size_t i = 0; i < std::size(want); i++) {
        INFO("frame " << i * 25);
        CHECK(std::fabs(p[i * 25] - want[i]) < (f32 ? 1e-4f : 0.05f));
    }
}
