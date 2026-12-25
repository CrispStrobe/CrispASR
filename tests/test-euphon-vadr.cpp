// test-euphon-vadr.cpp — Euphon VAD-R (issue #764).
//
// Without a model: a small network with random weights in the published GGUF
// layout. Its speech probabilities mean nothing, but the state must carry over
// exactly: any way of cutting the audio into calls gives the same result.
//
// With CRISPASR_MODEL_EUPHON_VADR=<euphon-vad-r-f32.gguf or -q8_0.gguf>: the
// outputs for samples/jfk.wav, with and without an audible agent, against the
// original ONNX model.

#include <catch2/catch_test_macros.hpp>

#include "crispasr.h"
#include "crispasr_vad.h"
#include "euphon_turns.h"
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
stream_ptr open_stream(const model_ptr& m, bool with_agent) {
    return stream_ptr(euphon_vadr_stream_new(m.get(), with_agent), euphon_vadr_stream_free);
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

void write_tiny_model(const std::string& path, int n_cross = 2, const char* arch = "euphon-vad-r",
                      int kv_out = 2 * kD) {
    gguf_context* f = gguf_init_empty();
    ggml_context* ctx = ggml_init({4 * 1024 * 1024, nullptr, false});
    gguf_set_val_str(f, "general.architecture", arch);
    gguf_set_val_u32(f, "euphon-vad-r.d_model", kD);
    gguf_set_val_u32(f, "euphon-vad-r.n_heads", kHeads);
    gguf_set_val_u32(f, "euphon-vad-r.n_channel_layers", 2);
    gguf_set_val_u32(f, "euphon-vad-r.n_cross_layers", (uint32_t)n_cross);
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
    for (int i = 0; i < n_cross; i++) {
        const std::string l = "cross_layers." + std::to_string(i) + ".";
        for (const char* n : {"ln_s", "ln_q", "ln_kv", "ln_f"})
            norm(l + n);
        attention(l + "self_att");
        attention(l + "cross_att");
        ff(l + "ff");
    }
    norm("ln_out");
    linear("heads.vad", kD, 1, 12.0f);
    linear("heads.eot", kD, 1, 12.0f);
    linear("heads.backchannel", kD, 1, 12.0f);
    linear("heads.barge_in", kD, 1, 12.0f);
    linear("heads.para", kD, 4, 12.0f);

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

using frames_t = std::vector<euphon_vadr_frame>;

float largest_difference(const frames_t& a, const frames_t& b) { // over all outputs
    REQUIRE(a.size() == b.size());
    const float *x = &a[0].vad, *y = &b[0].vad;
    float d = 0.0f;
    for (size_t i = 0; i < a.size() * sizeof(a[0]) / sizeof(float); i++) {
        REQUIRE(std::isfinite(x[i]));
        d = std::max(d, std::fabs(x[i] - y[i]));
    }
    return d;
}

frames_t score(const stream_ptr& st, const std::vector<float>& user, const float* agent, int n_threads = 2) {
    frames_t out(user.size() / kHop);
    REQUIRE(euphon_vadr_stream_push(st.get(), user.data(), agent, (int)out.size(), n_threads, out.data()) == 0);
    return out;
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

TEST_CASE("euphon: the cut into calls does not change the outputs", "[unit][euphon-vadr]") {
    const int n = 300; // more than one graph or the cache holds, and many times the window
    const std::vector<float> x = test_audio(n * kHop);
    std::vector<float> voice(x.rbegin(), x.rend());
    for (const int n_cross : {1, 2, 3}) {
        TempFile file("euphon-tiny.gguf");
        write_tiny_model(file.path, n_cross);
        const model_ptr model = open_model(file.path);
        REQUIRE(model);
        for (const bool with_agent : {false, true}) {
            INFO(n_cross << " cross layers, agent " << with_agent);
            const float* agent = with_agent ? voice.data() : nullptr;
            const stream_ptr a = open_stream(model, with_agent);
            const frames_t whole = score(a, x, agent);
            const auto range = std::minmax_element(whole.begin(), whole.end(),
                                                   [](const auto& p, const auto& q) { return p.vad < q.vad; });
            REQUIRE(range.second->vad - range.first->vad > 0.3f); // the comparison below can fail

            frames_t single((size_t)n), uneven((size_t)n);
            const stream_ptr b = open_stream(model, with_agent), c = open_stream(model, with_agent);
            int at = 0;
            for (int i = 0; i < n; i++) { // interleaved: their states are apart
                const size_t f = (size_t)i, g = (size_t)std::min(at, n - 1);
                REQUIRE(euphon_vadr_stream_push(b.get(), &x[f * kHop], agent ? agent + f * kHop : nullptr, 1, 1,
                                                &single[f]) == 0);
                const int k = std::min(1 + i * 5 % 13, n - at);
                REQUIRE(euphon_vadr_stream_push(c.get(), &x[g * kHop], agent ? agent + g * kHop : nullptr, k, 1,
                                                &uneven[g]) == 0);
                at += k;
            }
            REQUIRE(at == n);
            CHECK(largest_difference(whole, single) < 1e-4f);
            CHECK(largest_difference(whole, uneven) < 1e-4f);

            euphon_vadr_stream_reset(a.get());
            CHECK(largest_difference(whole, score(a, x, agent)) < 1e-6f);
        }

        // The shortcuts for a silent agent change nothing.
        const frames_t with = score(open_stream(model, true), x, nullptr);
        CHECK(largest_difference(with, score(open_stream(model, false), x, nullptr)) < 1e-4f);
        CHECK(largest_difference(with, score(open_stream(model, true), x, voice.data())) > 0.01f);
    }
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

    // The whisper_vad API and the functions on top of it take the same file,
    // also when its name does not tell what it is.
    TempFile renamed("speech.gguf");
    std::filesystem::copy_file(file.path, renamed.path);
    CHECK(crispasr_vad_model_is_euphon(renamed.path));
    const int m =
        crispasr_vad_segments(renamed.path.c_str(), x.data(), (int)x.size(), 16000, 0.0f, 60, 0, 1, false, &spans);
    CHECK(m > 0);
    crispasr_vad_free(spans);

    whisper_vad_context* ctx =
        whisper_vad_init_from_file_with_params(renamed.path.c_str(), whisper_vad_default_context_params());
    REQUIRE(ctx);
    REQUIRE(whisper_vad_detect_speech(ctx, x.data(), 1000)); // 3 frames and a part of one
    CHECK(whisper_vad_n_probs(ctx) == 4);
    whisper_vad_free(ctx);
    crispasr_vad_free_cache();
}

TEST_CASE("euphon: together with Silero", "[unit][euphon-vadr]") {
    const std::string silero = std::string(CRISPASR_SOURCE_DIR) + "/models/for-tests-silero-v6.2.0-ggml.bin";
    TempFile tiny("euphon+tiny.gguf"); // a "+" in the name of a single file
    write_tiny_model(tiny.path);
    const std::string both = silero + "+" + tiny.path;
    std::string a, b;
    REQUIRE(crispasr_vad_split_pair(both, &a, &b));
    CHECK((a == silero && b == tiny.path));
    REQUIRE(crispasr_vad_split_pair(tiny.path + "+" + silero, &a, &b));
    CHECK((a == silero && b == tiny.path));
    CHECK(crispasr_vad_model_is_euphon(tiny.path + "+" + silero));
    CHECK_FALSE(crispasr_vad_split_pair(tiny.path, nullptr, nullptr));
    CHECK_FALSE(crispasr_vad_split_pair(silero + "+" + silero, nullptr, nullptr));
    CHECK_FALSE(crispasr_vad_split_pair(tiny.path + "+" + tiny.path, nullptr, nullptr));

    using context = std::unique_ptr<whisper_vad_context, void (*)(whisper_vad_context*)>;
    auto open = [](const std::string& path) {
        return context(whisper_vad_init_from_file_with_params(path.c_str(), whisper_vad_default_context_params()),
                       whisper_vad_free);
    };
    auto probs = [](const context& c) {
        return std::vector<float>(whisper_vad_probs(c.get()),
                                  whisper_vad_probs(c.get()) + whisper_vad_n_probs(c.get()));
    };
    std::vector<float> x = read_wav16(std::string(CRISPASR_SOURCE_DIR) + "/samples/jfk.wav");
    x.resize(16000 * 6 + 100); // the last frame is a part of one
    const context s = open(silero), e = open(tiny.path), c = open(both);
    REQUIRE((s && e && c));
    REQUIRE(whisper_vad_detect_speech(s.get(), x.data(), (int)x.size()));
    REQUIRE(whisper_vad_detect_speech(e.get(), x.data(), (int)x.size()));
    REQUIRE(whisper_vad_detect_speech(c.get(), x.data(), (int)x.size()));
    const std::vector<float> ps = probs(s), pe = probs(e), whole = probs(c);
    REQUIRE(whole.size() == pe.size());
    CHECK(whole[0] == pe[0]); // no Silero window is complete yet
    float worst = 0.0f;
    for (size_t i = 1; i + 1 < whole.size(); i++)
        worst = std::max(worst, std::fabs(whole[i] - 0.5f * (pe[i] + ps[(i + 1) * kHop / 512 - 1])));
    CHECK(worst < 1e-5f);

    // In pieces, from a used context: the same.
    std::vector<float> pieces;
    for (int at = 0, k = 1; at < 300; at += k, k = std::min(1 + at * 5 % 13, 300 - at)) {
        REQUIRE(
            (at ? whisper_vad_detect_speech_continue : whisper_vad_detect_speech)(c.get(), &x[at * kHop], k * kHop));
        const std::vector<float> p = probs(c);
        pieces.insert(pieces.end(), p.begin(), p.end());
    }
    REQUIRE(pieces.size() == 300);
    worst = 0.0f;
    for (size_t i = 0; i < pieces.size(); i++)
        worst = std::max(worst, std::fabs(pieces[i] - whole[i]));
    CHECK(worst < 1e-4f);

    crispasr_vad_options opts;
    opts.threshold = 0.4f;
    opts.chunk_seconds = 0;
    bool failed = true;
    x.resize(300 * kHop);
    const auto want = crispasr_compute_vad_slices(x.data(), (int)x.size(), 16000, both.c_str(), opts, &failed);
    CHECK_FALSE(failed);
    REQUIRE_FALSE(want.empty());
    std::unique_ptr<crispasr_stream_vad, void (*)(crispasr_stream_vad*)> st(crispasr_stream_vad_new(),
                                                                            crispasr_stream_vad_free);
    std::vector<crispasr_audio_slice> got;
    for (size_t end = 0; end < x.size();) {
        end = std::min(end + 5000, x.size());
        REQUIRE(crispasr_stream_vad_slices(st.get(), x.data(), (int)end, 0, 0, 16000, both.c_str(), opts, got));
    }
    REQUIRE(got.size() == want.size());
    CHECK(got.front().start == want.front().start);
    CHECK(got.back().end == want.back().end);

    // Turn-taking uses the Euphon part.
    crispasr_turns* turns = crispasr_turns_open(both.c_str(), 1);
    CHECK(turns);
    crispasr_turns_free(turns);
    crispasr_compute_vad_slices(x.data(), (int)x.size(), 16000, (both + "x").c_str(), opts, &failed);
    CHECK(failed);
    crispasr_vad_free_cache();
}

TEST_CASE("euphon: turn-taking rules", "[unit][euphon-vadr]") {
    euphon_turns turns;
    turns.config.eot_min_silence_ms = 600;
    std::deque<crispasr_turn_event> events;
    // vad, eot, backchannel, barge_in for a time, with or without the agent
    auto run = [&](double seconds, euphon_vadr_frame f, bool agent) {
        for (int i = 0; i < (int)std::lround(seconds * 50); i++)
            turns.step(f, agent, events);
        std::vector<int> types;
        for (const auto& e : events)
            types.push_back(e.type);
        events.clear();
        return types;
    };
    using V = std::vector<int>;
    const euphon_vadr_frame speech{0.9f, 0, 0, 0, 0, 0, 0, 0}, silence{0.1f, 0, 0, 0, 0, 0, 0, 0},
        done{0.1f, 0.8f, 0, 0, 0, 0, 0, 0}, react{0.9f, 0, 0.7f, 0, 0, 0, 0, 0}, stop{0.9f, 0, 0, 0.9f, 0, 0, 0, 0},
        laugh{0.1f, 0, 0, 0, 0.9f, 0, 0, 0};

    CHECK(run(1.0, silence, false).empty());
    CHECK(run(0.04, speech, false).empty()); // too short
    CHECK(run(0.1, silence, false).empty());
    CHECK(run(1.0, react, false) == V{CRISPASR_TURN_SPEECH_START}); // too early for a reaction
    CHECK(run(2.0, react, false) == V{CRISPASR_TURN_BACKCHANNEL});
    CHECK(run(0.5, done, false) == V{CRISPASR_TURN_SPEECH_END}); // not silent for long enough
    CHECK(run(0.2, done, false) == V{CRISPASR_TURN_END_OF_TURN});
    CHECK(run(1.0, silence, false) == V{CRISPASR_TURN_FILLER});

    CHECK(run(1.0, silence, true).empty());
    CHECK(run(0.5, speech, true) == V{CRISPASR_TURN_SPEECH_START});
    CHECK_FALSE(turns.turn_open());
    CHECK(run(3.0, done, true) == V{CRISPASR_TURN_SPEECH_END, CRISPASR_TURN_USER_BACKCHANNEL}); // no turn, no end
    CHECK(run(0.5, stop, true) == V{CRISPASR_TURN_SPEECH_START, CRISPASR_TURN_BARGE_IN});
    CHECK(turns.turn_open());
    CHECK(run(1.0, done, false) == V{CRISPASR_TURN_SPEECH_END, CRISPASR_TURN_END_OF_TURN});
    CHECK(run(0.3, laugh, true) == V{CRISPASR_TURN_USER_LAUGH});

    CHECK_FALSE(turns.turn_open());
    CHECK(run(0.5, speech, true) == V{CRISPASR_TURN_SPEECH_START});
    CHECK(run(0.1, speech, false).empty()); // the agent stops: now it is a turn
    CHECK(turns.turn_open());
    turns.close();
    CHECK(run(3.0, done, false) == V{CRISPASR_TURN_SPEECH_END});

    run(0.5, speech, false);
    for (int i = 0; i < 100; i++)
        turns.step(silence, false, events);
    REQUIRE(events.size() == 2);
    CHECK(events[1].type == CRISPASR_TURN_END_OF_TURN);
    CHECK(events[1].by_timeout == 1);
    CHECK(std::fabs(events[1].time_s - events[1].at_s - 1.5) < 1e-6);
    CHECK_FALSE(turns.config.set("no_such_option", 1));
}

TEST_CASE("euphon: crispasr_turns_*", "[unit][euphon-vadr]") {
    TempFile file("euphon-tiny.gguf");
    write_tiny_model(file.path);
    const std::vector<float> x = test_audio(16000 * 6), agent(x.rbegin(), x.rend());
    using turns_ptr = std::unique_ptr<crispasr_turns, void (*)(crispasr_turns*)>;
    const turns_ptr t(crispasr_turns_open(file.path.c_str(), 1), crispasr_turns_free);
    REQUIRE(t);
    CHECK(crispasr_turns_open("/no/such/euphon.gguf", 1) == nullptr);
    CHECK(crispasr_turns_set_option(t.get(), "vad_min_on_ms", 20) == 0);
    CHECK(crispasr_turns_set_option(t.get(), "typo", 20) == -1);

    auto run = [&](size_t chunk) {
        std::vector<crispasr_turn_event> events;
        crispasr_turn_event e;
        for (size_t i = 0; i < x.size(); i += chunk) {
            const int n = (int)std::min(chunk, x.size() - i);
            REQUIRE(crispasr_turns_push(t.get(), &x[i], &agent[i], n) >= 0);
            while (crispasr_turns_next(t.get(), &e) == 1)
                events.push_back(e);
        }
        return events;
    };
    const auto a = run(x.size());
    crispasr_turn_probs p, q;
    CHECK(crispasr_turns_get_probs(t.get(), &p) == 0);
    crispasr_turns_reset(t.get());
    const auto b = run(777); // not a whole number of frames
    CHECK(crispasr_turns_get_probs(t.get(), &q) == 0);
    CHECK(std::fabs(p.vad - q.vad) < 1e-4f);
    REQUIRE(!a.empty());
    REQUIRE(a.size() == b.size());
    for (size_t i = 0; i < a.size(); i++) {
        CHECK(a[i].type == b[i].type);
        CHECK(a[i].time_s == b[i].time_s);
    }
    CHECK(crispasr_turns_push(t.get(), nullptr, nullptr, 5) == -1);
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
    write_tiny_model(other.path, 1, "llama");
    CHECK_FALSE(open_model(other.path));
    write_tiny_model(shape.path, 1, "euphon-vad-r", kD);
    CHECK_FALSE(open_model(shape.path));
    CHECK(crispasr_vad_segments(missing.path.c_str(), x.data(), (int)x.size(), 16000, 0, 0, 0, 1, false, &spans) == -2);
}

TEST_CASE("euphon: jfk.wav against the original model", "[live][euphon-vadr]") {
    const char* path = std::getenv("CRISPASR_MODEL_EUPHON_VADR");
    if (!path || !*path)
        SKIP("set CRISPASR_MODEL_EUPHON_VADR to a published Euphon VAD-R GGUF");
    const model_ptr model = open_model(path);
    REQUIRE(model);
    const std::vector<float> x = read_wav16(std::string(CRISPASR_SOURCE_DIR) + "/samples/jfk.wav");
    const frames_t p = score(open_stream(model, false), x, nullptr);

    // euphon-vad-r.onnx (fp32) of tetiai/euphon-vad-r, the agent silent, every 25th frame.
    const float want[] = {0.008613f, 0.998365f, 0.995336f, 0.998801f, 0.990922f, 0.039316f, 0.007168f, 0.988098f,
                          0.432154f, 0.054052f, 0.035970f, 0.971568f, 0.964872f, 0.998975f, 0.883173f, 0.976463f,
                          0.018078f, 0.992971f, 0.999815f, 0.999579f, 0.995382f, 0.313694f};
    const bool f32 = std::string(path).find("f32") != std::string::npos;
    for (size_t i = 0; i < std::size(want); i++) {
        INFO("frame " << i * 25);
        CHECK(std::fabs(p[i * 25].vad - want[i]) < (f32 ? 1e-4f : 0.05f));
    }

    // The same clip as the user's voice and, backwards, as the agent's: vad, eot,
    // backchannel, barge_in, para[4] at every 50th frame.
    const float both[][8] = {
        {0.005587f, 0.309260f, 0.033577f, 0.237680f, 0.002357f, 0.001260f, 0.003948f, 0.000785f},
        {0.994045f, 0.113926f, 0.083209f, 0.915229f, 0.016682f, 0.090013f, 0.000322f, 0.020344f},
        {0.992623f, 0.206486f, 0.107711f, 0.754908f, 0.019042f, 0.106172f, 0.000364f, 0.004100f},
        {0.011779f, 0.703645f, 0.123643f, 0.582244f, 0.006797f, 0.010195f, 0.000507f, 0.001662f},
        {0.651045f, 0.226916f, 0.049923f, 0.681010f, 0.012026f, 0.091698f, 0.001590f, 0.017130f},
        {0.136734f, 0.553330f, 0.054826f, 0.439151f, 0.004440f, 0.014169f, 0.001959f, 0.004109f},
        {0.972844f, 0.278762f, 0.193844f, 0.987054f, 0.032537f, 0.207656f, 0.011348f, 0.013421f},
        {0.961539f, 0.402446f, 0.094304f, 0.882393f, 0.004641f, 0.002570f, 0.001878f, 0.000487f},
        {0.002748f, 0.652974f, 0.223972f, 0.213245f, 0.004615f, 0.006271f, 0.001638f, 0.000959f},
        {0.995610f, 0.262238f, 0.046090f, 0.952082f, 0.003400f, 0.008072f, 0.001109f, 0.000813f},
        {0.993016f, 0.474549f, 0.094254f, 0.213211f, 0.003502f, 0.003337f, 0.003277f, 0.000767f},
    };
    const std::vector<float> agent(x.rbegin(), x.rend());
    const frames_t q = score(open_stream(model, true), x, agent.data());
    for (size_t i = 0; i < std::size(both); i++) {
        for (int k = 0; k < 8; k++) {
            INFO("frame " << i * 50 << ", output " << k);
            CHECK(std::fabs((&q[i * 50].vad)[k] - both[i][k]) < (f32 ? 1e-4f : 0.08f));
        }
    }
}
