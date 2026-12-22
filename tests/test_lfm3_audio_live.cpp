// LFM3-Audio integration test (#743) — ASR on samples/jfk.wav through the
// public C API, with the language pinned and with the model inferring it.
//
// Requires CRISPASR_MODEL_LFM3_AUDIO pointing to a GGUF model file (see
// tests/env-live-tests.sh). SKIPs cleanly when it is not set.
//
// Tests:
//   1. Model load + sample rate / mel count
//   2. ASR with "Perform ASR in English." (lfm3_audio_asr_prompt("en"))
//   3. ASR with "Perform ASR." (NULL prompt: the model infers the language)
//   4. Staged run delivers the token-id stages the diff harness relies on

#include <catch2/catch_test_macros.hpp>

#include "lfm3_audio.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

static std::vector<float> load_wav_16k(const char* path) {
    // samples/jfk.wav is canonical 16 kHz mono s16 with a 44-byte header.
    FILE* f = fopen(path, "rb");
    if (!f)
        return {};
    fseek(f, 0, SEEK_END);
    long sz = ftell(f) - 44;
    fseek(f, 44, SEEK_SET);
    std::vector<int16_t> raw(sz > 0 ? sz / 2 : 0);
    size_t n = fread(raw.data(), 2, raw.size(), f);
    fclose(f);
    raw.resize(n);
    std::vector<float> pcm(raw.size());
    for (size_t i = 0; i < raw.size(); i++)
        pcm[i] = raw[i] / 32768.0f;
    return pcm;
}

static std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

// The model path, or nullptr when the env var is unset/empty or names a file
// that does not exist (tests/env-live-tests.sh exports a default path whether
// or not the model has been downloaded) -> the caller SKIPs.
static const char* model_path_or_null() {
    const char* p = std::getenv("CRISPASR_MODEL_LFM3_AUDIO");
    if (!p || !*p)
        return nullptr;
    FILE* f = fopen(p, "rb");
    if (!f)
        return nullptr;
    fclose(f);
    return p;
}

static lfm3_audio_context* open_model(const char* model_path) {
    auto params = lfm3_audio_context_default_params();
    params.verbosity = 0;
    return lfm3_audio_init_from_file(model_path, params);
}

static void check_jfk(const std::string& text) {
    INFO("transcript: " << text);
    const std::string t = lower(text);
    CHECK(t.find("americans") != std::string::npos);
    CHECK(t.find("country") != std::string::npos);
}

TEST_CASE("lfm3-audio EN ASR", "[integration][lfm3]") {
    const char* model_path = model_path_or_null();
    if (!model_path)
        SKIP("CRISPASR_MODEL_LFM3_AUDIO not set or file missing");
    lfm3_audio_context* ctx = open_model(model_path);
    REQUIRE(ctx != nullptr);
    CHECK(lfm3_audio_sample_rate(ctx) == 16000);
    CHECK(lfm3_audio_n_mels(ctx) == 128);

    auto pcm = load_wav_16k("samples/jfk.wav");
    REQUIRE(!pcm.empty());

    char* sys = lfm3_audio_asr_prompt("en");
    REQUIRE(sys != nullptr);
    char* text = lfm3_audio_transcribe(ctx, pcm.data(), (int)pcm.size(), sys, 0);
    free(sys);
    REQUIRE(text != nullptr);
    check_jfk(text);
    free(text);

    // NULL system prompt = "Perform ASR." — the model infers the language.
    text = lfm3_audio_transcribe(ctx, pcm.data(), (int)pcm.size(), nullptr, 0);
    REQUIRE(text != nullptr);
    check_jfk(text);
    free(text);

    lfm3_audio_free(ctx);
}

TEST_CASE("lfm3-audio staged run delivers token stages", "[integration][lfm3]") {
    const char* model_path = model_path_or_null();
    if (!model_path)
        SKIP("CRISPASR_MODEL_LFM3_AUDIO not set or file missing");
    lfm3_audio_context* ctx = open_model(model_path);
    REQUIRE(ctx != nullptr);
    auto pcm = load_wav_16k("samples/jfk.wav");
    REQUIRE(!pcm.empty());

    std::set<std::string> stages;
    auto cb = [](const char* name, const float*, int, int, void* ud) {
        static_cast<std::set<std::string>*>(ud)->insert(name);
    };
    char* text = lfm3_audio_run_staged(ctx, pcm.data(), (int)pcm.size(), nullptr, nullptr, 0, 0, cb, &stages);
    REQUIRE(text != nullptr);
    check_jfk(text);
    free(text);
    CHECK(stages.count("mel") == 1);
    CHECK(stages.count("prompt_token_ids") == 1);
    CHECK(stages.count("generated_token_ids") == 1);
    CHECK(stages.count("llm_logits_last") == 1);

    lfm3_audio_free(ctx);
}
