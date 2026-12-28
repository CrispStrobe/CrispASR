// Automatic language detection encodes the first window; the transcription after it must not do that again.
//
// Uses the committed model without weights: this counts encoder runs, not words.

#include "crispasr.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef CRISPASR_TEST_MODEL
#error "CRISPASR_TEST_MODEL must be set by CMake"
#endif

extern "C" float crispasr_detect_language(whisper_context* ctx, const float* pcm, int n_samples, int n_threads,
                                          char* out_code, int out_cap);

namespace {

std::string g_log;

struct Whisper {
    whisper_context* ctx;
    std::vector<float> audio;

    Whisper() {
        whisper_context_params params = whisper_context_default_params();
        params.use_gpu = false;
        ctx = whisper_init_from_file_with_params(CRISPASR_TEST_MODEL, params);
        for (int i = 0; i < 16000; i++)
            audio.push_back(0.2f * std::sin(0.05f * (float)i));
    }
    ~Whisper() { whisper_free(ctx); }

    int transcribe(const char* language, int audio_ctx = 0) {
        whisper_full_params params = whisper_full_default_params(CRISPASR_SAMPLING_GREEDY);
        params.language = language;
        params.audio_ctx = audio_ctx;
        params.n_threads = 2;
        params.max_tokens = 2;
        params.temperature_inc = 0.0f;
        params.print_progress = false;
        return whisper_full(ctx, params, audio.data(), (int)audio.size());
    }

    // Encoder runs since the last call, from the log: "encode time = 1.23 ms / 2 runs". No run prints 0.00 ms.
    int encoder_runs() {
        g_log.clear();
        whisper_print_timings(ctx);
        const size_t at = g_log.find("encode time");
        double ms = 0;
        int runs = -1;
        if (at == std::string::npos || std::sscanf(g_log.c_str() + at, "encode time = %lf ms / %d", &ms, &runs) != 2)
            return -1;
        whisper_reset_timings(ctx);
        return ms == 0 ? 0 : runs;
    }
};

} // namespace

TEST_CASE("language detection and transcription share one encoder run", "[unit][whisper]") {
    whisper_log_set([](ggml_log_level, const char* text, void*) { g_log += text; }, nullptr);
    Whisper w;
    REQUIRE(w.ctx != nullptr);
    whisper_reset_timings(w.ctx);

    SECTION("in one call") {
        REQUIRE(w.transcribe("auto") == 0);
        CHECK(w.encoder_runs() == 1);
    }
    SECTION("in two calls, and only once") {
        char code[8] = "";
        // Without weights the probability is not a number; errors are negative.
        const float p = crispasr_detect_language(w.ctx, w.audio.data(), (int)w.audio.size(), 2, code, sizeof code);
        REQUIRE_FALSE(p < 0.0f);
        CHECK(code[0] != '\0');
        CHECK(w.encoder_runs() == 1);
        REQUIRE(w.transcribe("en") == 0);
        CHECK(w.encoder_runs() == 0);
        REQUIRE(w.transcribe("en") == 0);
        CHECK(w.encoder_runs() == 1);
    }
    SECTION("not for other audio") {
        REQUIRE(whisper_pcm_to_mel(w.ctx, w.audio.data(), (int)w.audio.size(), 2) == 0);
        REQUIRE(whisper_lang_auto_detect(w.ctx, 0, 2, nullptr) >= 0);
        CHECK(w.encoder_runs() == 1);
        w.audio[8000] = 0.9f;
        REQUIRE(w.transcribe("en") == 0);
        CHECK(w.encoder_runs() == 1);
    }
    SECTION("not for a shorter encoder context") {
        REQUIRE(w.transcribe("auto", 512) == 0);
        CHECK(w.encoder_runs() == 2);
        // From now on, detection uses 512 as well.
        REQUIRE(w.transcribe("auto", 512) == 0);
        CHECK(w.encoder_runs() == 1);
    }
    whisper_log_set(nullptr, nullptr);
}
