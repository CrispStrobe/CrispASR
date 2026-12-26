// test-voxtral-tts-params.cpp — unit tests for voxtral_tts_context_params defaults
// and null-guard coverage. No GGUF required.

#include <catch2/catch_test_macros.hpp>
#include "voxtral_tts.h"

#include <string>

TEST_CASE("voxtral_tts_params: default values are sensible", "[unit][voxtral-tts]") {
    struct voxtral_tts_context_params p = voxtral_tts_context_default_params();

    REQUIRE(p.n_threads >= 1);
    REQUIRE(p.verbosity >= 0);
    // 0 selects the built-in defaults (8 ODE steps, CFG alpha 1.2).
    REQUIRE(p.n_ode_steps >= 0);
    REQUIRE(p.cfg_alpha >= 0.0f);
}

TEST_CASE("voxtral_tts_sample_rate: 24 kHz", "[unit][voxtral-tts]") {
    REQUIRE(voxtral_tts_sample_rate() == 24000);
}

TEST_CASE("voxtral_tts_init_from_file: null path returns nullptr", "[unit][voxtral-tts]") {
    struct voxtral_tts_context_params p = voxtral_tts_context_default_params();
    struct voxtral_tts_context* ctx = voxtral_tts_init_from_file(nullptr, p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("voxtral_tts_init_from_file: empty path returns nullptr", "[unit][voxtral-tts]") {
    struct voxtral_tts_context_params p = voxtral_tts_context_default_params();
    struct voxtral_tts_context* ctx = voxtral_tts_init_from_file("", p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("voxtral_tts_free: NULL context is a no-op", "[unit][voxtral-tts]") {
    voxtral_tts_free(nullptr);
    SUCCEED("voxtral_tts_free tolerated a NULL ctx.");
}

TEST_CASE("voxtral_tts_set_seed / pcm_free: NULL ctx tolerated", "[unit][voxtral-tts]") {
    voxtral_tts_set_seed(nullptr, 42);
    voxtral_tts_pcm_free(nullptr);
    SUCCEED("NULL-guarded APIs tolerated a NULL ctx.");
}

TEST_CASE("voxtral_tts_last_error: NULL ctx gives no reason", "[unit][voxtral-tts]") {
    // #683: the session reads this to name a GPU failure instead of blaming the GGUF.
    REQUIRE(voxtral_tts_last_error(nullptr) == nullptr);
}

TEST_CASE("voxtral_tts: the default voice speaks the language of the text", "[unit][voxtral-tts]") {
    const char* names[] = {"casual_male", "neutral_female", "de_male", "de_female", "pt_female", "ar_male", nullptr};
    const auto voice = [&](const char* language) { return std::string(voxtral_tts_default_voice(names, language)); };
    CHECK(voice("de") == "de_female");
    CHECK(voice("DE-at") == "de_female");
    CHECK(voice("pt_BR") == "pt_female");
    CHECK(voice("ar") == "ar_male"); // its only voice
    for (const char* other : {"en", "auto", "ja", "", "d", (const char*)nullptr})
        CHECK(voice(other) == "neutral_female");
    CHECK(std::string(voxtral_tts_default_voice(nullptr, "de")) == "neutral_female");
}
