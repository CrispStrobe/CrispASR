// test-pokka-tts-params.cpp -- Pokka TTS C API defaults and failure behaviour (hermetic, no model).
//
// The defaults are upstream's (PokkaTTS.generate / pokka._native engine / synthesis.py); each one changes
// audible output while every diff stage stays green (wrong temperature = different noise scale, wrong
// pause = different timing), so they are pinned here. Opening a missing file must fail cleanly.

#include "pokka_tts.h"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("pokka-tts: default params are upstream's", "[unit][pokka]") {
    auto p = pokka_tts_context_default_params();
    CHECK(p.temperature == 0.25f);
    CHECK(p.seed == 470u);
    CHECK(p.eos_threshold == -4.0f);
    CHECK(p.min_steps_before_eos == 6);
    CHECK(p.steps_after_eos == 2);
    CHECK(p.max_steps == 300);
    CHECK(p.max_tokens_per_chunk == 280);
    CHECK(p.min_tokens_per_chunk == 25);
    CHECK(p.trim_silence);
    CHECK(p.pause_samples == 5280);            // round(0.22 * 24000)
    CHECK(p.paragraph_pause_samples == 10800); // round(0.45 * 24000)
    CHECK(p.edge_fade_samples == 120);         // 5 ms
}

TEST_CASE("pokka-tts: a missing model fails cleanly and NULL contexts are safe", "[unit][pokka]") {
    auto p = pokka_tts_context_default_params();
    p.verbosity = 0;
    CHECK(pokka_tts_init_from_file("/nonexistent/pokka.gguf", p) == nullptr);
    pokka_tts_free(nullptr);
    int n = -1;
    CHECK(pokka_tts_synthesize(nullptr, "hi", "en", nullptr, &n) == nullptr);
    CHECK(n == 0);
    CHECK(pokka_tts_n_voices(nullptr) == 0);
    CHECK(pokka_tts_sample_rate(nullptr) == 24000);
}
