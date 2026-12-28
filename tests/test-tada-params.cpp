// test-tada-params.cpp — unit tests for tada_context_params defaults
// and null-guard coverage. No GGUF required.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include "core/tada_text.h"
#include "core/tada_word_length.h"
#include "tada_tts.h"

TEST_CASE("tada_params: default values are sensible", "[unit][tada]") {
    struct tada_context_params p = tada_context_default_params();

    REQUIRE(p.n_threads >= 1);
    REQUIRE(p.verbosity >= 0);
}

// Defaults-audit / config-parity guard (motivated by #197). crispasr-diff
// compares the C++ forward pass against a Python reference pinned to a
// non-default mode (text_do_sample=False) for determinism, so it cannot catch a
// production default diverging from upstream — the talker shipping greedy with a
// dead `temperature` field was invisible to the stage diff for exactly that
// reason. This encodes the upstream tada.py InferenceOptions contract directly,
// so a future regression (a knob reset to a non-upstream value, or removed)
// fails CI.
TEST_CASE("tada_params: value knobs match upstream InferenceOptions", "[unit][tada]") {
    struct tada_context_params p = tada_context_default_params();

    REQUIRE(p.temperature == Catch::Approx(0.6f));             // text_temperature
    REQUIRE(p.text_top_p == Catch::Approx(0.9f));              // text_top_p
    REQUIRE(p.text_top_k == 0);                                // text_top_k
    REQUIRE(p.text_repetition_penalty == Catch::Approx(1.1f)); // text_repetition_penalty
    REQUIRE(p.acoustic_cfg == Catch::Approx(1.6f));            // acoustic_cfg_scale
    REQUIRE(p.noise_temp == Catch::Approx(0.9f));              // noise_temperature
    REQUIRE(p.num_fm_steps == 0);                              // 0 = the 10-step default (num_flow_matching_steps)
}

// The one deliberate lib-vs-production split: the LIBRARY default is
// deterministic *text sampling* off (greedy) so crispasr-diff matches the greedy
// Python reference bit-exactly, while the CLI adapter and session C ABI flip
// text_do_sample=True (upstream production). That is the ONLY knob the adapters
// override — num_acoustic_candidates stays at the library default of 1 in every
// path (lib, CLI, c_api). #192: the adapters used to re-hardcode it to 4 (and a
// parallel session to 8), which is NOT upstream (InferenceOptions default is 1)
// and mangled output (best-of-N with the acoustic-only reconstruction scorer
// picks duration outliers: "…four hours" → "…and forth"). The adapters now
// INHERIT this value instead of overriding it, so this single assertion guards
// the effective default of all three paths.
TEST_CASE("tada_params: library default is deterministic for diff parity", "[unit][tada]") {
    struct tada_context_params p = tada_context_default_params();
    REQUIRE(p.text_do_sample == false);
    REQUIRE(p.num_acoustic_candidates == 1); // upstream InferenceOptions default; adapters inherit, never hardcode
}

// Sampling setters must be NULL-safe (each guards `if (ctx)`).
TEST_CASE("tada setters: null context is a safe no-op", "[unit][tada]") {
    tada_set_do_sample(nullptr, true);
    tada_set_top_p(nullptr, 0.8f);
    tada_set_top_k(nullptr, 50);
    tada_set_repetition_penalty(nullptr, 1.3f);
    tada_set_temperature(nullptr, 0.7f);
    tada_set_num_candidates(nullptr, 4);
    SUCCEED("null-context setters did not crash");
}

TEST_CASE("tada_init_from_file: null path returns nullptr", "[unit][tada]") {
    struct tada_context_params p = tada_context_default_params();
    struct tada_context* ctx = tada_init_from_file(nullptr, p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("tada_init_from_file: empty path returns nullptr", "[unit][tada]") {
    struct tada_context_params p = tada_context_default_params();
    struct tada_context* ctx = tada_init_from_file("", p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("tada_free: NULL context is a no-op", "[unit][tada]") {
    tada_free(nullptr);
    SUCCEED("tada_free tolerated a NULL ctx.");
}

TEST_CASE("tada: a long word with a single frame has no time, others are left alone", "[unit][tada]") {
    CHECK(tada_word_collapsed("\xc4\xa0house", 1)); // "Ġhouse", as in the vocabulary
    CHECK(tada_word_collapsed("\xc4\xa0house", 0));
    CHECK_FALSE(tada_word_collapsed("\xc4\xa0into", 3)); // the shortest that was heard
    CHECK_FALSE(tada_word_collapsed("\xc4\xa0house", 2));
    CHECK_FALSE(tada_word_collapsed("\xc4\xa0the", 1));
    CHECK_FALSE(tada_word_collapsed(".", 1));
    CHECK_FALSE(tada_word_collapsed("\xe4\xbb\x8a\xe6\x97\xa5", 1));
}

// Expected values from tada/utils/text.py of hume-tada 0.1.9.
TEST_CASE("tada: text is normalized as in the original", "[unit][tada]") {
    using core_tada::normalize_text;
    CHECK(normalize_text("\xe2\x80\x9c" "Come in,\xe2\x80\x9d she said \xe2\x80\x93 at LAST\xe2\x80\xa6 (or not)") ==
          "Come in, she said, at last... Or not");
    CHECK(normalize_text("One rule: wait; it bites  !") == "One rule, wait. It bites!");
    // "ÄPFEL und Äpfel. über ŁÓDŹ" -> "Äpfel und äpfel. Über łódź"
    CHECK(normalize_text("\xc3\x84PFEL und \xc3\x84pfel. \xc3\xbc" "ber \xc5\x81\xc3\x93" "D\xc5\xb9") ==
          "\xc3\x84pfel und \xc3\xa4pfel. \xc3\x9c" "ber \xc5\x82\xc3\xb3" "d\xc5\xba");
    CHECK(normalize_text("").empty());
    // References made before kept typographic quotes.
    CHECK(normalize_text("\xe2\x80\x9cYes\xe2\x80\x9d", false) == "\xe2\x80\x9cyes\xe2\x80\x9d");
}
