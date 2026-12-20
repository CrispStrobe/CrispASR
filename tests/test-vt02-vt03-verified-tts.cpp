// test-vt02-vt03-verified-tts.cpp — Catch2 unit tests for VT02 (native
// text/audio quality scorer) and VT03 (bounded verified synthesis & retries).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/crispasr_tts_verifier.h"

#include <cmath>
#include <string>
#include <vector>

using Catch::Approx;

namespace {

std::vector<float> make_tone(size_t n_samples, int sr, float amp = 0.25f) {
    std::vector<float> out(n_samples, 0.0f);
    for (size_t i = 0; i < n_samples; ++i)
        out[i] = amp * std::sin(2.0f * 3.14159265358979323846f * 220.0f * (float)i / (float)sr);
    return out;
}

} // namespace

TEST_CASE("VT02: golden tests for error classes, Unicode, negation, numbers, and uncertainty", "[unit][vt02]") {
    constexpr int kSr = 24000;
    const auto tone = make_tone(kSr, kSr);
    const auto good_audio = core_tts_verify::measure_audio_metrics(tone.data(), tone.size(), kSr, true);

    SECTION("Clean EN and DE Unicode matches pass") {
        auto r_en =
            core_tts_verify::score_tts_candidate("Order 407 ships today.", "order 407 ships today", 0.95, good_audio);
        REQUIRE(r_en.passed());
        REQUIRE(r_en.wer == Approx(0.0));
        REQUIRE(r_en.cer == Approx(0.0));

        auto r_de =
            core_tts_verify::score_tts_candidate("Öffnen Sie das Ventil nicht, bevor es fällt.",
                                                 "öffnen sie das ventil nicht bevor es fällt", 0.92, good_audio);
        REQUIRE(r_de.passed());
        REQUIRE(r_de.wer == Approx(0.0));
    }

    SECTION("Negation drop is caught even when WER is low") {
        auto r =
            core_tts_verify::score_tts_candidate("Do not open the valve before pressure drops to zero.",
                                                 "do open the valve before pressure drops to zero", 0.95, good_audio);
        REQUIRE_FALSE(r.passed());
        REQUIRE(r.negation_dropped);
        REQUIRE(r.outcome == core_tts_verify::VerifyOutcome::FailNegationDrop);
    }

    SECTION("Number mismatch is caught even when WER is low") {
        auto r = core_tts_verify::score_tts_candidate("Order 407 ships on March 19 at eight thirty.",
                                                      "order 408 ships on march 19 at eight thirty", 0.95, good_audio);
        REQUIRE_FALSE(r.passed());
        REQUIRE(r.number_mismatched);
        REQUIRE(r.outcome == core_tts_verify::VerifyOutcome::FailNumberMismatch);
    }

    SECTION("Repetition loop, silence, duration outlier, bad termination, and uncertain ASR") {
        auto r_rep =
            core_tts_verify::score_tts_candidate("hello world", "hello hello hello hello world", 0.95, good_audio);
        REQUIRE(r_rep.outcome == core_tts_verify::VerifyOutcome::FailRepetition);

        std::vector<float> silent(kSr, 0.0f);
        auto m_sil = core_tts_verify::measure_audio_metrics(silent.data(), silent.size(), kSr, true);
        auto r_sil = core_tts_verify::score_tts_candidate("hello", "hello", 0.95, m_sil);
        REQUIRE(r_sil.outcome == core_tts_verify::VerifyOutcome::FailSilentAudio);

        auto m_short = core_tts_verify::measure_audio_metrics(tone.data(), 100, kSr, true);
        auto r_dur = core_tts_verify::score_tts_candidate("hello", "hello", 0.95, m_short);
        REQUIRE(r_dur.outcome == core_tts_verify::VerifyOutcome::FailDurationOutlier);

        auto m_bad = core_tts_verify::measure_audio_metrics(tone.data(), tone.size(), kSr, false);
        auto r_term = core_tts_verify::score_tts_candidate("hello", "hello", 0.95, m_bad);
        REQUIRE(r_term.outcome == core_tts_verify::VerifyOutcome::FailBadTermination);

        auto r_unc = core_tts_verify::score_tts_candidate("hello", "hello", 0.10, good_audio);
        REQUIRE(r_unc.outcome == core_tts_verify::VerifyOutcome::UncertainAsr);
        REQUIRE_FALSE(r_unc.passed());
    }
}

TEST_CASE("VT03: bounded verified synthesis, retry recovery, exhaustion, cancellation, and defaults", "[unit][vt03]") {
    constexpr int kSr = 24000;
    const auto tone = make_tone(kSr, kSr);

    SECTION("Deterministic seed derivation differs across segments and attempts") {
        const uint64_t s00 = core_tts_verify::derive_attempt_seed(42, 0, 0);
        const uint64_t s01 = core_tts_verify::derive_attempt_seed(42, 0, 1);
        const uint64_t s10 = core_tts_verify::derive_attempt_seed(42, 1, 0);
        REQUIRE(s00 == core_tts_verify::derive_attempt_seed(42, 0, 0));
        REQUIRE(s00 != s01);
        REQUIRE(s00 != s10);
    }

    SECTION("Unverified mode preserves default pass-through without ASR") {
        core_tts_verify::VerifiedSynthPolicy pol;
        REQUIRE_FALSE(pol.enabled);
        auto synth = [&](const std::string&, uint64_t) {
            return core_tts_verify::SynthCandidate{tone, kSr, true, true};
        };
        auto res = core_tts_verify::run_verified_synthesis({"hello world"}, pol, synth, nullptr);
        REQUIRE(res.status == core_tts_verify::VerifiedRunStatus::UnverifiedPassThrough);
        REQUIRE(res.stitched_pcm.size() == tone.size());
    }

    SECTION("Missing ASR in verified mode fails explicitly") {
        core_tts_verify::VerifiedSynthPolicy pol;
        pol.enabled = true;
        auto synth = [&](const std::string&, uint64_t) {
            return core_tts_verify::SynthCandidate{tone, kSr, true, true};
        };
        auto res = core_tts_verify::run_verified_synthesis({"hello"}, pol, synth, nullptr);
        REQUIRE(res.status == core_tts_verify::VerifiedRunStatus::MissingAsr);
    }

    SECTION("Retry recovers on second attempt") {
        core_tts_verify::VerifiedSynthPolicy pol;
        pol.enabled = true;
        pol.max_attempts = 3;
        int call_count = 0;
        auto synth = [&](const std::string&, uint64_t) {
            ++call_count;
            return core_tts_verify::SynthCandidate{tone, kSr, true, true};
        };
        auto asr = [&](const float*, size_t, int) {
            if (call_count == 1)
                return core_tts_verify::AsrVerifyOutput{"do open the valve", 0.95, true}; // drops negation
            return core_tts_verify::AsrVerifyOutput{"do not open the valve", 0.95, true};
        };
        auto res = core_tts_verify::run_verified_synthesis({"Do not open the valve."}, pol, synth, asr);
        REQUIRE(res.status == core_tts_verify::VerifiedRunStatus::Success);
        REQUIRE(res.segments.size() == 1);
        REQUIRE(res.segments[0].attempts_used == 2);
        REQUIRE(res.segments[0].accepted);
    }

    SECTION("Exhaustion never silently accepts the last failed candidate") {
        core_tts_verify::VerifiedSynthPolicy pol;
        pol.enabled = true;
        pol.max_attempts = 2;
        pol.allow_partial_output = false;
        auto synth = [&](const std::string&, uint64_t) {
            return core_tts_verify::SynthCandidate{tone, kSr, true, true};
        };
        auto asr = [&](const float*, size_t, int) {
            return core_tts_verify::AsrVerifyOutput{"completely wrong words", 0.95, true};
        };
        auto res = core_tts_verify::run_verified_synthesis({"hello world"}, pol, synth, asr);
        REQUIRE(res.status == core_tts_verify::VerifiedRunStatus::Exhausted);
        REQUIRE(res.stitched_pcm.empty());
        REQUIRE(res.segments[0].attempts_used == 2);
        REQUIRE_FALSE(res.segments[0].accepted);
    }

    SECTION("Cancellation halts immediately") {
        core_tts_verify::VerifiedSynthPolicy pol;
        pol.enabled = true;
        pol.max_attempts = 3;
        int attempts = 0;
        auto synth = [&](const std::string&, uint64_t) {
            ++attempts;
            return core_tts_verify::SynthCandidate{tone, kSr, true, true};
        };
        auto asr = [&](const float*, size_t, int) { return core_tts_verify::AsrVerifyOutput{"wrong", 0.95, true}; };
        auto cancel = [&]() { return attempts >= 1; };
        auto res = core_tts_verify::run_verified_synthesis({"hello"}, pol, synth, asr, cancel);
        REQUIRE(res.status == core_tts_verify::VerifiedRunStatus::Cancelled);
        REQUIRE(attempts == 1);
    }
}
