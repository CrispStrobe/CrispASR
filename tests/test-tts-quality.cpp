// test-tts-quality.cpp — model-free golden unit tests for VT02 native
// text/audio quality scorer (src/core/tts_quality.h).

#include <catch2/catch_test_macros.hpp>

#include "core/tts_quality.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

// Generate a 220 Hz sine wave at `amp` for `duration_s` seconds.
std::vector<float> make_tone(double duration_s, int sr = 16000, float amp = 0.2f) {
    const size_t n = static_cast<size_t>(duration_s * static_cast<double>(sr));
    std::vector<float> pcm(n);
    for (size_t i = 0; i < n; ++i)
        pcm[i] = amp * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(i) / static_cast<float>(sr));
    return pcm;
}

bool has_reason(const core_tts_quality::SegmentReport& r, const std::string& code) {
    return std::find(r.reasons.begin(), r.reasons.end(), code) != r.reasons.end();
}

} // namespace

TEST_CASE("tts_quality: normalization preserves numbers, negations, and Unicode", "[unit][tts][vt02]") {
    REQUIRE(core_tts_quality::normalize_spoken_text("Don't pay 3.14 euros, not 42!") == "don't pay 3.14 euros not 42");
    REQUIRE(core_tts_quality::normalize_spoken_text("Überraschung: Äpfel & Öl — nicht kein!") ==
            "überraschung äpfel öl nicht kein");
    REQUIRE(core_tts_quality::normalize_spoken_text("今日は2026年です。") == "今日は2026年です");
}

TEST_CASE("tts_quality: accepts clean speech and emits valid JSON diagnostics", "[unit][tts][vt02]") {
    const std::string text = "Do not forget the 42 samples for today.";
    const auto pcm = make_tone(2.5, 16000, 0.2f);
    const auto r = core_tts_quality::score_segment(text, "Do not forget the 42 samples for today!", pcm.data(),
                                                   pcm.size(), 16000, true, 0.92, "en");
    REQUIRE(r.accepted);
    REQUIRE_FALSE(r.asr_uncertain);
    REQUIRE(r.word_edits.rate == 0.0);
    REQUIRE(r.char_edits.rate == 0.0);
    REQUIRE(r.reasons.empty());
    const std::string j = r.to_json();
    REQUIRE(j.find("\"accepted\":true") != std::string::npos);
    REQUIRE(j.find("\"wer\":0.0000") != std::string::npos);
    REQUIRE(j.find("\"reasons\":[]") != std::string::npos);
}

TEST_CASE("tts_quality: catches negation/number substitution, deletion, and insertion", "[unit][tts][vt02]") {
    const auto pcm = make_tone(2.0, 16000, 0.2f);

    // Negation dropped ("do not stop" -> "do stop")
    auto r_del = core_tts_quality::score_segment("do not stop now", "do stop now", pcm.data(), pcm.size(), 16000, true,
                                                 0.90, "en");
    REQUIRE(r_del.word_edits.deletions == 1);
    REQUIRE(r_del.word_edits.substitutions == 0);
    REQUIRE(r_del.word_edits.insertions == 0);

    // Number substituted ("42" -> "24") + extra word inserted
    auto r_sub = core_tts_quality::score_segment("send 42 boxes", "send 24 extra boxes", pcm.data(), pcm.size(), 16000,
                                                 true, 0.90, "en");
    REQUIRE(r_sub.word_edits.substitutions == 1);
    REQUIRE(r_sub.word_edits.insertions == 1);
    REQUIRE_FALSE(r_sub.accepted);
    REQUIRE(has_reason(r_sub, "wer_exceeded"));
}

TEST_CASE("tts_quality: catches repetition loops without false-positive on prompt repeats", "[unit][tts][vt02]") {
    const auto pcm = make_tone(2.5, 16000, 0.2f);

    // Loop not in prompt -> rejected
    auto r_loop = core_tts_quality::score_segment("hello world", "hello world world world", pcm.data(), pcm.size(),
                                                  16000, true, 0.90, "en");
    REQUIRE(r_loop.repetition.detected);
    REQUIRE(r_loop.repetition.max_repeat_count == 3);
    REQUIRE(r_loop.repetition.repeated_ngram == "world");
    REQUIRE_FALSE(r_loop.accepted);
    REQUIRE(has_reason(r_loop, "repetition_loop"));

    // Intentional repeat already in prompt -> allowed
    auto r_ok = core_tts_quality::score_segment("very very very good indeed", "very very very good indeed", pcm.data(),
                                                pcm.size(), 16000, true, 0.95, "en");
    REQUIRE_FALSE(r_ok.repetition.detected);
    REQUIRE(r_ok.accepted);
}

TEST_CASE("tts_quality: catches empty audio, non-finite audio, silence, and duration outliers", "[unit][tts][vt02]") {
    const std::string text = "This is a normal English sentence with enough characters.";

    // Empty audio
    auto r_empty = core_tts_quality::score_segment(text, "", nullptr, 0, 16000, true, -1.0, "en");
    REQUIRE_FALSE(r_empty.accepted);
    REQUIRE(has_reason(r_empty, "empty_audio"));
    REQUIRE(has_reason(r_empty, "empty_asr"));

    // Non-finite audio
    std::vector<float> bad_pcm = make_tone(1.0);
    bad_pcm[100] = std::numeric_limits<float>::quiet_NaN();
    auto r_nan = core_tts_quality::score_segment(text, text, bad_pcm.data(), bad_pcm.size(), 16000, true, 0.9, "en");
    REQUIRE_FALSE(r_nan.accepted);
    REQUIRE(has_reason(r_nan, "non_finite_audio"));

    // Silent audio
    std::vector<float> silent(16000 * 3, 0.0f);
    auto r_sil = core_tts_quality::score_segment(text, text, silent.data(), silent.size(), 16000, true, 0.9, "en");
    REQUIRE_FALSE(r_sil.accepted);
    REQUIRE(has_reason(r_sil, "silent_audio"));

    // Excessive internal silence (3.0 s dead gap between speech bursts)
    auto burst = make_tone(1.0);
    std::vector<float> gap(16000 * 3, 0.0f);
    std::vector<float> gapped;
    gapped.insert(gapped.end(), burst.begin(), burst.end());
    gapped.insert(gapped.end(), gap.begin(), gap.end());
    gapped.insert(gapped.end(), burst.begin(), burst.end());
    auto r_gap = core_tts_quality::score_segment(text, text, gapped.data(), gapped.size(), 16000, true, 0.9, "en");
    REQUIRE_FALSE(r_gap.accepted);
    REQUIRE(has_reason(r_gap, "excessive_silence"));

    // Duration too short (0.3 s for ~48 chars -> ~160 chars/s)
    auto tiny = make_tone(0.3);
    auto r_short = core_tts_quality::score_segment(text, text, tiny.data(), tiny.size(), 16000, true, 0.9, "en");
    REQUIRE_FALSE(r_short.accepted);
    REQUIRE(has_reason(r_short, "duration_too_short"));

    // Unclean termination (hit token limit)
    auto ok_pcm = make_tone(3.5);
    auto r_term = core_tts_quality::score_segment(text, text, ok_pcm.data(), ok_pcm.size(), 16000, false, 0.9, "en");
    REQUIRE_FALSE(r_term.accepted);
    REQUIRE(has_reason(r_term, "unclean_termination"));
}

TEST_CASE("tts_quality: ASR uncertainty is a diagnostic, not proof of failure", "[unit][tts][vt02]") {
    const std::string text = "Hello world, this is a test.";
    const auto pcm = make_tone(2.0);
    auto r = core_tts_quality::score_segment(text, text, pcm.data(), pcm.size(), 16000, true, 0.25, "en");
    REQUIRE(r.accepted);
    REQUIRE(r.asr_uncertain);
    REQUIRE(has_reason(r, "asr_uncertain"));
}

TEST_CASE("tts_quality: CJK language config gates on CER and CJK speaking rate", "[unit][tts][vt02]") {
    const std::string ja = "今日はとても良い天気ですね。";
    const auto pcm = make_tone(2.5);
    auto r = core_tts_quality::score_segment(ja, "今日はとても良い天気ですね", pcm.data(), pcm.size(), 16000, true,
                                             0.92, "ja");
    REQUIRE(r.accepted);
    REQUIRE(r.char_edits.rate == 0.0);
}
