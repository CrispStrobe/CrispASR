// test-crvs04-crvs05.cpp — Catch2 unit tests for CRVS04 (cue-duration &
// reference-quality primitives) and CRVS05 (edit-ready 24-bit PCM & 32-bit
// IEEE float WAV sample-format path).
//
// Hermetic, zero external weights, zero emotion/identity inference.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/crispasr_cue_ref_quality.h"
#include "core/crispasr_wav_format.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using Catch::Approx;

namespace {

std::vector<float> make_sine(size_t n_samples, int sample_rate, float freq_hz, float amp) {
    std::vector<float> out(n_samples, 0.0f);
    for (size_t i = 0; i < n_samples; ++i) {
        out[i] = amp * std::sin(2.0f * 3.14159265358979323846f * freq_hz * (float)i / (float)sample_rate);
    }
    return out;
}

uint16_t read_u16_le(const std::vector<uint8_t>& buf, size_t off) {
    return (uint16_t)buf[off] | (uint16_t)((uint16_t)buf[off + 1] << 8);
}

uint32_t read_u32_le(const std::vector<uint8_t>& buf, size_t off) {
    return (uint32_t)buf[off] | ((uint32_t)buf[off + 1] << 8) | ((uint32_t)buf[off + 2] << 16) |
           ((uint32_t)buf[off + 3] << 24);
}

int32_t read_s24_le(const std::vector<uint8_t>& buf, size_t off) {
    int32_t v = (int32_t)buf[off] | ((int32_t)buf[off + 1] << 8) | ((int32_t)buf[off + 2] << 16);
    if (v & 0x00800000)
        v |= ~0x00FFFFFF;
    return v;
}

} // namespace

TEST_CASE("CRVS04: reference audio quality analysis", "[unit][crvs04]") {
    constexpr int kSr = 16000;
    const core_cue_ref::RefDurationLimits limits{2.0, 15.0};

    SECTION("Healthy 3 s reference signal passes with speech intervals") {
        auto sig = make_sine(3 * kSr, kSr, 220.0f, 0.25f);
        auto res = core_cue_ref::analyze_reference_audio(sig.data(), sig.size(), kSr, limits, true);
        REQUIRE(res.status == core_cue_ref::RefQualityStatus::Ok);
        REQUIRE(res.usable_for_conditioning);
        REQUIRE(res.duration_s == Approx(3.0).margin(1e-3));
        REQUIRE(res.speech_coverage > 0.95);
        REQUIRE_FALSE(res.speech_intervals.empty());
        REQUIRE(res.non_finite_count == 0);
        REQUIRE(res.clipped_count == 0);
    }

    SECTION("Missing explicit rights is rejected before conditioning") {
        auto sig = make_sine(3 * kSr, kSr, 220.0f, 0.25f);
        auto res = core_cue_ref::analyze_reference_audio(sig.data(), sig.size(), kSr, limits, false);
        REQUIRE(res.status == core_cue_ref::RefQualityStatus::MissingRights);
        REQUIRE_FALSE(res.usable_for_conditioning);
    }

    SECTION("Silence and empty audio are rejected") {
        std::vector<float> silent(3 * kSr, 0.0f);
        auto r1 = core_cue_ref::analyze_reference_audio(silent.data(), silent.size(), kSr, limits, true);
        REQUIRE(r1.status == core_cue_ref::RefQualityStatus::EmptyOrSilent);
        REQUIRE_FALSE(r1.usable_for_conditioning);

        auto r2 = core_cue_ref::analyze_reference_audio(nullptr, 0, kSr, limits, true);
        REQUIRE(r2.status == core_cue_ref::RefQualityStatus::EmptyOrSilent);
        REQUIRE_FALSE(r2.usable_for_conditioning);
    }

    SECTION("NaN / Inf samples are rejected") {
        auto sig = make_sine(3 * kSr, kSr, 220.0f, 0.25f);
        sig[100] = std::numeric_limits<float>::quiet_NaN();
        sig[200] = std::numeric_limits<float>::infinity();
        auto res = core_cue_ref::analyze_reference_audio(sig.data(), sig.size(), kSr, limits, true);
        REQUIRE(res.status == core_cue_ref::RefQualityStatus::NonFiniteSignal);
        REQUIRE(res.non_finite_count == 2);
        REQUIRE_FALSE(res.usable_for_conditioning);
    }

    SECTION("Too-short and overlong references report honest status") {
        auto short_sig = make_sine(kSr / 2, kSr, 220.0f, 0.25f);
        auto r_short = core_cue_ref::analyze_reference_audio(short_sig.data(), short_sig.size(), kSr, limits, true);
        REQUIRE(r_short.status == core_cue_ref::RefQualityStatus::TooShort);
        REQUIRE_FALSE(r_short.usable_for_conditioning);

        auto long_sig = make_sine(16 * kSr, kSr, 220.0f, 0.25f);
        auto r_long = core_cue_ref::analyze_reference_audio(long_sig.data(), long_sig.size(), kSr, limits, true);
        REQUIRE(r_long.status == core_cue_ref::RefQualityStatus::TooLong);
        REQUIRE_FALSE(r_long.usable_for_conditioning);
    }

    SECTION("Heavy clipping triggers ClippedWarning") {
        std::vector<float> clipped(3 * kSr, 1.0f);
        auto res = core_cue_ref::analyze_reference_audio(clipped.data(), clipped.size(), kSr, limits, true);
        REQUIRE(res.status == core_cue_ref::RefQualityStatus::ClippedWarning);
        REQUIRE(res.clipped_count == clipped.size());
        REQUIRE(res.usable_for_conditioning);
    }
}

TEST_CASE("CRVS04: reference window selection and transcript span invalidation", "[unit][crvs04]") {
    SECTION("Matching span keeps transcript valid") {
        auto sel = core_cue_ref::select_reference_window(5000, 10000, {0, 5000}, "hello world", true);
        REQUIRE(sel.rights_verified);
        REQUIRE_FALSE(sel.trimmed);
        REQUIRE(sel.selected_span.t0_ms == 0);
        REQUIRE(sel.selected_span.t1_ms == 5000);
        REQUIRE(sel.transcript_valid);
        REQUIRE(sel.transcript == "hello world");
    }

    SECTION("Trimmed window invalidates mismatched full-clip transcript") {
        auto sel = core_cue_ref::select_reference_window(20000, 10000, {0, 20000}, "full twenty second text", true);
        REQUIRE(sel.rights_verified);
        REQUIRE(sel.trimmed);
        REQUIRE(sel.selected_span.t1_ms == 10000);
        REQUIRE_FALSE(sel.transcript_valid);
        REQUIRE(sel.transcript.empty());
    }

    SECTION("Missing rights blocks window selection") {
        auto sel = core_cue_ref::select_reference_window(5000, 10000, {0, 5000}, "hello", false);
        REQUIRE_FALSE(sel.rights_verified);
        REQUIRE_FALSE(sel.transcript_valid);
        REQUIRE(sel.selected_span.duration_ms() == 0);
    }
}

TEST_CASE("CRVS04: cue duration fit assessment", "[unit][crvs04]") {
    SECTION("Within tolerance fits") {
        auto a = core_cue_ref::evaluate_cue_duration_fit(2040.0, 2000.0, 24000, true, 100.0);
        REQUIRE(a.status == core_cue_ref::CueFitStatus::Fits);
        REQUIRE(a.within_bounds);
        REQUIRE(a.signed_error_ms == Approx(40.0));
        REQUIRE(a.recommended_speed == Approx(1.0));
    }

    SECTION("Overflow with duration control recommends bounded speed") {
        auto a = core_cue_ref::evaluate_cue_duration_fit(2400.0, 2000.0, 24000, true, 100.0, 0.75, 1.35);
        REQUIRE(a.status == core_cue_ref::CueFitStatus::Overflow);
        REQUIRE(a.within_bounds);
        REQUIRE(a.recommended_speed == Approx(1.2));
    }

    SECTION("Extreme overflow reports out-of-bounds honestly") {
        auto a = core_cue_ref::evaluate_cue_duration_fit(4000.0, 2000.0, 24000, true, 100.0, 0.75, 1.35);
        REQUIRE(a.status == core_cue_ref::CueFitStatus::Overflow);
        REQUIRE_FALSE(a.within_bounds);
        REQUIRE(a.recommended_speed == Approx(1.35));
    }

    SECTION("Overflow without duration control reports UnsupportedControl") {
        auto a = core_cue_ref::evaluate_cue_duration_fit(2500.0, 2000.0, 24000, false, 100.0);
        REQUIRE(a.status == core_cue_ref::CueFitStatus::UnsupportedControl);
        REQUIRE_FALSE(a.within_bounds);
    }

    SECTION("Underflow, invalid request, and cancellation report honest statuses") {
        auto under = core_cue_ref::evaluate_cue_duration_fit(1500.0, 2000.0, 24000, true, 100.0);
        REQUIRE(under.status == core_cue_ref::CueFitStatus::Underflow);
        REQUIRE(under.within_bounds);

        auto inv = core_cue_ref::evaluate_cue_duration_fit(1000.0, 0.0, 24000, true);
        REQUIRE(inv.status == core_cue_ref::CueFitStatus::InvalidRequest);
        REQUIRE_FALSE(inv.within_bounds);

        auto can = core_cue_ref::evaluate_cue_duration_fit(1000.0, 2000.0, 24000, true, 100.0, 0.75, 1.35, true);
        REQUIRE(can.status == core_cue_ref::CueFitStatus::Cancelled);
        REQUIRE_FALSE(can.within_bounds);
    }
}

TEST_CASE("CRVS05: WAV sample format parsing, byte estimates, and diagnostics", "[unit][crvs05]") {
    core_wav_fmt::WavSampleFormat fmt = core_wav_fmt::WavSampleFormat::Pcm16;
    REQUIRE(core_wav_fmt::parse_wav_format("pcm16", fmt));
    REQUIRE(fmt == core_wav_fmt::WavSampleFormat::Pcm16);
    REQUIRE(core_wav_fmt::parse_wav_format("pcm24", fmt));
    REQUIRE(fmt == core_wav_fmt::WavSampleFormat::Pcm24);
    REQUIRE(core_wav_fmt::parse_wav_format("f32", fmt));
    REQUIRE(fmt == core_wav_fmt::WavSampleFormat::Float32);
    REQUIRE(core_wav_fmt::parse_wav_format("float32", fmt));
    REQUIRE(fmt == core_wav_fmt::WavSampleFormat::Float32);
    REQUIRE_FALSE(core_wav_fmt::parse_wav_format("mp3", fmt));

    REQUIRE(core_wav_fmt::estimate_wav_bytes(1000, 1, core_wav_fmt::WavSampleFormat::Pcm16) == 44 + 2000);
    REQUIRE(core_wav_fmt::estimate_wav_bytes(1000, 1, core_wav_fmt::WavSampleFormat::Pcm24) == 44 + 3000);
    REQUIRE(core_wav_fmt::estimate_wav_bytes(1000, 2, core_wav_fmt::WavSampleFormat::Float32) == 44 + 8000);

    const std::vector<float> samples = {0.0f, 0.5f, -1.2f, std::numeric_limits<float>::quiet_NaN()};
    const auto diag = core_wav_fmt::analyze_pcm_diagnostics(samples.data(), samples.size());
    REQUIRE(diag.peak_abs == Approx(1.2));
    REQUIRE(diag.clipped_samples == 1);
    REQUIRE(diag.non_finite_samples == 1);
    REQUIRE_FALSE(diag.is_silent);
}

TEST_CASE("CRVS05: RIFF WAV encoding for PCM16, PCM24, and IEEE Float32", "[unit][crvs05]") {
    const std::vector<float> pcm = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f};
    constexpr uint32_t kSr = 24000;

    SECTION("PCM16 header and payload") {
        auto wav = core_wav_fmt::encode_wav_bytes(pcm.data(), pcm.size(), kSr, 1, core_wav_fmt::WavSampleFormat::Pcm16);
        REQUIRE(wav.size() == core_wav_fmt::estimate_wav_bytes(pcm.size(), 1, core_wav_fmt::WavSampleFormat::Pcm16));
        REQUIRE(std::memcmp(wav.data(), "RIFF", 4) == 0);
        REQUIRE(std::memcmp(wav.data() + 8, "WAVE", 4) == 0);
        REQUIRE(read_u16_le(wav, 20) == 1); // PCM
        REQUIRE(read_u16_le(wav, 22) == 1); // mono
        REQUIRE(read_u32_le(wav, 24) == kSr);
        REQUIRE(read_u16_le(wav, 34) == 16); // 16-bit
        REQUIRE(read_u32_le(wav, 40) == pcm.size() * 2);
    }

    SECTION("PCM24 header and 3-byte signed LE payload") {
        auto wav = core_wav_fmt::encode_wav_bytes(pcm.data(), pcm.size(), kSr, 1, core_wav_fmt::WavSampleFormat::Pcm24);
        REQUIRE(wav.size() == core_wav_fmt::estimate_wav_bytes(pcm.size(), 1, core_wav_fmt::WavSampleFormat::Pcm24));
        REQUIRE(read_u16_le(wav, 20) == 1);  // PCM
        REQUIRE(read_u16_le(wav, 32) == 3);  // block align = 3 bytes
        REQUIRE(read_u16_le(wav, 34) == 24); // 24-bit
        REQUIRE(read_u32_le(wav, 40) == pcm.size() * 3);
        REQUIRE(read_s24_le(wav, 44 + 0) == 0);
        REQUIRE(read_s24_le(wav, 44 + 9) == 8388607);
        REQUIRE(read_s24_le(wav, 44 + 12) == -8388607);
    }

    SECTION("Float32 header and IEEE 754 payload") {
        auto wav =
            core_wav_fmt::encode_wav_bytes(pcm.data(), pcm.size(), kSr, 1, core_wav_fmt::WavSampleFormat::Float32);
        REQUIRE(wav.size() == core_wav_fmt::estimate_wav_bytes(pcm.size(), 1, core_wav_fmt::WavSampleFormat::Float32));
        REQUIRE(read_u16_le(wav, 20) == 3);  // IEEE float
        REQUIRE(read_u16_le(wav, 32) == 4);  // block align = 4 bytes
        REQUIRE(read_u16_le(wav, 34) == 32); // 32-bit
        REQUIRE(read_u32_le(wav, 40) == pcm.size() * 4);
        float decoded = 0.0f;
        std::memcpy(&decoded, wav.data() + 44 + 4, sizeof(float));
        REQUIRE(decoded == Approx(0.5f));
    }

    SECTION("strict_finite rejects NaN/Inf") {
        std::vector<float> bad = {0.1f, std::numeric_limits<float>::quiet_NaN(), 0.2f};
        auto rejected = core_wav_fmt::encode_wav_bytes(bad.data(), bad.size(), kSr, 1,
                                                       core_wav_fmt::WavSampleFormat::Float32, true);
        REQUIRE(rejected.empty());

        auto sanitized = core_wav_fmt::encode_wav_bytes(bad.data(), bad.size(), kSr, 1,
                                                        core_wav_fmt::WavSampleFormat::Float32, false);
        REQUIRE_FALSE(sanitized.empty());
    }
}

TEST_CASE("CRVS05: RIFF sizes include padding but data sizes do not", "[unit][crvs05][wav-padding]") {
    const float samples[] = {1.0f, -1.0f, 0.5f, -0.5f, 0.25f, -0.25f};
    struct FormatCase {
        core_wav_fmt::WavSampleFormat fmt;
        uint32_t bytes_per_sample;
    };
    const FormatCase formats[] = {{core_wav_fmt::WavSampleFormat::Pcm16, 2},
                                  {core_wav_fmt::WavSampleFormat::Pcm24, 3},
                                  {core_wav_fmt::WavSampleFormat::Float32, 4}};
    for (const auto& format : formats) {
        const auto fmt = format.fmt;
        for (const uint16_t channels : {1, 2}) {
            for (const size_t frames : {1, 2, 3}) {
                CAPTURE((int)fmt, channels, frames);
                const uint32_t data_bytes = (uint32_t)frames * channels * format.bytes_per_sample;
                const size_t file_bytes = 44 + data_bytes + (data_bytes & 1u);
                const auto wav = core_wav_fmt::encode_wav_bytes(samples, frames, 24000, channels, fmt);
                REQUIRE(wav.size() == file_bytes);
                REQUIRE(core_wav_fmt::estimate_wav_bytes(frames, channels, fmt) == file_bytes);
                REQUIRE(read_u32_le(wav, 4) == file_bytes - 8);
                REQUIRE(read_u32_le(wav, 40) == data_bytes);
                if (data_bytes & 1u)
                    REQUIRE(wav[44 + data_bytes] == 0);
            }
        }
    }
}

TEST_CASE("CRVS05: sizes and format fields must fit the WAV header", "[unit][crvs05]") {
    using core_wav_fmt::WavSampleFormat;
    const float sample = 0.25f;
    const uint64_t max_size = std::numeric_limits<uint64_t>::max();
    REQUIRE(core_wav_fmt::estimate_wav_bytes(max_size, 1, WavSampleFormat::Pcm24) == max_size);
    REQUIRE(
        core_wav_fmt::encode_wav_bytes(&sample, std::numeric_limits<size_t>::max(), 24000, 1, WavSampleFormat::Pcm24)
            .empty());
    // Both checks must reject metadata before reading any extra samples.
    REQUIRE(core_wav_fmt::encode_wav_bytes(&sample, 1, 24000, 32768, WavSampleFormat::Pcm16).empty());
    REQUIRE(
        core_wav_fmt::encode_wav_bytes(&sample, 1, std::numeric_limits<uint32_t>::max(), 1, WavSampleFormat::Float32)
            .empty());
}
