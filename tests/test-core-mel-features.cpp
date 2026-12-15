// test-core-mel-features.cpp — verification of core_mel normalization, pre-emphasis,
// layout, and multithreaded bit-exact parity across feature configurations.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "core/fft.h"
#include "core/mel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

void test_fft_r2c(const float* in, int N, float* out) {
    core_fft::fft_radix2_wrapper(in, N, out);
}

std::vector<float> generate_synthetic_audio(int n_samples, int sample_rate = 16000) {
    std::vector<float> audio((size_t)n_samples);
    for (int i = 0; i < n_samples; i++) {
        const double t = (double)i / sample_rate;
        audio[(size_t)i] = 0.6f * std::sin(2.0 * M_PI * 300.0 * t) + 0.3f * std::sin(2.0 * M_PI * 1200.0 * t) +
                           0.1f * std::sin(2.0 * M_PI * 3400.0 * t);
    }
    return audio;
}

std::vector<float> generate_window(int n_fft) {
    std::vector<float> win((size_t)n_fft);
    for (int i = 0; i < n_fft; i++) {
        win[(size_t)i] = 0.5f * (1.0f - std::cos(2.0f * (float)M_PI * (float)i / (float)(n_fft - 1)));
    }
    return win;
}

} // namespace

TEST_CASE("core_mel PerFeatureZ normalization with pre-emphasis and reflect-padding", "[mel][unit]") {
    const int sr = 16000;
    const int n_fft = 512;
    const int n_mels = 80;
    const int n_freqs = n_fft / 2 + 1;
    const int n_samples = sr * 4; // 4 seconds of audio

    const auto audio = generate_synthetic_audio(n_samples, sr);
    const auto win = generate_window(n_fft);
    const auto fb = core_mel::build_slaney_fb(sr, n_fft, n_mels, 0.0f, 8000.0f, core_mel::FbLayout::MelsFreqs);

    core_mel::Params p;
    p.n_fft = n_fft;
    p.hop_length = 160;
    p.win_length = n_fft;
    p.n_mels = n_mels;
    p.log_base = core_mel::LogBase::Ln;
    p.log_eps = 1e-5f;
    p.log_guard = core_mel::LogGuard::AddEpsilon;
    p.spec_kind = core_mel::SpecKind::Power;
    p.norm = core_mel::Normalization::PerFeatureZ;
    p.layout = core_mel::Layout::TimeMels;
    p.fb_layout = core_mel::FbLayout::MelsFreqs;
    p.center_pad = true;
    p.center_pad_reflect = true;
    p.preemph = 0.97f;

    int T_single = 0;
    p.n_threads = 1;
    const auto mel_single = core_mel::compute(audio.data(), (int)audio.size(), win.data(), n_fft, fb.data(), n_freqs,
                                              test_fft_r2c, p, T_single);

    int T_multi = 0;
    p.n_threads = 8;
    const auto mel_multi = core_mel::compute(audio.data(), (int)audio.size(), win.data(), n_fft, fb.data(), n_freqs,
                                             test_fft_r2c, p, T_multi);

    REQUIRE(T_single > 0);
    REQUIRE(T_single == T_multi);
    REQUIRE(mel_single.size() == mel_multi.size());

    // Verify bit-identical results across all elements
    size_t diff_count = 0;
    for (size_t i = 0; i < mel_single.size(); i++) {
        if (mel_single[i] != mel_multi[i]) {
            diff_count++;
        }
    }
    REQUIRE(diff_count == 0);

    // Verify PerFeatureZ properties: per mel band mean should be close to 0 and std close to 1 / (std + 1e-5)
    for (int m = 0; m < n_mels; m++) {
        double sum = 0.0;
        for (int t = 0; t < T_single; t++) {
            sum += mel_single[(size_t)t * n_mels + m];
        }
        const double mean = sum / T_single;
        REQUIRE_THAT(mean, Catch::Matchers::WithinAbs(0.0, 1e-4));
    }
}

TEST_CASE("core_mel MelsTime transposed layout bit-exact parity", "[mel][unit]") {
    const int sr = 16000;
    const int n_fft = 512;
    const int n_mels = 128;
    const int n_freqs = n_fft / 2 + 1;
    const int n_samples = sr * 3;

    const auto audio = generate_synthetic_audio(n_samples, sr);
    const auto win = generate_window(n_fft);
    const auto fb = core_mel::build_htk_fb(sr, n_fft, n_mels, 0.0f, 8000.0f, core_mel::FbLayout::MelsFreqs);

    core_mel::Params p;
    p.n_fft = n_fft;
    p.hop_length = 160;
    p.win_length = n_fft;
    p.n_mels = n_mels;
    p.log_base = core_mel::LogBase::Log10;
    p.log_eps = 1e-10f;
    p.log_guard = core_mel::LogGuard::MaxClip;
    p.norm = core_mel::Normalization::None;
    p.layout = core_mel::Layout::MelsTime;
    p.fb_layout = core_mel::FbLayout::MelsFreqs;
    p.center_pad = true;
    p.center_pad_reflect = false;

    int T_single = 0;
    p.n_threads = 1;
    const auto mel_single = core_mel::compute(audio.data(), (int)audio.size(), win.data(), n_fft, fb.data(), n_freqs,
                                              test_fft_r2c, p, T_single);

    int T_multi = 0;
    p.n_threads = 8;
    const auto mel_multi = core_mel::compute(audio.data(), (int)audio.size(), win.data(), n_fft, fb.data(), n_freqs,
                                             test_fft_r2c, p, T_multi);

    REQUIRE(T_single > 0);
    REQUIRE(T_single == T_multi);
    REQUIRE(mel_single.size() == mel_multi.size());

    size_t diff_count = 0;
    for (size_t i = 0; i < mel_single.size(); i++) {
        if (mel_single[i] != mel_multi[i]) {
            diff_count++;
        }
    }
    REQUIRE(diff_count == 0);
}

TEST_CASE("core_mel GlobalClipMax normalization bit-exact parity", "[mel][unit]") {
    const int sr = 16000;
    const int n_fft = 400;
    const int n_mels = 80;
    const int n_freqs = n_fft / 2 + 1;
    const int n_samples = sr * 2;

    const auto audio = generate_synthetic_audio(n_samples, sr);
    const auto win = generate_window(n_fft);
    const auto fb = core_mel::build_slaney_fb(sr, n_fft, n_mels, 0.0f, 8000.0f, core_mel::FbLayout::MelsFreqs);

    core_mel::Params p;
    p.n_fft = 512;
    p.hop_length = 160;
    p.win_length = n_fft;
    p.n_mels = n_mels;
    p.log_base = core_mel::LogBase::Log10;
    p.log_guard = core_mel::LogGuard::MaxClip;
    p.log_eps = 1e-5f;
    p.norm = core_mel::Normalization::GlobalClipMax;
    p.layout = core_mel::Layout::TimeMels;
    p.center_pad = true;

    int T_single = 0;
    p.n_threads = 1;
    const auto mel_single = core_mel::compute(audio.data(), (int)audio.size(), win.data(), n_fft, fb.data(), n_freqs,
                                              test_fft_r2c, p, T_single);

    int T_multi = 0;
    p.n_threads = 8;
    const auto mel_multi = core_mel::compute(audio.data(), (int)audio.size(), win.data(), n_fft, fb.data(), n_freqs,
                                             test_fft_r2c, p, T_multi);

    REQUIRE(T_single > 0);
    REQUIRE(T_single == T_multi);
    REQUIRE(mel_single.size() == mel_multi.size());

    size_t diff_count = 0;
    for (size_t i = 0; i < mel_single.size(); i++) {
        if (mel_single[i] != mel_multi[i]) {
            diff_count++;
        }
    }
    REQUIRE(diff_count == 0);
}

TEST_CASE("core_mel GlobalClipMax takes the clip ceiling from clip_percentile over the real frames", "[mel][unit]") {
    const int sr = 16000, n_fft = 512, n_mels = 128, n_freqs = n_fft / 2 + 1; // radix-2 FFT
    auto audio = generate_synthetic_audio(sr * 4, sr);
    for (float& x : audio)
        x *= 0.05f;
    for (int i = 0; i < 0.05 * sr; i++) // a 50 ms full-scale click, 26 dB over the signal
        audio[(size_t)(2 * sr + i)] = (i % 2) ? 1.0f : -1.0f;
    const auto win = generate_window(n_fft);
    const auto fb = core_mel::build_slaney_fb(sr, n_fft, n_mels, 0.0f, 8000.0f, core_mel::FbLayout::MelsFreqs);

    core_mel::Params p;
    p.n_fft = n_fft;
    p.hop_length = 160;
    p.win_length = n_fft;
    p.n_mels = n_mels;
    p.log_base = core_mel::LogBase::Log10;
    p.log_guard = core_mel::LogGuard::MaxClip;
    p.log_eps = 1e-10f;
    p.layout = core_mel::Layout::TimeMels;
    p.norm = core_mel::Normalization::None;
    int T = 0;
    const auto raw =
        core_mel::compute(audio.data(), (int)audio.size(), win.data(), n_fft, fb.data(), n_freqs, test_fft_r2c, p, T);
    REQUIRE(T > 0);

    // numpy.percentile(raw, 99), linear interpolation.
    std::vector<float> sorted(raw);
    std::sort(sorted.begin(), sorted.end());
    const double pos = 0.99 * (double)(sorted.size() - 1);
    const size_t lo = (size_t)pos;
    const float pct = sorted[lo] + (float)(pos - (double)lo) * (sorted[lo + 1] - sorted[lo]);
    REQUIRE(pct < sorted.back() - 1.0f); // the click lifts the maximum, not the percentile

    // Padded to twice the length: the padding must not move the percentile.
    p.norm = core_mel::Normalization::GlobalClipMax;
    p.clip_percentile = 99.0f;
    p.pad_to_T = 2 * T;
    int T_pad = 0;
    const auto mel =
        core_mel::compute(audio.data(), (int)audio.size(), win.data(), n_fft, fb.data(), n_freqs, test_fft_r2c, p, T_pad);
    REQUIRE(T_pad == 2 * T);
    const float floor_v = pct - 8.0f;
    float max_diff = 0.0f;
    for (size_t i = 0; i < raw.size(); i++)
        max_diff = std::max(max_diff, std::fabs(mel[i] - (std::max(raw[i], floor_v) + 4.0f) / 4.0f));
    REQUIRE(max_diff < 1e-6f);
    REQUIRE_THAT(mel.back(), Catch::Matchers::WithinAbs((floor_v + 4.0f) / 4.0f, 1e-6));
}

TEST_CASE("core_mel restores a window and filterbank stored as bf16", "[mel][unit]") {
    const int sr = 16000, n_fft = 512, n_mels = 128;
    auto bf16 = [](std::vector<float> v) {
        for (float& x : v) {
            uint32_t bits;
            std::memcpy(&bits, &x, sizeof(bits));
            bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u; // to nearest, ties to even
            std::memcpy(&x, &bits, sizeof(bits));
        }
        return v;
    };
    const auto win = generate_window(400);
    const auto fb = core_mel::build_slaney_fb(sr, n_fft, n_mels, 0.0f, 8000.0f);

    auto w = bf16(win), f = bf16(fb);
    REQUIRE(w != win);
    REQUIRE(core_mel::restore_rounded_frontend(w, f, sr, n_fft, n_mels) == 2);
    REQUIRE(f == fb);
    for (size_t i = 0; i < w.size(); i++)
        REQUIRE(std::fabs(w[i] - win[i]) < 1e-6f);

    // A different window (periodic Hann) or filterbank (HTK) is the model's own choice: untouched.
    std::vector<float> periodic(400);
    for (int i = 0; i < 400; i++)
        periodic[(size_t)i] = 0.5f - 0.5f * std::cos(2.0f * (float)M_PI * (float)i / 400.0f);
    auto w2 = periodic, f2 = core_mel::build_htk_fb(sr, n_fft, n_mels, 0.0f, 8000.0f);
    const auto htk = f2;
    REQUIRE(core_mel::restore_rounded_frontend(w2, f2, sr, n_fft, n_mels) == 0);
    REQUIRE(w2 == periodic);
    REQUIRE(f2 == htk);
}
