// core/audio_snr.h — header-only speech SNR estimation and observation-adding
// denoise gate (ENS02, cleanroom).
//
// Zero external dependencies beyond C++17 standard headers. Provides:
//   1. `estimate_speech_snr_db`: fast frame-energy percentile SNR estimator
//      (20 ms frames, 10 ms hop, 90th-percentile speech level vs 15th-percentile
//      non-silent noise floor). Used to gate speech enhancement so clean speech
//      incurs 0.00s neural denoising overhead.
//   2. `mix_observation_adding`: dry/wet linear blend `out = (1-mix)*orig + mix*enh`
//      (e.g. mix=0.5 observation adding to preserve acoustic cues and suppress
//      denoiser distortion on ASR).
//   3. `evaluate_denoise_gate`: combines SNR gate threshold and dry/wet mix into
//      a single deterministic decision struct.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace core_audio_snr {

struct SnrEstimate {
    float snr_db = 0.0f;
    float speech_rms_db = -120.0f;
    float noise_rms_db = -120.0f;
    size_t n_frames = 0;
    bool valid = false;
};

struct DenoiseGateDecision {
    bool should_denoise = false;
    float estimated_snr_db = 0.0f;
    bool snr_valid = false;
    float mix = 0.5f;
};

// Estimate speech-to-noise ratio (dB) from a mono float32 waveform in [-1, 1].
// Uses 20 ms frames with 10 ms hop. Ignores exact digital silence frames (< -96 dBFS)
// when estimating the noise floor unless the entire clip is silent.
inline SnrEstimate estimate_speech_snr_db(const float* samples, size_t n_samples, int sample_rate = 16000) {
    SnrEstimate est;
    if (!samples || n_samples == 0 || sample_rate <= 0)
        return est;

    const size_t frame_len = std::max<size_t>(1, (size_t)sample_rate / 50); // 20 ms
    const size_t hop_len = std::max<size_t>(1, frame_len / 2);              // 10 ms
    if (n_samples < frame_len)
        return est;

    constexpr double kEpsPower = 1e-12; // -120 dBFS
    constexpr double kDigitalZeroPower = 1e-10;

    std::vector<double> all_db;
    std::vector<double> active_db;
    const size_t approx_frames = (n_samples - frame_len) / hop_len + 1;
    all_db.reserve(approx_frames);
    active_db.reserve(approx_frames);

    for (size_t pos = 0; pos + frame_len <= n_samples; pos += hop_len) {
        double sum_sq = 0.0;
        for (size_t i = 0; i < frame_len; ++i) {
            const double v = (double)samples[pos + i];
            sum_sq += v * v;
        }
        const double mean_sq = sum_sq / (double)frame_len;
        const double db = 10.0 * std::log10(std::max(mean_sq, kEpsPower));
        all_db.push_back(db);
        if (mean_sq > kDigitalZeroPower)
            active_db.push_back(db);
    }

    est.n_frames = all_db.size();
    if (est.n_frames < 4)
        return est;

    // If the entire clip is digital silence, report invalid/no-speech.
    if (active_db.empty())
        return est;

    std::sort(all_db.begin(), all_db.end());
    std::sort(active_db.begin(), active_db.end());

    auto percentile = [](const std::vector<double>& sorted, double p) -> double {
        if (sorted.empty())
            return -120.0;
        const double idx = p * (double)(sorted.size() - 1);
        const size_t lo = (size_t)std::floor(idx);
        const size_t hi = std::min(sorted.size() - 1, lo + 1);
        const double frac = idx - (double)lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    };

    // Speech level = 90th percentile of active frames.
    // Noise floor = 15th percentile of active frames when >= 10 active frames
    // (robust to leading/trailing digital zero padding); otherwise fall back to
    // 15th percentile of all frames.
    const double speech_db = percentile(active_db, 0.90);
    const double noise_db = active_db.size() >= 10 ? percentile(active_db, 0.15) : percentile(all_db, 0.15);

    est.speech_rms_db = (float)speech_db;
    est.noise_rms_db = (float)noise_db;
    est.snr_db = (float)std::max(0.0, speech_db - noise_db);
    est.valid = true;
    return est;
}

// Blend original and enhanced waveforms with observation adding:
//   out[i] = (1 - mix) * orig[i] + mix * enhanced[i]
// Safe for in-place usage (`out == orig` or `out == enhanced`).
inline void mix_observation_adding(const float* orig, const float* enhanced, float* out, size_t n_samples, float mix) {
    if (!orig || !enhanced || !out || n_samples == 0)
        return;
    const float w_enh = std::max(0.0f, std::min(1.0f, std::isnan(mix) ? 0.5f : mix));
    const float w_orig = 1.0f - w_enh;
    for (size_t i = 0; i < n_samples; ++i)
        out[i] = w_orig * orig[i] + w_enh * enhanced[i];
}

// Decide whether to invoke speech enhancement given an SNR gate threshold (dB).
//   - If `mix <= 0.0f`: bypass (no effect).
//   - If `snr_gate_db <= -100.0f`: gate disabled -> always denoise.
//   - Otherwise: estimate SNR and denoise iff `est.valid && est.snr_db < snr_gate_db`.
inline DenoiseGateDecision evaluate_denoise_gate(const float* samples, size_t n_samples, int sample_rate,
                                                 float snr_gate_db, float mix) {
    DenoiseGateDecision d;
    d.mix = std::max(0.0f, std::min(1.0f, std::isnan(mix) ? 0.5f : mix));
    if (d.mix <= 0.0f || !samples || n_samples == 0) {
        d.should_denoise = false;
        return d;
    }
    if (snr_gate_db <= -100.0f) {
        d.should_denoise = true;
        return d;
    }
    const SnrEstimate est = estimate_speech_snr_db(samples, n_samples, sample_rate);
    d.estimated_snr_db = est.snr_db;
    d.snr_valid = est.valid;
    d.should_denoise = est.valid && (est.snr_db < snr_gate_db);
    return d;
}

} // namespace core_audio_snr
