#pragma once

#include "nemotron_fa_ctc.h"

#include <cstdint>
#include <string>
#include <vector>

namespace nemotron_fa {

constexpr int local_channels = 91;
constexpr int local_start_frames = 49;
constexpr int local_context_width = 1280;

// Finite-input IEEE storage roundtrips shared by the Original and Dense diagnostics.
float round_bfloat16(float value);
float round_float16(float value);

struct local_timeline {
    int origin = 0; // 10 ms ticks
    int rows = 0;
    std::vector<float> values; // [rows, 91]
};

// Unnormalized shared PCM feature timeline for Original START and END heads.
// Different from the 128-mel acoustic encoder frontend.
bool make_local_timeline(const std::vector<float>& audio, local_timeline& output, std::string& error);

struct start_features {
    int words = 0;
    std::vector<float> audio;   // [words, 49, 91]
    std::vector<float> context; // [words, 4, 1280]: anchor, word, prev, next
    std::vector<float> curves;  // [words, 49, 2]: blank and first-token probabilities
    std::vector<uint8_t> context_valid;
    std::vector<uint8_t> audio_valid;
    std::vector<int> centers_ms;
    std::vector<int> peak_rel_ms;
};

// Build the unprepared START feature batch from a validated coarse token path.
// The word context pool includes a leading standalone SentencePiece spacing
// token, but the center and peak use the first content token.
bool make_start_features(const local_timeline& timeline, size_t audio_samples, const std::vector<float>& log_probs,
                         int frames, int vocab, int blank, const std::vector<float>& hidden,
                         const std::vector<int>& ids, const std::vector<word_cut>& cuts,
                         const std::vector<ctc_label_span>& token_spans, start_features& output, std::string& error);

// Match Original's two BF16 casts around feature normalization, and FP16
// context/curve casts. Values remain F32 storage; masks and times are unchanged.
bool prepare_start_features(const start_features& raw, const std::vector<float>& mean, const std::vector<float>& stddev,
                            start_features& output, std::string& error);

struct local_interval {
    double start, end; // seconds
};

// Neighbor overlap repair followed by duration-safe projection; no model.
bool repair_local_intervals(const std::vector<local_interval>& raw, double duration,
                            std::vector<local_interval>& output, std::string& error);

constexpr int local_end_frames = 77;
constexpr int local_end_channels = 98;
constexpr int local_end_offsets = 61;

struct end_features {
    int words = 0;
    std::vector<float> audio;             // [words, 77, 98], F16-rounded F32, flux slot zero
    std::vector<float> context;           // [words, 4, 1280], F16-rounded F32
    std::vector<float> flux;              // [words, 77], unrounded spectral flux side channel
    std::vector<uint8_t> candidate_valid; // [words, 61], -120..480 ms
    std::vector<int> centers_ms;
    std::vector<double> lower_ms, upper_ms, base_ms;
};

// Reference END depends on the frozen repaired START intervals. shared_start
// must come from make_start_features for the same CTC inputs: only its three
// word/neighbor pools are used; the END anchor is gathered independently.
bool make_end_features(const local_timeline& timeline, size_t audio_samples, const std::vector<float>& log_probs,
                       int frames, int vocab, int blank, const std::vector<float>& hidden, const std::vector<int>& ids,
                       const std::vector<word_cut>& cuts, const std::vector<ctc_label_span>& token_spans,
                       const start_features& shared_start, const std::vector<local_interval>& repaired,
                       end_features& output, std::string& error);

} // namespace nemotron_fa
