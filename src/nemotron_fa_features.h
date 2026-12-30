#pragma once

#include "nemotron_fa_ctc.h"

#include <cstdint>
#include <string>
#include <vector>

namespace nemotron_fa {

constexpr int local_channels = 91;
constexpr int local_start_frames = 49;
constexpr int local_context_width = 1280;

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

} // namespace nemotron_fa
