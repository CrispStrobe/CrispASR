#pragma once

#include "nemotron_fa_acoustic.h"
#include "nemotron_fa_heads.h"
#include "nemotron_fa_tokenizer.h"

namespace nemotron_fa {

struct original_options {
    bool start_head = true;
    bool end_head = true;
    bool repair = true;
    int head_batch_size = 64;
};

struct original_word_alignment {
    std::string text;
    double start, end; // seconds
    double ctc_start, ctc_end;
    double refined_start;
    bool repaired;
};

struct original_alignment {
    int ctc_frames = 0;
    tokenized_units tokens;
    std::vector<ctc_label_span> token_spans;
    std::vector<ctc_label_span> word_spans;
    std::vector<original_word_alignment> words;
};

// The native plain-text Original reference pipeline. This entry isolates
// orchestration for tests; all input acoustic states must belong to audio.
bool original_align_encoded(const local_head_weights* heads, const std::vector<float>& audio,
                            const std::vector<std::string>& units, const tokenized_units& tokens,
                            const acoustic_output& acoustic, const original_options& options,
                            original_alignment& output, std::string& error);

// Starts from finite 16 kHz mono PCM and independent explicit text units;
// never consumes reference token paths or acoustic states. With repair=false
// the pinned Original intentionally permits overlapping/raw START intervals.
// Limited to the current native 0.01–120 s frontend contract. No public
// runtime dispatch, speaker streams, resampling, quantization or V2 hybrid.
bool original_align(const unit_tokenizer& tokenizer, const unit_cleaner& cleaner, const acoustic_weights& acoustic,
                    const local_head_weights* heads, const std::vector<float>& audio,
                    const std::vector<std::string>& units, const original_options& options,
                    original_alignment& output, std::string& error, int threads = 1);

} // namespace nemotron_fa
