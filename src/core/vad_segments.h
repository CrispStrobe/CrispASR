#pragma once
#include "crispasr.h"

// whisper_vad_segments_from_probs for probabilities of any detector: one per
// n_window samples (16 kHz). Same thresholds, padding and merging as Silero.
// Free the result with whisper_vad_free_segments.
struct whisper_vad_segments* crispasr_vad_segments_from_probs(const float* probs, int n_probs, int n_window,
                                                              struct whisper_vad_params params);
