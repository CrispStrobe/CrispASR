#pragma once

#include "nemotron_fa_ctc.h"

#include <cstdint>
#include <string>

namespace nemotron_fa {

// Word-conditioned Dense scores on the physical 10 ms grid. Global logits
// [ticks,2], per-word condition [words,2,ticks]; both float32.
struct hybrid_dense_scores {
    int ticks = 0, words = 0;
    std::vector<float> global;
    std::vector<float> conditioned;
};

// Linear interpolation with endpoint saturation (dense_at in pinned V2).
bool hybrid_dense_at(const hybrid_dense_scores& dense, int endpoint, int candidates,
                     const std::vector<double>& times_ms, std::vector<double>& output, std::string& error);

// Dense max potential +/-10 ms around each 40 ms CTC frame, plus the
// interpolated masked START score bonus. Output [words,frames+1], float64.
bool hybrid_boundary_scores(const hybrid_dense_scores& dense, int frames, const std::vector<int>& centers_ms,
                            const std::vector<float>& start_logits, const std::vector<uint8_t>& start_valid,
                            std::vector<double>& output, std::string& error);

// Pinned plain-text boundary-aware search, oracle=false, selected or full
// float32 CTC log probabilities [frames,vocab]. Entry bonus only on first
// content token, duration penalty on the internal blank states of a word.
bool hybrid_ctc_path(const std::vector<float>& log_probs, int frames, int vocab, int blank,
                     const std::vector<int>& ids, const std::vector<word_cut>& cuts,
                     const std::vector<double>& boundary_scores, std::vector<ctc_label_span>& spans,
                     std::string& error);

struct hybrid_fusion_batch {
    int endpoint = 0, words = 0, candidates = 0;
    std::vector<float> local, dense; // masked/max-normalized, clipped [-24,0]
    std::vector<float> features;     // [words,15], posterior slots 8:12 zero
    std::vector<uint8_t> valid, bad;
    std::vector<float> times, lower, upper, fallback; // milliseconds
};

// Source nofb_features: no fake posterior, retain explicit all-invalid
// fallback and exact per-word raw interval duration/bounds inputs.
bool hybrid_fusion_features(int endpoint, int words, const std::vector<float>& local_logits,
                            const std::vector<double>& dense_logits, const std::vector<uint8_t>& valid,
                            const std::vector<double>& times_ms, const std::vector<double>& raw_start_ms,
                            const std::vector<double>& raw_end_ms, const std::vector<double>& lower_ms,
                            const std::vector<double>& upper_ms, const std::vector<double>& fallback_ms,
                            hybrid_fusion_batch& output, std::string& error);

enum class hybrid_fusion_method { mean, median };

// a [words,4] is the adaptive 15->32->4 MLP output. This function covers
// only the pinned fb=False contract, bias, masked distribution and clamp.
bool hybrid_fusion_apply(const hybrid_fusion_batch& batch, const std::vector<float>& a, hybrid_fusion_method method,
                         std::vector<float>& times_ms, std::vector<float>& probabilities, std::string& error);

// Pinned exact_end_bounds: validate float32 Fusion output to 0.01 ms,
// then remove END rounding via exact float64 bounds; never change START.
bool hybrid_exact_end_bounds(const std::vector<double>& repaired_starts_ms, const std::vector<float>& predicted_ends_ms,
                             const std::vector<double>& lower_ms, const std::vector<double>& upper_ms,
                             double begin_ms, double end_ms, std::vector<double>& ends_ms, std::string& error);

} // namespace nemotron_fa
