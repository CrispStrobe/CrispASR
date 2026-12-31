#pragma once

#include "nemotron_fa_heads.h"
#include "nemotron_fa_hybrid.h"

namespace nemotron_fa {

// Pinned Dense word-mode row, including exact source storage casts, padding
// and original-path word means. F32 storage of rounded BF16 input values.
struct hybrid_dense_input {
    int ticks = 0, padded_ticks = 0, words = 0;
    std::vector<float> mel;     // [padded_ticks,80]
    std::vector<float> hidden;  // [padded_ticks/4,1280]
    std::vector<float> context; // [words,1280]
    std::vector<uint8_t> valid;  // [padded_ticks]
};

bool make_hybrid_dense_input(const local_timeline& timeline, size_t audio_samples, const std::vector<float>& hidden,
                             int frames, const std::vector<word_cut>& cuts, const std::vector<ctc_label_span>& spans,
                             const std::vector<float>& mean, const std::vector<float>& stddev,
                             hybrid_dense_input& output, std::string& error);

// Real-weight F32 CPU diagnostic corresponding to Dense('word',128) WITHOUT
// CUDA autocast. Inputs preserve source half/BF16 storage semantics; output
// explicitly does not claim trained CUDA BF16 parity.
bool hybrid_dense_forward_f32(const local_head_weights& weights, const hybrid_dense_input& input,
                              hybrid_dense_scores& output, std::string& error);

// Pinned fb=False learned 15->32->4 adaptive MLP in F32, then the native
// source mean/median fusion contract. Static weights are not consulted.
bool hybrid_fusion_forward(const local_head_weights& weights, const hybrid_fusion_batch& input,
                           hybrid_fusion_method method, std::vector<float>& adaptive, std::vector<float>& times_ms,
                           std::vector<float>& probabilities, std::string& error);

namespace dense_detail {
bool masked_group_norm(std::vector<float>& values, const std::vector<uint8_t>& valid, int width, int groups);
} // namespace dense_detail

} // namespace nemotron_fa
