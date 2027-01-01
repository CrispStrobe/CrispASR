#pragma once

#include "nemotron_fa_dense.h"
#include "nemotron_fa_original.h"

namespace nemotron_fa {

struct hybrid_diagnostic_alignment {
    original_alignment alignment;
    std::vector<ctc_label_span> initial_path;
    bool path_changed = false;
};

// Joined native F32 CPU diagnostic. Not the pinned CUDA BF16 Hybrid runtime.
// Dense conditioning uses the initial path, while START/END pools follow the
// selected boundary-aware path. All final intervals are strictly physical.
bool hybrid_align_encoded_f32(const local_head_weights& heads, const local_head_weights& hybrid,
                              hybrid_fusion_method start_method, hybrid_fusion_method end_method,
                              const std::vector<float>& audio, const std::vector<std::string>& units,
                              const tokenized_units& tokens, const acoustic_output& acoustic, int head_batch_size,
                              hybrid_diagnostic_alignment& output, std::string& error);

bool hybrid_align_f32(const unit_tokenizer& tokenizer, const unit_cleaner& cleaner, const acoustic_weights& acoustic,
                      const local_head_weights& heads, const local_head_weights& hybrid,
                      hybrid_fusion_method start_method, hybrid_fusion_method end_method,
                      const std::vector<float>& audio, const std::vector<std::string>& units, int head_batch_size,
                      hybrid_diagnostic_alignment& output, std::string& error, int threads = 1);

} // namespace nemotron_fa
