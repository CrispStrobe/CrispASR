#pragma once

// Internal CPU/GPU diagnostic interface for crispasr-diff. No public ABI.
#include "moss_transcribe_diarize.h"
#include <vector>
#include <cmath>

namespace moss_diarize_diff {
// IDs are serialized as FP32. Validate before casting or allocating KV.
inline bool read_trajectory(const float* ids, size_t count, std::vector<int32_t>& out) {
    if (!ids || !count || count > 1024)
        return false;
    for (size_t i = 0; i < count; ++i) {
        const float id = ids[i];
        if (!std::isfinite(id) || id < 0 || id >= 16777216.0f || id != std::floor(id))
            return false;
    }
    out.assign(ids, ids + count);
    return true;
}

struct Trace {
    int width = 0, layers = 0, vocab = 0, encoder_width = 0;
    std::vector<float> mel, conv, encoder_layer_0, encoder_output, audio_embeds;
    std::vector<float> prompt_ids, prompt_embeds;
    // Last position of prefill, then one last position per forced token.
    std::vector<float> hidden, logits, predictions;
};

// Use an independent diff context. An empty trajectory stops before KV allocation.
bool replay(moss_diarize_context* ctx, const float* samples, int n_samples, const std::vector<int32_t>& trajectory,
            Trace& trace);
} // namespace moss_diarize_diff
