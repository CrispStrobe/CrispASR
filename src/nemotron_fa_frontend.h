#pragma once

#include <vector>

namespace nemotron_fa {

// Plain-text Nemotron Ultra V2 pinned frontend. The checkpoint's window and
// filter bank are widened from BF16 to F32, not regenerated.
struct frontend_output {
    // Centered STFT frames, including final masked one.
    int frames = 0;
    // floor(audio_samples / 160)
    int valid_frames = 0;
    // [128, frames], feature-major, before and after per-feature normalization.
    std::vector<float> mel;
    std::vector<float> normalized;
};

bool frontend(const std::vector<float>& audio, const std::vector<float>& window, const std::vector<float>& filterbank,
              frontend_output& output);

// Stack consecutive valid frames in time-major order, zero-padding to 8. The
// caller supplies one independent encoder chunk (at most 3000 mel frames).
bool stack_features(const frontend_output& input, int begin, int count, std::vector<float>& output);

} // namespace nemotron_fa
