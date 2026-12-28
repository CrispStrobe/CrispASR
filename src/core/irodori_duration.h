// core/irodori_duration.h — length of an Irodori-TTS clip from the duration predictor's logits, one per token.
//
// The start token stands for the time without words. The predictor gives it about 12 latent frames (0.5 s) or 45 to
// 50 (2 s), and in 2 s the model says something that is not in the text, before or after it. So it gets 12 at most.

#pragma once

#include <algorithm>
#include <cmath>

namespace core_irodori {

constexpr float k_start_frames = 12.0f;

inline double token_frames(float logit) { // softplus
    return (double)std::max(logit, 0.0f) + std::log1p(std::exp(-std::fabs((double)logit)));
}

// `max_start_frames` <= 0: no limit, as in the original. `has_start`: the first token is the start token.
inline double total_frames(const float* logits, int n, bool has_start, float max_start_frames) {
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        double frames = token_frames(logits[i]);
        if (i == 0 && has_start && n > 1 && max_start_frames > 0.0f)
            frames = std::min(frames, (double)max_start_frames);
        total += frames;
    }
    return total;
}

} // namespace core_irodori
