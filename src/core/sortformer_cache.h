// sortformer_cache.h — Sidon PR #27's refreshed Arrival-Order Speaker Cache ranking.
//
// The cache keeps its original confidence scores after compression. Once every channel has
// been represented, old near-certain frames can crowd out a current voice. This ranking
// gives clear recent frames a chance against them and keeps strong old examples for active
// channels. It changes only the order in which frames compete for cache slots; cached
// predictions, speaker order and the cache size stay the same.
#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace sortformer_cache {

// scores and probs are [n_frames][n_spk] at the encoder frame rate. The first `length`
// rows are the already compressed cache; the rest are new frames. `history` is the number
// of strongest old frames per speaker that may receive the retention bonus.
// Returns true when the ranking was refreshed.
inline bool refresh_scores(std::vector<float>& scores, const std::vector<float>& probs, int n_frames, int n_spk,
                           int length, int history) {
    if (n_spk <= 0 || length <= 0 || n_frames <= length || history < 0)
        return false;
    for (int s = 0; s < n_spk; ++s) {
        bool represented = false;
        for (int f = 0; f < length; ++f) {
            if (probs[(size_t)f * n_spk + s] > 0.5f) {
                represented = true;
                break;
            }
        }
        if (!represented)
            return false;
    }

    const float ln2 = std::log(2.0f);
    std::vector<int> idx((size_t)length);
    for (int s = 0; s < n_spk; ++s) {
        bool recent = false;
        for (int f = length; f < n_frames; ++f) {
            if (scores[(size_t)f * n_spk + s] > 0.0f) {
                recent = true;
                break;
            }
        }
        if (!recent)
            continue;

        // Clear recent frames get half a bit; weak or overlapping frames have no positive score.
        for (int f = length; f < n_frames; ++f) {
            float& v = scores[(size_t)f * n_spk + s];
            if (v > 0.0f)
                v += ln2 / 2.0f;
        }
        if (history == 0)
            continue;

        // Keep the strongest old examples when the same channel also has new clear speech.
        std::iota(idx.begin(), idx.end(), 0);
        const int k = std::min(history, length);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
            const float va = scores[(size_t)a * n_spk + s];
            const float vb = scores[(size_t)b * n_spk + s];
            return va > vb || (va == vb && a < b);
        });
        for (int i = 0; i < k; ++i) {
            float& v = scores[(size_t)idx[(size_t)i] * n_spk + s];
            if (v > 0.0f)
                v += ln2;
        }
    }
    return true;
}

} // namespace sortformer_cache
