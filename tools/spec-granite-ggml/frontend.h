// SPDX-License-Identifier: MIT
#pragma once

#include <vector>

namespace granite5 {

// Mono 16 kHz PCM (at least 1120 samples in [-1, 1]) and the checkpoint's
// F32 frontend.mel_filterbank (80 rows of 257 weights) and frontend.window
// (400 samples). Accepts 1 to 64 threads.
// Returns [ceil(floor(n_samples/160)/2), 320], with no batch padding.
std::vector<float> frontend(const std::vector<float>& pcm, const float* filters, const float* window, int threads);

} // namespace granite5
