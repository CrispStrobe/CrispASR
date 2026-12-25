// SPDX-License-Identifier: MIT
#include "frontend.h"

#include "core/fft.h"
#include "core/mel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace granite5 {

std::vector<float> frontend(const std::vector<float>& pcm, const float* filters, const float* window, int threads) {
    constexpr int hop = 160;
    constexpr int bins = 80;
    constexpr int fft = 512;
    if (!filters || !window || threads < 1 || threads > 64 || pcm.size() > std::numeric_limits<int>::max() - fft) {
        throw std::invalid_argument("Granite frontend: invalid tables, thread count or sample count");
    }
    const int hops = static_cast<int>(pcm.size()) / hop;
    const int frames = hops + (hops % 2);
    // Two stride-2 encoder layers need at least four pairs.
    if (frames < 8 || !std::all_of(pcm.begin(), pcm.end(), [](float x) { return std::abs(x) <= 1.0f; })) {
        throw std::invalid_argument("Granite frontend: expected at least 1120 normalized PCM samples");
    }

    // GraniteSpeech5FeatureExtractor rounds the number of complete hops up
    // to an even count *before* finding the utterance peak. A centered STFT
    // contributes one extra frame, which is wanted only for odd hop counts.
    // Exactly on an odd hop boundary, append one zero before reflection.
    std::vector<float> extended;
    if (hops % 2 && pcm.size() % hop == 0) {
        extended.reserve(pcm.size() + 1);
        extended.assign(pcm.begin(), pcm.end());
        extended.push_back(0.0f);
    }
    const auto& samples = extended.empty() ? pcm : extended;
    core_mel::Params p;
    p.n_fft = fft;
    p.win_length = 400;
    p.hop_length = hop;
    p.n_mels = bins;
    p.center_pad_reflect = true;
    p.drop_last_frame = hops % 2 == 0;
    p.layout = core_mel::Layout::TimeMels;
    p.fb_layout = core_mel::FbLayout::MelsFreqs;
    p.log_guard = core_mel::LogGuard::MaxClip;
    p.log_base = core_mel::LogBase::Log10;
    p.norm = core_mel::Normalization::GlobalClipMax;
    p.n_threads = threads;
    int rows = 0;
    // The shared mixed-radix path also accepts 512. Its direct twiddles
    // avoid accumulated phase error in the quiet bins of this log spectrum.
    const auto mel = core_mel::compute(samples.data(), static_cast<int>(samples.size()), window, p.win_length,
                                       filters, fft / 2 + 1, core_fft::fft_nonpow2_r2c, p, rows);
    if (rows != frames) {
        throw std::runtime_error("Granite frontend: unexpected frame count");
    }

    // Three-frame deltas with endpoint replication, computed across pair
    // boundaries. Each adjacent pair contributes [mel0, delta0, mel1, delta1].
    std::vector<float> features(2 * mel.size());
    for (int t = 0; t < rows; ++t) {
        const float* frame = mel.data() + t * bins;
        const float* prev = t > 0 ? frame - bins : frame;
        const float* next = t + 1 < rows ? frame + bins : frame;
        float* output = features.data() + 2 * t * bins;
        std::copy_n(frame, bins, output);
        for (int m = 0; m < bins; ++m) {
            output[bins + m] = 0.5f * (next[m] - prev[m]);
        }
    }
    return features;
}

} // namespace granite5
