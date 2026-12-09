// core/dither.h — deterministic Gaussian dither for feature front ends.
//
// Several checkpoints' feature extractors add a tiny amount of Gaussian noise
// to the waveform before the STFT (`dither` in processor_config.json, e.g.
// 1e-5 for Cohere Transcribe 2). Its job is not to change speech features but
// to keep digital silence from collapsing into a constant: with all-zero input
// every mel bin is the same value, a per-feature z-normalization maps that to
// all zeros, and the model sees an input it never saw in training.
//
// The noise is reproducible across platforms: std::mt19937 output is fixed by
// the standard, but std::normal_distribution is not, so the normal deviates
// come from an explicit Box–Muller transform.

#pragma once

#include <cmath>
#include <cstdint>
#include <random>

namespace core_dither {

// Add N(0, sigma^2) noise to x[0..n), seeded by `seed` (callers use the
// chunk length, as the reference does, so the result does not depend on how
// a batch was composed).
inline void add_gaussian(float* x, int n, float sigma, uint32_t seed) {
    if (!x || n <= 0 || !(sigma > 0.0f))
        return;
    std::mt19937 rng(seed);
    const double two_pi = 6.283185307179586;
    auto uniform = [&rng]() { // (0, 1], never 0, so log() is finite
        return ((double)rng() + 1.0) / 4294967296.0;
    };
    for (int i = 0; i < n; i += 2) {
        const double r = std::sqrt(-2.0 * std::log(uniform()));
        const double th = two_pi * uniform();
        x[i] += sigma * (float)(r * std::cos(th));
        if (i + 1 < n)
            x[i + 1] += sigma * (float)(r * std::sin(th));
    }
}

} // namespace core_dither
