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

#include "core/parallel_for.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace core_dither {

// Add N(0, sigma^2) noise to x[0..n), seeded by `seed` (callers use the
// chunk length, as the reference does, so the result does not depend on how
// a batch was composed). The generator runs in order on the calling thread and
// only the transform is shared out, so the thread count changes no bit.
inline void add_gaussian(float* x, int n, float sigma, uint32_t seed, int n_threads = 1) {
    if (!x || n <= 0 || !(sigma > 0.0f))
        return;
    constexpr int kBlock = 1 << 17; // samples per round; bounds the buffer
    std::mt19937 rng(seed);
    std::vector<uint32_t> draws((size_t)std::min(n, kBlock) + 1);
    for (int begin = 0; begin < n; begin += kBlock) {
        const int len = std::min(kBlock, n - begin), pairs = (len + 1) / 2;
        float* y = x + begin;
        for (int i = 0; i < 2 * pairs; i++)
            draws[(size_t)i] = (uint32_t)rng();
        // Below some 4000 pairs a thread costs more than it saves.
        const int threads = std::min(n_threads, pairs / 4096);
        core_parallel::for_each_chunk(pairs, std::max(1, threads), [&](int p0, int p1) {
            const double two_pi = 6.283185307179586;
            auto uniform = [](uint32_t v) { return ((double)v + 1.0) / 4294967296.0; }; // (0, 1], so log() is finite
            for (int p = p0; p < p1; p++) {
                const double r = std::sqrt(-2.0 * std::log(uniform(draws[(size_t)p * 2])));
                const double th = two_pi * uniform(draws[(size_t)p * 2 + 1]);
                y[2 * p] += sigma * (float)(r * std::cos(th));
                if (2 * p + 1 < len)
                    y[2 * p + 1] += sigma * (float)(r * std::sin(th));
            }
        });
    }
}

} // namespace core_dither
