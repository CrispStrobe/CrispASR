// core/cpu_grouped_conv1d.h: a grouped convolution in time on (T, C) data.
//
// The convolution with 16 groups of 64 channels that tells a transformer the positions: kernel 31 in F5-TTS and its
// relatives, 128 in wav2vec 2.0 and its relatives. Every group runs on the tiles of core/cpu_packed_conv1d.h (AVX-512, AVX2, NEON).

#pragma once

#include "core/cpu_packed_conv1d.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

namespace core_cpu_conv1d {

struct PackedGroupedConv1d {
    int channels = 0, per_group = 0, kernel = 0, left = 0;
    std::vector<PackedConv1d> groups;

    // Weights [C][C / groups][K] and the bias [C] or null; `left_zeros` in front, as many frames out as in. False if this
    // CPU or the width of a group has no tiles; the caller keeps its own loops then.
    bool reset(const float* weights, const float* bias, int K, int C, int n_groups, int left_zeros, int n_threads = 1) {
        groups.clear();
        if (n_groups <= 0 || C % n_groups || resolve_isa(conv_isa(), C / n_groups) == Isa::scalar)
            return false;
        channels = C;
        per_group = C / n_groups;
        kernel = K;
        left = left_zeros;
        groups.resize((std::size_t)n_groups);
        core_parallel::for_each_chunk(n_groups, n_threads, [&](int begin, int end) {
            for (int g = begin; g < end; g++) {
                groups[(std::size_t)g].reset(weights + (std::size_t)g * per_group * per_group * K,
                                             bias ? bias + g * per_group : nullptr, K, per_group, per_group, 1, left);
                groups[(std::size_t)g].use_fused();
            }
        });
        return true;
    }

    bool empty() const { return groups.empty(); }

    // The frames [begin, end) of y from x, both T frames of C values.
    void run_rows(const float* x, float* y, int T, int begin, int end) const {
        constexpr int step = 240; // a multiple of the frames of every tile
        const int G = per_group, right = kernel - 1 - left;
        std::vector<float> in((std::size_t)(step + kernel) * G), out((std::size_t)(step + kernel) * G);
        for (int t = begin; t < end; t += step) {
            const int n = std::min(step, end - t);
            const int first = std::max(0, t - left), last = std::min(T, t + n + std::max(0, right));
            for (std::size_t g = 0; g < groups.size(); g++) {
                for (int i = first; i < last; i++)
                    std::memcpy(in.data() + (std::size_t)(i - first) * G, x + (std::size_t)i * channels + g * G,
                                (std::size_t)G * sizeof(float));
                groups[g].run_rows(in.data(), out.data(), last - first, t - first, t - first + n);
                for (int i = 0; i < n; i++)
                    std::memcpy(y + (std::size_t)(t + i) * channels + g * G,
                                out.data() + (std::size_t)(t - first + i) * G, (std::size_t)G * sizeof(float));
            }
        }
    }
};

} // namespace core_cpu_conv1d
