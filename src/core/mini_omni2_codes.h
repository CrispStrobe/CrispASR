// core/mini_omni2_codes.h — from the seven audio streams of Mini-Omni2 to the three codebooks of SNAC.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace core_mini_omni2 {

constexpr int kAudioCodes = 4096;  // ids of the codec; behind them are the special ids
constexpr int kAudioEnd = 4096;    // the last stream ends the reply with it
constexpr int kAudioLogits = 4160; // per stream, with the special ids. All take part in the choice of an id.
constexpr int kAudioStreams = 7;

// Stream i lags i steps behind the first one, and every stream starts with one step that carries no code: the first
// i + 1 steps of stream i are dropped, as in reconscruct_snac() of the original. Per step, codebook 0 gets one code,
// codebook 1 two and codebook 2 four. Returns the number of steps, 0 if the reply has no audio.
inline int align_streams(const std::vector<std::vector<int32_t>>& streams, std::vector<int32_t> (&codebooks)[3]) {
    for (auto& c : codebooks)
        c.clear();
    if (streams.size() != (size_t)kAudioStreams)
        return 0;
    int n_steps = (int)streams[kAudioStreams - 1].size() - kAudioStreams;
    for (int i = 0; i < kAudioStreams; i++)
        if ((int)streams[(size_t)i].size() < n_steps + i + 1)
            return 0;
    if (n_steps <= 0)
        return 0;
    static const int codebook[kAudioStreams] = {0, 1, 2, 2, 1, 2, 2};
    for (int step = 0; step < n_steps; step++)
        for (int i = 0; i < kAudioStreams; i++) {
            const int32_t id = streams[(size_t)i][(size_t)(step + i + 1)];
            codebooks[codebook[i]].push_back(id >= 0 && id < kAudioCodes ? id : 0);
        }
    return n_steps;
}

} // namespace core_mini_omni2
