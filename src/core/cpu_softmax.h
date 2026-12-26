// core/cpu_softmax.h — softmax of a row of attention scores, for hand-written CPU attention.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace core_cpu_softmax {

// exp(x) for x <= 0, as differences to a maximum are: 0 below -87 (single precision ends there), else a relative error of
// a few 1e-7. No calls: compilers vectorize loops over it.
inline float exp_nonpositive(float x) {
    constexpr float kLn2A = 0.693359375f, kLn2B = -2.12194440e-4f, kInvLn2 = 1.44269504f;
    const float v = x > -87.0f ? x : -87.0f;
    const int32_t k = (int32_t)(v * kInvLn2 - 0.5f);
    const float r = (v - (float)k * kLn2A) - (float)k * kLn2B;
    const float p =
        1.0f +
        r * (1.0f + r * (0.5f + r * (1.6666667e-1f + r * (4.1666667e-2f + r * (8.3333333e-3f + r * 1.3888889e-3f)))));
    const int32_t bits = (k + 127) << 23; // 2^k
    float scale;
    std::memcpy(&scale, &bits, sizeof scale);
    return x > -87.0f ? p * scale : 0.0f;
}

// s = softmax(s), n > 0
inline void softmax(float* s, int64_t n) {
    // Sums in lanes: compilers may not reorder a plain float sum into vectors.
    constexpr int64_t kLanes = 16;
    const int64_t whole = n / kLanes * kLanes;
    float peak[kLanes], sum[kLanes] = {};
    std::fill(peak, peak + kLanes, s[0]);
    for (int64_t i = 0; i < whole; i += kLanes)
        for (int64_t l = 0; l < kLanes; l++)
            peak[l] = s[i + l] > peak[l] ? s[i + l] : peak[l];
    float top = *std::max_element(peak, peak + kLanes);
    for (int64_t i = whole; i < n; i++)
        top = std::max(top, s[i]);

    for (int64_t i = 0; i < whole; i += kLanes)
        for (int64_t l = 0; l < kLanes; l++) {
            const float e = exp_nonpositive(s[i + l] - top);
            s[i + l] = e;
            sum[l] += e;
        }
    double total = 0.0;
    for (int64_t i = whole; i < n; i++) {
        s[i] = exp_nonpositive(s[i] - top);
        total += s[i];
    }
    for (const float v : sum)
        total += v;
    const float inv = (float)(1.0 / total);
    for (int64_t i = 0; i < n; i++)
        s[i] *= inv;
}

} // namespace core_cpu_softmax
