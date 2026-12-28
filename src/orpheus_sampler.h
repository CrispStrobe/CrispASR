// orpheus_sampler.h - picks the next token of Orpheus. Header-only for tests/test-orpheus-params.cpp.
#pragma once

#include "core/repetition_penalty.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace orpheus_sampler {

// The sampler of engine_class.py: repetition penalty over the prompt and everything generated, temperature, top-p.
// `logits` start at token first_row. xorshift64* RNG via *rng_state. temperature 0 takes the best token.
inline int sample(std::vector<float>& logits, int first_row, const std::vector<int32_t>& history, float temperature,
                  float top_p, float repetition_penalty, uint64_t* rng_state) {
    std::vector<int32_t> rows;
    rows.reserve(history.size());
    for (const int32_t id : history)
        rows.push_back(id - first_row);
    core_sampling::apply_repetition_penalty(logits.data(), (int)logits.size(), rows, repetition_penalty);
    const int best = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    if (temperature <= 0.0f)
        return first_row + best;

    // Candidates: tokens at least exp(-30) as likely as the best one.
    std::vector<std::pair<double, int>> cand;
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); i++) {
        const double e = (double)(logits[i] - logits[(size_t)best]) / (double)temperature;
        if (e > -30.0) {
            cand.emplace_back(std::exp(e), (int)i);
            sum += cand.back().first;
        }
    }
    if (cand.empty()) // not a number anywhere
        return first_row + best;
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    if (top_p > 0.0f && top_p < 1.0f) {
        double mass = 0.0;
        size_t keep = 0;
        while (keep < cand.size() && mass < (double)top_p * sum)
            mass += cand[keep++].first;
        cand.resize(keep);
        sum = mass;
    }
    uint64_t x = *rng_state ? *rng_state : 0xdeadbeefcafebabeULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    double left = sum * (double)((x * 0x2545f4914f6cdd1dULL) >> 11) / (double)(1ULL << 53);
    for (const auto& c : cand) {
        left -= c.first;
        if (left < 0.0)
            return first_row + c.second;
    }
    return first_row + cand.back().second;
}

} // namespace orpheus_sampler
