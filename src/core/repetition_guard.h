// Incremental form of the Cohere v2 retry trigger. A hit anywhere in the
// generated text counts, even if the loop ends before EOS (#668, #672).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace core_repetition {

constexpr size_t min_repeats = 32;

// Copy with the beam. The token history already holds the sliding window.
struct State {
    uint8_t matching[4] = {};
    uint8_t distinct = 0;
    bool looping = false;

    // Call once per appended token, excluding the prompt and EOS.
    bool advance(const int32_t* ids, size_t n) {
        if (looping || !n)
            return looping;
        const int32_t t = ids[n - 1];
        for (size_t p = 1; p <= 4 && p < n; ++p) {
            auto& run = matching[p - 1];
            run = t == ids[n - 1 - p] ? run + 1 : 0;
            if (run >= p * (min_repeats - 1)) {
                looping = true;
                return true;
            }
        }
        // Only the outgoing and incoming tokens can change the distinct count.
        constexpr size_t window = 128, max_distinct = 40;
        const auto first = ids + (n > window ? n - window : 0);
        const auto last = ids + n - 1;
        if (n > window) {
            const int32_t old = ids[n - window - 1];
            if (old == t)
                return false;
            if (std::find(first, last, old) == last)
                --distinct;
        }
        if (std::find(first, last, t) == last)
            ++distinct;
        looping = n >= window && distinct <= max_distinct;
        return looping;
    }
};

static_assert(sizeof(State) == 6, "Keep the per-beam repetition state small");

} // namespace core_repetition
