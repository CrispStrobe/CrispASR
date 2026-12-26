// phoneme_split.h: where to divide a phoneme sequence that is longer than a model takes.
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace core_phoneme_split {

// How good a break right after a token is: 0 none, 1 a space, 2 a comma, 3 a clause, 4 a sentence.
inline int break_after(const std::string& token) {
    if (token == "." || token == "!" || token == "?" || token == "\xe2\x80\xa6" /* ... */)
        return 4;
    if (token == ";" || token == ":" || token == "\xe2\x80\x94" /* em dash */)
        return 3;
    if (token == ",")
        return 2;
    return token == " " ? 1 : 0;
}

// The end of each piece, given `strength[i]` = break_after(token i). No piece is longer than
// `limit`. Each break is the strongest in reach, of those the one that leaves the pieces most
// alike; neither side gets less than a quarter of the limit. One piece if everything fits.
inline std::vector<size_t> piece_ends(const std::vector<int>& strength, size_t limit) {
    std::vector<size_t> ends;
    const size_t n = strength.size();
    size_t start = 0;
    while (limit > 0 && n - start > limit) {
        const size_t rest = n - start;
        const size_t target = rest / ((rest + limit - 1) / limit);
        const size_t lo = std::max<size_t>(1, limit / 4);
        const size_t hi = std::min(limit, rest - lo);
        size_t best = std::min(target, limit);
        int best_strength = 0;
        for (size_t len = lo; len <= hi; len++) {
            // A mark is a break only where a space follows it: not in "3.5" or "...".
            int s = strength[start + len - 1];
            if (s > 1 && strength[start + len] != 1)
                s = 0;
            const size_t d = len > target ? len - target : target - len;
            const size_t best_d = best > target ? best - target : target - best;
            if (s > best_strength || (s > 0 && s == best_strength && d < best_d)) {
                best = len;
                best_strength = s;
            }
        }
        start += best;
        ends.push_back(start);
    }
    ends.push_back(n);
    return ends;
}

} // namespace core_phoneme_split
