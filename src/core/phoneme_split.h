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

// The best end of a piece of at most `limit` tokens from `start`, 0 if no break there is at
// least `weakest`: the strongest break, of those the one that leaves the pieces most alike.
// Neither side gets less than a quarter of the limit.
inline size_t best_break(const std::vector<int>& strength, size_t start, size_t limit, int weakest) {
    const size_t rest = strength.size() - start;
    const size_t target = rest / ((rest + limit - 1) / limit);
    const size_t lo = std::max<size_t>(1, limit / 4);
    const size_t hi = std::min(limit, rest - lo);
    size_t best = 0, best_d = 0;
    int best_strength = 0;
    for (size_t len = lo; len <= hi; len++) {
        // A mark is a break only where a space follows it: not in "3.5" or "...".
        int s = strength[start + len - 1];
        if (s > 1 && strength[start + len] != 1)
            s = 0;
        const size_t d = len > target ? len - target : target - len;
        if (s >= weakest && (s > best_strength || (s == best_strength && d < best_d))) {
            best = len;
            best_d = d;
            best_strength = s;
        }
    }
    return best;
}

// The end of each piece, given `strength[i]` = break_after(token i). One piece if everything
// fits in `limit`, which no piece exceeds. Pieces of at most `wanted` tokens are made where
// there is a comma or better to break at; a clause is cut only when it exceeds `limit`.
inline std::vector<size_t> piece_ends(const std::vector<int>& strength, size_t limit, size_t wanted) {
    std::vector<size_t> ends;
    const size_t n = strength.size();
    wanted = std::min(wanted, limit);
    size_t start = 0;
    while (wanted > 0 && n - start > wanted) {
        const size_t rest = n - start;
        size_t len = best_break(strength, start, wanted, 2);
        for (size_t i = wanted + 1; len == 0 && i < std::min(limit + 1, rest); i++) {
            if (strength[start + i - 1] > 1 && strength[start + i] == 1)
                len = i;
        }
        if (len == 0) {
            if (rest <= limit)
                break;
            len = best_break(strength, start, limit, 1);
            if (len == 0)
                len = std::min(limit, rest / ((rest + limit - 1) / limit));
        }
        start += len;
        ends.push_back(start);
    }
    ends.push_back(n);
    return ends;
}

inline std::vector<size_t> piece_ends(const std::vector<int>& strength, size_t limit) {
    return piece_ends(strength, limit, limit);
}

} // namespace core_phoneme_split
