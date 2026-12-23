#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace core_spec_decode {
using Tokens = std::vector<int32_t>;

struct Stats {
    size_t passes = 0, proposed = 0, accepted = 0, corrections = 0;
    bool eos = false;
};

// Find a unique longest suffix close to the expected draft position. A miss
// costs one ordinary target step. Never guess which repeated phrase to use.
inline size_t align_suffix(const Tokens& out, const Tokens& draft, size_t expected) {
    const size_t lo = expected > 8 ? expected - 8 : 0;
    const size_t hi = std::min(draft.size(), expected + 8);
    size_t best = 1, cursor = draft.size();
    for (size_t end = lo; end <= hi; ++end) {
        size_t n = 0;
        while (n < 4 && n < end && n < out.size() && out[out.size() - 1 - n] == draft[end - 1 - n])
            ++n;
        if (n > best) {
            best = n;
            cursor = end;
        } else if (n == best) {
            cursor = draft.size();
        }
    }
    return cursor;
}

// Prefill has cached the prompt and predicted first. K includes the one
// committed but uncached token. verify must overwrite KV starting at past,
// mask later positions and return one target prediction per input. On failure
// discard output and reset KV before retrying. Only plain greedy decoding.
template <class Verify>
bool run(int32_t first, int32_t eos, size_t prompt, size_t limit, size_t k, const Tokens& draft,
         Verify verify, Tokens& out, Stats& stats) {
    out.clear();
    stats = {};
    if (!k)
        return false;
    if (!limit || first == eos) {
        stats.eos = limit && first == eos;
        return true;
    }
    out.push_back(first);
    size_t expected = 1;
    size_t cursor = !draft.empty() && draft.front() == first ? 1 : draft.size();
    Tokens ids, predictions;
    while (out.size() < limit) {
        const size_t n = std::min({k - 1, draft.size() - cursor, limit - out.size() - 1});
        ids.assign(1, out.back());
        ids.insert(ids.end(), draft.begin() + cursor, draft.begin() + cursor + n);
        predictions.clear();
        if (!verify(ids, prompt + out.size() - 1, predictions) || predictions.size() != ids.size())
            return false;
        ++stats.passes;
        stats.proposed += n;
        for (size_t i = 0; i <= n; ++i) {
            const auto token = predictions[i];
            if (token == eos) {
                stats.eos = true;
                return true;
            }
            out.push_back(token);
            if (i < n && token == ids[i + 1]) {
                ++stats.accepted;
                continue;
            }
            // Correction or bonus token. Only the consumed inputs stay
            // cached. The next call overwrites the entire rejected suffix.
            stats.corrections += i < n;
            expected = (cursor < draft.size() ? cursor : expected) + i + 1;
            if (i == n && cursor + i < draft.size() && token == draft[cursor + i])
                cursor += i + 1;
            else
                cursor = align_suffix(out, draft, expected);
            break;
        }
    }
    return true;
}
} // namespace core_spec_decode
