#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace core_spec_decode {
using Tokens = std::vector<int32_t>;

struct Stats {
    // Count all submitted proposal rows. Accepted/corrections describe the
    // verified prefix, including EOS if it was proposed. A bonus EOS is
    // termination, not a proposal acceptance or correction.
    size_t passes = 0, proposed = 0, accepted = 0, corrections = 0;
    bool eos = false;
};

// Where to resume the draft once `out` has left it. `expected` skips one draft
// token per emitted one, which is right after a substitution. In order:
//  1. the longest match of 2 to 4 tokens ending within 8 of `expected`, the
//     nearest one if several tie;
//  2. the last emitted token within 3 of `expected`, nearest first;
//  3. `expected` itself.
// A wrong guess wastes proposals, never correctness: the target decides.
inline size_t align_suffix(const Tokens& out, const Tokens& draft, size_t expected) {
    const auto distance = [&](size_t end) { return end > expected ? end - expected : expected - end; };
    const size_t lo = expected > 8 ? expected - 8 : 0;
    if (lo > draft.size())
        return draft.size();
    const size_t hi = expected >= draft.size() ? draft.size() : expected + std::min<size_t>(8, draft.size() - expected);
    size_t best = 1, cursor = draft.size();
    for (size_t end = lo; end <= hi; ++end) {
        size_t n = 0;
        while (n < 4 && n < end && n < out.size() && out[out.size() - 1 - n] == draft[end - 1 - n])
            ++n;
        if (n > best || (n == best && n > 1 && distance(end) < distance(cursor))) {
            best = n;
            cursor = end;
        }
    }
    if (best > 1 || expected >= draft.size() || out.empty())
        return cursor;
    for (size_t step = 1; step <= 3; ++step) {
        if (expected + step <= draft.size() && draft[expected + step - 1] == out.back())
            return expected + step;
        if (expected > step && draft[expected - step - 1] == out.back())
            return expected - step;
    }
    return expected;
}

// Prefill has cached the prompt and predicted first. K includes the one
// committed but uncached token. verify must overwrite KV starting at past,
// mask later positions and return one target prediction per input. The caller
// ensures draft token IDs and prompt + limit fit the target model/cache, and
// that draft is distinct from out. On failure, out and stats are cleared but
// KV may be dirty: reset/re-prefill before retrying. Only plain greedy decoding.
// on_token(row, id) sees each emitted, non-EOS verification row, including a
// correction or bonus. The prefill seed is owned by the caller. Keep any
// recorded scores private until run returns true.
struct IgnoreToken {
    bool operator()(size_t, int32_t) const { return true; }
};

template <class Verify, class OnToken = IgnoreToken>
bool run(int32_t first, int32_t eos, size_t prompt, size_t limit, size_t k, const Tokens& draft, Verify verify,
         Tokens& out, Stats& stats, OnToken on_token = {}) {
    out.clear();
    stats = {};
    if (!k || &draft == &out || limit > std::numeric_limits<size_t>::max() - prompt)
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
        if (!verify(ids, prompt + out.size() - 1, predictions) || predictions.size() != ids.size()) {
            // A verifier can fail after modifying KV or emitting some rows.
            // Never expose a partially verified result to the caller.
            out.clear();
            stats = {};
            return false;
        }
        ++stats.passes;
        stats.proposed += n;
        for (size_t i = 0; i <= n; ++i) {
            const auto token = predictions[i];
            if (token == eos) {
                if (i < n) {
                    if (token == ids[i + 1])
                        ++stats.accepted;
                    else
                        ++stats.corrections;
                }
                stats.eos = true;
                return true;
            }
            if (!on_token(i, token)) {
                out.clear();
                stats = {};
                return false;
            }
            out.push_back(token);
            if (i < n && token == ids[i + 1]) {
                ++stats.accepted;
                continue;
            }
            // Correction or bonus token. Only the consumed inputs stay
            // cached. The next call overwrites the entire rejected suffix.
            stats.corrections += i < n;
            const size_t base = cursor < draft.size() ? cursor : expected;
            expected = base + std::min(i + 1, std::numeric_limits<size_t>::max() - base);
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
