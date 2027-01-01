// MIT license; see LICENSE. Shared gap discovery and admission (#818).
#pragma once

#include "gap_fill_policy.h"
#include "parakeet_word_ranges.h"
#include "unicode_categ.h"
#include <algorithm>

namespace core_gap_fill {
using interval = std::pair<int64_t, int64_t>;

inline bool lexical(const std::string& text) {
    for (size_t i = 0; i < text.size();) {
        // Incomplete byte fallback pieces are conservatively protected. The
        // mask below assembles adjacent bytes before classifying punctuation.
        if (!core_utf8::sequence_length(text, i))
            return true;
        const auto cat = core_unicode::category(core_unicode::utf8_next(text.data(), text.size(), i));
        if (core_unicode::is_letter(cat) || core_unicode::is_number(cat) || cat == core_unicode::CAT_M)
            return true;
    }
    return false;
}

template <class Tokens> std::vector<bool> lexical_mask(const Tokens& tokens) {
    std::vector<bool> mask(tokens.size(), false);
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::string text = tokens[i].text;
        size_t last = i;
        if (text.size() == 1 && (unsigned char)text[0] >= 0xC2) {
            for (size_t j = i + 1; j < tokens.size() && j < i + 4; ++j) {
                const auto& next = tokens[j].text;
                if (next.size() != 1 || ((unsigned char)next[0] & 0xC0) != 0x80)
                    break;
                text += next;
                if (core_utf8::sequence_length(text, 0) == text.size()) {
                    last = j;
                    break;
                }
            }
        }
        const bool content = lexical(text);
        for (size_t j = i; j <= last; ++j)
            mask[j] = content;
        i = last;
    }
    return mask;
}

// Zero-duration lexical pieces still occupy their frame. Punctuation never
// extends coverage. If lexical timings are incomplete, use the conservative
// word/segment fallback rather than manufacture a hole inside untimed speech.
template <class Segment> std::vector<interval> lexical_coverage(const Segment& seg) {
    std::vector<interval> out;
    bool timed = false, missing = false;
    const auto mask = lexical_mask(seg.tokens);
    for (size_t ti = 0; ti < seg.tokens.size(); ++ti) {
        const auto& t = seg.tokens[ti];
        if (!mask[ti])
            continue;
        if (t.t0 < 0 || t.t1 < t.t0) {
            missing = true;
            continue;
        }
        timed = true;
        out.push_back({t.t0, std::max(t.t0 + 1, t.t1)});
    }
    if (timed && !missing)
        return out;
    out.clear();
    for (const auto& w : seg.words)
        if (lexical(w.text) && w.t0 >= 0 && w.t1 >= w.t0)
            out.push_back({w.t0, std::max(w.t0 + 1, w.t1)});
    if (out.empty() && lexical(seg.text) && seg.t0 >= 0 && seg.t1 > seg.t0)
        out.push_back({seg.t0, seg.t1});
    return out;
}

inline std::vector<interval> merge_coverage(std::vector<interval> intervals, int64_t slop = 30) {
    std::sort(intervals.begin(), intervals.end());
    std::vector<interval> out;
    for (const auto& iv : intervals) {
        if (!out.empty() && iv.first <= out.back().second + slop)
            out.back().second = std::max(out.back().second, iv.second);
        else
            out.push_back(iv);
    }
    return out;
}

inline bool overlaps(interval span, const std::vector<interval>& covered) {
    span.second = std::max(span.first + 1, span.second);
    for (const auto& iv : covered)
        if (span.first < iv.second && span.second > iv.first)
            return true;
    return false;
}

// Timestamp ownership fallback for generic CLI backends. Half-open word
// boundaries prevent a token at the next word's start from voting twice.
template <class Segment> std::vector<size_t> word_tokens(const Segment& seg, size_t wi) {
    std::vector<size_t> out;
    // Prefer exact native ownership when the word list agrees with the token
    // grouping. This preserves tied/zero-duration pieces without attributing
    // them to both neighbours. Other backends keep the time-based fallback.
    const auto ranges =
        core_parakeet_words::token_ranges((int)seg.tokens.size(), [&](int i) { return seg.tokens[i].text.c_str(); });
    bool native = ranges.size() == seg.words.size();
    for (size_t i = 0; native && i < ranges.size(); ++i) {
        std::string text;
        for (int j = ranges[i].first; j < ranges[i].second; ++j)
            text += seg.tokens[j].text;
        native = norm_word(text) == norm_word(seg.words[i].text);
    }
    if (native) {
        // Untimed pieces leave the existing word bounds in use.
        for (int ti = ranges[wi].first; ti < ranges[wi].second; ++ti)
            if (seg.tokens[ti].t0 >= 0)
                out.push_back((size_t)ti);
        return out;
    }
    const auto& w = seg.words[wi];
    for (size_t ti = 0; ti < seg.tokens.size(); ++ti) {
        const auto& t = seg.tokens[ti];
        if (t.t0 < w.t0 || t.t0 > w.t1 || t.t0 < 0)
            continue;
        if (wi + 1 < seg.words.size() && t.t0 >= seg.words[wi + 1].t0)
            continue;
        out.push_back(ti);
    }
    return out;
}
} // namespace core_gap_fill
