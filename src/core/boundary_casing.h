// src/core/boundary_casing.h — weight-free text logic for repairing the casing of
// the first word after an internal chunk boundary (#746).
//
// Backends that cut long audio into independent windows decoded with the same
// prompt (Cohere Transcribe 2: <= 35 s, cut at the quietest 100 ms, no overlap,
// no text context) write the first word of every window as a sentence start.
// When the cut falls into a pause in the middle of a sentence that gives
// "in einem Netzwerk, Das hieß Solinetz." A rule ("lowercase after a comma")
// is wrong for German nouns, names and the formal "Sie", so the runtime
// re-decodes a short window ACROSS the cut — where the model sees the sentence
// continue — and takes the casing of the same word from there. This header is
// the part of that repair the diff harness cannot see:
//
//   ends_sentence(prev)          does the text before the cut end a sentence?
//   starts_capitalized(next)     does the text after it start with a capital?
//   adopt_boundary_casing(...)   find the word in the overlap decode, anchored by
//                                its surrounding words, and return the original
//                                word with the overlap's letter case.
//
// Invariant (tests/test-boundary-casing.cpp): the result differs from the
// original only by swapping letters for their simple-case partner, codepoint by
// codepoint. Punctuation, spelling, normalization form and every caseless
// script come back byte-identical; when anything is ambiguous, nothing changes.
#pragma once

#include "core/boundary_casing_tables.h"
#include "core/unicode_categ.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace core_boundary_casing {

inline uint32_t to_lower(uint32_t c) {
    if (c < 0x80)
        return (c >= 'A' && c <= 'Z') ? c + 32 : c;
    if (c == 0x1E9E) // capital sharp s; one way only, since ß has no single-codepoint capital
        return 0x00DF;
    size_t lo = 0, hi = sizeof(k_case_pairs) / sizeof(k_case_pairs[0]);
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (k_case_pairs[mid][0] < c)
            lo = mid + 1;
        else
            hi = mid;
    }
    return (lo < sizeof(k_case_pairs) / sizeof(k_case_pairs[0]) && k_case_pairs[lo][0] == c) ? k_case_pairs[lo][1] : c;
}

inline uint32_t to_upper(uint32_t c) {
    if (c < 0x80)
        return (c >= 'a' && c <= 'z') ? c - 32 : c;
    if (c == 0x03C2) // final sigma
        return 0x03A3;
    for (const auto& p : k_case_pairs)
        if (p[1] == c)
            return p[0];
    return c;
}

namespace detail {

inline std::vector<uint32_t> decode(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();)
        out.push_back(core_unicode::utf8_next(s.data(), s.size(), i));
    return out;
}

inline void put(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

inline std::string encode(const std::vector<uint32_t>& cps, size_t a, size_t b) {
    std::string s;
    for (size_t i = a; i < b; i++)
        put(s, cps[i]);
    return s;
}

inline bool is_ws(uint32_t cp) {
    return cp == 0x00A0 || cp == 0x3000 || core_unicode::category(cp) == core_unicode::CAT_WS;
}

inline bool is_punct(uint32_t cp) {
    return core_unicode::category(cp) == core_unicode::CAT_P;
}

inline bool is_mark(uint32_t cp) {
    return core_unicode::category(cp) == core_unicode::CAT_M;
}

inline uint32_t compose(uint32_t base, uint32_t mark) {
    size_t lo = 0, hi = sizeof(k_compose) / sizeof(k_compose[0]);
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        const auto& e = k_compose[mid];
        if (e[0] < base || (e[0] == base && e[1] < mark))
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < sizeof(k_compose) / sizeof(k_compose[0]) && k_compose[lo][0] == base && k_compose[lo][1] == mark)
        return k_compose[lo][2];
    return 0;
}

// A letter with its combining marks, [a, b) in the codepoint vector.
struct unit {
    size_t a, b;
};

inline std::vector<unit> units(const std::vector<uint32_t>& cps, size_t a, size_t b) {
    std::vector<unit> out;
    for (size_t i = a; i < b;) {
        size_t j = i + 1;
        while (j < b && is_mark(cps[j]))
            j++;
        out.push_back({i, j});
        i = j;
    }
    return out;
}

// NFC of one unit (as far as the composition table reaches), case-folded.
inline std::vector<uint32_t> folded(const std::vector<uint32_t>& cps, unit u) {
    std::vector<uint32_t> out{cps[u.a]};
    for (size_t i = u.a + 1; i < u.b; i++) {
        const uint32_t c = compose(out.back(), cps[i]);
        if (c && out.size() == 1)
            out.back() = c;
        else
            out.push_back(cps[i]);
    }
    for (auto& c : out) {
        c = to_lower(c);
        if (c == 0x03C2)
            c = 0x03C3; // final sigma folds to sigma
    }
    return out;
}

// The NFC letter a unit stands for (its case decides the adopted case).
inline uint32_t composed_head(const std::vector<uint32_t>& cps, unit u) {
    uint32_t c = cps[u.a];
    if (u.b > u.a + 1)
        if (const uint32_t k = compose(c, cps[u.a + 1]))
            c = k;
    return c;
}

// [a, b): the word without leading / trailing punctuation.
inline void core_span(const std::vector<uint32_t>& cps, size_t& a, size_t& b) {
    a = 0;
    b = cps.size();
    while (a < b && is_punct(cps[a]))
        a++;
    while (b > a && is_punct(cps[b - 1]))
        b--;
}

inline bool units_equal(const std::vector<uint32_t>& x, size_t xa, size_t xb, const std::vector<uint32_t>& y, size_t ya,
                        size_t yb) {
    const auto ux = units(x, xa, xb), uy = units(y, ya, yb);
    if (ux.size() != uy.size())
        return false;
    for (size_t i = 0; i < ux.size(); i++)
        if (folded(x, ux[i]) != folded(y, uy[i]))
            return false;
    return true;
}

inline bool cores_equal(const std::string& a, const std::string& b) {
    const auto x = decode(a), y = decode(b);
    size_t xa, xb, ya, yb;
    core_span(x, xa, xb);
    core_span(y, ya, yb);
    return xb > xa && yb > ya && units_equal(x, xa, xb, y, ya, yb);
}

inline bool matching_pair(const std::vector<std::string>& a, size_t i,
                          const std::vector<std::string>& b, size_t j) {
    return cores_equal(a[i], b[j]) && cores_equal(a[i + 1], b[j + 1]);
}

} // namespace detail

// Text before a cut ends a sentence: its last non-space character, behind any
// closing quotes or brackets, is terminal punctuation. Empty text counts as an
// end (there is nothing to continue).
inline bool ends_sentence(const std::string& prev_text) {
    const auto cps = detail::decode(prev_text);
    size_t n = cps.size();
    while (n > 0 && detail::is_ws(cps[n - 1]))
        n--;
    auto closing = [](uint32_t c) {
        switch (c) {
        case ')':
        case ']':
        case '}':
        case '"':
        case '\'':
        case 0x00AB:
        case 0x00BB:
        case 0x2018:
        case 0x2019:
        case 0x201C:
        case 0x201D:
        case 0x2039:
        case 0x203A:
        case 0x300D:
        case 0x300F:
        case 0x3011:
        case 0x3009:
        case 0x300B:
        case 0x3015:
        case 0xFF09:
        case 0xFF3D:
        case 0xFF63:
            return true;
        default:
            return false;
        }
    };
    while (n > 0 && closing(cps[n - 1]))
        n--;
    if (n == 0)
        return true;
    switch (cps[n - 1]) {
    case '.':
    case '?':
    case '!':
    case 0x2026: // …
    case 0x203C:
    case 0x2047:
    case 0x2048:
    case 0x2049: // ‼ ⁇ ⁈ ⁉
    case 0x3002:
    case 0xFF61:
    case 0xFF0E:
    case 0xFF1F:
    case 0xFF01: // 。｡．？！
    case 0x061F:
    case 0x06D4:
    case 0x0964:
    case 0x0965: // ؟ ۔ । ॥
        return true;
    default:
        return false;
    }
}

// The first letter (after spaces and opening punctuation) is an uppercase or
// titlecase letter. Digits and caseless scripts answer false.
inline bool starts_capitalized(const std::string& next_text) {
    for (uint32_t c : detail::decode(next_text)) {
        if (detail::is_ws(c) || detail::is_punct(c))
            continue;
        return core_unicode::category(c) == core_unicode::CAT_LU;
    }
    return false;
}

// Same letters in the same order, ignoring case; NFD and NFC spellings compare equal.
inline bool equal_ignoring_case(const std::string& a, const std::string& b) {
    const auto x = detail::decode(a), y = detail::decode(b);
    if (x.empty() || y.empty())
        return x.empty() && y.empty();
    return detail::units_equal(x, 0, x.size(), y, 0, y.size());
}

// `original` with the letter case of `reference`, when the two are the same word
// (punctuation around either is ignored and the original's is kept). Otherwise
// `original` unchanged. Only a letter's simple-case partner is ever substituted.
inline std::string adopt_casing(const std::string& original, const std::string& reference) {
    const auto x = detail::decode(original), y = detail::decode(reference);
    size_t xa, xb, ya, yb;
    detail::core_span(x, xa, xb);
    detail::core_span(y, ya, yb);
    if (xb == xa || yb == ya || !detail::units_equal(x, xa, xb, y, ya, yb))
        return original;
    auto out = x;
    const auto ux = detail::units(x, xa, xb), uy = detail::units(y, ya, yb);
    for (size_t i = 0; i < ux.size(); i++) {
        const uint8_t want = core_unicode::category(detail::composed_head(y, uy[i]));
        const uint32_t c = x[ux[i].a];
        const uint32_t r = want == core_unicode::CAT_LL ? to_lower(c) : want == core_unicode::CAT_LU ? to_upper(c) : c;
        // Recase only to the letter's own partner (never e.g. ẞ -> ß -> a different codepoint count).
        if (r != c && to_lower(r) == to_lower(c))
            out[ux[i].a] = r;
    }
    return detail::encode(out, 0, out.size());
}

// Whitespace-separated words (any Unicode white space).
inline std::vector<std::string> split_words(const std::string& text) {
    const auto cps = detail::decode(text);
    std::vector<std::string> out;
    size_t i = 0;
    while (i < cps.size()) {
        while (i < cps.size() && detail::is_ws(cps[i]))
            i++;
        size_t j = i;
        while (j < cps.size() && !detail::is_ws(cps[j]))
            j++;
        if (j > i)
            out.push_back(detail::encode(cps, i, j));
        i = j;
    }
    return out;
}

inline std::string first_word(const std::string& text) {
    const auto w = split_words(text);
    return w.empty() ? std::string() : w.front();
}

inline std::string last_word(const std::string& text) {
    const auto w = split_words(text);
    return w.empty() ? std::string() : w.back();
}

// First try an exact adjacent pair across the cut, ignoring case and surrounding
// punctuation. If no pair matches, allow one insertion, deletion or substitution
// immediately before the target in the overlap, backed by two matching words on
// either side. The target itself must still match exactly, and all candidates
// at the chosen level of matching must agree on its casing.
inline std::string adopt_boundary_casing(const std::vector<std::string>& next_words,
                                         const std::vector<std::string>& prev_words,
                                         const std::vector<std::string>& overlap_words) {
    if (next_words.empty())
        return {};
    const auto& next_first = next_words.front();
    if (prev_words.empty())
        return next_first;
    const auto& prev_last = prev_words.back();
    std::string result;
    bool found = false;
    for (size_t j = 1; j < overlap_words.size(); j++) {
        if (!detail::cores_equal(overlap_words[j], next_first) || !detail::cores_equal(overlap_words[j - 1], prev_last))
            continue;
        const std::string cand = adopt_casing(next_first, overlap_words[j]);
        if (found && cand != result)
            return next_first; // ambiguous
        result = cand;
        found = true;
    }
    if (found)
        return result;

    const size_t n = prev_words.size();
    if (n < 2 || next_words.size() < 3)
        return next_first;
    for (size_t j = 2; j + 2 < overlap_words.size(); j++) {
        if (!detail::cores_equal(overlap_words[j], next_first) ||
            !detail::matching_pair(next_words, 1, overlap_words, j + 1))
            continue;
        // The extra or changed word must be next to the cut. Compare the two
        // still-matching words immediately before that edit.
        const bool inserted = j >= 3 && detail::matching_pair(prev_words, n - 2, overlap_words, j - 3);
        const bool deleted = n >= 3 && detail::matching_pair(prev_words, n - 3, overlap_words, j - 2);
        const bool substituted = n >= 3 && j >= 3 && detail::matching_pair(prev_words, n - 3, overlap_words, j - 3);
        if (!inserted && !deleted && !substituted)
            continue;
        const std::string cand = adopt_casing(next_first, overlap_words[j]);
        if (found && cand != result)
            return next_first;
        result = cand;
        found = true;
    }
    return found ? result : next_first;
}

// For a token piece `piece` that spells the start of `old_word`: the same piece
// spelled as the start of `new_word` (same codepoint count). "" when `piece` is
// not a prefix of `old_word` or the words differ in length.
inline std::string recase_prefix(const std::string& piece, const std::string& old_word, const std::string& new_word) {
    if (piece.empty() || old_word.compare(0, piece.size(), piece) != 0)
        return {};
    const auto o = detail::decode(old_word), n = detail::decode(new_word), p = detail::decode(piece);
    if (o.size() != n.size() || p.size() > n.size())
        return {};
    return detail::encode(n, 0, p.size());
}

} // namespace core_boundary_casing
