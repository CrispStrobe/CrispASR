// Preserve decoder text while projecting measured word times onto it.
// Alignment labels may omit punctuation or unrepresentable characters. They
// provide timing anchors, not a replacement transcript (#668).
#pragma once

#include "unicode_punct.h"
#include "utf8.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace core_transcript {

inline size_t utf8_sequence_length(const std::string& text, size_t i) {
    return core_utf8::sequence_length(text, i);
}

inline std::string sanitize_utf8(const std::string& text) {
    std::string out = text;
    core_utf8::replace_invalid(out);
    return out;
}

inline uint32_t codepoint(const std::string& text, size_t i, size_t n) {
    uint32_t cp = (unsigned char)text[i] & (n == 1 ? 0x7Fu : n == 2 ? 0x1Fu : n == 3 ? 0x0Fu : 0x07u);
    for (size_t j = 1; j < n; ++j)
        cp = (cp << 6) | ((unsigned char)text[i + j] & 0x3Fu);
    return cp;
}

inline bool whitespace(uint32_t cp) {
    return cp <= 0x20 || cp == 0x7F || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

inline uint32_t normalized(uint32_t cp) {
    if (cp >= 0xFF01 && cp <= 0xFF5E)
        cp -= 0xFEE0; // full-width ASCII used by some alignment label streams
    if (cp >= 'A' && cp <= 'Z')
        cp += 'a' - 'A';
    return cp;
}

inline bool speech_character(uint32_t cp) {
    return !whitespace(cp) && cp != 0xFFFD && !core_unicode::is_punct_p(cp);
}

inline bool has_unspaced_cjk(const std::string& text) {
    for (size_t i = 0; i < text.size();) {
        const size_t n = utf8_sequence_length(text, i);
        if (n == 0) {
            ++i;
            continue;
        }
        const uint32_t cp = codepoint(text, i, n);
        if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x9FFF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
            (cp >= 0xFF66 && cp <= 0xFF9D) || (cp >= 0x20000 && cp <= 0x3134F))
            return true;
        i += n;
    }
    return false;
}

struct unit {
    size_t begin = 0, end = 0; // byte offsets in projection::text
    uint32_t cp = 0;
    int64_t t0 = 0, t1 = 0; // centiseconds; local interpolation when !matched
    bool matched = false;   // only a positive, monotone measured anchor
    bool speech = false;
    size_t word_index = std::string::npos;
};

struct projection {
    std::string text;
    std::vector<unit> units;
    size_t matched_speech = 0, total_speech = 0;
    size_t matched_words = 0, unmapped_words = 0;
};

// Match normalized words in order; punctuation/whitespace are not CTC labels.
// Advance past invalid-timing words too: a later repeated syllable must not be
// anchored to an earlier zero-duration occurrence. Unmatched transcript text
// remains intact and receives only local interpolation between its neighbors.
template <class Words> projection project(const std::string& text, const Words& words, int64_t t0, int64_t t1) {
    projection out;
    out.text = sanitize_utf8(text);
    std::u32string labels;
    std::vector<size_t> positions;
    for (size_t i = 0; i < out.text.size();) {
        const size_t n = utf8_sequence_length(out.text, i);
        const uint32_t cp = codepoint(out.text, i, n);
        const bool speech = speech_character(normalized(cp));
        out.units.push_back({i, i + n, cp, 0, 0, false, speech, std::string::npos});
        if (speech) {
            labels.push_back(normalized(cp));
            positions.push_back(out.units.size() - 1);
        }
        i += n;
    }
    out.total_speech = positions.size();
    t1 = std::max(t0, t1);
    size_t cursor = 0;
    int64_t previous_end = t0;
    size_t word_index = 0;
    for (const auto& word : words) {
        std::u32string needle;
        const std::string clean = sanitize_utf8(word.text);
        for (size_t i = 0; i < clean.size();) {
            const size_t n = utf8_sequence_length(clean, i);
            const uint32_t cp = normalized(codepoint(clean, i, n));
            if (speech_character(cp))
                needle.push_back(cp);
            i += n;
        }
        const size_t index = word_index++;
        if (needle.empty())
            continue;
        const size_t match = labels.find(needle, cursor);
        if (match == std::u32string::npos) {
            ++out.unmapped_words;
            continue;
        }
        cursor = match + needle.size();
        const int64_t begin = std::max(previous_end, std::max(t0, word.t0));
        const int64_t end = std::min(t1, word.t1);
        if (end <= begin)
            continue;
        ++out.matched_words;
        for (size_t j = 0; j < needle.size(); ++j) {
            auto& u = out.units[positions[match + j]];
            u.t0 = begin + (int64_t)((long double)(end - begin) * j / needle.size());
            u.t1 = begin + (int64_t)((long double)(end - begin) * (j + 1) / needle.size());
            u.matched = true;
            u.word_index = index;
            ++out.matched_speech;
        }
        previous_end = end;
    }

    // Punctuation belongs to its preceding speech and must not consume the
    // following silence. Missing speech is interpolated within its local gap.
    size_t start = 0;
    int64_t left = t0;
    while (start < out.units.size()) {
        if (out.units[start].matched) {
            left = out.units[start].t1;
            ++start;
            continue;
        }
        size_t end = start, speech = 0;
        while (end < out.units.size() && !out.units[end].matched) {
            speech += out.units[end].speech;
            ++end;
        }
        const int64_t right = end < out.units.size() ? out.units[end].t0 : t1;
        const int64_t span = std::max<int64_t>(0, right - left);
        size_t consumed = 0;
        for (size_t i = start; i < end; ++i) {
            auto& u = out.units[i];
            u.t0 = speech ? left + (int64_t)((long double)span * consumed / speech) : left;
            consumed += u.speech;
            u.t1 = speech ? left + (int64_t)((long double)span * consumed / speech) : left;
        }
        start = end;
    }
    return out;
}

} // namespace core_transcript
