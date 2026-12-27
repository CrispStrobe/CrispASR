// crispasr_context_trim.h — cut the result of a piece of a long recording back to the piece.
//
// The dispatcher in crispasr_run.cpp gives every piece some seconds of context on both sides, so what is said there
// comes back from two pieces. Words are kept by the time at which they start; if a backend returns none, its tokens are
// grouped into words. Without any times only whole segments can be dropped, so such backends get no context
// (crispasr_chunk_context_gate.h).

#pragma once

#include "crispasr_backend.h" // crispasr_segment / _word / _token

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace crispasr_context_trim {

// Whether the tokens have times of their own, not none (-1) or those of the segment.
inline bool tokens_are_timed(const std::vector<crispasr_token>& tokens) {
    if (tokens.empty() || tokens.back().t0 <= tokens.front().t0)
        return false;
    return std::all_of(tokens.begin(), tokens.end(), [](const crispasr_token& t) { return t.t0 >= 0; });
}

// Lead bytes of three- and four-byte UTF-8: Chinese, kana, hangul, which are written without spaces between words.
inline bool is_wide(unsigned char lead) {
    return lead >= 0xE0;
}

// Whether the last character of `s` is one of these.
inline bool ends_wide(const std::string& s) {
    std::size_t i = s.size();
    while (i > 0 && ((unsigned char)s[i - 1] & 0xC0) == 0x80)
        i--;
    return i > 0 && is_wide((unsigned char)s[i - 1]);
}

// Whether a word starts in range, for every token; `at` is the place of every token in the text, npos if unknown.
inline std::vector<bool> tokens_in_range(const crispasr_segment& seg, const std::vector<std::size_t>& at,
                                         int64_t left_cs, int64_t right_cs) {
    std::vector<bool> keep(seg.tokens.size());
    bool space = true; // in front of this token
    bool word_kept = false;
    for (std::size_t i = 0; i < seg.tokens.size(); i++) {
        const crispasr_token& t = seg.tokens[i];
        if (i > 0 && at[i] != std::string::npos && at[i] > 0 && seg.text[at[i] - 1] == ' ')
            space = true;
        const bool blank = t.text.find_first_not_of(' ') == std::string::npos;
        if (!blank && (space || t.text[0] == ' ' || is_wide((unsigned char)t.text[0])))
            word_kept = t.t0 >= left_cs && t.t0 < right_cs;
        keep[i] = word_kept;
        space = blank || t.text.back() == ' ';
    }
    return keep;
}

// Keeps the words of `seg` that start in [left_cs, right_cs). Without words and timed tokens: all or nothing, by the
// middle of the segment. Clears the text if nothing is left.
inline void trim_segment(crispasr_segment& seg, int64_t left_cs, int64_t right_cs) {
    const bool timed = tokens_are_timed(seg.tokens);
    std::vector<std::size_t> at(seg.tokens.size(), std::string::npos);
    std::vector<bool> keep;
    bool found = timed; // whether the text consists of the tokens
    if (timed) {
        std::size_t pos = 0;
        for (std::size_t i = 0; i < seg.tokens.size() && found; i++) {
            const std::string& piece = seg.tokens[i].text;
            const std::size_t first = piece.find_first_not_of(' ');
            const std::string bare = first == std::string::npos ? "" : piece.substr(first);
            if (bare.empty())
                continue;
            at[i] = seg.text.find(bare, pos);
            found = at[i] != std::string::npos;
            pos = found ? at[i] + bare.size() : pos;
        }
        if (!found)
            std::fill(at.begin(), at.end(), std::string::npos);
        keep = tokens_in_range(seg, at, left_cs, right_cs);
    }

    std::string text;
    if (!seg.words.empty()) {
        std::vector<crispasr_word> kept;
        for (auto& w : seg.words)
            if (w.t0 >= left_cs && w.t0 < right_cs)
                kept.push_back(std::move(w));
        // Two conventions: whisper and parakeet have the space in the word (" on"), granite's [T:N] words do not
        // ("on"). A space goes in where neither has it, but not next to Chinese, kana or hangul.
        for (const auto& w : kept) {
            if (w.text.empty())
                continue;
            if (!text.empty() && w.text[0] != ' ' && !ends_wide(text) && !is_wide((unsigned char)w.text[0]))
                text += ' ';
            text += w.text;
        }
        seg.words = std::move(kept);
        if (!seg.words.empty()) {
            seg.t0 = seg.words.front().t0;
            seg.t1 = seg.words.back().t1;
        }
    } else if (timed) {
        std::size_t begin = std::string::npos, end = 0;
        int64_t t0 = -1, t1 = -1;
        for (std::size_t i = 0; i < seg.tokens.size(); i++) {
            const crispasr_token& t = seg.tokens[i];
            if (!keep[i] || t.text.find_first_not_of(' ') == std::string::npos) {
                if (keep[i] && !found)
                    text += t.text;
                continue;
            }
            if (t0 < 0)
                t0 = t.t0;
            t1 = std::max(t.t0, t.t1);
            if (found) {
                begin = std::min(begin, at[i]);
                end = at[i] + t.text.size() - t.text.find_first_not_of(' ');
            } else
                text += t.text;
        }
        if (found && begin != std::string::npos)
            text = seg.text.substr(begin, end - begin);
        if (t0 >= 0) {
            seg.t0 = t0;
            seg.t1 = t1;
        }
    } else {
        const int64_t middle = (seg.t0 + seg.t1) / 2;
        if (middle < left_cs || middle >= right_cs)
            seg.text.clear();
        return;
    }

    if (!text.empty() && text[0] == ' ')
        text.erase(0, 1);
    seg.text = std::move(text);
    if (timed) {
        std::vector<crispasr_token> tokens;
        for (std::size_t i = 0; i < seg.tokens.size(); i++)
            if (keep[i])
                tokens.push_back(std::move(seg.tokens[i]));
        seg.tokens = std::move(tokens);
    }
}

// Trims all segments of a piece and removes the empty ones.
inline void trim(std::vector<crispasr_segment>& segs, int64_t left_cs, int64_t right_cs) {
    for (auto& seg : segs)
        trim_segment(seg, left_cs, right_cs);
    segs.erase(std::remove_if(segs.begin(), segs.end(), [](const crispasr_segment& s) { return s.text.empty(); }),
               segs.end());
}

// The words of a segment with their times: its own, or its timed tokens put together. Letters and digits only, in lower
// case, for comparing.
inline std::vector<crispasr_word> bare_words(const crispasr_segment& seg) {
    std::vector<crispasr_word> words = seg.words;
    if (words.empty() && tokens_are_timed(seg.tokens)) {
        bool space = true;
        for (const crispasr_token& t : seg.tokens) {
            const bool blank = t.text.find_first_not_of(' ') == std::string::npos;
            if (!blank) {
                if (space || t.text[0] == ' ' || is_wide((unsigned char)t.text[0]))
                    words.push_back({"", t.t0, t.t1});
                words.back().text += t.text;
                words.back().t1 = t.t1;
            }
            space = blank || t.text.back() == ' ';
        }
    }
    for (crispasr_word& w : words) {
        std::string bare;
        for (const char c : w.text)
            if ((unsigned char)c >= 0x80 || std::isalnum((unsigned char)c))
                bare += (char)std::tolower((unsigned char)c);
        w.text = std::move(bare);
    }
    return words;
}

// Times differ a little between two pieces, so each keeps words a little beyond the seam, and one word can come from
// both. Removes it from the later piece: same letters, and starts not more than `apart_cs` from each other. Whether the
// later piece has times, that is, whether the seam is settled.
inline bool drop_repeats(const std::vector<crispasr_segment>& earlier, std::vector<crispasr_segment>& later,
                         int64_t apart_cs) {
    if (earlier.empty() || later.empty())
        return false;
    const std::vector<crispasr_word> last = bare_words(earlier.back()), first = bare_words(later.front());
    if (last.empty() || first.empty())
        return false;
    int64_t from = -1;
    for (std::size_t i = 0; i < first.size() && first[i].t0 <= last.back().t0 + apart_cs; i++)
        for (std::size_t j = last.size(); j-- > 0 && last[j].t0 + apart_cs >= first[i].t0;)
            if (!first[i].text.empty() && first[i].text == last[j].text)
                from = first[i].t0 + 1;
    if (from >= 0) {
        std::vector<crispasr_segment> rest(1);
        rest[0] = std::move(later.front());
        trim(rest, from, INT64_MAX);
        if (rest.empty())
            later.erase(later.begin());
        else
            later.front() = std::move(rest[0]);
    }
    return true;
}

} // namespace crispasr_context_trim
