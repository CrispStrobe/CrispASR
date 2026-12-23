// crispasr_translate_history.h — the window of earlier (source, translation)
// pairs a translator sees as history (`--translate-history N`). Header-only
// and weight-free, unit-tested in tests/test-translate-history.cpp.
//
// PLaMo 3 Translate (#745) takes earlier sentence pairs as PFML3 history so
// later sentences keep the same word choices and can resolve what an earlier
// sentence established (an omitted subject, a pronoun, a term). The window:
//
//   - holds only COMMITTED pairs: a sentence whose translation is final.
//     Live translation also translates drafts of the open sentence; a draft
//     never enters the window (it is about to change).
//   - keeps at most `max_pairs` pairs and at most `max_chars` characters
//     (Unicode code points, source + translation, all pairs together); the
//     oldest pair goes first. A single pair longer than the budget is not
//     kept at all, so a prompt never carries more than the budget.
//   - belongs to one language pair: committing under another pair (or
//     reset()) empties it first.
//   - counts its changes (generation()), so a translation made ahead of time
//     can be checked to have seen the same history as the commit would.
//
// max_pairs == 0 disables the window: commit() keeps nothing, pairs() is
// always empty, and a translator given these pairs builds exactly the prompt
// it builds without history.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace crispasr {

// (source text, its translation)
using translate_pair = std::pair<std::string, std::string>;

class translate_history {
public:
    // The default character budget: about 400-800 tokens of PLaMo 3's
    // vocabulary (CJK text runs near one token per character, Latin text
    // three to four characters per token), well inside the 2048-token
    // context the live translator opens.
    static constexpr size_t kDefaultMaxChars = 800;

    translate_history() = default;
    translate_history(size_t max_pairs, size_t max_chars) : max_pairs_(max_pairs), max_chars_(max_chars) {}

    bool enabled() const { return max_pairs_ > 0; }
    size_t max_pairs() const { return max_pairs_; }
    size_t max_chars() const { return max_chars_; }

    // Unicode code points in UTF-8 text (continuation bytes not counted).
    static size_t chars(const std::string& s) {
        size_t n = 0;
        for (unsigned char c : s)
            n += (c & 0xC0) != 0x80;
        return n;
    }

    // The language pair the window is for. A different pair empties it.
    void set_languages(const std::string& src, const std::string& tgt) {
        if (src == src_ && tgt == tgt_)
            return;
        clear();
        src_ = src;
        tgt_ = tgt;
    }

    // A finished (committed) translation. Pairs with an empty or blank side
    // are not kept: a failed translation is no example to follow.
    void commit(const std::string& src, const std::string& tr) {
        if (!enabled() || blank(src) || blank(tr))
            return;
        pairs_.emplace_back(src, tr);
        n_chars_ += chars(src) + chars(tr);
        while (!pairs_.empty() && (pairs_.size() > max_pairs_ || (max_chars_ > 0 && n_chars_ > max_chars_))) {
            n_chars_ -= chars(pairs_.front().first) + chars(pairs_.front().second);
            pairs_.erase(pairs_.begin());
        }
        ++generation_;
    }

    // Commit under a language pair (see set_languages).
    void commit(const std::string& src_lang, const std::string& tgt_lang, const std::string& src,
                const std::string& tr) {
        set_languages(src_lang, tgt_lang);
        commit(src, tr);
    }

    // Forget everything (a new session, a new document).
    void reset() { clear(); }

    // The window, oldest first.
    const std::vector<translate_pair>& pairs() const { return pairs_; }
    size_t total_chars() const { return n_chars_; }
    // Changes with every commit and reset.
    uint64_t generation() const { return generation_; }

private:
    static bool blank(const std::string& s) { return s.find_first_not_of(" \t\r\n\v\f") == std::string::npos; }

    void clear() {
        pairs_.clear();
        n_chars_ = 0;
        ++generation_;
    }

    size_t max_pairs_ = 0;
    size_t max_chars_ = 0;
    std::string src_, tgt_;
    std::vector<translate_pair> pairs_;
    size_t n_chars_ = 0;
    uint64_t generation_ = 0;
};

// A translator that takes the history window: (text, earlier pairs) -> translation.
using history_translate_fn =
    std::function<std::string(const std::string& text, const std::vector<translate_pair>& history)>;

// Translates the segments of a transcript in order. Each segment sees the
// pairs committed before it, then its own pair is committed. A blank segment
// is not translated (its translation is "") and leaves the window alone.
inline std::vector<std::string> translate_in_sequence(const std::vector<std::string>& sources, translate_history& h,
                                                      const history_translate_fn& fn) {
    std::vector<std::string> out;
    out.reserve(sources.size());
    for (const std::string& s : sources) {
        if (s.find_first_not_of(" \t\r\n\v\f") == std::string::npos) {
            out.emplace_back();
            continue;
        }
        out.push_back(fn(s, h.pairs()));
        h.commit(s, out.back());
    }
    return out;
}

} // namespace crispasr
