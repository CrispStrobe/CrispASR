// pokka_regex.h -- a small backtracking regex engine with Rust `regex` crate semantics, for the Pokka
// text frontend (a port of Rust code whose behaviour is defined by ~140 Rust regexes).
//
// Supported syntax = exactly what the ported patterns use: literals (UTF-8 in the pattern), `.`
// (any but '\n'), classes `[...]` / `[^...]` with ranges and escapes, `\d \D \s \S \w \W` (Unicode,
// as regex-syntax: \d = Nd, \s = White_Space, \w = Alphabetic|M|Nd|Pc|Join_Control), `\b \B` (Unicode word
// boundary), `^ $` (haystack start/end), `\p{Extended_Pictographic|Emoji_Modifier|Regional_Indicator|L|N}`,
// `\u{X}` / `\x{X}` / `\xHH`, escaped metacharacters, groups `( )` `(?: )`, flags `(?i)` / `(?i: )`
// (simple case folding), alternation, `* + ? {n} {n,} {n,m}` (+ lazy `?` suffix). Unsupported syntax
// throws std::runtime_error at construction (never a silent mis-parse).
//
// Matching is leftmost-first (the Rust/Perl preference order). All positions are UTF-32 indices.
// `search(hay, start)` is Rust's `captures_at`: the search begins at `start` but `\b` and `^` see the
// whole haystack. `find_all` / `replace_all` follow Rust's iteration rule for empty matches.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace pokka_re {

struct Match {
    // groups[0] = whole match; (-1,-1) = group did not participate
    std::vector<std::pair<int, int>> groups;
    int start() const { return groups[0].first; }
    int end() const { return groups[0].second; }
    bool has(size_t i) const { return i < groups.size() && groups[i].first >= 0; }
    std::u32string str(const std::u32string& hay, size_t i) const {
        return has(i) ? hay.substr(groups[i].first, groups[i].second - groups[i].first) : std::u32string();
    }
};

struct Node;

class Regex {
public:
    explicit Regex(const std::string& utf8_pattern);
    ~Regex();
    Regex(const Regex&) = delete;
    Regex& operator=(const Regex&) = delete;

    bool search(const std::u32string& hay, size_t start, Match& m) const; // Rust captures_at
    bool is_match(const std::u32string& hay) const;
    std::vector<Match> find_all(const std::u32string& hay) const; // Rust find_iter / captures_iter
    std::u32string replace_all(const std::u32string& hay,
                               const std::function<std::u32string(const Match&)>& repl) const;
    std::u32string replace_all(const std::u32string& hay, const std::u32string& literal) const;
    size_t n_groups() const { return n_groups_; } // including group 0
    const std::string& pattern() const { return pattern_; }

private:
    std::string pattern_;
    std::vector<std::unique_ptr<Node>> pool_;
    Node* root_ = nullptr;
    size_t n_groups_ = 1;
    friend struct Parser;
};

} // namespace pokka_re
