// pokka_frontend_util.h -- internal string helpers shared by pokka_normalize.cpp / pokka_frontend.cpp.
// All text is processed as UTF-32 (one element per Unicode scalar, like Rust's `char`); helpers keep the
// Rust semantics of the std functions they are named after (str::trim = White_Space, split_whitespace, ...).

#pragma once

#include "pokka_regex.h"
#include "pokka_unicode.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace pokka_fe {
namespace util {

using u32 = std::u32string;
constexpr int64_t NONE = -1;

inline u32 U(const std::string& s) {
    return pokka_uc::from_utf8(s);
}
inline std::string S(const u32& s) {
    return pokka_uc::to_utf8(s);
}

inline bool ws(uint32_t c) {
    return pokka_uc::is_whitespace(c);
}

inline u32 trim_start(const u32& s) {
    size_t i = 0;
    while (i < s.size() && ws(s[i])) {
        i++;
    }
    return s.substr(i);
}
inline u32 trim_end(const u32& s) {
    size_t j = s.size();
    while (j > 0 && ws(s[j - 1])) {
        j--;
    }
    return s.substr(0, j);
}
inline u32 trim(const u32& s) {
    return trim_start(trim_end(s));
}

inline std::vector<u32> split_whitespace(const u32& s) {
    std::vector<u32> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && ws(s[i])) {
            i++;
        }
        size_t j = i;
        while (j < s.size() && !ws(s[j])) {
            j++;
        }
        if (j > i) {
            out.push_back(s.substr(i, j - i));
        }
        i = j;
    }
    return out;
}

inline u32 join(const std::vector<u32>& parts, const u32& sep) {
    u32 o;
    for (size_t i = 0; i < parts.size(); i++) {
        if (i) {
            o += sep;
        }
        o += parts[i];
    }
    return o;
}

// common.rs collapse_ws: split_whitespace joined by ' '
inline u32 collapse_ws(const u32& s) {
    return join(split_whitespace(s), U" ");
}

inline bool starts_with(const u32& s, const u32& p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}
inline bool ends_with(const u32& s, const u32& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}
inline bool contains(const u32& s, uint32_t c) {
    return s.find((char32_t)c) != u32::npos;
}
inline bool contains(const u32& s, const u32& sub) {
    return s.find(sub) != u32::npos;
}
inline bool is_ascii(const u32& s) {
    for (auto c : s) {
        if (c >= 0x80) {
            return false;
        }
    }
    return true;
}

inline int64_t prev_char(const u32& s, size_t idx) {
    return idx == 0 ? NONE : (int64_t)s[idx - 1];
}
inline int64_t next_char(const u32& s, size_t idx) {
    return idx >= s.size() ? NONE : (int64_t)s[idx];
}
// Option<char>::is_some_and(f)
template <class F> inline bool some_and(int64_t c, F f) {
    return c != NONE && f((uint32_t)c);
}

inline bool is_ascii_alnum_or_slash(uint32_t c) {
    return pokka_uc::is_ascii_alnum(c) || c == '/';
}

// trim_end_matches(set) / trim_start_matches(set)
inline u32 trim_end_matches(const u32& s, const u32& set) {
    size_t j = s.size();
    while (j > 0 && contains(set, s[j - 1])) {
        j--;
    }
    return s.substr(0, j);
}
inline u32 trim_start_matches(const u32& s, const u32& set) {
    size_t i = 0;
    while (i < s.size() && contains(set, s[i])) {
        i++;
    }
    return s.substr(i);
}

inline bool eq_ignore_ascii_case(const u32& a, const u32& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (pokka_uc::ascii_lower(a[i]) != pokka_uc::ascii_lower(b[i])) {
            return false;
        }
    }
    return true;
}

inline u32 replace_all_str(const u32& s, const u32& from, const u32& to) {
    if (from.empty()) {
        return s;
    }
    u32 o;
    size_t i = 0;
    while (true) {
        size_t j = s.find(from, i);
        if (j == u32::npos) {
            o.append(s, i, u32::npos);
            break;
        }
        o.append(s, i, j - i);
        o += to;
        i = j + from.size();
    }
    return o;
}

// common.rs replace_bounded: like replace_all, but a match is only replaced when check(src, start, end)
// holds; a rejected match restarts the search one character after its START (so overlapping candidates
// are still found), exactly as the Rust loop does with captures_at.
inline u32 replace_bounded(const pokka_re::Regex& re, const u32& text,
                           const std::function<bool(const u32&, size_t, size_t)>& check,
                           const std::function<u32(const pokka_re::Match&)>& repl) {
    u32 out;
    size_t last = 0, from = 0;
    while (from <= text.size()) {
        pokka_re::Match m;
        if (!re.search(text, from, m)) {
            break;
        }
        size_t st = (size_t)m.start(), en = (size_t)m.end();
        if (check(text, st, en)) {
            out.append(text, last, st - last);
            out += repl(m);
            last = en;
            if (en > st) {
                from = en;
            } else if (en < text.size()) {
                from = en + 1;
            } else {
                break;
            }
        } else if (st < text.size()) {
            from = st + 1;
        } else {
            break;
        }
    }
    out.append(text, last, u32::npos);
    return out;
}

// Rust `str::parse::<u32>()` on ASCII digits (optional leading '+'); false on error / overflow
inline bool parse_u32(const u32& s, uint32_t& out) {
    size_t i = 0;
    if (!s.empty() && s[0] == '+') {
        i = 1;
    }
    if (i >= s.size()) {
        return false;
    }
    uint64_t v = 0;
    for (; i < s.size(); i++) {
        if (!pokka_uc::is_ascii_digit(s[i])) {
            return false;
        }
        v = v * 10 + (s[i] - '0');
        if (v > 0xFFFFFFFFull) {
            return false;
        }
    }
    out = (uint32_t)v;
    return true;
}

} // namespace util
} // namespace pokka_fe
