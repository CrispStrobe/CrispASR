// pokka_ja_internal.h -- helpers shared by pokka_ja.cpp and pokka_ja_context.cpp (not a public API).
#pragma once

#include "pokka_ja.h"
#include "pokka_unicode.h"

#include <initializer_list>
#include <string>
#include <vector>

namespace pokka_ja {
namespace detail {

using u32 = std::u32string;
inline u32 U(const std::string& s) {
    return pokka_uc::from_utf8(s);
}
inline std::string S(const u32& s) {
    return pokka_uc::to_utf8(s);
}
inline bool starts_with(const std::string& s, const std::string& p) {
    return s.compare(0, p.size(), p) == 0;
}
inline bool ends_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}
// Python `x in {...}` for a literal set of strings
inline bool one_of(const std::string& x, std::initializer_list<const char*> set) {
    for (const char* s : set)
        if (x == s)
            return true;
    return false;
}
// Python `sub in s` (substring)
inline bool contains(const std::string& s, const std::string& sub) {
    return s.find(sub) != std::string::npos;
}
inline std::string strip_all(std::string s, const std::string& ch) { // str.replace(ch, "")
    for (size_t k; (k = s.find(ch)) != std::string::npos;)
        s.erase(k, ch.size());
    return s;
}
std::vector<std::string> split_kana_mora(const std::string& text); // utils.split_kana_mora
long next_uid();                   // identity of a new feature (Python: a new dict object)
size_t ulen(const std::string& s); // len(str)
std::string usub(const std::string& s, long from, long to = -1); // s[from:to] in code points (to=-1: end)

// _context_reading.py modify_context_reading
void modify_context_reading(std::vector<Feature>& fs);

} // namespace detail
} // namespace pokka_ja
