// pokka_unicode.cpp -- see pokka_unicode.h.

#include "pokka_unicode.h"

#include "pokka_unicode_data.h"

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pokka_uc {

static bool in_set(const uint32_t (*tab)[2], size_t n, uint32_t c) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (c < tab[mid][0]) {
            hi = mid;
        } else if (c > tab[mid][1]) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

Gc general_category(uint32_t c) {
    size_t lo = 0, hi = pokka_ucd::kGc_n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        const auto& r = pokka_ucd::kGc[mid];
        if (c < r.lo) {
            hi = mid;
        } else if (c > r.hi) {
            lo = mid + 1;
        } else {
            return (Gc)r.gc;
        }
    }
    return GC_CN;
}

bool is_alphabetic(uint32_t c) {
    if (c < 0x80) {
        return is_ascii_alpha(c);
    }
    return in_set(pokka_ucd::kAlphabetic, pokka_ucd::kAlphabetic_n, c);
}

bool is_numeric(uint32_t c) {
    if (c < 0x80) {
        return is_ascii_digit(c);
    }
    Gc g = general_category(c);
    return g == GC_ND || g == GC_NL || g == GC_NO;
}

bool is_alphanumeric(uint32_t c) {
    return is_alphabetic(c) || is_numeric(c);
}

bool is_whitespace(uint32_t c) {
    if (c < 0x80) {
        return c == ' ' || (c >= 0x09 && c <= 0x0D);
    }
    return in_set(pokka_ucd::kWhiteSpace, pokka_ucd::kWhiteSpace_n, c);
}

bool is_control(uint32_t c) {
    return general_category(c) == GC_CC;
}

bool is_format(uint32_t c) {
    return general_category(c) == GC_CF;
}

bool is_letter(uint32_t c) {
    Gc g = general_category(c);
    return g == GC_LU || g == GC_LL || g == GC_LT || g == GC_LM || g == GC_LO;
}

bool is_decimal(uint32_t c) {
    if (c < 0x80) {
        return is_ascii_digit(c);
    }
    return general_category(c) == GC_ND;
}

bool is_uppercase(uint32_t c) {
    if (c < 0x80) {
        return is_ascii_upper(c);
    }
    return in_set(pokka_ucd::kUppercase, pokka_ucd::kUppercase_n, c);
}

bool is_lowercase(uint32_t c) {
    if (c < 0x80) {
        return is_ascii_lower(c);
    }
    return in_set(pokka_ucd::kLowercase, pokka_ucd::kLowercase_n, c);
}

bool is_word(uint32_t c) {
    if (c < 0x80) {
        return is_ascii_alnum(c) || c == '_';
    }
    if (is_alphabetic(c)) {
        return true;
    }
    Gc g = general_category(c);
    if (g == GC_MN || g == GC_MC || g == GC_ME || g == GC_ND || g == GC_PC) {
        return true;
    }
    return in_set(pokka_ucd::kJoinControl, pokka_ucd::kJoinControl_n, c);
}

bool is_extended_pictographic(uint32_t c) {
    return in_set(pokka_ucd::kExtendedPictographic, pokka_ucd::kExtendedPictographic_n, c);
}

bool is_emoji_modifier(uint32_t c) {
    return in_set(pokka_ucd::kEmojiModifier, pokka_ucd::kEmojiModifier_n, c);
}

bool is_regional_indicator(uint32_t c) {
    return in_set(pokka_ucd::kRegionalIndicator, pokka_ucd::kRegionalIndicator_n, c);
}

uint32_t simple_fold(uint32_t c) {
    const auto* b = pokka_ucd::kFold;
    const auto* e = b + pokka_ucd::kFold_n;
    const auto* it = std::lower_bound(b, e, c, [](const pokka_ucd::Fold& f, uint32_t v) { return f.cp < v; });
    return (it != e && it->cp == c) ? it->to : c;
}

static bool is_cased(uint32_t c) {
    return in_set(pokka_ucd::kCased, pokka_ucd::kCased_n, c);
}

static bool is_case_ignorable(uint32_t c) {
    return in_set(pokka_ucd::kCaseIgnorable, pokka_ucd::kCaseIgnorable_n, c);
}

std::u32string to_lower(const std::u32string& s) {
    std::u32string out;
    out.reserve(s.size());
    const auto* b = pokka_ucd::kLower;
    const auto* e = b + pokka_ucd::kLower_n;
    for (size_t i = 0; i < s.size(); i++) {
        uint32_t c = s[i];
        if (c < 0x80) {
            out.push_back(ascii_lower(c));
            continue;
        }
        if (c == 0x03A3) { // Final_Sigma (alloc::str::to_lowercase map_uppercase_sigma)
            auto cased_after_ignorable = [&](size_t j, int dir) {
                while (dir < 0 ? j > 0 : j < s.size()) {
                    uint32_t d = dir < 0 ? s[j - 1] : s[j];
                    if (!is_case_ignorable(d)) {
                        return is_cased(d);
                    }
                    j = dir < 0 ? j - 1 : j + 1;
                }
                return false;
            };
            bool final_ = cased_after_ignorable(i, -1) && !cased_after_ignorable(i + 1, +1);
            out.push_back(final_ ? 0x03C2 : 0x03C3);
            continue;
        }
        const auto* it = std::lower_bound(b, e, c, [](const pokka_ucd::Lower& l, uint32_t v) { return l.cp < v; });
        if (it != e && it->cp == c) {
            for (uint32_t t : it->to) {
                if (t) {
                    out.push_back(t);
                }
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::u32string ascii_to_lower(const std::u32string& s) {
    std::u32string out(s);
    for (auto& c : out) {
        c = ascii_lower(c);
    }
    return out;
}

// ---- NFC --------------------------------------------------------------------------------------------

static const uint32_t SBase = 0xAC00, LBase = 0x1100, VBase = 0x1161, TBase = 0x11A7;
static const uint32_t LCount = 19, VCount = 21, TCount = 28, NCount = VCount * TCount, SCount = LCount * NCount;

static uint8_t ccc(uint32_t c) {
    if (c < 0x300) {
        return 0;
    }
    const auto* b = pokka_ucd::kCcc;
    const auto* e = b + pokka_ucd::kCcc_n;
    const auto* it = std::lower_bound(b, e, c, [](const pokka_ucd::Ccc& x, uint32_t v) { return x.cp < v; });
    return (it != e && it->cp == c) ? it->ccc : 0;
}

static const pokka_ucd::Decomp* find_decomp(uint32_t c) {
    const auto* b = pokka_ucd::kDecomp;
    const auto* e = b + pokka_ucd::kDecomp_n;
    const auto* it = std::lower_bound(b, e, c, [](const pokka_ucd::Decomp& x, uint32_t v) { return x.cp < v; });
    return (it != e && it->cp == c) ? it : nullptr;
}

static void decompose(uint32_t c, std::u32string& out) {
    if (c >= SBase && c < SBase + SCount) {
        uint32_t si = c - SBase;
        out.push_back(LBase + si / NCount);
        out.push_back(VBase + (si % NCount) / TCount);
        if (si % TCount) {
            out.push_back(TBase + si % TCount);
        }
        return;
    }
    const auto* d = (c < 0xC0) ? nullptr : find_decomp(c);
    if (!d) {
        out.push_back(c);
        return;
    }
    decompose(d->a, out);
    if (d->b) {
        decompose(d->b, out);
    }
}

static const std::unordered_map<uint64_t, uint32_t>& composition_map() {
    static const std::unordered_map<uint64_t, uint32_t> m = [] {
        std::unordered_map<uint64_t, uint32_t> r;
        for (size_t i = 0; i < pokka_ucd::kDecomp_n; i++) {
            const auto& d = pokka_ucd::kDecomp[i];
            if (!d.b) {
                continue;
            }
            if (in_set(pokka_ucd::kCompExclusion, pokka_ucd::kCompExclusion_n, d.cp)) {
                continue;
            }
            r[((uint64_t)d.a << 32) | d.b] = d.cp;
        }
        return r;
    }();
    return m;
}

static uint32_t compose_pair(uint32_t a, uint32_t b) {
    if (a >= LBase && a < LBase + LCount && b >= VBase && b < VBase + VCount) {
        return SBase + ((a - LBase) * VCount + (b - VBase)) * TCount;
    }
    if (a >= SBase && a < SBase + SCount && (a - SBase) % TCount == 0 && b > TBase && b < TBase + TCount) {
        return a + (b - TBase);
    }
    const auto& m = composition_map();
    auto it = m.find(((uint64_t)a << 32) | b);
    return it == m.end() ? 0 : it->second;
}

std::u32string nfc(const std::u32string& s) {
    bool ascii = true;
    for (uint32_t c : s) {
        if (c >= 0x80) {
            ascii = false;
            break;
        }
    }
    if (ascii) {
        return s;
    }
    std::u32string d;
    d.reserve(s.size() + 8);
    for (uint32_t c : s) {
        decompose(c, d);
    }
    // canonical ordering: stable sort each run of non-starters by ccc
    for (size_t i = 0; i < d.size();) {
        if (ccc(d[i]) == 0) {
            i++;
            continue;
        }
        size_t j = i;
        while (j < d.size() && ccc(d[j]) != 0) {
            j++;
        }
        std::stable_sort(d.begin() + i, d.begin() + j, [](uint32_t x, uint32_t y) { return ccc(x) < ccc(y); });
        i = j;
    }
    if (d.empty()) {
        return d;
    }
    size_t starter_pos = 0;
    uint32_t starter = d[0];
    int last_class = ccc(starter);
    if (last_class != 0) {
        last_class = 256;
    }
    size_t comp_pos = 1;
    for (size_t i = 1; i < d.size(); i++) {
        uint32_t ch = d[i];
        int ch_class = ccc(ch);
        uint32_t comp = compose_pair(starter, ch);
        if (comp && (last_class < ch_class || last_class == 0)) {
            d[starter_pos] = comp;
            starter = comp;
        } else {
            if (ch_class == 0) {
                starter_pos = comp_pos;
                starter = ch;
            }
            last_class = ch_class;
            d[comp_pos++] = ch;
        }
    }
    d.resize(comp_pos);
    return d;
}

// ---- UTF-8 ------------------------------------------------------------------------------------------

std::u32string from_utf8(const std::string& s) {
    std::u32string out;
    out.reserve(s.size());
    const unsigned char* p = (const unsigned char*)s.data();
    size_t n = s.size(), i = 0;
    while (i < n) {
        unsigned char b = p[i];
        uint32_t c;
        int len;
        if (b < 0x80) {
            c = b;
            len = 1;
        } else if ((b & 0xE0) == 0xC0) {
            c = b & 0x1F;
            len = 2;
        } else if ((b & 0xF0) == 0xE0) {
            c = b & 0x0F;
            len = 3;
        } else if ((b & 0xF8) == 0xF0) {
            c = b & 0x07;
            len = 4;
        } else {
            out.push_back(0xFFFD);
            i++;
            continue;
        }
        if (i + len > n) {
            out.push_back(0xFFFD);
            break;
        }
        bool ok = true;
        for (int k = 1; k < len; k++) {
            if ((p[i + k] & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            c = (c << 6) | (p[i + k] & 0x3F);
        }
        if (!ok || (len == 2 && c < 0x80) || (len == 3 && c < 0x800) || (len == 4 && (c < 0x10000 || c > 0x10FFFF)) ||
            (c >= 0xD800 && c <= 0xDFFF)) {
            out.push_back(0xFFFD);
            i++;
            continue;
        }
        out.push_back(c);
        i += len;
    }
    return out;
}

std::string to_utf8(uint32_t c) {
    std::string o;
    if (c < 0x80) {
        o.push_back((char)c);
    } else if (c < 0x800) {
        o.push_back((char)(0xC0 | (c >> 6)));
        o.push_back((char)(0x80 | (c & 0x3F)));
    } else if (c < 0x10000) {
        o.push_back((char)(0xE0 | (c >> 12)));
        o.push_back((char)(0x80 | ((c >> 6) & 0x3F)));
        o.push_back((char)(0x80 | (c & 0x3F)));
    } else {
        o.push_back((char)(0xF0 | (c >> 18)));
        o.push_back((char)(0x80 | ((c >> 12) & 0x3F)));
        o.push_back((char)(0x80 | ((c >> 6) & 0x3F)));
        o.push_back((char)(0x80 | (c & 0x3F)));
    }
    return o;
}

std::string to_utf8(const std::u32string& s) {
    std::string o;
    o.reserve(s.size());
    for (uint32_t c : s) {
        o += to_utf8(c);
    }
    return o;
}

} // namespace pokka_uc
