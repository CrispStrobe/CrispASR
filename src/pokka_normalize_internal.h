// pokka_normalize_internal.h -- internal interface between the Pokka normalizer translation units.
//
// pokka_normalize.cpp holds mod.rs (dispatch), common.rs (the language-parameterised hard-text passes) and
// en.rs; pokka_normalize_{fr,es,pt,de,cs,zh}.cpp are line-by-line ports of the matching Rust files of
// bgub/pokka rust/pokka-core/src/normalizer (normalizer 5.0.2). Everything here mirrors a Rust item of the
// same name; nothing in this header is public API (pokka_frontend.h is).

#pragma once

#include "pokka_frontend_util.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace pokka_fe {
namespace norm {

using util::u32;

// ============================================================================
// i128 -- Rust `i128` with release-build (wrapping) arithmetic, portable (no __int128: MSVC).
// The ported code only needs parse / to_string / compare / + - * and truncating / %.
// ============================================================================

struct i128 {
    uint64_t hi = 0, lo = 0; // two's complement

    i128() = default;
    i128(long long v) : hi(v < 0 ? ~0ull : 0ull), lo((uint64_t)v) {} // NOLINT: implicit like Rust literals

    static i128 from_bits(uint64_t h, uint64_t l) {
        i128 r;
        r.hi = h;
        r.lo = l;
        return r;
    }
    static i128 min_value() { return from_bits(0x8000000000000000ull, 0); }
    static i128 max_value() { return from_bits(0x7fffffffffffffffull, ~0ull); }

    bool is_neg() const { return (hi >> 63) != 0; }

    friend bool operator==(const i128& a, const i128& b) { return a.hi == b.hi && a.lo == b.lo; }
    friend bool operator!=(const i128& a, const i128& b) { return !(a == b); }
    friend bool operator<(const i128& a, const i128& b) {
        int64_t ah = (int64_t)a.hi, bh = (int64_t)b.hi;
        return ah != bh ? ah < bh : a.lo < b.lo;
    }
    friend bool operator>(const i128& a, const i128& b) { return b < a; }
    friend bool operator<=(const i128& a, const i128& b) { return !(b < a); }
    friend bool operator>=(const i128& a, const i128& b) { return !(a < b); }

    friend i128 operator+(const i128& a, const i128& b) {
        uint64_t l = a.lo + b.lo;
        return from_bits(a.hi + b.hi + (l < a.lo ? 1 : 0), l);
    }
    i128 operator-() const {
        uint64_t l = ~lo + 1;
        return from_bits(~hi + (l == 0 ? 1 : 0), l);
    }
    friend i128 operator-(const i128& a, const i128& b) { return a + (-b); }

    static void mul64(uint64_t a, uint64_t b, uint64_t& h, uint64_t& l) {
        uint64_t a0 = a & 0xffffffffull, a1 = a >> 32, b0 = b & 0xffffffffull, b1 = b >> 32;
        uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
        uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
        l = (p00 & 0xffffffffull) | (mid << 32);
        h = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    }
    friend i128 operator*(const i128& a, const i128& b) {
        uint64_t h, l;
        mul64(a.lo, b.lo, h, l);
        h += a.hi * b.lo + a.lo * b.hi;
        return from_bits(h, l);
    }

    // unsigned 128-bit divmod (shift-subtract)
    static void udivmod(uint64_t nh, uint64_t nl, uint64_t dh, uint64_t dl, uint64_t& qh, uint64_t& ql,
                        uint64_t& rh, uint64_t& rl) {
        qh = ql = rh = rl = 0;
        for (int i = 127; i >= 0; i--) {
            rh = (rh << 1) | (rl >> 63);
            rl <<= 1;
            uint64_t bit = i >= 64 ? (nh >> (i - 64)) & 1 : (nl >> i) & 1;
            rl |= bit;
            if (rh > dh || (rh == dh && rl >= dl)) {
                uint64_t borrow = rl < dl ? 1 : 0;
                rl -= dl;
                rh = rh - dh - borrow;
                if (i >= 64) {
                    qh |= 1ull << (i - 64);
                } else {
                    ql |= 1ull << i;
                }
            }
        }
    }
    // Rust `/` and `%` on i128: truncate toward zero; MIN / -1 wraps (release build). b != 0.
    static void divmod(const i128& a, const i128& b, i128& q, i128& r) {
        bool na = a.is_neg(), nb = b.is_neg();
        i128 ua = na ? -a : a, ub = nb ? -b : b; // MIN stays MIN = 2^127 as unsigned
        uint64_t qh, ql, rh, rl;
        udivmod(ua.hi, ua.lo, ub.hi, ub.lo, qh, ql, rh, rl);
        q = from_bits(qh, ql);
        r = from_bits(rh, rl);
        if (na != nb) {
            q = -q;
        }
        if (na) {
            r = -r;
        }
    }
    friend i128 operator/(const i128& a, const i128& b) {
        i128 q, r;
        divmod(a, b, q, r);
        return q;
    }
    friend i128 operator%(const i128& a, const i128& b) {
        i128 q, r;
        divmod(a, b, q, r);
        return r;
    }

    // i128::abs() in a release build (MIN.abs() == MIN)
    i128 abs() const { return is_neg() ? -*this : *this; }

    // value as size_t index (caller guarantees 0 <= v < 2^63)
    size_t idx() const { return (size_t)lo; }
    long long to_ll() const { return (long long)lo; }

    std::string to_string() const {
        bool neg = is_neg();
        i128 m = neg ? -*this : *this; // MIN -> MIN, read as unsigned 2^127 below
        uint64_t h = m.hi, l = m.lo;
        std::string d;
        if (h == 0 && l == 0) {
            d = "0";
        }
        while (h != 0 || l != 0) {
            uint64_t qh, ql, rh, rl;
            udivmod(h, l, 0, 10, qh, ql, rh, rl);
            d.push_back((char)('0' + rl));
            h = qh;
            l = ql;
        }
        if (neg) {
            d.push_back('-');
        }
        return std::string(d.rbegin(), d.rend());
    }
};

// Rust `str::parse::<i128>()`: optional '+'/'-', then >= 1 ASCII digit, no overflow
inline std::optional<i128> parse_i128(const u32& s) {
    size_t i = 0;
    bool neg = false;
    if (!s.empty() && (s[0] == '+' || s[0] == '-')) {
        neg = s[0] == '-';
        i = 1;
    }
    if (i >= s.size()) {
        return std::nullopt;
    }
    // accumulate as unsigned magnitude; limit 2^127 (neg) / 2^127 - 1 (pos)
    uint64_t h = 0, l = 0;
    for (; i < s.size(); i++) {
        uint32_t c = s[i];
        if (c < '0' || c > '9') {
            return std::nullopt;
        }
        // (h,l) * 10 + d, overflow check against 2^127
        uint64_t ph, pl;
        i128::mul64(l, 10, ph, pl);
        if (h > (0xffffffffffffffffull / 10)) {
            return std::nullopt;
        }
        uint64_t nh = h * 10 + ph;
        if (nh < ph) {
            return std::nullopt;
        }
        uint64_t nl = pl + (c - '0');
        if (nl < pl) {
            nh++;
            if (nh == 0) {
                return std::nullopt;
            }
        }
        if (nh > 0x8000000000000000ull || (nh == 0x8000000000000000ull && (nl != 0 || !neg))) {
            return std::nullopt;
        }
        h = nh;
        l = nl;
    }
    i128 v = i128::from_bits(h, l);
    return neg ? -v : v;
}
// `.parse::<i128>().unwrap_or(dflt)`
inline i128 parse_i128_or(const u32& s, const i128& dflt = 0) {
    auto v = parse_i128(s);
    return v ? *v : dflt;
}
// `.parse::<u32>().unwrap_or(dflt)`
inline uint32_t parse_u32_or(const u32& s, uint32_t dflt) {
    uint32_t v;
    return util::parse_u32(s, v) ? v : dflt;
}
// `.parse::<i128>().ok()` for an optional capture
inline std::optional<i128> parse_i128_opt(const pokka_re::Match& m, const u32& hay, size_t g) {
    if (!m.has(g)) {
        return std::nullopt;
    }
    return parse_i128(m.str(hay, g));
}

// ============================================================================
// common.rs
// ============================================================================

struct HardTextLang {
    const char* dot;
    const char* version_dot;
    const char* slash;
    const char* at;
    const char* dash;
    const char* underscore;
    const char* colon;
    const char* plus;
    const char* number_word;
    const char* const* digits;
    std::vector<u32> date_preps;
    std::vector<u32> phone_preps;
    u32 (*int_to_words)(const i128&);
    u32 (*format_date)(uint32_t day, uint32_t month, const long long* year, const u32& prefix);
    // Optional localized letter names for A..Z (nullptr -> uppercase letters `A B`)
    const char* const* letters = nullptr;

    u32 digit_words(const u32& s) const;
    u32 letter_name(uint32_t ch) const;
    u32 spell_letters(const u32& s) const;
    u32 speak_code_segment(const u32& seg) const;
};

struct MathFracWords {
    const char* and_half;
    const char* half;
    const char* quarter;
    const char* three_quarters;
    const char* third;
    const char* two_thirds;
    const char* plus;
    const char* minus;
    const char* times;
    const char* by;
    const char* equals;
    const char* plus_minus;
    const char* gte;
    const char* lte;
};

bool is_latin_alnum_or_slash(uint32_t c);
bool is_fr_alnum_or_slash(uint32_t c);
bool is_fr_alnum_dot_comma(uint32_t c);
u32 spell_out(const u32& w);
u32 normalize_unicode_minus(const u32& text);
u32 strip_space_seps(const u32& s);
u32 strip_dot_space_seps(const u32& s);
bool preceded_by_any_word(const u32& prefix, const std::vector<u32>& words);
bool split_once(const u32& s, uint32_t c, u32& a, u32& b);
double parse_f64(const u32& s); // `.parse::<f64>().unwrap_or(0.0)` on a digit / '.' / '-' string

u32 normalize_web_files_versions(const u32& text, const HardTextLang& cfg);
u32 normalize_numeric_dates(const u32& text, const HardTextLang& cfg, bool allow_en_mdy_fallback);
u32 normalize_codes_and_phones(const u32& text, const HardTextLang& cfg);
u32 normalize_numeric_ranges(const u32& text, const u32& range_word, bool score_when_desc,
                             u32 (*decimal_fn)(const u32&));
u32 normalize_fractions_and_math(const u32& text, const MathFracWords& w, bool expand_ascii_fracs);
u32 normalize_zero_padded_hyphen_codes(const u32& text, const HardTextLang& cfg);
u32 normalize_short_model_codes(const u32& text, const HardTextLang& cfg);

// ============================================================================
// per-language normalizers (fr.rs, es.rs, pt.rs, de.rs, cs.rs, zh.rs) and their number words
// ============================================================================

u32 normalize_fr(const u32& text);
u32 normalize_es(const u32& text);
u32 normalize_pt(const u32& text);
u32 normalize_de(const u32& text);
u32 normalize_cs(const u32& text);
u32 normalize_zh(const u32& text);
u32 normalize_yue(const u32& text);

u32 fr_int_to_words(const i128& n);
u32 fr_ordinal_to_words(const i128& n, const u32& suffix);
u32 fr_decimal_to_words(const u32& num_s);
u32 es_int_to_words(const i128& n);
u32 es_decimal_to_words(const u32& num_s);
u32 pt_int_to_words(const i128& n);
u32 pt_decimal_to_words(const u32& num_s);
u32 de_int_to_words(const i128& n);
u32 de_decimal_to_words(const u32& num_s);
u32 cs_int_to_words(const i128& n);
u32 cs_decimal_to_words(const u32& num_s);
u32 zh_int_to_words(const i128& n);

} // namespace norm
} // namespace pokka_fe
