// pokka_unicode.h -- Unicode predicates / transforms with Rust semantics, for the Pokka text frontend.
//
// The Pokka frontend is a port of Rust code; every predicate here mirrors the Rust function named in its
// comment (std char methods, unicode-normalization NFC, regex-syntax perl classes), on Unicode 16.0
// tables generated into src/pokka_unicode_data.h by tools/gen_pokka_unicode.py.

#pragma once

#include <cstdint>
#include <string>

namespace pokka_uc {

enum Gc : uint8_t {
    GC_CN = 0,
    GC_LU,
    GC_LL,
    GC_LT,
    GC_LM,
    GC_LO,
    GC_MN,
    GC_MC,
    GC_ME,
    GC_ND,
    GC_NL,
    GC_NO,
    GC_PC,
    GC_PD,
    GC_PS,
    GC_PE,
    GC_PI,
    GC_PF,
    GC_PO,
    GC_SM,
    GC_SC,
    GC_SK,
    GC_SO,
    GC_ZS,
    GC_ZL,
    GC_ZP,
    GC_CC,
    GC_CF,
    GC_CS,
    GC_CO
};

Gc general_category(uint32_t c);

bool is_alphabetic(uint32_t c);   // char::is_alphabetic      (Alphabetic)
bool is_numeric(uint32_t c);      // char::is_numeric         (Nd | Nl | No)
bool is_alphanumeric(uint32_t c); // char::is_alphanumeric
bool is_whitespace(uint32_t c);   // char::is_whitespace      (White_Space)
bool is_control(uint32_t c);      // char::is_control         (Cc)
bool is_format(uint32_t c);       // GeneralCategory::Format  (Cf)
bool is_letter(uint32_t c);       // L* (tokenizers ByteLevel \p{L})
bool is_decimal(uint32_t c);      // Nd (regex \d)
bool is_uppercase(uint32_t c);    // char::is_uppercase       (Uppercase)
bool is_lowercase(uint32_t c);    // char::is_lowercase       (Lowercase)
bool is_word(uint32_t c);         // regex \w: Alphabetic | M | Nd | Pc | Join_Control
bool is_extended_pictographic(uint32_t c);
bool is_emoji_modifier(uint32_t c);
bool is_regional_indicator(uint32_t c);

inline bool is_ascii_digit(uint32_t c) {
    return c >= '0' && c <= '9';
}
inline bool is_ascii_upper(uint32_t c) {
    return c >= 'A' && c <= 'Z';
}
inline bool is_ascii_lower(uint32_t c) {
    return c >= 'a' && c <= 'z';
}
inline bool is_ascii_alpha(uint32_t c) {
    return is_ascii_upper(c) || is_ascii_lower(c);
}
inline bool is_ascii_alnum(uint32_t c) {
    return is_ascii_alpha(c) || is_ascii_digit(c);
}
inline uint32_t ascii_lower(uint32_t c) {
    return is_ascii_upper(c) ? c + 32 : c;
}
inline uint32_t ascii_upper(uint32_t c) {
    return is_ascii_lower(c) ? c - 32 : c;
}

uint32_t simple_fold(uint32_t c); // CaseFolding C+S (regex (?i))

std::u32string to_lower(const std::u32string& s); // str::to_lowercase (full mapping + Final_Sigma)
std::u32string ascii_to_lower(const std::u32string& s);
std::u32string nfc(const std::u32string& s); // unicode-normalization .nfc()

std::u32string from_utf8(const std::string& s); // invalid bytes -> U+FFFD
std::string to_utf8(const std::u32string& s);
std::string to_utf8(uint32_t c);

} // namespace pokka_uc
