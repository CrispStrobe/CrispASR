// core/tada_text.h — TADA's text normalization, for the text to speak, the transcript of a voice reference and
// the encoder that makes the reference. All three must agree: a reference has one row per token.
//
// Port of tada/utils/text.py normalize_text() (hume-tada 0.1.9).

#pragma once

#include "core/bert_norm.h"
#include "core/unicode_categ.h"

#include <cstdint>
#include <string>
#include <vector>

namespace core_tada {

// Upper and lower case of the Latin letters of TADA's languages (Latin-1 and Latin Extended-A).
inline uint32_t to_lower(uint32_t c) {
    if ((c >= 'A' && c <= 'Z') || (c >= 0xC0 && c <= 0xDE && c != 0xD7))
        return c + 32;
    if (c == 0x178)
        return 0xFF;
    const bool odd_upper = (c >= 0x139 && c <= 0x147) || (c >= 0x179 && c <= 0x17D);
    const bool even_upper = (c >= 0x100 && c <= 0x136 && c != 0x130) || (c >= 0x14A && c <= 0x176);
    return (odd_upper && c % 2 == 1) || (even_upper && c % 2 == 0) ? c + 1 : c;
}
inline uint32_t to_upper(uint32_t c) {
    if (c >= 'a' && c <= 'z')
        return c - 32;
    if (c == 0xFF)
        return 0x178;
    if (c >= 0xE0 && c <= 0xFE && c != 0xF7)
        return c - 32;
    return c > 0x100 && c < 0x180 && to_lower(c - 1) == c ? c - 1 : c;
}

// `typographic` = false leaves out the first step, as our references did until 2026-12-28.
inline std::string normalize_text(const std::string& input, bool typographic = true) {
    static const struct {
        uint32_t cp;
        const char* ascii;
    } table[] = {
        {0x201C, "\""}, {0x201D, "\""},  {0x201E, "\""}, {0x201F, "\""}, {0x2018, "'"}, {0x2019, "'"},
        {0x201A, "'"},  {0x201B, "'"},   {0x2013, "-"},  {0x2014, "-"},  {0x2015, "-"}, {0x2010, "-"},
        {0x2011, "-"},  {0x2026, "..."}, {0x2039, "<"},  {0x203A, ">"},  {0xAB, "<<"},  {0xBB, ">>"},
    };
    std::string text;
    for (size_t i = 0; i < input.size();) {
        const size_t start = i;
        const uint32_t cp = core_unicode::utf8_next(input.data(), input.size(), i);
        const char* ascii = nullptr;
        for (const auto& t : table)
            if (typographic && t.cp == cp)
                ascii = t.ascii;
        text += ascii ? std::string(ascii) : input.substr(start, i - start);
    }

    static const char* const replacements[][2] = {
        {"; ", ". "}, {"\"", ""},  {":", ","},  {"(", ""},   {")", ""},   {"--", "-"},
        {"-", ", "},  {",,", ","}, {" '", " "}, {"' ", " "}, {"  ", " "},
    };
    for (const auto& r : replacements) {
        const std::string from = r[0], to = r[1];
        for (size_t pos = 0; (pos = text.find(from, pos)) != std::string::npos; pos += to.size())
            text.replace(pos, from.size(), to);
    }

    // No space before . , ? !; lower case, except for the first character and the first one after . ! ?
    std::vector<uint32_t> cps;
    for (size_t i = 0; i < text.size();) {
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
        if (cp == '.' || cp == ',' || cp == '?' || cp == '!')
            while (!cps.empty() && core_unicode::is_space(core_unicode::category(cps.back())))
                cps.pop_back();
        cps.push_back(cp);
    }
    std::string out;
    bool after_end = false;
    for (size_t i = 0; i < cps.size(); i++) {
        const uint8_t cat = core_unicode::category(cps[i]);
        const bool word = core_unicode::is_letter(cat) || core_unicode::is_number(cat) || cps[i] == '_';
        const uint32_t lower = to_lower(cps[i]);
        core_bert::append_utf8_cp(out, i == 0 || (after_end && word) ? to_upper(lower) : lower);
        if (cps[i] == '.' || cps[i] == '!' || cps[i] == '?')
            after_end = true;
        else if (!core_unicode::is_space(cat))
            after_end = false;
    }
    return out;
}

} // namespace core_tada
