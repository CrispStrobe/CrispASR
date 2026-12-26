// core/written_text.h: written English or German as words a small vocabulary can hold.
//
// For TTS models whose characters or dictionary have no digits, no typographic punctuation and no
// line break. All of these were dropped without a word there: "In 1984, 82 men" was spoken
// "In men", and words on both sides of a line break were glued together.

#pragma once

#include "core/g2p_alnum.h"
#include "core/num2words_de.h"
#include "core/num2words_en.h"
#include "core/unicode_categ.h"

#include <cstdint>
#include <string>

namespace core_written_text {

// ASCII for typographic punctuation and spaces; "" for every other character.
inline std::string ascii_punctuation(uint32_t cp) {
    switch (cp) {
    case 0x2018: // single quotes, high and low
    case 0x2019:
    case 0x201A:
    case 0x201B:
        return "'";
    case 0x201C: // double quotes and guillemets
    case 0x201D:
    case 0x201E:
    case 0x201F:
    case 0x00AB:
    case 0x00BB:
        return "\"";
    case 0x2010: // hyphens and dashes
    case 0x2011:
    case 0x2013:
    case 0x2014:
        return "-";
    case 0x2026:
        return "...";
    case 0x00A0: // spaces
    case 0x2009:
    case 0x202F:
        return " ";
    default:
        return "";
    }
}

inline bool is_german(const std::string& lang) {
    return lang.compare(0, 2, "de") == 0;
}

// Numbers as words, "&" as "and" or "und", plain punctuation, single spaces. lang: "de..." for
// German, anything else is English. A character of `keep` stays as it is.
inline std::string read_out(const std::string& text, const std::string& lang, const std::string& keep = "") {
    std::string plain;
    plain.reserve(text.size());
    auto add = [&](const std::string& s) {
        for (char c : s) {
            const bool space = c == ' ' || (c >= '\t' && c <= '\r');
            if (!space)
                plain += c;
            else if (!plain.empty() && plain.back() != ' ')
                plain += ' ';
        }
    };
    for (size_t i = 0; i < text.size();) {
        const size_t start = i;
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
        const std::string own = text.substr(start, i - start);
        if (cp == '&') {
            add(is_german(lang) ? " und " : " and ");
            continue;
        }
        const std::string ascii = cp >= 0x80 && keep.find(own) == std::string::npos ? ascii_punctuation(cp) : "";
        add(ascii.empty() ? own : ascii);
    }
    while (!plain.empty() && plain.back() == ' ')
        plain.pop_back();
    const std::string split = core_g2p_alnum::split_letters_digits(plain); // "MP3" as "MP three"
    return is_german(lang) ? core_num2words_de::expand(split) : core_num2words_en::expand(split);
}

} // namespace core_written_text
