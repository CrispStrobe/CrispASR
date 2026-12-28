// core/written_text.h: written English or German as words a small vocabulary can hold.
//
// For TTS models whose characters or dictionary have no digits, no typographic punctuation and no
// line break. All of these were dropped without a word there: "In 1984, 82 men" was spoken
// "In men", and words on both sides of a line break were glued together.

#pragma once

#include "core/g2p_alnum.h"
#include "core/num2words_de.h"
#include "core/num2words_en.h"
#include "core/spoken_symbols.h"
#include "core/written_quantities.h"
#include "core/unicode_categ.h"

#include <cstdint>
#include <cstring>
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

// "bread/cakes" as "bread, cakes" and "and/or" as "and or". Only between words of two or more letters, so not
// in 1/2, km/h or an address.
inline std::string split_slashes(const std::string& text) {
    auto letter = [&](size_t i) {
        const unsigned char c = i < text.size() ? (unsigned char)text[i] : 0;
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
    };
    std::string out;
    for (size_t i = 0; i < text.size(); i++) {
        const bool words = text[i] == '/' && i >= 2 && letter(i - 1) && letter(i - 2) && letter(i + 1) && letter(i + 2);
        if (!words)
            out += text[i];
        else
            out += i >= 3 && text.compare(i - 3, 6, "and/or") == 0 && !letter(i + 3) ? " " : ", ";
    }
    return out;
}

// Plain punctuation and single spaces, no markup. A character of `keep` stays as it is.
inline std::string plain_punctuation(const std::string& input, const std::string& keep = "") {
    const std::string text = core_symbols::without_markup(input);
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
        const std::string ascii = cp >= 0x80 && keep.find(own) == std::string::npos ? ascii_punctuation(cp) : "";
        add(ascii.empty() ? own : ascii);
    }
    while (!plain.empty() && plain.back() == ' ')
        plain.pop_back();
    return plain;
}

// plain_punctuation() and numbers as words, units, amounts, dates, "&" and "@" too. lang: "de..." for German, anything
// else is English.
inline std::string read_out(const std::string& text, const std::string& lang, const std::string& keep = "") {
    const bool german = is_german(lang);
    std::string words = plain_punctuation(core_quantities::read(text, german ? "de" : "en"), keep);
    words = core_g2p_alnum::split_letters_digits(words); // "MP3" as "MP three"
    return german ? core_num2words_de::expand(words) : core_num2words_en::expand(words);
}

// For a model that speaks nonsense in the place of quotation marks, colons, loose dashes, "...", brackets and
// slashes.
inline std::string commas_only(const std::string& input) {
    const std::string text = split_slashes(input);
    std::string out;
    for (size_t i = 0; i < text.size(); i++) {
        if (std::strchr("([{", text[i])) { // "sugar (brown) and" as "sugar, brown, and", "word(s)" as "words"
            if (out.size() > 1 && out.back() == ' ' && !std::strchr(",.!?", out[out.size() - 2]))
                out.insert(out.size() - 1, ",");
            continue;
        }
        if (std::strchr(")]}", text[i])) {
            const size_t open = text.find_last_of("([{", i);
            const bool aside = open != std::string::npos && (open == 0 || text[open - 1] == ' ');
            const bool ends = !out.empty() && std::strchr(",.!?", out.back());
            if (aside && !ends && i + 1 < text.size() && text[i + 1] == ' ')
                out += ',';
            continue;
        }
        const bool before_space = i + 1 < text.size() && text[i + 1] == ' ';
        if (text[i] == '"')
            continue;
        if (text.compare(i, 3, " - ") == 0) {
            out += ", ";
            i += 2;
        } else if (text.compare(i, 4, "... ") == 0) {
            out += ", ";
            i += 3;
        } else if ((text[i] == ':' || text[i] == ';') && before_space) {
            out += ',';
        } else {
            out += text[i];
        }
    }
    return out;
}

} // namespace core_written_text
