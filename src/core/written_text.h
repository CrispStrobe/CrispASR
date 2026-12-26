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

// Plain punctuation and single spaces. A character of `keep` stays as it is.
inline std::string plain_punctuation(const std::string& text, const std::string& keep = "") {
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

// "7:30" as "7 30", "7:05" as "7 oh 5", "7:00" as "7 o'clock"; German "7:30 Uhr" as "7 Uhr 30".
inline std::string read_times(const std::string& text, bool german) {
    auto digit = [&](size_t i) { return i < text.size() && text[i] >= '0' && text[i] <= '9'; };
    std::string out;
    for (size_t i = 0; i < text.size();) {
        const bool starts = digit(i) && (i == 0 || (!digit(i - 1) && !std::strchr(":.,", text[i - 1])));
        const size_t h = starts ? (digit(i + 1) ? 2 : 1) : 0;
        const size_t end = i + h + 3;
        const bool time = starts && i + h < text.size() && text[i + h] == ':' && digit(end - 2) && digit(end - 1) &&
                          !digit(end) && !(end < text.size() && text[end] == ':' && digit(end + 1)) &&
                          std::stoi(text.substr(i, h)) <= 24 && text[end - 2] < '6';
        if (!time) {
            out += text[i++];
            continue;
        }
        const int minute = std::stoi(text.substr(end - 2, 2));
        out += std::to_string(std::stoi(text.substr(i, h)));
        i = end;
        if (german) {
            out += " Uhr";
            if (text.compare(i, 4, " Uhr") == 0)
                i += 4;
        } else if (minute == 0) {
            const char next = i + 1 < text.size() && text[i] == ' ' ? text[i + 1] : '\0';
            const char after = i + 2 < text.size() ? text[i + 2] : '\0';
            const bool am_pm = next && std::strchr("aApP", next) && after && std::strchr(".mM", after);
            out += am_pm ? "" : " o'clock";
        } else if (minute < 10) {
            out += " oh";
        }
        if (minute > 0)
            out += " " + std::to_string(minute);
    }
    return out;
}

// plain_punctuation() and numbers as words, "&" as "and" or "und". lang: "de..." for German, anything
// else is English.
inline std::string read_out(const std::string& text, const std::string& lang, const std::string& keep = "") {
    const bool german = is_german(lang);
    std::string words;
    for (char c : text)
        if (c == '&')
            words += german ? " und " : " and ";
        else
            words += c;
    words = read_times(plain_punctuation(words, keep), german);
    words = core_g2p_alnum::split_letters_digits(words); // "MP3" as "MP three"
    return german ? core_num2words_de::expand(words) : core_num2words_en::expand(words);
}

// For a model that speaks nonsense in the place of quotation marks, colons, loose dashes and "...".
inline std::string commas_only(const std::string& text) {
    std::string out;
    for (size_t i = 0; i < text.size(); i++) {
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
