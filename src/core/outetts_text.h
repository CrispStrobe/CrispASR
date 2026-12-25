// core/outetts_text.h — what OuteTTS 0.3 is given to read.
//
// The model was trained on words of a-z only. Its Python package (outetts
// 0.3.3, version/v2/text_processor.py) spells numbers in English, turns every
// script into ASCII with anyascii, and writes the punctuation around a word as
// tokens of its own: "Hello, world." is "hello<|comma|>", "world<|period|>".
//
// This is a port of that. One part is approximated: the package first cuts the
// text with MeCab and a Japanese dictionary. For Latin and Korean text that
// comes down to cutting where the kind of character changes, which is done here
// (MeCab also cuts single letters off words longer than 24; this does not). In
// Chinese and Japanese the words come from the dictionary; here Chinese is cut
// into characters, and Japanese into pairs of kanji and single hiragana, which
// share 84 and 86 % of the word boundaries (F1, 300 sentences each).
#pragma once

#include "unicode_categ.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace core_outetts {

#include "anyascii_data.inc"

struct word {
    std::string before; // punctuation, one character of .!?," each
    std::string text;   // a-z
    std::string after;
};

// anyascii writes a Hangul syllable as its letters, the first one capital.
inline std::string hangul(uint32_t syllable) {
    static const char* const lead[] = {"G",  "Kk", "N", "D",  "Tt", "L", "M", "B", "Pp", "S",
                                       "Ss", "",   "J", "Jj", "Ch", "K", "T", "P", "H"};
    static const char* const vowel[] = {"a",  "ae", "ya", "yae", "eo", "e",  "yeo", "ye", "o",  "wa", "wae",
                                        "oe", "yo", "u",  "wo",  "we", "wi", "yu",  "eu", "ui", "i"};
    static const char* const tail[] = {"",   "g",  "kk", "gs", "n",  "nj", "nh", "d", "l",  "lg",
                                       "lm", "lb", "ls", "lt", "lp", "lh", "m",  "b", "bs", "s",
                                       "ss", "ng", "j",  "ch", "k",  "t",  "p",  "h"};
    std::string out = std::string(lead[syllable / 588]) + vowel[syllable / 28 % 21] + tail[syllable % 28];
    if (out[0] >= 'a')
        out[0] = (char)(out[0] - 'a' + 'A');
    return out;
}

inline std::string anyascii(const std::string& text) {
    std::string out;
    for (size_t i = 0; i < text.size();) {
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
        if (cp < 0x80) {
            out.push_back((char)cp);
            continue;
        }
        if (cp >= 0xAC00 && cp <= 0xD7A3) {
            out += hangul(cp - 0xAC00);
            continue;
        }
        size_t base = 0;
        for (const auto& range : ANYASCII_RANGES) {
            if (cp >= range[0] && cp <= range[1]) {
                out += ANYASCII_TEXT[ANYASCII_INDEX[base + (cp - range[0])]];
                break;
            }
            base += range[1] - range[0] + 1;
        }
    }
    return out;
}

// As inflect.engine().number_to_words() for a run of digits.
inline std::string number_words(std::string digits) {
    static const char* const ones[] = {"",         "one",     "two",     "three",     "four",     "five",    "six",
                                       "seven",    "eight",   "nine",    "ten",       "eleven",   "twelve",  "thirteen",
                                       "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
    static const char* const tens[] = {"",      "",      "twenty",  "thirty", "forty",
                                       "fifty", "sixty", "seventy", "eighty", "ninety"};
    static const char* const mill[] = {"",
                                       " thousand",
                                       " million",
                                       " billion",
                                       " trillion",
                                       " quadrillion",
                                       " quintillion",
                                       " sextillion",
                                       " septillion",
                                       " octillion",
                                       " nonillion",
                                       " decillion"};
    if (digits.size() > 36) { // out of range there; one by one here
        std::string out;
        for (char c : digits)
            out += (out.empty() ? "" : " ") + std::string(c == '0' ? "zero" : ones[c - '0']);
        return out;
    }
    digits.insert(0, (3 - digits.size() % 3) % 3, '0');
    std::string out;
    const size_t groups = digits.size() / 3;
    for (size_t g = 0; g < groups; g++) {
        const int n = (digits[3 * g] - '0') * 100 + (digits[3 * g + 1] - '0') * 10 + (digits[3 * g + 2] - '0');
        if (n == 0)
            continue;
        const int low = n % 100;
        if (!out.empty())
            out += g + 1 == groups && n < 100 ? " and " : ", ";
        if (n >= 100)
            out += std::string(ones[n / 100]) + " hundred" + (low ? " and " : "");
        if (low >= 20)
            out += std::string(tens[low / 10]) + (low % 10 ? "-" : "") + ones[low % 10];
        else
            out += ones[low];
        out += mill[groups - 1 - g];
    }
    return out.empty() ? "zero" : out;
}

namespace detail {

inline bool is_punctuation(const std::string& s) {
    static const char* const marks[] = {".", "!",   "?",  ",",  "\"", "„",  "¡", "¿",
                                        "…", "...", "。", "！", "？", "，", "؟"};
    for (const char* m : marks)
        if (s == m)
            return true;
    return false;
}

// MeCab keeps symbols that stand together as one piece if one of them is not in
// its dictionary: `",` is one, `."` too, but `.)` is two. A piece of several
// marks is no punctuation to the package, which drops it.
inline bool joins_symbols(uint32_t cp) {
    return cp == ',' || cp == '"' || cp == 0x201E || cp == 0x201A || cp == '-' || cp == ';' || cp == '[' || cp == ']' ||
           cp == '\\' || cp == '_' || cp == '^' || cp == 0x2122;
}

inline bool stands_alone(uint32_t cp) {
    return cp == 0x2026 || cp == 0x3001 || cp == 0xFF0C || cp == 0xFF1B || cp == 0x2019 || cp == 0x2212;
}

inline bool is_kana(uint32_t cp) {
    return cp >= 0x3041 && cp <= 0x30FF && cp != 0x30FB;
}

// Pieces of the text, none with whitespace in it.
inline std::vector<std::string> cut(const std::string& text) {
    enum kind { none, letters, korean, digits, number, hiragana, katakana, han, symbols };
    bool japanese = false;
    for (size_t i = 0; i < text.size();)
        japanese |= is_kana(core_unicode::utf8_next(text.data(), text.size(), i));

    std::vector<std::string> out;
    kind prev = none;
    int run = 0;               // characters in the last piece
    std::vector<size_t> marks; // where the characters of a run of symbols start
    bool one_piece = false;    // and whether they stay together
    auto end_symbols = [&] {
        if (!one_piece && marks.size() > 1) {
            const std::string all = out.back();
            out.pop_back();
            for (size_t m = 0; m < marks.size(); m++)
                out.push_back(all.substr(marks[m], (m + 1 < marks.size() ? marks[m + 1] : all.size()) - marks[m]));
        }
        marks.clear();
        one_piece = false;
    };
    for (size_t i = 0; i < text.size();) {
        const size_t start = i;
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
        const auto cat = core_unicode::category(cp);
        if (core_unicode::is_space(cat)) {
            end_symbols();
            prev = none;
            continue;
        }
        kind k = symbols;
        if (core_unicode::is_number(cat))
            k = cp < 0x80 ? digits : number;
        else if (is_kana(cp))
            k = cp < 0x30A0 ? hiragana : katakana;
        else if ((cp >= 0x3400 && cp <= 0x9FFF) || cp == 0x3005)
            k = han;
        else if (cp >= 0xAC00 && cp <= 0xD7A3)
            k = korean;
        else if (core_unicode::is_letter(cat) || cat == core_unicode::CAT_M)
            k = letters;
        const int most = k == hiragana || (k == han && !japanese) ? 1 : k == han ? 2 : INT32_MAX;
        if (k != symbols)
            end_symbols();
        if (k != prev || run >= most) {
            out.emplace_back();
            run = 0;
        }
        if (k == symbols) {
            marks.push_back(out.back().size());
            one_piece |= joins_symbols(cp);
        }
        out.back().append(text, start, i - start);
        run++;
        prev = k == symbols && marks.size() == 1 && stands_alone(cp) ? none : k;
        if (prev == none)
            end_symbols();
    }
    end_symbols();
    return out;
}

inline std::vector<std::string> split_spaces(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        const size_t start = s.find_first_not_of(' ', i);
        if (start == std::string::npos)
            break;
        i = std::min(s.find(' ', start), s.size());
        out.push_back(s.substr(start, i - start));
    }
    return out;
}

} // namespace detail

inline std::vector<word> process_text(const std::string& text) {
    std::string s;
    for (char c : text)
        if (c != '\'' && c != '`')
            s.push_back(c);

    std::string joined;
    for (const std::string& piece : detail::cut(s)) {
        if (!joined.empty() && !detail::is_punctuation(piece))
            joined += ' ';
        joined += piece;
    }

    const std::string ascii = anyascii(joined);
    std::string clean;
    for (size_t i = 0; i < ascii.size();) {
        const char c = ascii[i];
        if (c >= '0' && c <= '9') {
            const size_t start = i;
            while (i < ascii.size() && ascii[i] >= '0' && ascii[i] <= '9')
                i++;
            for (char w : number_words(ascii.substr(start, i - start)))
                if (w != '-') // "twenty-three" is one word
                    clean.push_back(w);
            continue;
        }
        i++;
        if (c >= 'A' && c <= 'Z')
            clean.push_back((char)(c + 32));
        else if (c == '-' || (c >= '\t' && c <= '\r'))
            clean.push_back(' ');
        else if ((c >= 'a' && c <= 'z') || c == ' ' || std::strchr(".!?,\"", c))
            clean.push_back(c);
    }

    // Punctuation on its own belongs to the word before it, and is dropped at
    // the start of the text or where several marks stand together.
    std::vector<std::string> tokens;
    for (const std::string& t : detail::split_spaces(clean)) {
        if (detail::is_punctuation(t) && !tokens.empty())
            tokens.back() += t;
        else
            tokens.push_back(t);
    }
    std::vector<word> out;
    for (const std::string& t : tokens) {
        const size_t first = t.find_first_of("abcdefghijklmnopqrstuvwxyz");
        if (first == std::string::npos)
            continue;
        const size_t last = t.find_last_of("abcdefghijklmnopqrstuvwxyz");
        word w;
        bool whole = true;
        for (size_t i = first; i <= last; i++) {
            if (t[i] >= 'a' && t[i] <= 'z')
                w.text.push_back(t[i]);
            else
                whole = false; // "a.b" is read as "ab", without its marks
        }
        if (whole) {
            w.before = t.substr(0, first);
            w.after = t.substr(last + 1);
        }
        out.push_back(w);
    }
    return out;
}

// The name of the token for a mark in word::before and word::after.
inline const char* mark_token(char c) {
    switch (c) {
    case '.':
        return "<|period|>";
    case '!':
        return "<|exclamation_mark|>";
    case '?':
        return "<|question_mark|>";
    case ',':
        return "<|comma|>";
    default:
        return "<|double_quote|>";
    }
}

} // namespace core_outetts
