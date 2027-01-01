// core/single_words.h - text to phonemes one word at a time, with everything between the words kept.
//
// Zonos was trained that way: its call of phonemizer lists the space among the punctuation marks, so each word goes to
// espeak-ng alone and is read in its full form ("mˈɪt", not "mɪt"), and commas, quotes and hyphens stay where they are.
#pragma once

#include <cctype>
#include <cstring>
#include <string>
#include <vector>

namespace core_single_words {

struct piece {
    std::string text;
    bool word = false; // or what is between two
};

// Zonos's list, plus line breaks.
inline bool separator(const std::string& c) {
    static const char* const others[] = {"¡", "¿", "—", "…", "«", "»", "“", "”", "\u00a0", "\u202f"};
    if (c.size() == 1)
        return std::strchr(";:,.!?\"() *~-/\\&\t\r\n", c[0]) != nullptr;
    for (const char* o : others)
        if (c == o)
            return true;
    return false;
}

inline bool has_digit(const std::string& s) {
    return s.find_first_of("0123456789") != std::string::npos;
}

// A figure stays in one piece with its marks ("1,5", "14:30") and with the word after it, by which it is read: "1 Kilo".
inline std::vector<piece> split(const std::string& text) {
    std::vector<piece> raw;
    for (size_t i = 0; i < text.size();) {
        size_t n = 1;
        while (i + n < text.size() && ((unsigned char)text[i + n] & 0xC0) == 0x80)
            ++n;
        std::string c = text.substr(i, n);
        const bool word = !separator(c);
        if (c == "\t" || c == "\r" || c == "\n" || c == "\u00a0" || c == "\u202f")
            c = " ";
        if (raw.empty() || raw.back().word != word)
            raw.push_back({"", word});
        if (c != " " || raw.back().text.empty() || raw.back().text.back() != ' ')
            raw.back().text += c;
        i += n;
    }
    std::vector<piece> out;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i].word && has_digit(raw[i].text)) {
            piece p = raw[i];
            while (i + 2 < raw.size()) {
                const std::string &last = raw[i].text, &gap = raw[i + 1].text, &next = raw[i + 2].text;
                const bool digits = std::isdigit((unsigned char)last.back());
                const bool number = digits && std::isdigit((unsigned char)next[0]);
                const bool inside = number && gap.size() == 1 && std::strchr(".,:/", gap[0]);
                const bool unit = digits && gap == " ";
                if (!inside && !unit)
                    break;
                p.text += gap + next;
                i += 2;
            }
            out.push_back(p);
        } else
            out.push_back(raw[i]);
    }
    return out;
}

// phonemize(word, phonemes) returns false if it cannot; then so does this.
template <class Phonemize> bool each(const std::string& text, std::string& out, const Phonemize& phonemize) {
    out.clear();
    bool any = false;
    std::string ipa;
    for (const piece& p : split(text)) {
        if (!p.word) {
            // a word without phonemes leaves no second space
            const bool twice = !p.text.empty() && p.text[0] == ' ' && !out.empty() && out.back() == ' ';
            out.append(p.text, twice ? 1 : 0, std::string::npos);
            continue;
        }
        ipa.clear();
        if (!phonemize(p.text, ipa))
            return false;
        const size_t from = ipa.find_first_not_of(" \n\r");
        if (from == std::string::npos)
            continue;
        out.append(ipa, from, ipa.find_last_not_of(" \n\r") + 1 - from);
        any = true;
    }
    while (!out.empty() && out[0] == ' ')
        out.erase(0, 1);
    while (!out.empty() && out.back() == ' ')
        out.pop_back();
    return any;
}

} // namespace core_single_words
