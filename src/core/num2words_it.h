// core/num2words_it.h — Italian numbers as words, for TTS models that take plain text.
//
// The words below a million are written as one, and vowels meet on the way: "ventuno", "ventotto", "centottanta",
// but "centouno"; a final "tre" gets an accent ("ventitré"). 1000 is "mille", 2000 "duemila". ',' is the decimal mark,
// '.' or a space group thousands. Units, currencies, dates and times: core/written_quantities.h, which runs before.

#pragma once

#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>

namespace core_num2words_it {

namespace detail {

inline bool is_digit(const std::string& t, size_t i) {
    return i < t.size() && t[i] >= '0' && t[i] <= '9';
}

inline std::string under_hundred(int64_t n) {
    static const char* ones[] = {"zero",        "uno",      "due",    "tre",         "quattro",  "cinque",    "sei",
                                 "sette",       "otto",     "nove",   "dieci",       "undici",   "dodici",    "tredici",
                                 "quattordici", "quindici", "sedici", "diciassette", "diciotto", "diciannove"};
    static const char* tens[] = {"",          "",         "venti",    "trenta",  "quaranta",
                                 "cinquanta", "sessanta", "settanta", "ottanta", "novanta"};
    if (n < 20)
        return ones[n];
    std::string out = tens[n / 10];
    const int64_t u = n % 10;
    if (u == 1 || u == 8)
        out.pop_back();
    return u == 0 ? out : out + (u == 3 ? "tré" : ones[u]);
}

inline std::string under_thousand(int64_t n) {
    if (n < 100)
        return under_hundred(n);
    std::string out = n < 200 ? "cento" : under_hundred(n / 100) + "cento";
    const int64_t rest = n % 100;
    if (rest == 8 || rest / 10 == 8) // "centotto", "centottanta"
        out.pop_back();
    return rest == 0 ? out : out + (rest == 3 ? "tré" : under_hundred(rest));
}

} // namespace detail

inline std::string cardinal(int64_t n) {
    std::string out;
    const auto add = [&](const std::string& w) { out += (out.empty() ? "" : " ") + w; };
    const int64_t billions = n / 1000000000, millions = n / 1000000 % 1000, rest = n % 1000000;
    if (billions)
        add(billions == 1 ? "un miliardo" : cardinal(billions) + " miliardi");
    if (millions)
        add(millions == 1 ? "un milione" : detail::under_thousand(millions) + " milioni");
    if (rest || out.empty()) {
        std::string w;
        if (rest >= 1000) {
            std::string k = detail::under_thousand(rest / 1000);
            if (k.size() > 4 && k.compare(k.size() - 4, 4, "tré") == 0)
                k.replace(k.size() - 4, 4, "tre"); // the accent is for the end of the word
            w = rest / 1000 == 1 ? "mille" : k + "mila";
        }
        if (rest % 1000 || rest == 0)
            w += !w.empty() && rest % 1000 == 3 ? "tré" : detail::under_thousand(rest % 1000);
        add(w);
    }
    return out;
}

inline std::string ordinal(int64_t n, bool feminine) {
    static const char* first[] = {"",      "primo",   "secondo", "terzo", "quarto", "quinto",
                                  "sesto", "settimo", "ottavo",  "nono",  "decimo"};
    std::string w;
    if (n >= 1 && n <= 10) {
        w = first[n];
    } else {
        w = cardinal(n);
        if (w.size() > 4 && w.compare(w.size() - 4, 4, "tré") == 0)
            w.replace(w.size() - 4, 4, "tre"); // "ventitreesimo"
        else if (n % 10 != 6 || n % 100 == 16) // "ventiseiesimo"
            w.pop_back();
        w += "esimo";
    }
    if (feminine)
        w.back() = 'a';
    return w;
}

// "1 metro" as "un metro", "1 ora" as "un'ora", "1 persona" as "una persona", "1 studente" as "uno studente".
// `next`: where the noun may start.
inline std::string one_before(const std::string& t, size_t next) {
    size_t e = next;
    while (e < t.size() && (std::isalpha((unsigned char)t[e]) || (unsigned char)t[e] >= 0x80))
        e++;
    const std::string w = t.substr(next, e - next);
    if (w.size() < 3 || !std::islower((unsigned char)w[0]))
        return "uno ";
    const bool vowel = std::strchr("aeiou", w[0]) != nullptr;
    if (w.back() == 'a' && w != "programma" && w != "problema" && w != "sistema" && w != "grammo")
        return vowel ? "un'" : "una ";
    const bool cluster = w[0] == 'z' || (w[0] == 's' && !std::strchr("aeiou", w[1]));
    return std::strchr("oe", w.back()) || w == "euro" ? (cluster ? "uno " : "un ") : "uno ";
}

// Every number of a text as words.
inline std::string expand(const std::string& t) {
    using detail::is_digit;
    std::string out;
    for (size_t i = 0; i < t.size();) {
        const bool starts = is_digit(t, i) && (i == 0 || !(std::isalnum((unsigned char)t[i - 1])));
        if (!starts) {
            out += t[i++];
            continue;
        }
        const size_t from = i;
        std::string whole, fraction;
        size_t group = 0; // digits since the last separator: "1987 200" are two numbers
        while (i < t.size()) {
            if (is_digit(t, i)) {
                whole += t[i++];
                group++;
            } else if ((t[i] == '.' || t[i] == ' ') && group <= 3 && whole[0] != '0' && is_digit(t, i + 1) &&
                       is_digit(t, i + 2) && is_digit(t, i + 3) && !is_digit(t, i + 4)) {
                i++;
                group = 0;
            } else {
                break;
            }
        }
        if (i < t.size() && t[i] == ',' && is_digit(t, i + 1))
            for (i++; is_digit(t, i);)
                fraction += t[i++];
        const auto each = [](const std::string& digits) {
            std::string w;
            for (char c : digits)
                w += (w.empty() ? "" : " ") + detail::under_hundred(c - '0');
            return w;
        };
        if (from > 0 && t[from - 1] == '-' && (from < 2 || t[from - 2] == ' ')) {
            out.pop_back();
            out += "meno ";
        }
        if (whole.size() > 12 || (whole.size() > 2 && whole[0] == '0')) { // a phone number, an ISBN
            out += each(whole);
        } else if (fraction.empty() && (t.compare(i, 2, "º") == 0 || t.compare(i, 2, "ª") == 0)) {
            out += ordinal(std::stoll(whole), t.compare(i, 2, "ª") == 0);
            i += 2;
        } else if (whole == "1" && fraction.empty() && i < t.size() && t[i] == ' ') {
            out += one_before(t, i + 1);
            i++;
        } else {
            out += cardinal(std::stoll(whole));
        }
        if (fraction.empty() && i < t.size() && t[i] == '.' && is_digit(t, i + 1)) { // "2.0"
            out += " punto ";
            i++;
        }
        if (!fraction.empty())
            out += " virgola " +
                   (fraction.size() == 2 && fraction[0] != '0' ? cardinal(std::stoll(fraction)) : each(fraction));
        if (i < t.size() && std::isalpha((unsigned char)t[i]) && out.back() != ' ' && out.back() != '\'') // "2.4Ghz"
            out += ' ';
    }
    return out;
}

} // namespace core_num2words_it
