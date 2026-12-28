// core/num2words_pt.h — Portuguese numbers as words, for TTS models that take plain text.
//
// "e" joins tens and ones, hundreds and tens, and the last group where it is below 100 or a round hundred: "mil e cem",
// "mil duzentos e cinquenta". 1, 2 and the hundreds from 200 have a feminine: "duas horas", "duzentas mil pessoas".
// The spelling is Brazilian ("dezesseis"). ',' is the decimal mark, '.' or a space group thousands.
// Units, currencies, dates and times: core/written_quantities.h, which runs before.

#pragma once

#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>

namespace core_num2words_pt {

namespace detail {

inline bool is_digit(const std::string& t, size_t i) {
    return i < t.size() && t[i] >= '0' && t[i] <= '9';
}

inline std::string under_hundred(int64_t n, bool feminine) {
    static const char* ones[] = {"zero",    "um",     "dois",      "três",      "quatro",  "cinco",   "seis",
                                 "sete",    "oito",   "nove",      "dez",       "onze",    "doze",    "treze",
                                 "catorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove"};
    static const char* tens[] = {"",          "",         "vinte",   "trinta",  "quarenta",
                                 "cinquenta", "sessenta", "setenta", "oitenta", "noventa"};
    if (n < 20)
        return feminine && n == 1 ? "uma" : feminine && n == 2 ? "duas" : ones[n];
    const int64_t u = n % 10;
    return tens[n / 10] + (u ? " e " + under_hundred(u, feminine) : std::string());
}

inline std::string under_thousand(int64_t n, bool feminine) {
    static const char* hundreds[] = {"",           "cento",      "duzentos",   "trezentos",  "quatrocentos",
                                     "quinhentos", "seiscentos", "setecentos", "oitocentos", "novecentos"};
    if (n < 100)
        return under_hundred(n, feminine);
    if (n == 100)
        return "cem";
    std::string out = hundreds[n / 100];
    if (feminine && n >= 200)
        out.replace(out.size() - 2, 2, "as");
    return out + (n % 100 ? " e " + under_hundred(n % 100, feminine) : std::string());
}

} // namespace detail

inline std::string cardinal(int64_t n, bool feminine = false) {
    std::string out;
    const auto add = [&](int64_t group, const std::string& w) {
        out += (out.empty() ? "" : group < 100 || group % 100 == 0 ? " e " : " ") + w;
    };
    const int64_t billions = n / 1000000000, millions = n / 1000000 % 1000, thousands = n / 1000 % 1000;
    if (billions)
        add(billions, billions == 1 ? "um bilhão" : cardinal(billions) + " bilhões");
    if (millions)
        add(millions, millions == 1 ? "um milhão" : detail::under_thousand(millions, false) + " milhões");
    if (thousands)
        add(thousands, thousands == 1 ? "mil" : detail::under_thousand(thousands, feminine) + " mil");
    if (n % 1000 || out.empty())
        add(n % 1000, detail::under_thousand(n % 1000, feminine));
    return out;
}

// Up to the tenth; above, speech has the cardinal.
inline std::string ordinal(int64_t n, bool feminine) {
    static const char* first[] = {"",      "primeiro", "segundo", "terceiro", "quarto", "quinto",
                                  "sexto", "sétimo",   "oitavo",  "nono",     "décimo"};
    if (n < 1 || n > 10)
        return cardinal(n, feminine);
    std::string w = first[n];
    if (feminine)
        w.back() = 'a';
    return w;
}

// Is the noun at `i` feminine, by its ending: "horas", "pessoas", "cidades", "nações"?
inline bool feminine_noun(const std::string& t, size_t i) {
    static const char* men = " dia dias mapa mapas problema problemas programa programas sistema sistemas tema temas"
                             " planeta planetas grama gramas quilograma quilogramas miligrama miligramas cinema cinemas"
                             " atleta atletas turista turistas clima climas poema poemas mas para ";
    size_t e = i;
    while (e < t.size() && (std::isalpha((unsigned char)t[e]) || (unsigned char)t[e] >= 0x80))
        e++;
    const std::string w = t.substr(i, e - i);
    if (w.size() < 3 || !std::islower((unsigned char)w[0]) || std::strstr(men, (" " + w + " ").c_str()))
        return false;
    for (const char* end : {"a", "as", "dade", "dades", "ção", "ções", "são", "sões", "gem", "gens"}) {
        const size_t n = std::strlen(end);
        if (w.size() > n && w.compare(w.size() - n, n, end) == 0)
            return true;
    }
    return false;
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
                w += (w.empty() ? "" : " ") + detail::under_hundred(c - '0', false);
            return w;
        };
        if (from > 0 && t[from - 1] == '-' && (from < 2 || t[from - 2] == ' ')) {
            out.pop_back();
            out += "menos ";
        }
        if (whole.size() > 12 || (whole.size() > 2 && whole[0] == '0')) { // a phone number, an ISBN
            out += each(whole);
        } else if (fraction.empty() && (t.compare(i, 2, "º") == 0 || t.compare(i, 2, "ª") == 0)) {
            out += ordinal(std::stoll(whole), t.compare(i, 2, "ª") == 0);
            i += 2;
        } else {
            out +=
                cardinal(std::stoll(whole), fraction.empty() && i < t.size() && t[i] == ' ' && feminine_noun(t, i + 1));
        }
        if (fraction.empty() && i < t.size() && t[i] == '.' && is_digit(t, i + 1)) { // "2.0"
            out += " ponto ";
            i++;
        }
        if (!fraction.empty())
            out += " vírgula " +
                   (fraction.size() == 2 && fraction[0] != '0' ? cardinal(std::stoll(fraction)) : each(fraction));
        if (i < t.size() && std::isalpha((unsigned char)t[i]) && out.back() != ' ' && out.back() != '\'') // "2.4Ghz"
            out += ' ';
    }
    return out;
}

} // namespace core_num2words_pt
