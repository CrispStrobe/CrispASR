// core/spoken_symbols.h — "&", "@" and degrees as words, and no marks of emphasis.
//
// For the built-in pronunciation rules and models with a small vocabulary, which drop these symbols without a
// word: "coffee & tea" was spoken "coffee tea". espeak-ng reads them by itself, but says "asterisk" for *this*.

#pragma once

#include <cctype>
#include <cstring>
#include <string>

namespace core_symbols {

struct words {
    const char *and_, *at, *dot, *degree, *degrees, *celsius, *fahrenheit;
};

// lang: "en", "de-DE" ...; nullptr for a language without a table.
inline const words* words_for(const std::string& lang) {
    static const words en = {"and", "at", "dot", "degree", "degrees", "Celsius", "Fahrenheit"};
    static const words de = {"und", "\xc3\xa4t", "Punkt", "Grad", "Grad", "Celsius", "Fahrenheit"};
    static const words fr = {"et", "arobase", "point", "degr\xc3\xa9", "degr\xc3\xa9s", "Celsius", "Fahrenheit"};
    static const words es = {"y", "arroba", "punto", "grado", "grados", "Celsius", "Fahrenheit"};
    const std::string l = lang.substr(0, 2);
    static const words it = {"e", "chiocciola", "punto", "grado", "gradi", "Celsius", "Fahrenheit"};
    static const words pt = {"e", "arroba", "ponto", "grau", "graus", "Celsius", "Fahrenheit"};
    return l == "en"   ? &en
           : l == "de" ? &de
           : l == "fr" ? &fr
           : l == "es" ? &es
           : l == "it" ? &it
           : l == "pt" ? &pt
                       : nullptr;
}

// Without the marks of *emphasis* and `code`. The asterisk of "2 * 3" stays.
inline std::string without_markup(const std::string& text) {
    std::string out;
    for (size_t i = 0; i < text.size(); i++) {
        const bool times = text[i] == '*' && i >= 2 && text[i - 1] == ' ' && std::isdigit((unsigned char)text[i - 2]) &&
                           i + 1 < text.size() && text[i + 1] == ' ';
        if ((text[i] != '*' && text[i] != '`') || times)
            out += text[i];
    }
    return out;
}

// Written short forms: "Dr. Meier" as "Doktor Meier". One at the end of a sentence keeps its full stop. English has
// its own (core/g2p_en.h).
inline std::string expand_short_forms(const std::string& text, const std::string& lang) {
    struct entry {
        const char *lang, *from, *to;
        bool ends; // can end a sentence
    };
    static const entry table[] = {
        {"de", "z. B.", "zum Beispiel", false},
        {"de", "z.B.", "zum Beispiel", false},
        {"de", "d. h.", "das hei\xc3\x9ft", false},
        {"de", "d.h.", "das hei\xc3\x9ft", false},
        {"de", "u. a.", "unter anderem", false},
        {"de", "u.a.", "unter anderem", false},
        {"de", "usw.", "und so weiter", true},
        {"de", "etc.", "et cetera", true},
        {"de", "bzw.", "beziehungsweise", false},
        {"de", "ca.", "circa", false},
        {"de", "Dr.", "Doktor", false},
        {"de", "Prof.", "Professor", false},
        {"de", "Nr.", "Nummer", false},
        {"de", "Abs.", "Absatz", false},
        {"de", "Tel.", "Telefon", false},
        {"de", "inkl.", "inklusive", false},
        {"de", "evtl.", "eventuell", false},
        {"de", "ggf.", "gegebenenfalls", false},
        {"de", "vgl.", "vergleiche", false},
        {"de", "Mio.", "Millionen", false},
        {"de", "WLAN", "W-Lan", false},
        {"de", "Mrd.", "Milliarden", false},
        {"fr", "Mme", "Madame", false},
        {"fr", "Mlle", "Mademoiselle", false},
        {"fr", "Dr", "Docteur", false},
        {"fr", "etc.", "et cetera", true},
        {"es", "EE. UU.", "Estados Unidos", true},
        {"es", "EE.UU.", "Estados Unidos", true},
        {"es", "p. ej.", "por ejemplo", false},
        {"es", "Sr.", "se\xc3\xb1or", false},
        {"es", "Sra.", "se\xc3\xb1ora", false},
        {"es", "Dr.", "doctor", false},
        {"es", "Dra.", "doctora", false},
        {"es", "Ud.", "usted", false},
        {"es", "Uds.", "ustedes", false},
        {"es", "etc.", "etc\xc3\xa9tera", true},
        {"it", "Sig.", "signor", false},
        {"it", "Sig.ra", "signora", false},
        {"it", "Dott.", "dottor", false},
        {"it", "dott.", "dottor", false},
        {"it", "Dr.", "dottor", false},
        {"it", "Prof.", "professor", false},
        {"it", "n.", "numero", false},
        {"it", "ecc.", "eccetera", true},
        {"pt", "Sr.", "senhor", false},
        {"pt", "Sra.", "senhora", false},
        {"pt", "Dr.", "doutor", false},
        {"pt", "Dra.", "doutora", false},
        {"pt", "Prof.", "professor", false},
        {"pt", "etc.", "et cetera", true},
    };
    auto inside = [&](size_t i) {
        return i < text.size() && (std::isalnum((unsigned char)text[i]) || (unsigned char)text[i] >= 0x80);
    };
    std::string out;
    for (size_t i = 0; i < text.size();) {
        const entry* found = nullptr;
        if (i == 0 || (!inside(i - 1) && text[i - 1] != '.'))
            for (const entry& e : table)
                if (lang.compare(0, 2, e.lang) == 0 && text.compare(i, std::strlen(e.from), e.from) == 0 &&
                    !inside(i + std::strlen(e.from))) {
                    found = &e;
                    break;
                }
        if (!found) {
            out += text[i++];
            continue;
        }
        out += found->to;
        i += std::strlen(found->from);
        size_t next = i;
        while (next < text.size() && std::isspace((unsigned char)text[next]))
            next++;
        const bool at_end = next == text.size() || (found->ends && next > i && std::isupper((unsigned char)text[next]));
        if (at_end && text[i - 1] == '.')
            out += '.';
    }
    return out;
}

inline std::string read(const std::string& input, const std::string& lang) {
    const std::string text = expand_short_forms(without_markup(input), lang);
    const words* w = words_for(lang);
    if (!w)
        return text;
    auto digit = [&](size_t i) { return i < text.size() && std::isdigit((unsigned char)text[i]); };
    auto inside = [&](size_t i) { // of a word: a letter, a digit or any character beyond ASCII
        return i < text.size() && (std::isalnum((unsigned char)text[i]) || (unsigned char)text[i] >= 0x80);
    };
    std::string out;
    auto word = [&](const std::string& s, size_t next) { // with a space on both sides
        if (!out.empty() && out.back() != ' ')
            out += ' ';
        out += s;
        if (inside(next))
            out += ' ';
    };
    for (size_t i = 0; i < text.size(); i++) {
        if (text[i] == '&') {
            size_t n = i + 1;
            while (n < text.size() && text[n] == ' ')
                n++;
            // Spanish "e" for "y" before the sound of i: "e hijo", but "y hielo"
            const auto next = [&](size_t k) {
                return n + k < text.size() ? std::tolower((unsigned char)text[n + k]) : 0;
            };
            const bool i_sound = next(0) == 'i' || (next(0) == 'h' && next(1) == 'i' && next(2) != 'e');
            word(i_sound && std::strcmp(w->and_, "y") == 0 ? "e" : w->and_, i + 1);
        } else if (text[i] == '@') {
            word(w->at, i + 1);
        } else if (text[i] == '.' && i > 0 && inside(i - 1) && inside(i + 1)) {
            // In an address only: name@example.com, www.example.com
            size_t a = i, b = i;
            while (a > 0 && !std::isspace((unsigned char)text[a - 1]))
                a--;
            while (b < text.size() && !std::isspace((unsigned char)text[b]))
                b++;
            const std::string token = text.substr(a, b - a);
            const size_t at = token.find('@');
            const bool address =
                (at != std::string::npos && at > 0 && at + 1 < token.size()) || token.compare(0, 4, "www.") == 0;
            if (address)
                word(w->dot, i + 1);
            else
                out += '.';
        } else if (text.compare(i, 2, "\xc2\xb0") == 0 || text.compare(i, 3, "\xe2\x84\x83") == 0) {
            if (lang.compare(0, 2, "it") == 0 && i > 0 && text[i - 1] == '1' && (i == 1 || text[i - 2] == ' ') &&
                text.compare(i, 3, "\xc2\xb0 ") == 0 && i + 3 < text.size() &&
                std::islower((unsigned char)text[i + 3])) {
                out += "\xc2\xba"; // "1° gennaio": the first
                i++;
                continue;
            }
            const bool with_scale = text[i] == '\xe2'; // the single character for degrees Celsius
            const size_t len = with_scale ? 3 : 2;
            size_t number = i; // the character after the number
            while (number > 0 && text[number - 1] == ' ')
                number--;
            if (number == 0 || !digit(number - 1)) {
                out += text.substr(i, len);
                i += len - 1;
                continue;
            }
            const bool one = text[number - 1] == '1' && (number == 1 || !std::strchr("0123456789.,", text[number - 2]));
            size_t end = i + len, scale = end;
            while (scale < text.size() && text[scale] == ' ')
                scale++;
            const char* name = with_scale ? w->celsius : nullptr;
            if (!with_scale && scale < text.size() && std::strchr("CF", text[scale]) && !inside(scale + 1)) {
                name = text[scale] == 'C' ? w->celsius : w->fahrenheit;
                end = scale + 1;
            }
            word(std::string(one ? w->degree : w->degrees) + (name ? std::string(" ") + name : ""), end);
            i = end - 1;
        } else {
            out += text[i];
        }
    }
    return out;
}

} // namespace core_symbols
