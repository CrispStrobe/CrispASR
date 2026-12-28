// core/num2words_de.h — spell German numbers out before phonemization.
//
// The German/French/Spanish half of #316. `core/num2words_en.h` fixed English;
// `g2p_de` never had a number path at all, so a numeric token produced NO
// phonemes and vanished from the audio:
//
//   "Ich habe 82 Euro"  ->  ɪç hɑːbə  ɔʏ̯roː      (the 82 is simply gone)
//   "82"                ->  ""
//
// Nothing errors. German kokoro/piper silently drops every price, date and
// quantity. Reproduced on main before this file existed.
//
// German is not English with different words — four rules change the shape:
//
//   1. UNITS COME FIRST, joined by "und", as ONE word:
//        82   zweiundachtzig            (two-and-eighty)
//        21   einundzwanzig             ("ein", never "eins", inside a compound)
//      Getting the order wrong is audible and wrong, not merely accented.
//
//   2. STEM CHANGES that are not the obvious concatenation:
//        16   sechzehn   (not sechszehn)     60  sechzig
//        17   siebzehn   (not siebenzehn)    70  siebzig
//        30   dreißig    (ß, not dreissig/dreizig)
//
//   3. DECIMAL SEPARATORS ARE INVERTED vs English. In German text "1.000" is
//      one thousand and "3,14" is three point one four — the comma is the
//      decimal mark and the period groups thousands. Feeding German text to the
//      English expander reads "3,14" as two numbers and "1.000" as a decimal.
//      This is the trap most likely to produce plausible-but-wrong audio.
//
//   4. YEARS use the hundreds form only below 2000:
//        1984 neunzehnhundertvierundachtzig    2026 zweitausendsechsundzwanzig
//      German switched to the cardinal reading at the millennium, so the
//      English "twenty twenty six" pattern has no German equivalent.
//
// Weight-free and header-only, like its English sibling — tests/test-num2words-de.cpp
// covers every line above without a model, because a wrong entry here is
// invisible to every numeric check we have: the phonemes it produces are
// perfectly well-formed, just for the wrong word.
#pragma once

#include "core/currency_symbols.h" // #316: the unit beside the number

#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>

namespace core_num2words_de {

namespace detail {

inline bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

// 0-19. Note "eins" here is the STANDALONE form; inside a compound German uses
// "ein" (einundzwanzig, einhundert), handled at each use site below.
inline const char* const kOnes[20] = {"null",     "eins",     "zwei",     "drei",     "vier",     "fünf",    "sechs",
                                      "sieben",   "acht",     "neun",     "zehn",     "elf",      "zwölf",   "dreizehn",
                                      "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"};

// Tens. dreißig carries the ß; sechzig/siebzig drop the stem consonants.
inline const char* const kTens[10] = {"",        "",        "zwanzig", "dreißig", "vierzig",
                                      "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"};

// 1-99 as the German compound. `standalone_one` picks "eins" vs "ein": a bare 1
// is "eins", but the 1 in 21 and the 1 in 100 are both "ein".
inline std::string under_hundred(int64_t n, bool standalone_one) {
    if (n < 20) {
        if (n == 1 && !standalone_one)
            return "ein";
        return kOnes[n];
    }
    const int64_t tens = n / 10, ones = n % 10;
    if (ones == 0)
        return kTens[tens];
    // units-first, joined by "und", written as one word
    const std::string u = (ones == 1) ? "ein" : kOnes[ones];
    return u + "und" + kTens[tens];
}

// 1-999.
inline std::string under_thousand(int64_t n, bool standalone_one) {
    if (n < 100)
        return under_hundred(n, standalone_one);
    const int64_t h = n / 100, rest = n % 100;
    std::string out = ((h == 1) ? std::string("ein") : std::string(kOnes[h])) + "hundert";
    if (rest)
        out += under_hundred(rest, /*standalone_one=*/true); // "einhunderteins"
    return out;
}

// Read a long digit run one digit at a time (phone numbers, hashes) rather than
// inventing a quadrillion — same guard as the English side.
inline std::string digits_each(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (!is_digit(c))
            continue;
        if (!out.empty())
            out += ' ';
        out += kOnes[c - '0'];
    }
    return out;
}

inline const char* const kMonths[13] = {"",     "Januar", "Februar",   "M\xc3\xa4rz", "April",    "Mai",     "Juni",
                                        "Juli", "August", "September", "Oktober",     "November", "Dezember"};

inline int parse_uint(const std::string& s, size_t pos, size_t len) {
    int v = 0;
    for (size_t k = 0; k < len; ++k)
        v = v * 10 + (s[pos + k] - '0');
    return v;
}

// The last word of `out`, ASCII-lowercased ("" if it does not end in one).
inline std::string last_word(const std::string& out) {
    size_t end = out.size();
    while (end > 0 && out[end - 1] == ' ')
        --end;
    size_t start = end;
    while (start > 0 && (std::isalnum((unsigned char)out[start - 1]) || (unsigned char)out[start - 1] >= 0x80))
        --start;
    std::string w = out.substr(start, end - start);
    for (char& c : w)
        c = (char)std::tolower((unsigned char)c);
    return w;
}

// Words after which an ordinal takes "-ten" ("am 3. Oktober" -> "am dritten
// Oktober", "den 3. Mai" -> "den dritten Mai").
inline bool inflects_ordinal(const std::string& w) {
    return w == "am" || w == "zum" || w == "vom" || w == "im" || w == "beim" || w == "dem" || w == "den" || w == "des";
}

// Bytes of one space at `i`: ASCII, no-break (U+00A0) or narrow no-break
// (U+202F), as German typesetting puts between a number and its unit.
inline size_t space_len(const std::string& text, size_t i) {
    if (i < text.size() && text[i] == ' ')
        return 1;
    if (text.compare(i, 2, "\xc2\xa0") == 0)
        return 2;
    return text.compare(i, 3, "\xe2\x80\xaf") == 0 ? 3 : 0;
}

// Length of a written-out currency at `i` ("12,50 Euro"). "Pfund" is left out:
// it is as often a weight, and "2,50 Pfund Mehl" is not an amount of money.
inline size_t match_currency_name(const std::string& text, size_t i, core_currency::sym& cs) {
    struct name {
        const char* word;
        size_t len;
        core_currency::sym cs;
    };
    static const name names[] = {{"Euro", 4, core_currency::sym::eur},
                                 {"EUR", 3, core_currency::sym::eur},
                                 {"Dollar", 6, core_currency::sym::usd}};
    for (const name& c : names) {
        const size_t e = i + c.len;
        if (text.compare(i, c.len, c.word) == 0 &&
            (e == text.size() || (!std::isalnum((unsigned char)text[e]) && (unsigned char)text[e] < 0x80))) {
            cs = c.cs;
            return c.len;
        }
    }
    return 0;
}

// Match an ASCII hyphen '-' or UTF-8 en-dash (U+2013) separating two numeric
// or currency-prefixed endpoints ("15-20", "15–20", "15:00-17:30", "€10-€20").
inline size_t match_range_dash(const std::string& text, size_t i) {
    const size_t n = text.size();
    size_t dlen = 0;
    if (i < n && text[i] == '-') {
        dlen = 1;
    } else if (i + 2 < n && (unsigned char)text[i] == 0xE2 && (unsigned char)text[i + 1] == 0x80 &&
               (unsigned char)text[i + 2] == 0x93) {
        dlen = 3;
    }
    if (dlen == 0)
        return 0;
    const size_t next = i + dlen;
    if (next < n && is_digit(text[next]))
        return dlen;
    size_t sym_len = 0;
    if (core_currency::at_postfix(text, next, sym_len) != core_currency::sym::none && next + sym_len < n &&
        is_digit(text[next + sym_len]))
        return dlen;
    return 0;
}

// One endpoint of a possible range: digits with this language's separators.
struct range_endpoint {
    double value = 0.0;
    size_t digits = 0;
    size_t end = 0;
    bool plain = true;         // digits only, no separators
    bool leading_zero = false; // "030", but not "0" or a decimal
};

inline range_endpoint parse_range_endpoint(const std::string& text, size_t p) {
    const size_t n = text.size();
    range_endpoint e;
    e.leading_zero = p + 1 < n && text[p] == '0' && is_digit(text[p + 1]);
    double scale = 0.0;
    while (p < n) {
        if (is_digit(text[p])) {
            const int d = text[p] - '0';
            if (scale > 0.0) {
                e.value += d * scale;
                scale /= 10.0;
            } else {
                e.value = e.value * 10.0 + d;
            }
            ++e.digits;
        } else if ((text[p] == '.' || text[p] == ',') && p + 1 < n && is_digit(text[p + 1])) {
            e.plain = false;
            if (text[p] == ',')
                scale = 0.1;
        } else {
            break;
        }
        ++p;
    }
    e.end = p;
    return e;
}

// A dash between two numbers is only spoken as a range when it reads as one.
// Phone numbers ("555-1234", "030-123456"), ISBNs and other dash chains, and
// scores ("3-2") keep their dash. `start` is the left number, `i` the dash.
inline size_t match_numeric_range(const std::string& text, size_t start, size_t i) {
    const size_t dlen = match_range_dash(text, i);
    if (dlen == 0)
        return 0;
    if (start >= 2 && text[start - 1] == '-' && is_digit(text[start - 2]))
        return 0;
    if (start >= 4 && text.compare(start - 3, 3, "\xe2\x80\x93") == 0 && is_digit(text[start - 4]))
        return 0;
    size_t r = i + dlen;
    if (!is_digit(text[r])) {
        size_t sym_len = 0;
        core_currency::at_postfix(text, r, sym_len);
        r += sym_len;
    }
    const range_endpoint a = parse_range_endpoint(text, start);
    const range_endpoint b = parse_range_endpoint(text, r);
    if (b.end < text.size() && text[b.end] == ':')
        return dlen; // "3-5:30"
    if (match_range_dash(text, b.end) > 0)
        return 0;
    if (a.leading_zero || b.leading_zero || b.value <= a.value || b.digits > a.digits + 3)
        return 0;
    // NNN-NNNN is a local phone number unless both ends are round ("800-1200").
    if (a.plain && b.plain && a.digits == 3 && b.digits == 4 && (text[a.end - 1] != '0' || text[b.end - 1] != '0'))
        return 0;
    return dlen;
}

// "3.-5. Mai": the dash after the '.' of an ordinal at `dot`, if another
// ordinal and a word follow.
inline size_t match_ordinal_range(const std::string& text, size_t dot) {
    const size_t dlen = match_range_dash(text, dot + 1);
    if (dlen == 0)
        return 0;
    size_t p = dot + 1 + dlen;
    const size_t first = p;
    while (p < text.size() && is_digit(text[p]))
        ++p;
    if (p == first || p - first > 2 || p >= text.size() || text[p] != '.')
        return 0;
    ++p;
    const size_t gap = space_len(text, p);
    return gap > 0 && p + gap < text.size() &&
                   (std::isalpha((unsigned char)text[p + gap]) || (unsigned char)text[p + gap] >= 0x80)
               ? dlen
               : 0;
}

// Words before type designations, where a dash is not a range ("Boeing 747-800").
inline bool is_designation_cue(const std::string& w) {
    static const char* const cues[] = {"boeing", "airbus", "embraer",       "typ",     "modell",
                                       "nummer", "nr",     "artikelnummer", "telefon", "aktenzeichen"};
    for (const char* c : cues)
        if (w == c)
            return true;
    return false;
}

// The currency written after the range whose dash is at `i`, if any.
inline core_currency::sym range_currency(const std::string& text, size_t start, size_t i) {
    core_currency::sym cs = core_currency::sym::none;
    const size_t dlen = match_numeric_range(text, start, i);
    if (dlen == 0 || !is_digit(text[i + dlen]))
        return cs;
    size_t p = parse_range_endpoint(text, i + dlen).end;
    if (p < text.size() && text[p] == ' ')
        ++p;
    size_t sym_len = 0;
    cs = core_currency::at_postfix(text, p, sym_len);
    if (cs == core_currency::sym::none && p < text.size())
        match_currency_name(text, p, cs);
    return cs;
}

// Only fractions people read as fractions. "24/7", "9/11", "4/4" and dates
// such as "12/25" keep their existing reading.
inline bool is_spoken_fraction(int num, int den) {
    switch (den) {
    case 2:
    case 3:
    case 4:
        return num >= 1 && num % den != 0;
    case 5:
    case 6:
    case 8:
    case 10:
    case 16:
        return num >= 1 && num < den;
    default:
        return false;
    }
}

// "3:16" is as likely a verse or a score as a time, so a one-digit hour needs
// a cue: a following "Uhr", a time range, or a preceding time preposition.
inline bool is_clock_context(const std::string& text, size_t end, const std::string& out) {
    size_t p = end;
    while (p < text.size() && text[p] == ' ')
        ++p;
    if (text.compare(p, 3, "Uhr") == 0)
        return true;
    if (const size_t dlen = match_range_dash(text, end); dlen > 0) {
        const range_endpoint e = parse_range_endpoint(text, end + dlen);
        if (e.end < text.size() && text[e.end] == ':')
            return true;
    }
    if (out.size() >= 5 && out.compare(out.size() - 5, 5, " bis ") == 0)
        return true;
    const std::string w = last_word(out);
    return w == "um" || w == "ab" || w == "bis" || w == "gegen" || w == "von" || w == "seit" || w == "zwischen";
}

// "gewannen 21:19", "mit 21:19", "21:19 verloren": a score, read like a ratio.
// `start` and `end` delimit the token in `text`.
inline bool is_score_context(const std::string& text, size_t start, size_t end) {
    size_t p = end + space_len(text, end);
    if (text.compare(p, 3, "Uhr") == 0 || match_range_dash(text, end) > 0)
        return false;
    const std::string before = last_word(text.substr(0, start));
    for (const char* w : {"um", "ab", "bis", "gegen", "von", "seit", "zwischen", "nach", "vor"})
        if (before == w)
            return false;
    for (const char* w : {"mit", "endstand", "ergebnis", "zwischenstand", "halbzeitstand", "spielstand"})
        if (before == w)
            return true;
    for (const char* w : {"gewonnen", "verloren", "geschlagen", "besiegt"})
        if (text.compare(p, std::char_traits<char>::length(w), w) == 0)
            return true;
    // A verb of winning or losing earlier in the clause: "Sie gewannen den ersten Satz 21:19".
    size_t from = text.find_last_of(".,;:!?\n", start == 0 ? 0 : start - 1);
    std::string word;
    for (size_t i = from == std::string::npos ? 0 : from + 1; i < start; ++i) {
        const unsigned char c = (unsigned char)text[i];
        if (std::isalnum(c) || c >= 0x80) {
            word += (char)std::tolower(c);
            continue;
        }
        for (const char* w : {"gewann", "gewannen", "gewinnt", "gewinnen", "siegte", "siegten", "siegt", "siegen",
                              "verlor", "verloren", "verliert", "verlieren", "unterlag", "unterlagen", "unterliegt"})
            if (word == w)
                return true;
        word.clear();
    }
    return false;
}

// "Verhältnis 16:10" and "16:10-Format" are ratios. `end` is past the number.
inline bool is_ratio_context(const std::string& text, size_t end, const std::string& out) {
    static const std::string cue = "verh\xc3\xa4ltnis"; // also "Seitenverhältnis"
    const std::string w = last_word(out);
    if (w.size() >= cue.size() && w.compare(w.size() - cue.size(), cue.size(), cue) == 0)
        return true;
    return end < text.size() && (text[end] == '-' || text[end] == ' ') && text.compare(end + 1, 6, "Format") == 0;
}

// True when a '.', ',' or ':' at `i` continues a number ("1/2.5") rather than
// ending the sentence or clause ("1/2.").
inline bool continues_number(const std::string& text, size_t i) {
    return i + 1 < text.size() && (text[i] == '.' || text[i] == ',' || text[i] == ':') && is_digit(text[i + 1]);
}

// A capitalised word comes next, which in German is a noun.
inline bool noun_follows(const std::string& text, size_t i) {
    if (i + 1 >= text.size() || text[i] != ' ')
        return false;
    const unsigned char c = (unsigned char)text[i + 1];
    if (c == 0xC3 && i + 2 < text.size()) {
        const unsigned char d = (unsigned char)text[i + 2]; // Ä Ö Ü
        return d == 0x84 || d == 0x96 || d == 0x9C;
    }
    return c >= 'A' && c <= 'Z';
}

inline void append_token(std::string& out, const std::string& words) {
    if (!out.empty() && out.back() != ' ')
        out += ' ';
    out += words;
}

inline std::string attributive_one(std::string words) {
    // Attributive form before a unit noun: "ein Euro", not "eins Euro".
    // Only a trailing standalone "eins" changes — "einundzwanzig" is untouched.
    if (words.size() >= 4 && words.compare(words.size() - 4, 4, "eins") == 0)
        words.pop_back();
    return words;
}

} // namespace detail

// Cardinal reading of a non-negative integer.
//
// Scale words are separate lexical words and inflect: "eine Million" /
// "zwei Millionen", against "eintausend" which is glued on. Emitted lowercase —
// the G2P lowercases before dictionary lookup, and casing carries no
// pronunciation.
inline std::string cardinal(int64_t n) {
    if (n == 0)
        return "null";
    std::string out;
    auto scale = [&out](int64_t count, const char* singular, const char* plural, bool feminine) {
        if (count == 0)
            return;
        if (!out.empty())
            out += ' ';
        if (count == 1)
            out += feminine ? std::string("eine ") + singular : std::string("ein ") + singular;
        else
            out += detail::under_thousand(count, /*standalone_one=*/true) + " " + plural;
    };

    const int64_t billions = n / 1000000000;
    const int64_t millions = (n / 1000000) % 1000;
    const int64_t thousands = (n / 1000) % 1000;
    const int64_t rest = n % 1000;

    scale(billions, "Milliarde", "Milliarden", /*feminine=*/true);
    scale(millions, "Million", "Millionen", /*feminine=*/true);
    if (thousands) {
        if (!out.empty())
            out += ' ';
        // "eintausend", not "ein tausend" — tausend glues, unlike Million.
        out += detail::under_thousand(thousands, /*standalone_one=*/false) + "tausend";
    }
    if (rest) {
        // Glue onto tausend/hundert ("eintausendfünf"), but keep a space after a
        // free-standing scale word ("zwei Millionen fünf").
        if (!out.empty() && thousands == 0)
            out += ' ';
        out += detail::under_thousand(rest, /*standalone_one=*/true);
    }
    return out;
}

// Ordinal ("3." -> "dritte"). German ordinals are written with a trailing
// period, and three stems are irregular: erste, dritte, siebte, achte.
inline std::string ordinal(int64_t n) {
    if (n == 1)
        return "erste";
    if (n == 3)
        return "dritte";
    if (n == 7)
        return "siebte";
    if (n == 8)
        return "achte";
    const std::string c = cardinal(n);
    // < 20 takes -te, from 20 up takes -ste.
    return c + (n < 20 ? "te" : "ste");
}

// Four-digit year reading. Below 2000 German says "<hi>hundert<rest>"
// (neunzehnhundertvierundachtzig); from 2000 it uses the plain cardinal
// (zweitausendsechsundzwanzig). Whole hundreds drop the tail.
inline std::string year(int64_t n) {
    if (n < 1100 || n >= 2000)
        return cardinal(n);
    const int64_t hi = n / 100, lo = n % 100;
    std::string out = detail::under_hundred(hi, /*standalone_one=*/false) + "hundert";
    if (lo)
        out += detail::under_hundred(lo, /*standalone_one=*/true);
    return out;
}

// Currency unit as it is SPOKEN, after the amount.
// German currency units are INVARIABLE: "ein Euro", "fuenfzig Euro" —
// never "Euros". Same for Dollar, Pfund and Yen.
inline std::string currency_word(core_currency::sym s, bool one) {
    switch (s) {
    case core_currency::sym::eur:
        return one ? "Euro" : "Euro";
    case core_currency::sym::usd:
        return one ? "Dollar" : "Dollar";
    case core_currency::sym::gbp:
        return one ? "Pfund" : "Pfund";
    case core_currency::sym::jpy:
        return one ? "Yen" : "Yen";
    default:
        return std::string();
    }
}

// Is the last word a noun that may have the number as its name: "Kapitel 1", "Formel 1"?
inline bool after_noun(const std::string& out) {
    size_t e = out.find_last_not_of(' ');
    if (e == std::string::npos)
        return false;
    size_t b = e + 1;
    while (b > 0 && (std::isalpha((unsigned char)out[b - 1]) || (unsigned char)out[b - 1] >= 0x80))
        b--;
    return b <= e && std::isupper((unsigned char)out[b]);
}

// "1 Hund" as "ein Hund", "1 Person" as "eine Person", "1 Uhr" as "ein Uhr", "1 Millionen" as "eine Million". `next`:
// where the noun may start; it moves behind a noun that changes. "" for a number that counts nothing ("1 von 3").
inline std::string one_before(const std::string& t, size_t& next) {
    static const char* women =
        " Person Frau Nacht Stadt Zahl Tür Wand Hand Bank Maus Kuh Nummer Schwester Tochter Mutter"
        " Regel Insel Kugel Tafel Gabel Art Fahrt Antwort Frucht Kraft Bahn Mark Wahl Woche ";
    static const char* others = " Name Junge Ende Auge Interesse Kunde Kollege Neffe Buchstabe Gedanke Käse Gebäude"
                                " Gebirge Getreide Löwe Hase Affe Franzose Zeuge Experte Kilometer ";
    size_t e = next;
    while (e < t.size() && (std::isalpha((unsigned char)t[e]) || (unsigned char)t[e] >= 0x80))
        e++;
    const std::string w = t.substr(next, e - next);
    if (w.size() < 3 || !(std::isupper((unsigned char)w[0]) || (unsigned char)w[0] >= 0x80) ||
        std::isupper((unsigned char)w[1]))
        return "";
    if (w == "Millionen" || w == "Milliarden") {
        next = e;
        return w == "Millionen" ? "eine Million" : "eine Milliarde";
    }
    const auto ends = [&](const char* s) {
        const size_t n = std::strlen(s);
        return w.size() > n && w.compare(w.size() - n, n, s) == 0;
    };
    const std::string key = " " + w + " ";
    const bool she = std::strstr(women, key.c_str()) || ends("ung") || ends("heit") || ends("keit") || ends("schaft") ||
                     ends("ion") || ends("tät") || (ends("e") && !std::strstr(others, key.c_str()));
    return she ? "eine" : "ein";
}

// Rewrite every numeric token in `text` as words, leaving the rest untouched.
//
// German separator convention (rule 3 above): '.' groups thousands, ',' is the
// decimal mark. Both are only consumed when the surrounding digits make them
// unambiguous — a '.' is a thousands separator only before exactly three
// digits, so "3.14" stays a period-terminated "3" rather than becoming 314, and
// a sentence-final "Es kostet 5." is not read as five hundred.
inline std::string expand(const std::string& text) {
    using detail::is_digit;
    std::string out;
    out.reserve(text.size() + 32);
    size_t i = 0;
    const size_t n = text.size();

    // Where the last date or ordinal ended in `out`, and whether it took "-n":
    // in "am 24.12. und 31.12." and "vom 3. bis 5. Mai" the second follows the
    // first.
    size_t ordinal_end = std::string::npos;
    bool ordinal_inflected = false;
    auto continues_ordinal = [&]() {
        if (ordinal_end == std::string::npos || ordinal_end > out.size())
            return false;
        const std::string gap = out.substr(ordinal_end);
        return gap == " bis" || gap == " bis " || gap == " und " || gap == " oder " || gap == ", ";
    };
    auto append_date = [&](int dy, int mo, int yr) {
        const std::string prev = detail::last_word(out);
        const bool inflect =
            detail::inflects_ordinal(prev) || prev == "bis" || (continues_ordinal() && ordinal_inflected);
        std::string words = ordinal(dy) + (inflect ? "n " : " ") + detail::kMonths[mo];
        if (yr > 0)
            words += " " + year(yr);
        detail::append_token(out, words);
        ordinal_end = out.size();
        ordinal_inflected = inflect;
    };

    while (i < n) {
        if (!is_digit(text[i])) {
            out += text[i++];
            continue;
        }
        // Only a token start is a number: leave "mp3" / "x64" to the word rules.
        const bool at_token_start = (i == 0) || !(std::isalnum((unsigned char)text[i - 1]) || text[i - 1] == '\'');
        if (!at_token_start) {
            out += text[i++];
            continue;
        }

        const size_t start = i;
        const bool designation = detail::is_designation_cue(detail::last_word(out));

        // 1. ISO date YYYY-MM-DD (checked before ranges so '-' is not read as "bis").
        if (i + 10 <= n && is_digit(text[i]) && is_digit(text[i + 1]) && is_digit(text[i + 2]) &&
            is_digit(text[i + 3]) && text[i + 4] == '-' && is_digit(text[i + 5]) && is_digit(text[i + 6]) &&
            text[i + 7] == '-' && is_digit(text[i + 8]) && is_digit(text[i + 9]) &&
            (i + 10 == n || (!is_digit(text[i + 10]) && text[i + 10] != '-'))) {
            const int yr = detail::parse_uint(text, i, 4);
            const int mo = detail::parse_uint(text, i + 5, 2);
            const int dy = detail::parse_uint(text, i + 8, 2);
            if (yr >= 1000 && yr <= 2999 && mo >= 1 && mo <= 12 && dy >= 1 && dy <= 31) {
                append_date(dy, mo, yr);
                i += 10;
                continue;
            }
        }

        // 2. German numeric date D(D).M(M).YYYY (requires 4-digit year so version numbers stay untouched).
        {
            size_t p = i;
            while (p < n && is_digit(text[p]) && p - i < 3)
                ++p;
            const size_t dlen = p - i;
            if (dlen >= 1 && dlen <= 2 && p < n && text[p] == '.') {
                const size_t mstart = p + 1;
                size_t mp = mstart;
                while (mp < n && is_digit(text[mp]) && mp - mstart < 3)
                    ++mp;
                const size_t mlen = mp - mstart;
                if (mlen >= 1 && mlen <= 2 && mp + 5 <= n && text[mp] == '.' && is_digit(text[mp + 1]) &&
                    is_digit(text[mp + 2]) && is_digit(text[mp + 3]) && is_digit(text[mp + 4]) &&
                    (mp + 5 == n || (!is_digit(text[mp + 5]) && !detail::continues_number(text, mp + 5)))) {
                    const int dy = detail::parse_uint(text, i, dlen);
                    const int mo = detail::parse_uint(text, mstart, mlen);
                    const int yr = detail::parse_uint(text, mp + 1, 4);
                    if (dy >= 1 && dy <= 31 && mo >= 1 && mo <= 12 && yr >= 1000 && yr <= 2999) {
                        append_date(dy, mo, yr);
                        i = mp + 5;
                        if (const size_t rlen = detail::match_range_dash(text, i); rlen > 0) {
                            out += " bis";
                            i += rlen;
                        }
                        continue;
                    }
                }
                // Without a year ("am 24.12.") it could be a version or section
                // number, so require a word that introduces a date.
                if (mlen >= 1 && mlen <= 2 && mp < n && text[mp] == '.' && (mp + 1 == n || !is_digit(text[mp + 1]))) {
                    static const int kDays[13] = {0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
                    const int dy = detail::parse_uint(text, i, dlen);
                    const int mo = detail::parse_uint(text, mstart, mlen);
                    const std::string w = detail::last_word(out);
                    // "der 2.4. Version": a noun follows, so the number belongs to it.
                    const bool article = w == "dem" || w == "den" || w == "der";
                    const bool cue = w == "am" || w == "vom" || w == "zum" || w == "bis" || continues_ordinal() ||
                                     (article && !detail::noun_follows(text, mp + 1));
                    if (cue && mo >= 1 && mo <= 12 && dy >= 1 && dy <= kDays[mo]) {
                        append_date(dy, mo, 0);
                        i = mp + 1;
                        // At the end of the text the period is also the full stop.
                        if (text.find_first_not_of(" \t\r\n", i) == std::string::npos)
                            out += '.';
                        if (const size_t rlen = detail::match_range_dash(text, i); rlen > 0) {
                            out += " bis";
                            i += rlen;
                        }
                        continue;
                    }
                }
            }
        }

        // 3. Ratio or score, only where the text says so: "Verhältnis 16:10", "16:9-Format", "gewannen 21:19".
        if (start == 0 || text[start - 1] != ':') {
            const detail::range_endpoint a = detail::parse_range_endpoint(text, i);
            if (a.plain && a.digits <= 4 && a.end + 1 < n && text[a.end] == ':' && is_digit(text[a.end + 1])) {
                const detail::range_endpoint b = detail::parse_range_endpoint(text, a.end + 1);
                if (b.plain && b.digits <= 4 && (b.end == n || text[b.end] != ':') &&
                    (detail::is_ratio_context(text, b.end, out) ||
                     (!a.leading_zero && !b.leading_zero && detail::is_score_context(text, start, b.end)))) {
                    detail::append_token(out, cardinal((int64_t)a.value) + " zu " + cardinal((int64_t)b.value));
                    i = b.end;
                    continue;
                }
            }
        }

        // 4. Clock time H(H):MM (e.g. "14:30", "08:05 Uhr", "15:00-17:30 Uhr").
        if (start == 0 || text[start - 1] != ':') {
            size_t p = i;
            while (p < n && is_digit(text[p]) && p - i < 3)
                ++p;
            const size_t hlen = p - i;
            if (hlen >= 1 && hlen <= 2 && p + 3 <= n && text[p] == ':' && is_digit(text[p + 1]) &&
                is_digit(text[p + 2]) && (p + 3 == n || (!is_digit(text[p + 3]) && text[p + 3] != ':'))) {
                const int hr = detail::parse_uint(text, i, hlen);
                const int mn = detail::parse_uint(text, p + 1, 2);
                if (hr <= 23 && mn <= 59 && (hlen == 2 || detail::is_clock_context(text, p + 3, out))) {
                    std::string words = (hr == 1 ? std::string("ein") : cardinal(hr)) + " Uhr";
                    if (mn > 0)
                        words += " " + cardinal(mn);
                    i = p + 3;
                    // Consume redundant trailing " Uhr" so "14:30 Uhr" -> "vierzehn Uhr dreißig".
                    size_t u = i;
                    while (u < n && text[u] == ' ')
                        ++u;
                    if (u + 3 <= n && text.compare(u, 3, "Uhr") == 0 &&
                        (u + 3 == n ||
                         (!std::isalnum((unsigned char)text[u + 3]) && (unsigned char)text[u + 3] < 0x80))) {
                        i = u + 3;
                    }
                    detail::append_token(out, words);
                    if (const size_t dlen = detail::match_range_dash(text, i); dlen > 0) {
                        out += " bis";
                        i += dlen;
                    }
                    continue;
                }
            }
        }

        // 5. Common fractions N/D (e.g. "1/2" -> "ein halb", "3/4" -> "drei Viertel").
        if (start == 0 ||
            (text[start - 1] != '/' && text[start - 1] != '.' && text[start - 1] != ',' && text[start - 1] != ':')) {
            size_t p = i;
            while (p < n && is_digit(text[p]) && p - i < 3)
                ++p;
            const size_t nlen = p - i;
            if (nlen >= 1 && nlen <= 2 && p + 1 < n && text[p] == '/' && is_digit(text[p + 1])) {
                size_t dp = p + 1;
                while (dp < n && is_digit(text[dp]) && dp - (p + 1) < 3)
                    ++dp;
                const size_t dlen = dp - (p + 1);
                const bool clean_end = (dp == n) || (!std::isalnum((unsigned char)text[dp]) && text[dp] != '/' &&
                                                     !detail::continues_number(text, dp));
                if (dlen >= 1 && dlen <= 2 && clean_end) {
                    const int num = detail::parse_uint(text, i, nlen);
                    const int den = detail::parse_uint(text, p + 1, dlen);
                    if (detail::is_spoken_fraction(num, den)) {
                        std::string words;
                        if (den == 2) {
                            words = (num == 1) ? "ein halb" : cardinal(num) + " Halbe";
                        } else {
                            std::string denom = ordinal(den) + "l";
                            denom[0] = (char)std::toupper((unsigned char)denom[0]);
                            words = (num == 1 ? std::string("ein ") : cardinal(num) + " ") + denom;
                        }
                        detail::append_token(out, words);
                        i = dp;
                        continue;
                    }
                }
            }
        }

        std::string int_part;
        while (i < n) {
            if (is_digit(text[i])) {
                int_part += text[i++];
                continue;
            }
            // Thousands separator: a '.' followed by EXACTLY three digits that
            // are not themselves followed by another digit.
            if (text[i] == '.' && i + 3 < n + 1 && i + 3 <= n - 1 + 1) {
                const bool three = (i + 3 < n + 1) && is_digit(text[i + 1]) && (i + 2 < n) && is_digit(text[i + 2]) &&
                                   (i + 3 < n) && is_digit(text[i + 3]);
                const bool no_fourth = three && (i + 4 >= n || !is_digit(text[i + 4]));
                if (three && no_fourth) {
                    i++; // skip '.'
                    continue;
                }
            }
            break;
        }
        std::string frac_part;
        if (i < n && text[i] == ',' && i + 1 < n && is_digit(text[i + 1])) {
            i++;
            while (i < n && is_digit(text[i]))
                frac_part += text[i++];
        }
        // Ordinal: a trailing '.' that is NOT a thousands separator. Require a
        // following space or end so "1. Mai" is ordinal while "Es kostet 5."
        // keeps its full stop as punctuation — decided by the caller's text, so
        // only treat it as ordinal when a letter follows the space.
        bool is_ordinal = false;
        size_t ordinal_dash = 0;
        if (frac_part.empty() && i < n && text[i] == '.') {
            size_t j = i + 1;
            while (j < n && text[j] == ' ')
                j++;
            if (j < n && std::isalpha((unsigned char)text[j])) {
                is_ordinal = true;
                i++;
            } else if (int_part.size() <= 2 && (ordinal_dash = detail::match_ordinal_range(text, i)) > 0) {
                is_ordinal = true; // "vom 3.-5. Mai"
                i++;
            }
        }

        // cardinal() stops below 10^12. Longer runs are ids such as an ISBN, which
        // read better digit by digit anyway.
        if (int_part.size() > 12) {
            detail::append_token(out, detail::digits_each(int_part));
            continue;
        }
        int64_t value = 0;
        for (char c : int_part)
            value = value * 10 + (c - '0');

        std::string words;
        if (is_ordinal) {
            words = ordinal(value);
            ordinal_inflected =
                detail::inflects_ordinal(detail::last_word(out)) || (continues_ordinal() && ordinal_inflected);
            if (ordinal_inflected)
                words += 'n';
        } else if (!frac_part.empty()) {
            words = cardinal(value) + " Komma " + detail::digits_each(frac_part);
        } else if (int_part.size() == 4 && int_part[0] != '0') {
            words = year(value);
        } else {
            words = cardinal(value);
        }

        // #316: detect '%' or currency unit before checking sign so "-€2,50"
        // works alongside "-2,50 €", "-5", and "+15%".
        bool is_percent = false;
        core_currency::sym cs = core_currency::sym::none;
        const size_t gap = detail::space_len(text, i);
        if (!is_ordinal && i + gap < n && text[i + gap] == '%') { // "3,5%" and, by DIN 5008, "3,5 %"
            is_percent = true;
            i += gap + 1;
        } else {
            size_t sym_len = 0;
            cs = core_currency::at_postfix(text, i, sym_len);
            size_t skipped = 0;
            if (cs == core_currency::sym::none && gap > 0 && i + gap < n) {
                skipped = gap;
                cs = core_currency::at_postfix(text, i + gap, sym_len);
                if (cs == core_currency::sym::none && !is_ordinal)
                    sym_len = detail::match_currency_name(text, i + gap, cs);
            }
            if (cs != core_currency::sym::none) {
                i += sym_len + skipped;
            } else {
                cs = core_currency::take_prefix(out);
                // "1,50-2,50 Euro": the unit after the range covers both ends.
                if (cs == core_currency::sym::none && frac_part.size() == 2)
                    cs = detail::range_currency(text, start, i);
            }
        }

        bool negative = false;
        bool positive = false;
        if (!out.empty() && (out.back() == '-' || out.back() == '+')) {
            const bool prev_is_word = out.size() >= 2 && std::isalnum((unsigned char)out[out.size() - 2]);
            if (!prev_is_word) {
                negative = (out.back() == '-');
                positive = (out.back() == '+');
                out.pop_back();
            }
        }
        if (value == 1 && int_part == "1" && frac_part.empty() && !is_ordinal && !is_percent && !designation &&
            cs == core_currency::sym::none && i < n && text[i] == ' ' &&
            !after_noun(out)) { // not "Formel 1 Rennen"
            size_t next = i + 1;
            const std::string one = one_before(text, next);
            if (!one.empty())
                words = one;
            if (next > i + 1)
                i = next;
        }
        const std::string sign_prefix = negative ? "minus " : (positive ? "plus " : "");

        if (is_percent) {
            words = sign_prefix + words + " Prozent";
        } else {
            const std::string unit = currency_word(cs, value == 1 && frac_part.empty());
            if (!unit.empty()) {
                if (frac_part.size() == 2 && cs != core_currency::sym::jpy) {
                    const int cents = detail::parse_uint(frac_part, 0, 2);
                    const char* sub = (cs == core_currency::sym::gbp) ? "Pence" : "Cent";
                    if (value == 0 && cents > 0) {
                        words = sign_prefix + detail::attributive_one(cardinal(cents)) + " " + sub;
                    } else if (cents == 0) {
                        words = sign_prefix + detail::attributive_one(cardinal(value)) + " " + unit;
                    } else {
                        words =
                            sign_prefix + detail::attributive_one(cardinal(value)) + " " + unit + " " + cardinal(cents);
                    }
                } else {
                    words = sign_prefix + detail::attributive_one(std::move(words)) + " " + unit;
                }
            } else {
                words = sign_prefix + words;
            }
        }

        if (!is_ordinal && frac_part.empty() && i + 1 < n && text[i] == '.' && is_digit(text[i + 1])) { // "Version 2.0"
            size_t e = i + 1;
            while (e < n && is_digit(text[e]))
                e++;
            if (e == n || text[e] != '.') { // not "24.12."
                words += " Punkt";
                i++;
            }
        }

        detail::append_token(out, words);
        if (is_ordinal) {
            ordinal_end = out.size();
            if (ordinal_dash > 0) {
                out += " bis";
                i += ordinal_dash;
            }
        }

        // Numeric / currency ranges ("15-20", "15–20", "10-20 €", "€10-€20").
        if (!is_ordinal && !designation) {
            if (const size_t dlen = detail::match_numeric_range(text, start, i); dlen > 0) {
                out += " bis";
                i += dlen;
            }
        }
    }
    return out;
}

} // namespace core_num2words_de
