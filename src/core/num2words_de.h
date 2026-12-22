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

// Check if the preceding word in `out` is a German dative preposition/article
// governing an inflected "-ten" ordinal ("am 3. Oktober" -> "am dritten Oktober").
inline bool preceded_by_dative(const std::string& out) {
    size_t end = out.size();
    while (end > 0 && out[end - 1] == ' ')
        --end;
    size_t start = end;
    while (start > 0 && std::isalpha((unsigned char)out[start - 1]))
        --start;
    if (start == end)
        return false;
    if (start > 0 && (std::isalnum((unsigned char)out[start - 1]) || (unsigned char)out[start - 1] >= 0x80))
        return false;
    std::string w;
    w.reserve(end - start);
    for (size_t k = start; k < end; ++k)
        w += (char)std::tolower((unsigned char)out[k]);
    return w == "am" || w == "zum" || w == "vom" || w == "im" || w == "beim" || w == "dem";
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
    size_t e = out.size();
    while (e > 0 && out[e - 1] == ' ')
        --e;
    size_t b = e;
    while (b > 0 && std::isalpha((unsigned char)out[b - 1]))
        --b;
    std::string w;
    for (size_t k = b; k < e; ++k)
        w += (char)std::tolower((unsigned char)out[k]);
    return w == "um" || w == "ab" || w == "bis" || w == "gegen" || w == "von" || w == "seit" || w == "zwischen";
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

        // 1. ISO date YYYY-MM-DD (checked before ranges so '-' is not read as "bis").
        if (i + 10 <= n && is_digit(text[i]) && is_digit(text[i + 1]) && is_digit(text[i + 2]) &&
            is_digit(text[i + 3]) && text[i + 4] == '-' && is_digit(text[i + 5]) && is_digit(text[i + 6]) &&
            text[i + 7] == '-' && is_digit(text[i + 8]) && is_digit(text[i + 9]) &&
            (i + 10 == n || (!is_digit(text[i + 10]) && text[i + 10] != '-'))) {
            const int yr = detail::parse_uint(text, i, 4);
            const int mo = detail::parse_uint(text, i + 5, 2);
            const int dy = detail::parse_uint(text, i + 8, 2);
            if (yr >= 1000 && yr <= 2999 && mo >= 1 && mo <= 12 && dy >= 1 && dy <= 31) {
                std::string day_w = ordinal(dy);
                if (detail::preceded_by_dative(out))
                    day_w += 'n';
                detail::append_token(out, day_w + " " + detail::kMonths[mo] + " " + year(yr));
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
                    (mp + 5 == n || (!is_digit(text[mp + 5]) && text[mp + 5] != '.'))) {
                    const int dy = detail::parse_uint(text, i, dlen);
                    const int mo = detail::parse_uint(text, mstart, mlen);
                    const int yr = detail::parse_uint(text, mp + 1, 4);
                    if (dy >= 1 && dy <= 31 && mo >= 1 && mo <= 12 && yr >= 1000 && yr <= 2999) {
                        std::string day_w = ordinal(dy);
                        if (detail::preceded_by_dative(out))
                            day_w += 'n';
                        detail::append_token(out, day_w + " " + detail::kMonths[mo] + " " + year(yr));
                        i = mp + 5;
                        continue;
                    }
                }
            }
        }

        // 3. Clock time H(H):MM (e.g. "14:30", "08:05 Uhr", "15:00-17:30 Uhr").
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

        // 4. Common fractions N/D (e.g. "1/2" -> "ein halb", "3/4" -> "drei Viertel").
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
                                                     text[dp] != '.' && text[dp] != ',' && text[dp] != ':');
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
        if (frac_part.empty() && i < n && text[i] == '.') {
            size_t j = i + 1;
            while (j < n && text[j] == ' ')
                j++;
            if (j < n && std::isalpha((unsigned char)text[j])) {
                is_ordinal = true;
                i++;
            }
        }

        if (int_part.size() > 15) {
            detail::append_token(out, detail::digits_each(int_part));
            continue;
        }
        int64_t value = 0;
        for (char c : int_part)
            value = value * 10 + (c - '0');

        std::string words;
        if (is_ordinal) {
            words = ordinal(value);
            if (detail::preceded_by_dative(out))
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
        if (i < n && text[i] == '%') {
            is_percent = true;
            i++;
        } else {
            size_t sym_len = 0;
            cs = core_currency::at_postfix(text, i, sym_len);
            if (cs == core_currency::sym::none && i + 1 < n && text[i] == ' ')
                cs = core_currency::at_postfix(text, i + 1, sym_len);
            if (cs != core_currency::sym::none) {
                i += sym_len + (text[i] == ' ' ? 1 : 0);
            } else {
                cs = core_currency::take_prefix(out);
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

        detail::append_token(out, words);

        // Numeric / currency ranges ("15-20", "15–20", "10-20 €", "€10-€20").
        if (!is_ordinal) {
            if (const size_t dlen = detail::match_numeric_range(text, start, i); dlen > 0) {
                out += " bis";
                i += dlen;
            }
        }
    }
    return out;
}

} // namespace core_num2words_de
