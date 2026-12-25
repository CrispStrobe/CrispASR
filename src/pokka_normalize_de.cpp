// pokka_normalize_de.cpp -- German text normalizer: line-by-line port of
// bgub/pokka rust/pokka-core/src/normalizer/de.rs (normalizer 5.0.2).

#include "pokka_normalize_internal.h"

#include <map>
#include <memory>

namespace pokka_fe {
namespace norm {

using namespace util;
using pokka_re::Match;
using pokka_re::Regex;

namespace {

const char32_t* const DE_ONES[] = {U"null",     U"eins",     U"zwei",     U"drei",     U"vier",
                                   U"fünf",     U"sechs",    U"sieben",   U"acht",     U"neun",
                                   U"zehn",     U"elf",      U"zwölf",    U"dreizehn", U"vierzehn",
                                   U"fünfzehn", U"sechzehn", U"siebzehn", U"achtzehn", U"neunzehn"};
const char32_t* const DE_TENS[] = {U"",        U"zehn",    U"zwanzig", U"dreißig", U"vierzig",
                                   U"fünfzig", U"sechzig", U"siebzig", U"achtzig", U"neunzig"};
const char32_t* const DE_MONTHS[] = {U"",     U"Januar", U"Februar",   U"März",    U"April",    U"Mai",     U"Juni",
                                     U"Juli", U"August", U"September", U"Oktober", U"November", U"Dezember"};
const char* const DE_LETTERS[26] = {"A",    "Be", "Ce", "De",  "E",  "Ef", "Ge",      "Ha",  "I",
                                    "Jott", "Ka", "El", "Em",  "En", "O",  "Pe",      "Ku",  "Er",
                                    "Es",   "Te", "U",  "Vau", "We", "Ix", "Ypsilon", "Zett"};

const std::vector<u32>& de_oblique_date_preps() {
    static const std::vector<u32> v = {U"am",   U"zum", U"vom", U"im",   U"dem", U"den",
                                       U"seit", U"ab",  U"bis", U"nach", U"vor"};
    return v;
}

u32 de_sub_thousand(const i128& n, bool final_eins) {
    if (n < 20) {
        if (n == 1 && !final_eins) {
            return U"ein";
        }
        return DE_ONES[n.idx()];
    }
    if (n < 100) {
        i128 q = n / 10, r = n % 10;
        if (r == 0) {
            return DE_TENS[q.idx()];
        }
        u32 one = r == 1 ? u32(U"ein") : u32(DE_ONES[r.idx()]);
        return one + U"und" + DE_TENS[q.idx()];
    }
    i128 q = n / 100, r = n % 100;
    u32 h = q == 1 ? u32(U"einhundert") : u32(DE_ONES[q.idx()]) + U"hundert";
    if (r == 0) {
        return h;
    }
    return h + de_sub_thousand(r, final_eins);
}

u32 de_digits_to_words(const u32& s) {
    std::vector<u32> parts;
    for (auto c : s) {
        if (pokka_uc::is_ascii_digit(c)) {
            parts.push_back(DE_ONES[c - '0']);
        }
    }
    return join(parts, U" ");
}

u32 de_ordinal_stem(uint32_t n) {
    switch (n) {
    case 1:
        return U"erst";
    case 3:
        return U"dritt";
    case 7:
        return U"siebt";
    case 8:
        return U"acht";
    default:
        break;
    }
    if (n >= 2 && n <= 19) {
        return de_int_to_words(i128((long long)n)) + U"t";
    }
    return de_int_to_words(i128((long long)n)) + U"st";
}

u32 de_ordinal_for_prefix(uint32_t n, const u32& prefix) {
    u32 stem = de_ordinal_stem(n);
    if (preceded_by_any_word(prefix, de_oblique_date_preps())) {
        return stem + U"en";
    }
    return stem + U"er";
}

u32 de_year_to_words(const i128& y) {
    if (y >= 1100 && y <= 1999) {
        i128 hi = y / 100, lo = y % 100;
        if (lo == 0) {
            return de_sub_thousand(hi, false) + U"hundert";
        }
        return de_sub_thousand(hi, false) + U"hundert" + de_sub_thousand(lo, true);
    }
    return de_int_to_words(y);
}

size_t count_char(const u32& s, uint32_t ch) {
    size_t n = 0;
    for (auto c : s) {
        n += c == ch ? 1 : 0;
    }
    return n;
}

struct SplitNum {
    bool neg;
    u32 ip;
    std::optional<u32> fp;
};

SplitNum de_split_num(const u32& raw) {
    bool neg = starts_with(raw, U"-");
    u32 body = trim_start_matches(raw, U"+-");
    u32 ip, fp;
    if (split_once(body, ',', ip, fp)) {
        return {neg, strip_dot_space_seps(ip), fp};
    }
    if (split_once(body, '.', ip, fp)) {
        bool all_dig = true;
        for (auto c : fp) {
            all_dig = all_dig && pokka_uc::is_ascii_digit(c);
        }
        bool is_thousands = fp.size() == 3 && all_dig && !ip.empty() && ip.size() <= 3 && ip != U"0";
        if (is_thousands || count_char(body, '.') >= 2) {
            return {neg, strip_dot_space_seps(body), std::nullopt};
        }
        return {neg, strip_dot_space_seps(ip), fp};
    }
    return {neg, strip_dot_space_seps(body), std::nullopt};
}

u32 de_currency_to_words(const u32& num_s, const u32& unit, const u32& sub) {
    SplitNum sn = de_split_num(num_s);
    u32 pref = sn.neg ? U"minus " : U"";
    i128 n_int = parse_i128_or(sn.ip);
    u32 int_w = n_int == 1 ? u32(U"ein") : de_int_to_words(n_int);
    if (sn.fp) {
        const u32& fp = *sn.fp;
        if (fp.size() == 2) {
            i128 cents = parse_i128_or(fp);
            if (cents == 0) {
                return pref + int_w + U" " + unit;
            }
            if (n_int == 0) {
                u32 cw = cents == 1 ? u32(U"ein") : de_int_to_words(cents);
                return pref + cw + U" " + sub;
            }
            return pref + int_w + U" " + unit + U" " + de_int_to_words(cents);
        }
        return pref + de_decimal_to_words(num_s) + U" " + unit;
    }
    return pref + int_w + U" " + unit;
}

u32 de_format_date(uint32_t day, uint32_t month, const long long* year, const u32& prefix) {
    u32 d_ord = de_ordinal_for_prefix(day, prefix);
    u32 m_w = month < 13 ? u32(DE_MONTHS[month]) : u32();
    if (year) {
        return d_ord + U" " + m_w + U" " + de_year_to_words(i128(*year));
    }
    return d_ord + U" " + m_w;
}

const char* const DE_DIGITS[10] = {"null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"};

const HardTextLang& de_hard_cfg() {
    static const HardTextLang cfg = {
        "Punkt",
        "Punkt",
        "Slash",
        "at",
        "Bindestrich",
        "Unterstrich",
        "Doppelpunkt",
        "plus",
        "Nummer",
        DE_DIGITS,
        de_oblique_date_preps(),
        {U"rufen", U"unter", U"die", U"telefon", U"tel", U"nummer", U"wählen"},
        de_int_to_words,
        de_format_date,
        DE_LETTERS,
    };
    return cfg;
}

struct DeTables {
    std::map<u32, std::pair<u32, u32>> units_sp;
    Regex re_nummer{R"(\bNr\.\s*([A-Z0-9]+(?:-[A-Z0-9]+)*)\b)"};
    Regex re_day_month{
        R"(\b([1-9]|[12]\d|3[01])\.\s*(Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember)\b)"};
    Regex re_uhr_range{R"(\b([01]?\d|2[0-3])\s*[-–—]\s*([01]?\d|2[0-3])\s*Uhr\b)"};
    Regex re_colon_range{R"(\b([01]?\d|2[0-3]):([0-5]\d)\s*[-–—]\s*([01]?\d|2[0-3]):([0-5]\d)(?:\s*Uhr)?\b)"};
    Regex re_colon_uhr{R"(\b([01]?\d|2[0-3]):([0-5]\d)(?:\s*Uhr)?\b)"};
    Regex re_dur_std_min{R"(\b(\d{1,2})\s*Std\.\s*([0-5]?\d)\s*Min\.)"};
    Regex re_million_euro;
    Regex re_euro;
    Regex re_dollar;
    Regex re_pound;
    Regex re_chf;
    Regex re_percent;
    Regex re_num_unit;
    Regex re_unit_standalone{R"((?i)\b(km/h|m/s)\b)"};
    Regex re_gate_code{
        R"(\b((?i:Gate|Gleis|Raum|Zimmer|Tisch|Flug|Terminal|Ebene|Block|Platz|Wohnung))\s+(?:([A-Z])(\d{1,4})|(\d{1,4})([A-Z]))\b)"};
    Regex re_24_7{R"(\b24/7\b)"};
    std::vector<std::pair<std::unique_ptr<Regex>, u32>> re_abbrevs;
    Regex re_num;

    static std::string ip() { return R"((?:\d{1,3}(?:[.\s\u{00a0}]\d{3})+|\d+))"; }

    DeTables()
        : re_million_euro("(-?" + ip() + R"((?:,\d+)?)\s*(?:(Mio\.|Mrd\.|Tsd\.)\s*(€|US\$|\$|£|CHF)|(M€|Md€|k€)))"),
          re_euro("(-?" + ip() + R"((?:,\d+)?)\s*€|(-?)€\s*()" + ip() + R"((?:,\d+)?))"),
          re_dollar(R"((-?)(?:US)?\$\s*()" + ip() + R"((?:[,.]\d+)?)|(-?)" + ip() + R"((?:[,.]\d+)?)\s*(?:US)?\$)"),
          re_pound(R"((-?)£\s*()" + ip() + R"((?:[,.]\d+)?)|(-?)" + ip() + R"((?:[,.]\d+)?)\s*£)"),
          re_chf("(-?" + ip() + R"((?:[,.]\d+)?)\s*CHF\b)"), re_percent("(-?" + ip() + R"((?:[,.]\d+)?)\s*%)"),
          re_num_unit(
              "(-?" + ip() +
              R"((?:[,.]\d+)?)(?:\s*(km/h|m/s²|m/s|°C|℃|°F|°|m²|m³|kWh|kHz|MHz|GHz|Hz|KB|MB|GB|TB|kW|MW|dB|km|cm|mm|kg|mg|ml|ms|Std\.|Min\.|Sek\.)|\s+(m)))"),
          re_num("(-?" + ip() + R"()(?:,(\d+))?)") {
        // a table built once, after the regexes above
        // cppcheck-suppress useInitializationList
        units_sp = {
            {U"°C", {U"Grad Celsius", U"Grad Celsius"}},
            {U"℃", {U"Grad Celsius", U"Grad Celsius"}},
            {U"°F", {U"Grad Fahrenheit", U"Grad Fahrenheit"}},
            {U"°", {U"Grad", U"Grad"}},
            {U"km/h", {U"Kilometer pro Stunde", U"Kilometer pro Stunde"}},
            {U"m/s²", {U"Meter pro Quadratsekunde", U"Meter pro Quadratsekunde"}},
            {U"m/s", {U"Meter pro Sekunde", U"Meter pro Sekunde"}},
            {U"m²", {U"Quadratmeter", U"Quadratmeter"}},
            {U"m³", {U"Kubikmeter", U"Kubikmeter"}},
            {U"kWh", {U"Kilowattstunde", U"Kilowattstunden"}},
            {U"km", {U"Kilometer", U"Kilometer"}},
            {U"cm", {U"Zentimeter", U"Zentimeter"}},
            {U"mm", {U"Millimeter", U"Millimeter"}},
            {U"kg", {U"Kilogramm", U"Kilogramm"}},
            {U"mg", {U"Milligramm", U"Milligramm"}},
            {U"ml", {U"Milliliter", U"Milliliter"}},
            {U"ms", {U"Millisekunde", U"Millisekunden"}},
            {U"Hz", {U"Hertz", U"Hertz"}},
            {U"kHz", {U"Kilohertz", U"Kilohertz"}},
            {U"MHz", {U"Megahertz", U"Megahertz"}},
            {U"GHz", {U"Gigahertz", U"Gigahertz"}},
            {U"KB", {U"Kilobyte", U"Kilobyte"}},
            {U"MB", {U"Megabyte", U"Megabyte"}},
            {U"GB", {U"Gigabyte", U"Gigabyte"}},
            {U"TB", {U"Terabyte", U"Terabyte"}},
            {U"kW", {U"Kilowatt", U"Kilowatt"}},
            {U"MW", {U"Megawatt", U"Megawatt"}},
            {U"dB", {U"Dezibel", U"Dezibel"}},
            {U"Std.", {U"Stunde", U"Stunden"}},
            {U"Min.", {U"Minute", U"Minuten"}},
            {U"Sek.", {U"Sekunde", U"Sekunden"}},
            {U"m", {U"Meter", U"Meter"}},
        };
        const std::pair<const char*, const char32_t*> abbrevs[] = {
            {R"(\bUS\$)", U"US-Dollar"},         {R"(\bDr\.)", U"Doktor"},         {R"(\bProf\.)", U"Professor"},
            {R"(\bz\.\s*B\.)", U"zum Beispiel"}, {R"(\bca\.)", U"circa"},          {R"(\busw\.)", U"und so weiter"},
            {R"(\bbzw\.)", U"beziehungsweise"},  {R"(\bd\.\s*h\.)", U"das heißt"},
        };
        for (const auto& a : abbrevs) {
            re_abbrevs.emplace_back(std::make_unique<Regex>(a.first), u32(a.second));
        }
    }
};

const DeTables& de_tables() {
    static const DeTables t;
    return t;
}

u32 de_speak_time(const i128& hh, const i128& mm) {
    u32 hw = hh == 1 ? u32(U"ein") : de_int_to_words(hh);
    if (mm == 0) {
        return hw + U" Uhr";
    }
    return hw + U" Uhr " + de_int_to_words(mm);
}

} // namespace

u32 de_int_to_words(const i128& n) {
    if (n == i128::min_value()) {
        return U(n.to_string());
    }
    if (n < 0) {
        return U"minus " + de_int_to_words(-n);
    }
    if (n < 1000) {
        return de_sub_thousand(n, true);
    }
    if (n < 1000000) {
        i128 q = n / 1000, r = n % 1000;
        u32 head = q == 1 ? u32(U"eintausend") : de_sub_thousand(q, false) + U"tausend";
        return r == 0 ? head : head + de_sub_thousand(r, true);
    }
    if (n < 1000000000) {
        i128 q = n / 1000000, r = n % 1000000;
        u32 head = q == 1 ? u32(U"eine Million") : de_int_to_words(q) + U" Millionen";
        return r == 0 ? head : head + U" " + de_int_to_words(r);
    }
    if (n < i128(1000000000000LL)) {
        i128 q = n / 1000000000, r = n % 1000000000;
        u32 head = q == 1 ? u32(U"eine Milliarde") : de_int_to_words(q) + U" Milliarden";
        return r == 0 ? head : head + U" " + de_int_to_words(r);
    }
    return de_digits_to_words(U(n.to_string()));
}

u32 de_decimal_to_words(const u32& num_s) {
    SplitNum sn = de_split_num(num_s);
    u32 head = sn.ip.empty() ? u32(U"null") : de_int_to_words(parse_i128_or(sn.ip));
    u32 val = sn.fp ? head + U" Komma " + de_digits_to_words(*sn.fp) : head;
    return sn.neg ? U"minus " + val : val;
}

u32 normalize_de(const u32& text) {
    const DeTables& t = de_tables();
    const HardTextLang& cfg = de_hard_cfg();

    u32 s = normalize_unicode_minus(text);
    s = normalize_web_files_versions(s, cfg);
    s = normalize_numeric_dates(s, cfg, false);

    // `Nr. 7`, `Nr. 773102`, `Nr. 3B` before long-ID pass
    {
        const u32 in = s;
        s = t.re_nummer.replace_all(in, [&](const Match& c) {
            u32 body = c.str(in, 1);
            bool all_dig = true;
            for (auto ch : body) {
                all_dig = all_dig && pokka_uc::is_ascii_digit(ch);
            }
            if (all_dig) {
                if (body.size() >= 5 || (body.size() >= 2 && body[0] == '0')) {
                    return U"Nummer " + de_digits_to_words(body);
                }
                return U"Nummer " + de_int_to_words(parse_i128_or(body));
            }
            std::vector<u32> segs;
            size_t i = 0;
            while (true) {
                size_t j = body.find(U'-', i);
                segs.push_back(cfg.speak_code_segment(body.substr(i, j == u32::npos ? u32::npos : j - i)));
                if (j == u32::npos) {
                    break;
                }
                i = j + 1;
            }
            return U"Nummer " + join(segs, U", ");
        });
    }

    // `<day>. <Month>` (e.g. `für den 22. Februar` -> `für den zweiundzwanzigsten Februar`)
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_day_month, in,
            [](const u32& src, size_t st, size_t) {
                return !some_and(prev_char(src, st),
                                 [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == '.'; });
            },
            [&](const Match& c) {
                uint32_t d = parse_u32_or(c.str(in, 1), 1);
                return de_ordinal_for_prefix(d, in.substr(0, c.start())) + U" " + c.str(in, 2);
            });
    }

    s = normalize_codes_and_phones(s, cfg);
    s = normalize_zero_padded_hyphen_codes(s, cfg);

    // Durations & times
    {
        const u32 in = s;
        s = t.re_dur_std_min.replace_all(in, [&](const Match& c) {
            i128 h = parse_i128_or(c.str(in, 1)), m = parse_i128_or(c.str(in, 2));
            u32 hw = h == 1 ? u32(U"eine Stunde") : de_int_to_words(h) + U" Stunden";
            u32 mw = m == 1 ? u32(U"eine Minute") : de_int_to_words(m) + U" Minuten";
            return hw + U" " + mw;
        });
    }
    {
        const u32 in = s;
        s = t.re_uhr_range.replace_all(in, [&](const Match& c) {
            return de_int_to_words(parse_i128_or(c.str(in, 1))) + U" bis " +
                   de_int_to_words(parse_i128_or(c.str(in, 2))) + U" Uhr";
        });
    }
    {
        const u32 in = s;
        s = t.re_colon_range.replace_all(in, [&](const Match& c) {
            return de_speak_time(parse_i128_or(c.str(in, 1)), parse_i128_or(c.str(in, 2))) + U" bis " +
                   de_speak_time(parse_i128_or(c.str(in, 3)), parse_i128_or(c.str(in, 4)));
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_colon_uhr, in,
            [](const u32& src, size_t st, size_t en) {
                auto bad = [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == ':'; };
                return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
            },
            [&](const Match& c) { return de_speak_time(parse_i128_or(c.str(in, 1)), parse_i128_or(c.str(in, 2))); });
    }

    // Numeric ranges & fractions/math
    s = normalize_numeric_ranges(s, U"bis", false, de_decimal_to_words);
    static const MathFracWords DE_MATH = {"einhalb",
                                          "einhalb",
                                          "ein Viertel",
                                          "drei Viertel",
                                          "ein Drittel",
                                          "zwei Drittel",
                                          "plus",
                                          "minus",
                                          "mal",
                                          "mal",
                                          "gleich",
                                          "plus minus",
                                          "größer oder gleich",
                                          "kleiner oder gleich"};
    s = normalize_fractions_and_math(s, DE_MATH, true);

    // Currencies (`3,5 Mio. €`, `3,5 Mrd. €`, `85 Tsd. €`, `4,2 Mio. US$`, `1,5 M€`)
    auto prev_ok = [](const u32& src, size_t st, size_t) {
        return !some_and(prev_char(src, st), is_latin_alnum_or_slash);
    };
    {
        const u32 in = s;
        s = replace_bounded(t.re_million_euro, in, prev_ok, [&](const Match& c) {
            u32 num_w = de_decimal_to_words(c.str(in, 1));
            if (c.has(4)) {
                u32 k = c.str(in, 4);
                const char32_t* suf = k == U"M€"    ? U"Millionen Euro"
                                      : k == U"Md€" ? U"Milliarden Euro"
                                                    : U"tausend Euro";
                return num_w + U" " + suf;
            }
            u32 k2 = c.str(in, 2), k3 = c.str(in, 3);
            const char32_t* sc = k2 == U"Mio." ? U"Millionen" : k2 == U"Mrd." ? U"Milliarden" : U"tausend";
            const char32_t* cur = k3 == U"€"     ? U"Euro"
                                  : k3 == U"US$" ? U"US-Dollar"
                                  : k3 == U"$"   ? U"Dollar"
                                  : k3 == U"£"   ? U"Pfund"
                                                 : U"Franken";
            return num_w + U" " + sc + U" " + cur;
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_euro, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(1) ? c.str(in, 1) : c.str(in, 2) + c.str(in, 3);
            return de_currency_to_words(num, U"Euro", U"Cent");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_dollar, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(2) ? c.str(in, 1) + c.str(in, 2) : c.str(in, 3);
            return de_currency_to_words(num, U"Dollar", U"Cent");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_pound, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(2) ? c.str(in, 1) + c.str(in, 2) : c.str(in, 3);
            return de_currency_to_words(num, U"Pfund", U"Pence");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_chf, in, prev_ok,
                            [&](const Match& c) { return de_currency_to_words(c.str(in, 1), U"Franken", U"Rappen"); });
    }

    // Percentages & units
    {
        const u32 in = s;
        s = replace_bounded(t.re_percent, in, prev_ok,
                            [&](const Match& c) { return de_decimal_to_words(c.str(in, 1)) + U" Prozent"; });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_num_unit, in,
            [](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), is_latin_alnum_or_slash) &&
                       !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_alphanumeric(c); });
            },
            [&](const Match& c) {
                u32 num_s = c.str(in, 1);
                u32 unit = c.has(2) ? c.str(in, 2) : c.str(in, 3);
                const auto& sp = t.units_sp.at(unit);
                SplitNum sn = de_split_num(num_s);
                bool is_one = !sn.fp && sn.ip == U"1";
                u32 num_w;
                if (is_one) {
                    bool fem = unit == U"Std." || unit == U"Min." || unit == U"Sek." || unit == U"ms" || unit == U"kWh";
                    num_w = fem ? U"eine" : U"ein";
                } else {
                    num_w = de_decimal_to_words(num_s);
                }
                return num_w + U" " + (is_one ? sp.first : sp.second);
            });
    }
    {
        const u32 in = s;
        s = t.re_unit_standalone.replace_all(in, [&](const Match& c) {
            return eq_ignore_ascii_case(c.str(in, 1), U"km/h") ? u32(U"Kilometer pro Stunde")
                                                               : u32(U"Meter pro Sekunde");
        });
    }

    // Gate/seat codes, model codes, 24/7, abbreviations
    {
        const u32 in = s;
        s = t.re_gate_code.replace_all(in, [&](const Match& c) {
            if (c.has(2) && c.has(3)) {
                return c.str(in, 1) + U" " + cfg.letter_name(c.str(in, 2)[0]) + U" " +
                       de_int_to_words(parse_i128_or(c.str(in, 3)));
            }
            return c.str(in, 1) + U" " + de_int_to_words(parse_i128_or(c.str(in, 4))) + U" " +
                   cfg.letter_name(c.str(in, 5)[0]);
        });
    }
    s = normalize_short_model_codes(s, cfg);
    s = t.re_24_7.replace_all(u32(s), U"vierundzwanzig sieben");
    for (const auto& ab : t.re_abbrevs) {
        s = ab.first->replace_all(u32(s), ab.second);
    }

    // Remaining numbers (years 1100..=1999 when bare 4-digit, else cardinal/decimal)
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_num, in,
            [](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), is_latin_alnum_or_slash) &&
                       !some_and(next_char(src, en), is_latin_alnum_or_slash);
            },
            [&](const Match& c) {
                if (c.has(2)) {
                    return de_decimal_to_words(c.str(in, 1) + U"," + c.str(in, 2));
                }
                return de_decimal_to_words(c.str(in, 1));
            });
    }

    return collapse_ws(s);
}

} // namespace norm
} // namespace pokka_fe
