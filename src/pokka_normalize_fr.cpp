// pokka_normalize_fr.cpp -- French text normalizer: line-by-line port of
// bgub/pokka rust/pokka-core/src/normalizer/fr.rs (normalizer 5.0.2).

#include "pokka_normalize_internal.h"

#include <cmath>
#include <map>
#include <set>

namespace pokka_fe {
namespace norm {

using namespace util;
using pokka_re::Match;
using pokka_re::Regex;

namespace {

const char32_t* const FR_UNITS[] = {U"zéro",     U"un",     U"deux",  U"trois",    U"quatre",   U"cinq",    U"six",
                                    U"sept",     U"huit",   U"neuf",  U"dix",      U"onze",     U"douze",   U"treize",
                                    U"quatorze", U"quinze", U"seize", U"dix-sept", U"dix-huit", U"dix-neuf"};
const char32_t* const FR_TENS[] = {U"", U"dix", U"vingt", U"trente", U"quarante", U"cinquante", U"soixante"};
const char32_t* const FR_MONTHS[] = {U"",        U"janvier", U"février",   U"mars",    U"avril",    U"mai",     U"juin",
                                     U"juillet", U"août",    U"septembre", U"octobre", U"novembre", U"décembre"};

u32 fr_digits_to_words(const u32& s) {
    std::vector<u32> parts;
    for (auto c : s) {
        if (pokka_uc::is_ascii_digit(c)) {
            parts.push_back(FR_UNITS[c - '0']);
        }
    }
    return join(parts, U" ");
}

u32 fr_format_date(uint32_t day, uint32_t month, const long long* year, const u32&) {
    u32 d_w = day == 1 ? u32(U"premier") : fr_int_to_words(i128((long long)day));
    u32 m_w = month < 13 ? u32(FR_MONTHS[month]) : u32();
    if (year) {
        return d_w + U" " + m_w + U" " + fr_int_to_words(i128(*year));
    }
    return d_w + U" " + m_w;
}

const char* const FR_DIGITS[10] = {"zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf"};

const HardTextLang& fr_hard_cfg() {
    static const HardTextLang cfg = {
        "point",
        "point",
        "slash",
        "arobase",
        "tiret",
        "tiret bas",
        "deux points",
        "plus",
        "numéro",
        FR_DIGITS,
        {U"le", U"du", U"au", U"d'ici", U"avant", U"après", U"depuis", U"jusqu'au"},
        {U"appelez", U"appeler", U"téléphonez", U"le", U"au", U"numéro", U"tél"},
        fr_int_to_words,
        fr_format_date,
        nullptr,
    };
    return cfg;
}

// Rust `trim_start_matches(['+', '-'])`
u32 trim_sign(const u32& s) {
    return trim_start_matches(s, U"+-");
}

// sep = ',' if present, else '.', else none
uint32_t fr_sep(const u32& s) {
    if (contains(s, U',')) {
        return ',';
    }
    if (contains(s, U'.')) {
        return '.';
    }
    return 0;
}

u32 fr_currency_to_words(const u32& num_s, const u32& sing, const u32& plur, const u32& sub_s, const u32& sub_p) {
    bool neg = starts_with(num_s, U"-");
    u32 prefix = neg ? U"moins " : U"";
    u32 s = strip_space_seps(trim_sign(num_s));
    uint32_t sep = fr_sep(s);
    if (sep) {
        u32 ip, fp;
        split_once(s, sep, ip, fp);
        i128 n_int = ip.empty() ? i128(0) : parse_i128_or(ip);
        if (fp.size() == 2) {
            i128 cents = parse_i128_or(fp);
            const u32& unit = n_int == 1 ? sing : plur;
            if (cents == 0) {
                return prefix + fr_int_to_words(n_int) + U" " + unit;
            }
            if (n_int == 0) {
                const u32& c_unit = cents == 1 ? sub_s : sub_p;
                return prefix + fr_int_to_words(cents) + U" " + c_unit;
            }
            return prefix + fr_int_to_words(n_int) + U" " + unit + U" " + fr_int_to_words(cents);
        }
        return prefix + fr_decimal_to_words(s) + U" " + plur;
    }
    i128 n_int = parse_i128_or(s);
    const u32& unit = n_int == 1 ? sing : plur;
    return prefix + fr_int_to_words(n_int) + U" " + unit;
}

struct FrTables {
    std::set<u32> initialisms;
    std::map<u32, std::pair<u32, u32>> units_sp;
    Regex re_h_range{
        R"((?i)\b([01]?\d|2[0-3])\s*h(?:\s*([0-5]\d))?\s*[-–—]\s*([01]?\d|2[0-3])\s*h(?:\s*([0-5]\d))?\b)"};
    Regex re_colon_range{R"(\b([01]?\d|2[0-3]):([0-5]\d)\s*[-–—]\s*([01]?\d|2[0-3]):([0-5]\d)\b)"};
    Regex re_colon_time{R"(\b([01]?\d|2[0-3]):([0-5]\d)\b)"};
    Regex re_time{R"((?i)([01]?\d|2[0-3])\s*h(?:\s*([0-5]\d))?)"};
    Regex re_numero{R"((?i)\bn°\s*([A-Z0-9]+(?:-[A-Z0-9]+)*)\b)"};
    Regex re_million_euro;
    Regex re_euro;
    Regex re_dollar;
    Regex re_pound;
    Regex re_chf;
    Regex re_percent;
    Regex re_ordinal{R"((?i)\b(\d+)(er|re|ère|ere|e|ème|eme)\b)"};
    Regex re_num_unit;
    Regex re_unit{R"((?i)\b(km/h|m/s)\b)"};
    Regex re_gate_code{
        R"(\b((?i:porte|voie|quai|salle|vol|ligne|terminal|bâtiment|chambre|bureau|place|appartement|siège))\s+(?:([A-Z])(\d{1,4})|(\d{1,4})([A-Z]))\b)"};
    Regex re_24_7{R"(\b24/7\b)"};
    std::vector<std::pair<std::unique_ptr<Regex>, u32>> re_abbrevs;
    Regex re_init{R"(\b([A-Z]{2,5})\b)"};
    Regex re_num;

    static std::string ip() { return R"((?:\d{1,3}(?:[ \u{00a0}\u{202f}]\d{3})+|\d+))"; }

    FrTables()
        : re_million_euro("(-?" + ip() + R"((?:[,.]\d+)?)\s*(M€|Md€|k€|M\$|US\$))"),
          re_euro("(-?" + ip() + R"((?:[,.]\d+)?)\s*€|(-?)€\s*()" + ip() + R"((?:[,.]\d+)?))"),
          re_dollar(R"((-?)(?:US)?\$\s*()" + ip() + R"((?:[,.]\d+)?)|(-?)" + ip() + R"((?:[,.]\d+)?)\s*(?:US)?\$)"),
          re_pound(R"((-?)£\s*()" + ip() + R"((?:[,.]\d+)?)|(-?)" + ip() + R"((?:[,.]\d+)?)\s*£)"),
          re_chf("(-?" + ip() + R"((?:[,.]\d+)?)\s*CHF\b)"), re_percent("(-?" + ip() + R"()(?:[,.](\d+))?\s*%)"),
          re_num_unit(
              "(-?" + ip() +
              R"((?:[,.]\d+)?)(?:\s*(km/h|m/s²|m/s|°C|℃|°F|°|m²|m³|kWh|kHz|MHz|GHz|Hz|KB|MB|GB|TB|Go|Mo|Ko|kW|MW|dB|km|cm|mm|kg|mg|ml|ms)|\s+(m)))"),
          re_num("(-?" + ip() + R"()(?:[,.](\d+))?)") {
        // a table built once, after the regexes above
        // cppcheck-suppress useInitializationList
        initialisms = {U"SNCF", U"TGV", U"RATP", U"ONU", U"UE",  U"PDG", U"TVA", U"PIB", U"SMIC", U"RSA",
                       U"CAF",  U"EDF", U"GDF",  U"AFP", U"TF1", U"BFM", U"FBI", U"CIA", U"API",  U"GPU",
                       U"CPU",  U"URL", U"PDF",  U"USB", U"GPS", U"ADN", U"IRM", U"VIP", U"USA",  U"UK",
                       U"AI",   U"IA",  U"LLM",  U"TTS", U"TV",  U"CD",  U"DVD", U"SMS"};
        // a table built once, after the regexes above
        // cppcheck-suppress useInitializationList
        units_sp = {
            {U"°C", {U"degré Celsius", U"degrés Celsius"}},
            {U"℃", {U"degré Celsius", U"degrés Celsius"}},
            {U"°F", {U"degré Fahrenheit", U"degrés Fahrenheit"}},
            {U"°", {U"degré", U"degrés"}},
            {U"km/h", {U"kilomètre par heure", U"kilomètres par heure"}},
            {U"m/s²", {U"mètre par seconde au carré", U"mètres par seconde au carré"}},
            {U"m/s", {U"mètre par seconde", U"mètres par seconde"}},
            {U"m²", {U"mètre carré", U"mètres carrés"}},
            {U"m³", {U"mètre cube", U"mètres cubes"}},
            {U"kWh", {U"kilowattheure", U"kilowattheures"}},
            {U"km", {U"kilomètre", U"kilomètres"}},
            {U"cm", {U"centimètre", U"centimètres"}},
            {U"mm", {U"millimètre", U"millimètres"}},
            {U"kg", {U"kilogramme", U"kilogrammes"}},
            {U"mg", {U"milligramme", U"milligrammes"}},
            {U"ml", {U"millilitre", U"millilitres"}},
            {U"ms", {U"milliseconde", U"millisecondes"}},
            {U"Hz", {U"hertz", U"hertz"}},
            {U"kHz", {U"kilohertz", U"kilohertz"}},
            {U"MHz", {U"mégahertz", U"mégahertz"}},
            {U"GHz", {U"gigahertz", U"gigahertz"}},
            {U"KB", {U"kilooctet", U"kilooctets"}},
            {U"MB", {U"mégaoctet", U"mégaoctets"}},
            {U"GB", {U"gigaoctet", U"gigaoctets"}},
            {U"TB", {U"téraoctet", U"téraoctets"}},
            {U"Go", {U"gigaoctet", U"gigaoctets"}},
            {U"Mo", {U"mégaoctet", U"mégaoctets"}},
            {U"Ko", {U"kilooctet", U"kilooctets"}},
            {U"kW", {U"kilowatt", U"kilowatts"}},
            {U"MW", {U"mégawatt", U"mégawatts"}},
            {U"dB", {U"décibel", U"décibels"}},
            {U"m", {U"mètre", U"mètres"}},
        };
        const std::pair<const char*, const char32_t*> abbrevs[] = {
            {R"(\bM\.)", U"Monsieur"}, {R"(\bMme\.?)", U"Madame"},     {R"(\bMlle\.?)", U"Mademoiselle"},
            {R"(\bDr\.)", U"Docteur"}, {R"(\bProf\.)", U"Professeur"}, {R"(\bSt\.)", U"Saint"},
            {R"(\bSte\.)", U"Sainte"},
        };
        for (const auto& a : abbrevs) {
            re_abbrevs.emplace_back(std::make_unique<Regex>(a.first), u32(a.second));
        }
    }
};

const FrTables& fr_tables() {
    static const FrTables t;
    return t;
}

u32 fr_speak_hm(const i128& hh, const std::optional<i128>& mm) {
    u32 head;
    if (hh == 0) {
        head = U"zéro heure";
    } else if (hh == 1) {
        head = U"une heure";
    } else {
        head = fr_int_to_words(hh) + U" heures";
    }
    if (!mm || *mm == 0) {
        return head;
    }
    return head + U" " + fr_int_to_words(*mm);
}

} // namespace

u32 fr_int_to_words(const i128& n) {
    if (n == i128::min_value()) {
        return U(n.to_string());
    }
    if (n < 0) {
        return U"moins " + fr_int_to_words(-n);
    }
    if (n < 20) {
        return FR_UNITS[n.idx()];
    }
    if (n < 70) {
        i128 q = n / 10, r = n % 10;
        if (r == 0) {
            return FR_TENS[q.idx()];
        }
        if (r == 1) {
            return u32(FR_TENS[q.idx()]) + U" et un";
        }
        return u32(FR_TENS[q.idx()]) + U"-" + FR_UNITS[r.idx()];
    }
    if (n < 80) {
        i128 r = n - 60;
        if (r == 11) {
            return U"soixante et onze";
        }
        return u32(U"soixante-") + FR_UNITS[r.idx()];
    }
    if (n < 100) {
        i128 r = n - 80;
        if (r == 0) {
            return U"quatre-vingts";
        }
        return u32(U"quatre-vingt-") + FR_UNITS[r.idx()];
    }
    if (n < 1000) {
        i128 q = n / 100, r = n % 100;
        u32 head;
        if (q == 1) {
            head = U"cent";
        } else if (r == 0) {
            head = u32(FR_UNITS[q.idx()]) + U" cents";
        } else {
            head = u32(FR_UNITS[q.idx()]) + U" cent";
        }
        return r == 0 ? head : head + U" " + fr_int_to_words(r);
    }
    if (n < 1000000) {
        i128 q = n / 1000, r = n % 1000;
        u32 head = q == 1 ? u32(U"mille") : fr_int_to_words(q) + U" mille";
        return r == 0 ? head : head + U" " + fr_int_to_words(r);
    }
    if (n < 1000000000) {
        i128 q = n / 1000000, r = n % 1000000;
        u32 head = q == 1 ? u32(U"un million") : fr_int_to_words(q) + U" millions";
        return r == 0 ? head : head + U" " + fr_int_to_words(r);
    }
    i128 q = n / 1000000000, r = n % 1000000000;
    u32 head = q == 1 ? u32(U"un milliard") : fr_int_to_words(q) + U" milliards";
    return r == 0 ? head : head + U" " + fr_int_to_words(r);
}

u32 fr_ordinal_to_words(const i128& n, const u32& suffix) {
    u32 suf = pokka_uc::to_lower(suffix);
    if (n == 1) {
        return (suf == U"re" || suf == U"ère" || suf == U"ere") ? U"première" : U"premier";
    }
    u32 base = fr_int_to_words(n);
    if (ends_with(base, U"e")) {
        base.pop_back();
    } else if (ends_with(base, U"f")) {
        base.pop_back();
        base.push_back('v');
    } else if (ends_with(base, U"cinq")) {
        base.push_back('u');
    }
    return base + U"ième";
}

u32 fr_decimal_to_words(const u32& num_s) {
    bool neg = starts_with(num_s, U"-");
    u32 s = strip_space_seps(trim_sign(num_s));
    uint32_t sep = fr_sep(s);
    u32 val;
    if (sep) {
        u32 ip, fp;
        split_once(s, sep, ip, fp);
        u32 head = ip.empty() ? u32(U"zéro") : fr_int_to_words(parse_i128_or(ip));
        u32 tail;
        if (fp.size() <= 2 && !starts_with(fp, U"0")) {
            tail = fr_int_to_words(parse_i128_or(fp));
        } else {
            tail = fr_digits_to_words(fp);
        }
        val = head + U" virgule " + tail;
    } else {
        val = fr_int_to_words(parse_i128_or(s));
    }
    return neg ? U"moins " + val : val;
}

u32 normalize_fr(const u32& text) {
    const FrTables& t = fr_tables();
    const HardTextLang& cfg = fr_hard_cfg();

    // 0. Unicode minus, URLs/emails/filenames/versions, numeric dates, codes & phones
    u32 s = normalize_unicode_minus(text);
    s = normalize_web_files_versions(s, cfg);
    s = normalize_numeric_dates(s, cfg, false);
    // Handle `n° <code|digits>` before long-ID rule
    {
        const u32 in = s;
        s = t.re_numero.replace_all(in, [&](const Match& c) {
            u32 body = c.str(in, 1);
            bool all_dig = true;
            for (auto ch : body) {
                all_dig = all_dig && pokka_uc::is_ascii_digit(ch);
            }
            if (all_dig) {
                if (body.size() >= 5 || (body.size() >= 2 && body[0] == '0')) {
                    return U"numéro " + fr_digits_to_words(body);
                }
                return U"numéro " + fr_int_to_words(parse_i128_or(body));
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
            return U"numéro " + join(segs, U", ");
        });
    }
    s = normalize_codes_and_phones(s, cfg);
    s = normalize_zero_padded_hyphen_codes(s, cfg);

    // 1. Time ranges (`9 h-17 h`, `14:00-16:00`), colon times (`14:30`, `18:00`), and `10h15` / `2 h 15`
    {
        const u32 in = s;
        s = t.re_h_range.replace_all(in, [&](const Match& c) {
            i128 h1 = parse_i128_or(c.str(in, 1));
            auto m1 = parse_i128_opt(c, in, 2);
            i128 h2 = parse_i128_or(c.str(in, 3));
            auto m2 = parse_i128_opt(c, in, 4);
            return fr_speak_hm(h1, m1) + U" à " + fr_speak_hm(h2, m2);
        });
    }
    {
        const u32 in = s;
        s = t.re_colon_range.replace_all(in, [&](const Match& c) {
            i128 h1 = parse_i128_or(c.str(in, 1)), m1 = parse_i128_or(c.str(in, 2));
            i128 h2 = parse_i128_or(c.str(in, 3)), m2 = parse_i128_or(c.str(in, 4));
            return fr_speak_hm(h1, m1) + U" à " + fr_speak_hm(h2, m2);
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_colon_time, in,
            [](const u32& src, size_t st, size_t en) {
                auto bad = [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == ':'; };
                return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
            },
            [&](const Match& c) { return fr_speak_hm(parse_i128_or(c.str(in, 1)), parse_i128_or(c.str(in, 2))); });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_time, in,
            [](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), is_fr_alnum_dot_comma) &&
                       !some_and(next_char(src, en),
                                 [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || (c >= 0xC0 && c <= 0xFF); });
            },
            [&](const Match& c) { return fr_speak_hm(parse_i128_or(c.str(in, 1)), parse_i128_opt(c, in, 2)); });
    }

    // 2. Numeric ranges & fractions/math
    s = normalize_numeric_ranges(s, U"à", false, fr_decimal_to_words);
    static const MathFracWords FR_MATH = {"et demi",
                                          "un demi",
                                          "un quart",
                                          "trois quarts",
                                          "un tiers",
                                          "deux tiers",
                                          "plus",
                                          "moins",
                                          "fois",
                                          "par",
                                          "égale",
                                          "plus ou moins",
                                          "supérieur ou égal à",
                                          "inférieur ou égal à"};
    s = normalize_fractions_and_math(s, FR_MATH, true);

    // 3. Currencies (`1,5 M€`, `Md€`, `k€`, `€`, `$`, `£`, `CHF`)
    auto prev_ok = [](const u32& src, size_t st, size_t) {
        return !some_and(prev_char(src, st), is_fr_alnum_or_slash);
    };
    {
        const u32 in = s;
        s = replace_bounded(t.re_million_euro, in, prev_ok, [&](const Match& c) {
            u32 k = c.str(in, 2);
            const char32_t* suf = k == U"M€"    ? U"millions d'euros"
                                  : k == U"Md€" ? U"milliards d'euros"
                                  : k == U"k€"  ? U"mille euros"
                                  : k == U"M$"  ? U"millions de dollars"
                                                : U"dollars américains";
            return fr_decimal_to_words(c.str(in, 1)) + U" " + suf;
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_euro, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(1) ? c.str(in, 1) : c.str(in, 2) + c.str(in, 3);
            return fr_currency_to_words(num, U"euro", U"euros", U"centime", U"centimes");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_dollar, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(2) ? c.str(in, 1) + c.str(in, 2) : c.str(in, 3);
            return fr_currency_to_words(num, U"dollar", U"dollars", U"cent", U"cents");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_pound, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(2) ? c.str(in, 1) + c.str(in, 2) : c.str(in, 3);
            return fr_currency_to_words(num, U"livre", U"livres", U"penny", U"pence");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_chf, in, prev_ok, [&](const Match& c) {
            return fr_currency_to_words(c.str(in, 1), U"franc suisse", U"francs suisses", U"centime", U"centimes");
        });
    }

    // 4. Percentages, ordinals, units, gate codes, abbreviations, initialisms
    {
        const u32 in = s;
        s = replace_bounded(t.re_percent, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(2) ? c.str(in, 1) + U"," + c.str(in, 2) : c.str(in, 1);
            return fr_decimal_to_words(num) + U" pour cent";
        });
    }
    {
        const u32 in = s;
        s = t.re_ordinal.replace_all(
            in, [&](const Match& c) { return fr_ordinal_to_words(parse_i128_or(c.str(in, 1)), c.str(in, 2)); });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_num_unit, in,
            [](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), is_fr_alnum_or_slash) &&
                       !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_alphanumeric(c); });
            },
            [&](const Match& c) {
                u32 num_s = c.str(in, 1);
                u32 unit = c.has(2) ? c.str(in, 2) : c.str(in, 3);
                const auto& sp = t.units_sp.at(unit);
                u32 clean = replace_all_str(strip_space_seps(num_s), U",", U".");
                double val_f = parse_f64(clean);
                const u32& label = (std::fabs(val_f) < 2.0 && !contains(clean, U'.')) ? sp.first : sp.second;
                return fr_decimal_to_words(num_s) + U" " + label;
            });
    }
    {
        const u32 in = s;
        s = t.re_unit.replace_all(in, [&](const Match& c) {
            return eq_ignore_ascii_case(c.str(in, 1), U"km/h") ? u32(U"kilomètres par heure")
                                                               : u32(U"mètres par seconde");
        });
    }
    {
        const u32 in = s;
        s = t.re_gate_code.replace_all(in, [&](const Match& c) {
            if (c.has(2) && c.has(3)) {
                return c.str(in, 1) + U" " + c.str(in, 2) + U" " + fr_int_to_words(parse_i128_or(c.str(in, 3)));
            }
            return c.str(in, 1) + U" " + fr_int_to_words(parse_i128_or(c.str(in, 4))) + U" " + c.str(in, 5);
        });
    }
    s = normalize_short_model_codes(s, cfg);
    s = t.re_24_7.replace_all(u32(s), U"vingt-quatre heures sur vingt-quatre, sept jours sur sept");

    for (const auto& ab : t.re_abbrevs) {
        const u32 in = s;
        const u32& repl = ab.second;
        s = replace_bounded(
            *ab.first, in,
            [](const u32& src, size_t, size_t en) {
                u32 rest = src.substr(en);
                u32 trimmed = trim_start(rest);
                return rest.size() > trimmed.size() && !trimmed.empty() &&
                       (pokka_uc::is_ascii_upper(trimmed[0]) || (trimmed[0] >= 0xC0 && trimmed[0] <= 0xDE));
            },
            [&](const Match&) { return repl; });
    }
    {
        const u32 in = s;
        s = t.re_init.replace_all(in, [&](const Match& c) {
            u32 w = c.str(in, 1);
            return t.initialisms.count(w) ? spell_out(w) : w;
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_num, in,
            [](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st), is_fr_alnum_or_slash)) {
                    return false;
                }
                if (!some_and(next_char(src, en), is_fr_alnum_or_slash)) {
                    return true;
                }
                for (size_t k = st; k < en; k++) {
                    if (src[k] == '.' || src[k] == ',') {
                        return true;
                    }
                }
                return false;
            },
            [&](const Match& c) {
                u32 ip = c.str(in, 1);
                if (c.has(2)) {
                    if (some_and(next_char(in, (size_t)c.groups[2].second), is_fr_alnum_or_slash)) {
                        u32 number = fr_int_to_words(parse_i128_or(strip_space_seps(ip)));
                        return number + c.str(in, 0).substr(ip.size());
                    }
                    return fr_decimal_to_words(ip + U"," + c.str(in, 2));
                }
                u32 clean = strip_space_seps(ip);
                i128 n = parse_i128_or(clean);
                if (n.abs() >= i128(1000000000000LL)) {
                    return fr_digits_to_words(clean);
                }
                return fr_int_to_words(n);
            });
    }
    return collapse_ws(s);
}

} // namespace norm
} // namespace pokka_fe
