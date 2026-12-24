// pokka_normalize_es.cpp -- Spanish text normalizer: line-by-line port of
// bgub/pokka rust/pokka-core/src/normalizer/es.rs (normalizer 5.0.2).

#include "pokka_normalize_internal.h"

#include <map>
#include <memory>

namespace pokka_fe {
namespace norm {

using namespace util;
using pokka_re::Match;
using pokka_re::Regex;

namespace {

const char32_t* const ES_ONES[] = {
    U"cero",       U"uno",          U"dos",         U"tres",       U"cuatro",     U"cinco",
    U"seis",       U"siete",        U"ocho",        U"nueve",      U"diez",       U"once",
    U"doce",       U"trece",        U"catorce",     U"quince",     U"dieciséis",  U"diecisiete",
    U"dieciocho",  U"diecinueve",   U"veinte",      U"veintiuno",  U"veintidós",  U"veintitrés",
    U"veinticuatro", U"veinticinco", U"veintiséis", U"veintisiete", U"veintiocho", U"veintinueve"};
const char32_t* const ES_TENS[] = {U"",          U"diez",    U"veinte",  U"treinta", U"cuarenta",
                                   U"cincuenta", U"sesenta", U"setenta", U"ochenta", U"noventa"};
const char32_t* const ES_HUNDREDS[] = {U"",           U"ciento",       U"doscientos", U"trescientos",
                                       U"cuatrocientos", U"quinientos", U"seiscientos", U"setecientos",
                                       U"ochocientos", U"novecientos"};
const char32_t* const ES_MONTHS[] = {U"",      U"enero",   U"febrero",    U"marzo",   U"abril",
                                     U"mayo",  U"junio",   U"julio",      U"agosto",  U"septiembre",
                                     U"octubre", U"noviembre", U"diciembre"};
const char* const ES_LETTERS[26] = {"a",  "be", "ce", "de",   "e",   "efe",  "ge",        "hache", "i",
                                    "jota", "ka", "ele", "eme", "ene", "o",    "pe",        "cu",    "erre",
                                    "ese",  "te", "u",  "uve", "doble uve", "equis", "i griega", "zeta"};

u32 es_apocopate(const u32& w) {
    if (ends_with(w, U"veintiuno")) {
        return w.substr(0, w.size() - 9) + U"veintiún";
    }
    if (ends_with(w, U"uno")) {
        return w.substr(0, w.size() - 3) + U"un";
    }
    return w;
}

u32 es_digits_to_words(const u32& s) {
    std::vector<u32> parts;
    for (auto c : s) {
        if (pokka_uc::is_ascii_digit(c)) {
            parts.push_back(ES_ONES[c - '0']);
        }
    }
    return join(parts, U" ");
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

// Parse European-formatted Spanish decimal or thousands-dotted integer.
SplitNum es_split_num(const u32& raw) {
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
        // Dot with 3 digits and no other dots: thousands separator unless leading 0 (e.g. `0.250`)
        bool is_thousands = fp.size() == 3 && all_dig && !ip.empty() && ip.size() <= 3 && ip != U"0";
        if (is_thousands || count_char(body, '.') >= 2) {
            return {neg, strip_dot_space_seps(body), std::nullopt};
        }
        return {neg, strip_dot_space_seps(ip), fp};
    }
    return {neg, strip_dot_space_seps(body), std::nullopt};
}

u32 es_currency_to_words(const u32& num_s, const u32& sing, const u32& plur, const u32& sub_s, const u32& sub_p) {
    SplitNum sn = es_split_num(num_s);
    u32 pref = sn.neg ? U"menos " : U"";
    i128 n_int = parse_i128_or(sn.ip);
    if (sn.fp) {
        const u32& fp = *sn.fp;
        if (fp.size() == 2) {
            i128 cents = parse_i128_or(fp);
            const u32& unit = n_int == 1 ? sing : plur;
            u32 int_w = (n_int == 1 && !ends_with(sing, U"a")) ? u32(U"un") : es_int_to_words(n_int);
            if (cents == 0) {
                return pref + int_w + U" " + unit;
            }
            if (n_int == 0) {
                const u32& c_u = cents == 1 ? sub_s : sub_p;
                u32 c_w = cents == 1 ? u32(U"un") : es_int_to_words(cents);
                return pref + c_w + U" " + c_u;
            }
            return pref + int_w + U" " + unit + U" con " + es_int_to_words(cents);
        }
        return pref + es_decimal_to_words(num_s) + U" " + plur;
    }
    const u32& unit = n_int == 1 ? sing : plur;
    u32 int_w = (n_int == 1 && !ends_with(sing, U"a")) ? u32(U"un") : es_int_to_words(n_int);
    return pref + int_w + U" " + unit;
}

std::optional<u32> es_ordinal_to_words(uint32_t n, bool fem) {
    const char32_t* base;
    switch (n) {
    case 1:
        base = U"primer";
        break;
    case 2:
        base = U"segund";
        break;
    case 3:
        base = U"tercer";
        break;
    case 4:
        base = U"cuart";
        break;
    case 5:
        base = U"quint";
        break;
    case 6:
        base = U"sext";
        break;
    case 7:
        base = U"séptim";
        break;
    case 8:
        base = U"octav";
        break;
    case 9:
        base = U"noven";
        break;
    case 10:
        base = U"décim";
        break;
    case 11:
        base = U"undécim";
        break;
    case 12:
        base = U"duodécim";
        break;
    case 20:
        base = U"vigésim";
        break;
    case 30:
        base = U"trigésim";
        break;
    case 50:
        base = U"quincuagésim";
        break;
    case 100:
        base = U"centésim";
        break;
    default:
        return std::nullopt;
    }
    return u32(base) + (fem ? U"a" : U"o");
}

u32 es_format_date(uint32_t day, uint32_t month, const long long* year, const u32&) {
    u32 d_w = es_int_to_words(i128((long long)day));
    u32 m_w = month < 13 ? u32(ES_MONTHS[month]) : u32();
    if (year) {
        return d_w + U" de " + m_w + U" de " + es_int_to_words(i128(*year));
    }
    return d_w + U" de " + m_w;
}

const char* const ES_DIGITS[10] = {"cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"};

const HardTextLang& es_hard_cfg() {
    static const HardTextLang cfg = {
        "punto",
        "punto",
        "barra",
        "arroba",
        "guion",
        "guion bajo",
        "dos puntos",
        "más",
        "número",
        ES_DIGITS,
        {U"el", U"del", U"al", U"hasta", U"desde", U"antes", U"después", U"día"},
        {U"llame", U"llama", U"llamar", U"al", U"teléfono", U"tel", U"número"},
        es_int_to_words,
        es_format_date,
        ES_LETTERS,
    };
    return cfg;
}

struct EsTables {
    std::map<u32, std::pair<u32, u32>> units_sp;
    Regex re_numero{R"((?i)\bn\.?º\s*([A-Z0-9]+(?:-[A-Z0-9]+)*)\b)"};
    Regex re_h_range{R"((?i)\b([01]?\d|2[0-3])\s*[-–—]\s*([01]?\d|2[0-3])\s*h\b)"};
    Regex re_dur_hm{R"((?i)\b(\d{1,2})\s*h\s*([0-5]\d)\b)"};
    Regex re_colon_range{R"(\b([01]?\d|2[0-3]):([0-5]\d)\s*[-–—]\s*([01]?\d|2[0-3]):([0-5]\d)\b)"};
    Regex re_colon_time{R"(\b([01]?\d|2[0-3]):([0-5]\d)\b)"};
    Regex re_million_euro;
    Regex re_euro;
    Regex re_dollar;
    Regex re_pound;
    Regex re_percent;
    Regex re_ordinal{R"(\b(\d{1,3})\.?([ºª]))"};
    Regex re_num_unit;
    Regex re_unit_standalone{R"((?i)\b(km/h|m/s)\b)"};
    Regex re_gate_code{
        R"(\b((?i:puerta|andén|vía|sala|vuelo|terminal|piso|planta|mesa|habitación|bloque|asiento|apartamento))\s+(?:([A-Z])(\d{1,4})|(\d{1,4})([A-Z]))\b)"};
    Regex re_24_7{R"(\b24/7\b)"};
    std::vector<std::pair<std::unique_ptr<Regex>, u32>> re_abbrevs;
    Regex re_num;

    static std::string ip() { return R"((?:\d{1,3}(?:[.\s\u{00a0}]\d{3})+|\d+))"; }

    EsTables() :
        re_million_euro("(-?" + ip() + R"((?:,\d+)?)\s*(M€|Md€|k€))"),
        re_euro("(-?" + ip() + R"((?:,\d+)?)\s*€|(-?)€\s*()" + ip() + R"((?:,\d+)?))"),
        re_dollar(R"((-?)(?:US)?\$\s*()" + ip() + R"((?:[,.]\d+)?)|(-?)" + ip() + R"((?:[,.]\d+)?)\s*(?:US)?\$)"),
        re_pound(R"((-?)£\s*()" + ip() + R"((?:[,.]\d+)?)|(-?)" + ip() + R"((?:[,.]\d+)?)\s*£)"),
        re_percent("(-?" + ip() + R"((?:[,.]\d+)?)\s*%)"),
        re_num_unit(
            "(-?" + ip() +
            R"((?:[,.]\d+)?)(?:\s*(km/h|m/s²|m/s|°C|℃|°F|°|m²|m³|kWh|kHz|MHz|GHz|Hz|KB|MB|GB|TB|kW|MW|dB|km|cm|mm|kg|mg|ml|ms)|\s+(m)))"),
        re_num("(-?" + ip() + R"()(?:,(\d+))?)") {
        units_sp = {
            {U"°C", {U"grado Celsius", U"grados Celsius"}},
            {U"℃", {U"grado Celsius", U"grados Celsius"}},
            {U"°F", {U"grado Fahrenheit", U"grados Fahrenheit"}},
            {U"°", {U"grado", U"grados"}},
            {U"km/h", {U"kilómetro por hora", U"kilómetros por hora"}},
            {U"m/s²", {U"metro por segundo al cuadrado", U"metros por segundo al cuadrado"}},
            {U"m/s", {U"metro por segundo", U"metros por segundo"}},
            {U"m²", {U"metro cuadrado", U"metros cuadrados"}},
            {U"m³", {U"metro cúbico", U"metros cúbicos"}},
            {U"kWh", {U"kilovatio hora", U"kilovatios hora"}},
            {U"km", {U"kilómetro", U"kilómetros"}},
            {U"cm", {U"centímetro", U"centímetros"}},
            {U"mm", {U"milímetro", U"milímetros"}},
            {U"kg", {U"kilogramo", U"kilogramos"}},
            {U"mg", {U"miligramo", U"miligramos"}},
            {U"ml", {U"mililitro", U"mililitros"}},
            {U"ms", {U"milisegundo", U"milisegundos"}},
            {U"Hz", {U"hercio", U"hercios"}},
            {U"kHz", {U"kilohercio", U"kilohercios"}},
            {U"MHz", {U"megahercio", U"megahercios"}},
            {U"GHz", {U"gigahercio", U"gigahercios"}},
            {U"KB", {U"kilobyte", U"kilobytes"}},
            {U"MB", {U"megabyte", U"megabytes"}},
            {U"GB", {U"gigabyte", U"gigabytes"}},
            {U"TB", {U"terabyte", U"terabytes"}},
            {U"kW", {U"kilovatio", U"kilovatios"}},
            {U"MW", {U"megavatio", U"megavatios"}},
            {U"dB", {U"decibelio", U"decibelios"}},
            {U"m", {U"metro", U"metros"}},
        };
        const std::pair<const char*, const char32_t*> abbrevs[] = {
            {R"(\bUS\$)", U"dólares estadounidenses"},
            {R"((?i)\bc/\s+)", U"calle "},
            {R"(\bSr\.)", U"Señor"},
            {R"(\bSra\.)", U"Señora"},
            {R"(\bSrta\.)", U"Señorita"},
            {R"(\bDr\.)", U"Doctor"},
            {R"(\bDra\.)", U"Doctora"},
            {R"((?i)\bp\.\s*ej\.)", U"por ejemplo"},
            {R"((?i)\betc\.)", U"etcétera"},
        };
        for (const auto& a : abbrevs) {
            re_abbrevs.emplace_back(std::make_unique<Regex>(a.first), u32(a.second));
        }
    }
};

const EsTables& es_tables() {
    static const EsTables t;
    return t;
}

u32 es_speak_time(const i128& hh, const i128& mm) {
    u32 hw = hh == 1 ? u32(U"una") : es_int_to_words(hh);
    if (mm == 0) {
        if (hh == 1) {
            return U"una en punto";
        }
        return hw + U" horas";
    }
    if (mm < 10) {
        return hw + U" cero " + ES_ONES[mm.idx()];
    }
    return hw + U" " + es_int_to_words(mm);
}

} // namespace

u32 es_int_to_words(const i128& n) {
    if (n == i128::min_value()) {
        return U(n.to_string());
    }
    if (n < 0) {
        return U"menos " + es_int_to_words(-n);
    }
    if (n < 30) {
        return ES_ONES[n.idx()];
    }
    if (n < 100) {
        i128 q = n / 10, r = n % 10;
        if (r == 0) {
            return ES_TENS[q.idx()];
        }
        return u32(ES_TENS[q.idx()]) + U" y " + ES_ONES[r.idx()];
    }
    if (n == 100) {
        return U"cien";
    }
    if (n < 1000) {
        i128 q = n / 100, r = n % 100;
        if (r == 0) {
            return ES_HUNDREDS[q.idx()];
        }
        return u32(ES_HUNDREDS[q.idx()]) + U" " + es_int_to_words(r);
    }
    if (n < 1000000) {
        i128 q = n / 1000, r = n % 1000;
        u32 head = q == 1 ? u32(U"mil") : es_apocopate(es_int_to_words(q)) + U" mil";
        return r == 0 ? head : head + U" " + es_int_to_words(r);
    }
    if (n < i128(1000000000000LL)) {
        i128 q = n / 1000000, r = n % 1000000;
        u32 head = q == 1 ? u32(U"un millón") : es_apocopate(es_int_to_words(q)) + U" millones";
        return r == 0 ? head : head + U" " + es_int_to_words(r);
    }
    return es_digits_to_words(U(n.to_string()));
}

u32 es_decimal_to_words(const u32& num_s) {
    SplitNum sn = es_split_num(num_s);
    u32 head = sn.ip.empty() ? u32(U"cero") : es_int_to_words(parse_i128_or(sn.ip));
    u32 val;
    if (sn.fp) {
        const u32& fp = *sn.fp;
        u32 tail = (fp.size() <= 2 && !starts_with(fp, U"0")) ? es_int_to_words(parse_i128_or(fp))
                                                                : es_digits_to_words(fp);
        val = head + U" coma " + tail;
    } else {
        val = head;
    }
    return sn.neg ? U"menos " + val : val;
}

u32 normalize_es(const u32& text) {
    const EsTables& t = es_tables();
    const HardTextLang& cfg = es_hard_cfg();

    u32 s = normalize_unicode_minus(text);
    s = normalize_web_files_versions(s, cfg);
    s = normalize_numeric_dates(s, cfg, false);

    // `n.º 7`, `n.º 773102`, `n.º 3B`, `n.º A12` before long-ID pass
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
                    return U"número " + es_digits_to_words(body);
                }
                return U"número " + es_int_to_words(parse_i128_or(body));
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
            return U"número " + join(segs, U", ");
        });
    }

    s = normalize_codes_and_phones(s, cfg);
    s = normalize_zero_padded_hyphen_codes(s, cfg);

    // Time ranges, durations, colon times
    {
        const u32 in = s;
        s = t.re_h_range.replace_all(in, [&](const Match& c) {
            return es_int_to_words(parse_i128_or(c.str(in, 1))) + U" a " + es_int_to_words(parse_i128_or(c.str(in, 2))) +
                   U" horas";
        });
    }
    {
        const u32 in = s;
        s = t.re_dur_hm.replace_all(in, [&](const Match& c) {
            i128 h = parse_i128_or(c.str(in, 1)), m = parse_i128_or(c.str(in, 2));
            const char32_t* h_unit = h == 1 ? U"hora" : U"horas";
            u32 hw = h == 1 ? u32(U"una") : es_int_to_words(h);
            if (m == 0) {
                return hw + U" " + h_unit;
            }
            return hw + U" " + h_unit + U" " + es_int_to_words(m);
        });
    }
    {
        const u32 in = s;
        s = t.re_colon_range.replace_all(in, [&](const Match& c) {
            return es_speak_time(parse_i128_or(c.str(in, 1)), parse_i128_or(c.str(in, 2))) + U" a " +
                   es_speak_time(parse_i128_or(c.str(in, 3)), parse_i128_or(c.str(in, 4)));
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
            [&](const Match& c) { return es_speak_time(parse_i128_or(c.str(in, 1)), parse_i128_or(c.str(in, 2))); });
    }

    // Numeric ranges & fractions/math
    s = normalize_numeric_ranges(s, U"a", false, es_decimal_to_words);
    static const MathFracWords ES_MATH = {"y medio",
                                          "medio",
                                          "un cuarto",
                                          "tres cuartos",
                                          "un tercio",
                                          "dos tercios",
                                          "más",
                                          "menos",
                                          "por",
                                          "por",
                                          "es igual a",
                                          "más menos",
                                          "mayor o igual a",
                                          "menor o igual a"};
    s = normalize_fractions_and_math(s, ES_MATH, true);

    // Currencies
    auto prev_ok = [](const u32& src, size_t st, size_t) {
        return !some_and(prev_char(src, st), is_latin_alnum_or_slash);
    };
    {
        const u32 in = s;
        s = replace_bounded(t.re_million_euro, in, prev_ok, [&](const Match& c) {
            u32 k = c.str(in, 2);
            const char32_t* suf = k == U"M€"    ? U"millones de euros"
                                  : k == U"Md€" ? U"mil millones de euros"
                                                : U"mil euros";
            return es_decimal_to_words(c.str(in, 1)) + U" " + suf;
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_euro, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(1) ? c.str(in, 1) : c.str(in, 2) + c.str(in, 3);
            return es_currency_to_words(num, U"euro", U"euros", U"céntimo", U"céntimos");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_dollar, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(2) ? c.str(in, 1) + c.str(in, 2) : c.str(in, 3);
            return es_currency_to_words(num, U"dólar", U"dólares", U"centavo", U"centavos");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_pound, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(2) ? c.str(in, 1) + c.str(in, 2) : c.str(in, 3);
            return es_currency_to_words(num, U"libra", U"libras", U"penique", U"peniques");
        });
    }

    // Percentages & ordinals
    {
        const u32 in = s;
        s = replace_bounded(t.re_percent, in, prev_ok,
                            [&](const Match& c) { return es_decimal_to_words(c.str(in, 1)) + U" por ciento"; });
    }
    {
        const u32 in = s;
        s = t.re_ordinal.replace_all(in, [&](const Match& c) {
            uint32_t n = parse_u32_or(c.str(in, 1), 0);
            bool fem = c.str(in, 2) == U"ª";
            auto o = es_ordinal_to_words(n, fem);
            return o ? *o : es_int_to_words(i128((long long)n));
        });
    }

    // Number + unit & standalone compound units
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
                SplitNum sn = es_split_num(num_s);
                bool is_one = !sn.fp && sn.ip == U"1";
                u32 num_w = is_one ? u32(U"un") : es_decimal_to_words(num_s);
                return num_w + U" " + (is_one ? sp.first : sp.second);
            });
    }
    {
        const u32 in = s;
        s = t.re_unit_standalone.replace_all(in, [&](const Match& c) {
            return eq_ignore_ascii_case(c.str(in, 1), U"km/h") ? u32(U"kilómetros por hora")
                                                                : u32(U"metros por segundo");
        });
    }

    // Gate/seat codes (`puerta B12`, `asiento 14C`), model codes, 24/7 & abbreviations
    {
        const u32 in = s;
        s = t.re_gate_code.replace_all(in, [&](const Match& c) {
            if (c.has(2) && c.has(3)) {
                return c.str(in, 1) + U" " + cfg.letter_name(c.str(in, 2)[0]) + U" " +
                       es_int_to_words(parse_i128_or(c.str(in, 3)));
            }
            return c.str(in, 1) + U" " + es_int_to_words(parse_i128_or(c.str(in, 4))) + U" " +
                   cfg.letter_name(c.str(in, 5)[0]);
        });
    }
    s = normalize_short_model_codes(s, cfg);
    s = t.re_24_7.replace_all(u32(s), U"veinticuatro siete");
    for (const auto& ab : t.re_abbrevs) {
        s = ab.first->replace_all(u32(s), ab.second);
    }

    // Remaining numbers & decimals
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
                    return es_decimal_to_words(c.str(in, 1) + U"," + c.str(in, 2));
                }
                return es_decimal_to_words(c.str(in, 1));
            });
    }

    return collapse_ws(s);
}

} // namespace norm
} // namespace pokka_fe
