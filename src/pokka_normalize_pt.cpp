// pokka_normalize_pt.cpp -- Portuguese (pt-BR / pt-PT) text normalizer: line-by-line port of
// bgub/pokka rust/pokka-core/src/normalizer/pt.rs (normalizer 5.0.2).

#include "pokka_normalize_internal.h"

#include <map>
#include <memory>

namespace pokka_fe {
namespace norm {

using namespace util;
using pokka_re::Match;
using pokka_re::Regex;

namespace {

const char32_t* const PT_ONES[] = {U"zero",     U"um",        U"dois",      U"três",   U"quatro",
                                   U"cinco",    U"seis",      U"sete",      U"oito",   U"nove",
                                   U"dez",      U"onze",      U"doze",      U"treze",  U"quatorze",
                                   U"quinze",   U"dezesseis", U"dezessete", U"dezoito", U"dezenove"};
const char32_t* const PT_TENS[] = {U"",          U"dez",     U"vinte",   U"trinta",  U"quarenta",
                                   U"cinquenta", U"sessenta", U"setenta", U"oitenta", U"noventa"};
const char32_t* const PT_HUNDREDS[] = {U"",          U"cento",      U"duzentos",   U"trezentos", U"quatrocentos",
                                       U"quinhentos", U"seiscentos", U"setecentos", U"oitocentos", U"novecentos"};
const char32_t* const PT_MONTHS[] = {U"",      U"janeiro", U"fevereiro", U"março",   U"abril",
                                     U"maio",  U"junho",   U"julho",     U"agosto",  U"setembro",
                                     U"outubro", U"novembro", U"dezembro"};
const char* const PT_LETTERS[26] = {"á",  "bê", "cê", "dê",   "é",   "efe",    "gê",      "agá", "i",
                                    "jota", "cá", "ele", "eme", "ene", "ó",      "pê",      "quê", "erre",
                                    "esse", "tê", "u",  "vê",  "dáblio", "xis", "ípsilon", "zê"};

u32 pt_digits_to_words(const u32& s) {
    std::vector<u32> parts;
    for (auto c : s) {
        if (pokka_uc::is_ascii_digit(c)) {
            parts.push_back(PT_ONES[c - '0']);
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

SplitNum pt_split_num(const u32& raw) {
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

u32 pt_currency_to_words(const u32& num_s, const u32& sing, const u32& plur, const u32& sub_s, const u32& sub_p) {
    SplitNum sn = pt_split_num(num_s);
    u32 pref = sn.neg ? U"menos " : U"";
    i128 n_int = parse_i128_or(sn.ip);
    if (sn.fp) {
        const u32& fp = *sn.fp;
        if (fp.size() == 2) {
            i128 cents = parse_i128_or(fp);
            const u32& unit = n_int == 1 ? sing : plur;
            if (cents == 0) {
                return pref + pt_int_to_words(n_int) + U" " + unit;
            }
            const u32& c_unit = cents == 1 ? sub_s : sub_p;
            if (n_int == 0) {
                return pref + pt_int_to_words(cents) + U" " + c_unit;
            }
            return pref + pt_int_to_words(n_int) + U" " + unit + U" e " + pt_int_to_words(cents) + U" " + c_unit;
        }
        return pref + pt_decimal_to_words(num_s) + U" " + plur;
    }
    const u32& unit = n_int == 1 ? sing : plur;
    return pref + pt_int_to_words(n_int) + U" " + unit;
}

std::optional<u32> pt_ordinal_to_words(uint32_t n, bool fem) {
    const char32_t* base;
    switch (n) {
    case 1:
        base = U"primeir";
        break;
    case 2:
        base = U"segund";
        break;
    case 3:
        base = U"terceir";
        break;
    case 4:
        base = U"quart";
        break;
    case 5:
        base = U"quint";
        break;
    case 6:
        base = U"sext";
        break;
    case 7:
        base = U"sétim";
        break;
    case 8:
        base = U"oitav";
        break;
    case 9:
        base = U"non";
        break;
    case 10:
        base = U"décim";
        break;
    case 20:
        base = U"vigésim";
        break;
    case 30:
        base = U"trigésim";
        break;
    case 50:
        base = U"quinquagésim";
        break;
    case 100:
        base = U"centésim";
        break;
    default:
        return std::nullopt;
    }
    return u32(base) + (fem ? U"a" : U"o");
}

u32 pt_format_date(uint32_t day, uint32_t month, const long long* year, const u32&) {
    u32 d_w = pt_int_to_words(i128((long long)day));
    u32 m_w = month < 13 ? u32(PT_MONTHS[month]) : u32();
    if (year) {
        return d_w + U" de " + m_w + U" de " + pt_int_to_words(i128(*year));
    }
    return d_w + U" de " + m_w;
}

const char* const PT_DIGITS[10] = {"zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove"};

const HardTextLang& pt_hard_cfg() {
    static const HardTextLang cfg = {
        "ponto",
        "ponto",
        "barra",
        "arroba",
        "hífen",
        "sublinhado",
        "dois pontos",
        "mais",
        "número",
        PT_DIGITS,
        {U"em", U"dia", U"no", U"até", U"desde", U"antes", U"depois", U"de"},
        {U"ligue", U"ligar", U"telefone", U"tel", U"número", U"para", U"pelo"},
        pt_int_to_words,
        pt_format_date,
        PT_LETTERS,
    };
    return cfg;
}

struct PtTables {
    std::map<u32, std::pair<u32, u32>> units_sp;
    Regex re_numero{R"((?i)\bn\.?º\s*([A-Z0-9]+(?:-[A-Z0-9]+)*)\b)"};
    Regex re_h_range{R"((?i)\b([01]?\d|2[0-3])\s*[-–—]\s*([01]?\d|2[0-3])\s*h\b)"};
    Regex re_dur_hm{R"((?i)\b(\d{1,2})\s*h\s*([0-5]\d)\b)"};
    Regex re_bare_h{R"((?i)\b([01]?\d|2[0-3])h\b)"};
    Regex re_colon_range{R"(\b([01]?\d|2[0-3]):([0-5]\d)\s*[-–—]\s*([01]?\d|2[0-3]):([0-5]\d)\b)"};
    Regex re_colon_time{R"(\b([01]?\d|2[0-3]):([0-5]\d)\b)"};
    Regex re_brl_range;
    Regex re_brl;
    Regex re_euro;
    Regex re_dollar;
    Regex re_pound;
    Regex re_percent;
    Regex re_ordinal{R"(\b(\d{1,3})\.?([ºª]))"};
    Regex re_num_unit;
    Regex re_unit_standalone{R"((?i)\b(km/h|m/s)\b)"};
    Regex re_gate_code{
        R"(\b((?i:portão|plataforma|sala|voo|terminal|bloco|mesa|quarto|andar|assento|apartamento))\s+(?:([A-Z])(\d{1,4})|(\d{1,4})([A-Z]))\b)"};
    Regex re_24_7{R"(\b24/7\b)"};
    std::vector<std::pair<std::unique_ptr<Regex>, u32>> re_abbrevs;
    Regex re_num;

    static std::string ip() { return R"((?:\d{1,3}(?:[.\s\u{00a0}]\d{3})+|\d+))"; }

    PtTables() :
        re_brl_range(R"(R\$\s*()" + ip() + R"((?:,\d+)?)\s*[-–—]\s*()" + ip() + R"((?:,\d+)?))"),
        re_brl(R"((-?)R\$\s*()" + ip() + R"((?:,\d+)?))"),
        re_euro("(-?" + ip() + R"((?:,\d+)?)\s*€|(-?)€\s*()" + ip() + R"((?:,\d+)?))"),
        re_dollar(R"((-?)(?:US)?\$\s*()" + ip() + R"((?:[,.]\d+)?)|(-?)" + ip() + R"((?:[,.]\d+)?)\s*(?:US)?\$)"),
        re_pound(R"((-?)£\s*()" + ip() + R"((?:[,.]\d+)?)|(-?)" + ip() + R"((?:[,.]\d+)?)\s*£)"),
        re_percent("(-?" + ip() + R"((?:[,.]\d+)?)\s*%)"),
        re_num_unit(
            "(-?" + ip() +
            R"((?:[,.]\d+)?)(?:\s*(km/h|m/s²|m/s|°C|℃|°F|°|m²|m³|kWh|kHz|MHz|GHz|Hz|KB|MB|GB|TB|kW|MW|dB|km|cm|mm|kg|mg|ml|ms)|\s+(m)))"),
        re_num("(-?" + ip() + R"()(?:,(\d+))?)") {
        units_sp = {
            {U"°C", {U"grau Celsius", U"graus Celsius"}},
            {U"℃", {U"grau Celsius", U"graus Celsius"}},
            {U"°F", {U"grau Fahrenheit", U"graus Fahrenheit"}},
            {U"°", {U"grau", U"graus"}},
            {U"km/h", {U"quilômetro por hora", U"quilômetros por hora"}},
            {U"m/s²", {U"metro por segundo ao quadrado", U"metros por segundo ao quadrado"}},
            {U"m/s", {U"metro por segundo", U"metros por segundo"}},
            {U"m²", {U"metro quadrado", U"metros quadrados"}},
            {U"m³", {U"metro cúbico", U"metros cúbicos"}},
            {U"kWh", {U"quilowatt-hora", U"quilowatts-hora"}},
            {U"km", {U"quilômetro", U"quilômetros"}},
            {U"cm", {U"centímetro", U"centímetros"}},
            {U"mm", {U"milímetro", U"milímetros"}},
            {U"kg", {U"quilograma", U"quilogramas"}},
            {U"mg", {U"miligrama", U"miligramas"}},
            {U"ml", {U"mililitro", U"mililitros"}},
            {U"ms", {U"milissegundo", U"milissegundos"}},
            {U"Hz", {U"hertz", U"hertz"}},
            {U"kHz", {U"quilohertz", U"quilohertz"}},
            {U"MHz", {U"megahertz", U"megahertz"}},
            {U"GHz", {U"gigahertz", U"gigahertz"}},
            {U"KB", {U"quilobyte", U"quilobytes"}},
            {U"MB", {U"megabyte", U"megabytes"}},
            {U"GB", {U"gigabyte", U"gigabytes"}},
            {U"TB", {U"terabyte", U"terabytes"}},
            {U"kW", {U"quilowatt", U"quilowatts"}},
            {U"MW", {U"megawatt", U"megawatts"}},
            {U"dB", {U"decibel", U"decibéis"}},
            {U"m", {U"metro", U"metros"}},
        };
        const std::pair<const char*, const char32_t*> abbrevs[] = {
            {R"(\bUS\$)", U"dólares americanos"}, {R"(\bSr\.)", U"Senhor"},   {R"(\bSra\.)", U"Senhora"},
            {R"(\bDr\.)", U"Doutor"},             {R"(\bDra\.)", U"Doutora"}, {R"((?i)\betc\.)", U"etcétera"},
        };
        for (const auto& a : abbrevs) {
            re_abbrevs.emplace_back(std::make_unique<Regex>(a.first), u32(a.second));
        }
    }
};

const PtTables& pt_tables() {
    static const PtTables t;
    return t;
}

u32 pt_hours(const i128& h) {
    if (h == 1) {
        return U"uma hora";
    }
    if (h == 2) {
        return U"duas horas";
    }
    return pt_int_to_words(h) + U" horas";
}

u32 pt_speak_time(const i128& hh, const i128& mm) {
    u32 hw = hh == 1 ? u32(U"uma") : hh == 2 ? u32(U"duas") : pt_int_to_words(hh);
    if (mm == 0) {
        if (hh == 1) {
            return U"uma hora";
        }
        return hw + U" horas";
    }
    return hw + U" e " + pt_int_to_words(mm);
}

} // namespace

u32 pt_int_to_words(const i128& n) {
    if (n == i128::min_value()) {
        return U(n.to_string());
    }
    if (n < 0) {
        return U"menos " + pt_int_to_words(-n);
    }
    if (n < 20) {
        return PT_ONES[n.idx()];
    }
    if (n < 100) {
        i128 q = n / 10, r = n % 10;
        if (r == 0) {
            return PT_TENS[q.idx()];
        }
        return u32(PT_TENS[q.idx()]) + U" e " + PT_ONES[r.idx()];
    }
    if (n == 100) {
        return U"cem";
    }
    if (n < 1000) {
        i128 q = n / 100, r = n % 100;
        if (r == 0) {
            return PT_HUNDREDS[q.idx()];
        }
        return u32(PT_HUNDREDS[q.idx()]) + U" e " + pt_int_to_words(r);
    }
    if (n < 1000000) {
        i128 q = n / 1000, r = n % 1000;
        u32 head = q == 1 ? u32(U"mil") : pt_int_to_words(q) + U" mil";
        if (r == 0) {
            return head;
        }
        if (r < 100 || r % 100 == 0) {
            return head + U" e " + pt_int_to_words(r);
        }
        return head + U" " + pt_int_to_words(r);
    }
    if (n < 1000000000) {
        i128 q = n / 1000000, r = n % 1000000;
        u32 head = q == 1 ? u32(U"um milhão") : pt_int_to_words(q) + U" milhões";
        return r == 0 ? head : head + U" " + pt_int_to_words(r);
    }
    if (n < i128(1000000000000LL)) {
        i128 q = n / 1000000000, r = n % 1000000000;
        u32 head = q == 1 ? u32(U"um bilhão") : pt_int_to_words(q) + U" bilhões";
        return r == 0 ? head : head + U" " + pt_int_to_words(r);
    }
    return pt_digits_to_words(U(n.to_string()));
}

u32 pt_decimal_to_words(const u32& num_s) {
    SplitNum sn = pt_split_num(num_s);
    u32 head = sn.ip.empty() ? u32(U"zero") : pt_int_to_words(parse_i128_or(sn.ip));
    u32 val;
    if (sn.fp) {
        const u32& fp = *sn.fp;
        u32 tail = (fp.size() <= 2 && !starts_with(fp, U"0")) ? pt_int_to_words(parse_i128_or(fp))
                                                                : pt_digits_to_words(fp);
        val = head + U" vírgula " + tail;
    } else {
        val = head;
    }
    return sn.neg ? U"menos " + val : val;
}

u32 normalize_pt(const u32& text) {
    const PtTables& t = pt_tables();
    const HardTextLang& cfg = pt_hard_cfg();

    u32 s = normalize_unicode_minus(text);
    s = normalize_web_files_versions(s, cfg);
    s = normalize_numeric_dates(s, cfg, false);

    // `nº 7`, `nº 773102`, `nº 3B` before long-ID pass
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
                    return U"número " + pt_digits_to_words(body);
                }
                return U"número " + pt_int_to_words(parse_i128_or(body));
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
            return pt_int_to_words(parse_i128_or(c.str(in, 1))) + U" a " + pt_int_to_words(parse_i128_or(c.str(in, 2))) +
                   U" horas";
        });
    }
    {
        const u32 in = s;
        s = t.re_dur_hm.replace_all(in, [&](const Match& c) {
            i128 h = parse_i128_or(c.str(in, 1)), m = parse_i128_or(c.str(in, 2));
            u32 hw = pt_hours(h);
            if (m == 0) {
                return hw;
            }
            return hw + U" e " + pt_int_to_words(m);
        });
    }
    {
        const u32 in = s;
        s = t.re_bare_h.replace_all(in, [&](const Match& c) { return pt_hours(parse_i128_or(c.str(in, 1))); });
    }
    {
        const u32 in = s;
        s = t.re_colon_range.replace_all(in, [&](const Match& c) {
            return pt_speak_time(parse_i128_or(c.str(in, 1)), parse_i128_or(c.str(in, 2))) + U" às " +
                   pt_speak_time(parse_i128_or(c.str(in, 3)), parse_i128_or(c.str(in, 4)));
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
            [&](const Match& c) { return pt_speak_time(parse_i128_or(c.str(in, 1)), parse_i128_or(c.str(in, 2))); });
    }

    // BRL currency range (`R$ 40-60`) BEFORE numeric ranges so `R$` isn't orphaned
    {
        const u32 in = s;
        s = t.re_brl_range.replace_all(in, [&](const Match& c) {
            return pt_decimal_to_words(c.str(in, 1)) + U" a " + pt_decimal_to_words(c.str(in, 2)) + U" reais";
        });
    }

    // Numeric ranges & fractions/math
    s = normalize_numeric_ranges(s, U"a", false, pt_decimal_to_words);
    static const MathFracWords PT_MATH = {"e meio",
                                          "meio",
                                          "um quarto",
                                          "três quartos",
                                          "um terço",
                                          "dois terços",
                                          "mais",
                                          "menos",
                                          "vezes",
                                          "por",
                                          "igual a",
                                          "mais ou menos",
                                          "maior ou igual a",
                                          "menor ou igual a"};
    s = normalize_fractions_and_math(s, PT_MATH, true);

    // Currencies (R$ before $!)
    auto prev_ok = [](const u32& src, size_t st, size_t) {
        return !some_and(prev_char(src, st), is_latin_alnum_or_slash);
    };
    {
        const u32 in = s;
        s = replace_bounded(t.re_brl, in, prev_ok, [&](const Match& c) {
            return pt_currency_to_words(c.str(in, 1) + c.str(in, 2), U"real", U"reais", U"centavo", U"centavos");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_euro, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(1) ? c.str(in, 1) : c.str(in, 2) + c.str(in, 3);
            return pt_currency_to_words(num, U"euro", U"euros", U"cêntimo", U"cêntimos");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_dollar, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(2) ? c.str(in, 1) + c.str(in, 2) : c.str(in, 3);
            return pt_currency_to_words(num, U"dólar", U"dólares", U"centavo", U"centavos");
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_pound, in, prev_ok, [&](const Match& c) {
            u32 num = c.has(2) ? c.str(in, 1) + c.str(in, 2) : c.str(in, 3);
            return pt_currency_to_words(num, U"libra", U"libras", U"penny", U"pence");
        });
    }

    // Percentages & ordinals
    {
        const u32 in = s;
        s = replace_bounded(t.re_percent, in, prev_ok,
                            [&](const Match& c) { return pt_decimal_to_words(c.str(in, 1)) + U" por cento"; });
    }
    {
        const u32 in = s;
        s = t.re_ordinal.replace_all(in, [&](const Match& c) {
            uint32_t n = parse_u32_or(c.str(in, 1), 0);
            bool fem = c.str(in, 2) == U"ª";
            auto o = pt_ordinal_to_words(n, fem);
            return o ? *o : pt_int_to_words(i128((long long)n));
        });
    }

    // Units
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
                SplitNum sn = pt_split_num(num_s);
                bool is_one = !sn.fp && sn.ip == U"1";
                return pt_decimal_to_words(num_s) + U" " + (is_one ? sp.first : sp.second);
            });
    }
    {
        const u32 in = s;
        s = t.re_unit_standalone.replace_all(in, [&](const Match& c) {
            return eq_ignore_ascii_case(c.str(in, 1), U"km/h") ? u32(U"quilômetros por hora")
                                                                : u32(U"metros por segundo");
        });
    }

    // Gate/seat codes, model codes, 24/7 & abbreviations
    {
        const u32 in = s;
        s = t.re_gate_code.replace_all(in, [&](const Match& c) {
            if (c.has(2) && c.has(3)) {
                return c.str(in, 1) + U" " + cfg.letter_name(c.str(in, 2)[0]) + U" " +
                       pt_int_to_words(parse_i128_or(c.str(in, 3)));
            }
            return c.str(in, 1) + U" " + pt_int_to_words(parse_i128_or(c.str(in, 4))) + U" " +
                   cfg.letter_name(c.str(in, 5)[0]);
        });
    }
    s = normalize_short_model_codes(s, cfg);
    s = t.re_24_7.replace_all(u32(s), U"vinte e quatro por sete");
    for (const auto& ab : t.re_abbrevs) {
        s = ab.first->replace_all(u32(s), ab.second);
    }

    // Remaining numbers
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
                    return pt_decimal_to_words(c.str(in, 1) + U"," + c.str(in, 2));
                }
                return pt_decimal_to_words(c.str(in, 1));
            });
    }

    return collapse_ws(s);
}

} // namespace norm
} // namespace pokka_fe
