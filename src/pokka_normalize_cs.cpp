// pokka_normalize_cs.cpp -- Czech text normalizer: line-by-line port of
// bgub/pokka rust/pokka-core/src/normalizer/cs.rs (normalizer 5.0.2).
// Covers currencies (Kč, ,-, €, $, mld., mil.), percentages (including attached adjectival compounds like
// `5% šance` -> `pětiprocentní šance`), units & fractions, dates/times/decades/centuries, prepositional
// declension & ordinals, math/ratios, and codes/abbreviations (including bgub/pokka#3).

#include "pokka_normalize_internal.h"

#include <map>
#include <memory>
#include <stdexcept>

namespace pokka_fe {
namespace norm {

using namespace util;
using pokka_re::Match;
using pokka_re::Regex;

namespace {

const char32_t* const CS_ONES[] = {U"nula",    U"jedna",    U"dva",      U"tři",     U"čtyři",
                                   U"pět",     U"šest",     U"sedm",     U"osm",     U"devět",
                                   U"deset",   U"jedenáct", U"dvanáct",  U"třináct", U"čtrnáct",
                                   U"patnáct", U"šestnáct", U"sedmnáct", U"osmnáct", U"devatenáct"};
const char32_t* const CS_TENS[] = {U"",        U"deset",   U"dvacet",    U"třicet",   U"čtyřicet",
                                   U"padesát", U"šedesát", U"sedmdesát", U"osmdesát", U"devadesát"};
const char32_t* const CS_HUNDREDS[] = {U"",        U"sto",      U"dvě stě",  U"tři sta", U"čtyři sta",
                                       U"pět set", U"šest set", U"sedm set", U"osm set", U"devět set"};
const char32_t* const CS_MONTHS_GEN[] = {U"",       U"ledna",     U"února",    U"března", U"dubna",
                                         U"května", U"června",    U"července", U"srpna",  U"září",
                                         U"října",  U"listopadu", U"prosince"};
const char* const CS_LETTERS[26] = {"á",  "bé", "cé", "dé", "é",          "ef",  "gé",      "há",  "í",
                                    "jé", "ká", "el", "em", "en",         "ó",   "pé",      "kvé", "er",
                                    "es", "té", "ú",  "vé", "dvojité vé", "iks", "ypsilon", "zet"};

enum class CsGender { Masc, Fem, Neut };
enum class CsCase { Nom, GenLoc, Dat, Ins };
enum class CsOrdForm { FemNom, GenMasc, LocNeut, FemIns, LocPlur };

u32 cs_digits_to_words(const u32& s) {
    std::vector<u32> parts;
    for (auto c : s) {
        if (pokka_uc::is_ascii_digit(c)) {
            parts.push_back(CS_ONES[c - '0']);
        }
    }
    return join(parts, U" ");
}

u32 cs_int_gender(const i128& n, CsGender gender, bool one_masc_jeden) {
    if (n == i128::min_value()) {
        return U(n.to_string());
    }
    if (n < 0) {
        return U"minus " + cs_int_gender(-n, gender, one_masc_jeden);
    }
    if (n == 1) {
        switch (gender) {
        case CsGender::Masc:
            return one_masc_jeden ? U"jeden" : U"jedna";
        case CsGender::Fem:
            return U"jedna";
        default:
            return U"jedno";
        }
    }
    if (n == 2) {
        return gender == CsGender::Masc ? U"dva" : U"dvě";
    }
    if (n < 20) {
        return CS_ONES[n.idx()];
    }
    if (n < 100) {
        i128 q = n / 10, r = n % 10;
        if (r == 0) {
            return CS_TENS[q.idx()];
        }
        u32 rw;
        if (r == 1) {
            if (gender == CsGender::Masc && one_masc_jeden) {
                rw = U"jeden";
            } else if (gender == CsGender::Neut) {
                rw = U"jedno";
            } else {
                rw = U"jedna";
            }
        } else if (r == 2) {
            rw = gender == CsGender::Masc ? U"dva" : U"dvě";
        } else {
            rw = CS_ONES[r.idx()];
        }
        return u32(CS_TENS[q.idx()]) + U" " + rw;
    }
    if (n < 1000) {
        i128 q = n / 100, r = n % 100;
        if (r == 0) {
            return CS_HUNDREDS[q.idx()];
        }
        return u32(CS_HUNDREDS[q.idx()]) + U" " + cs_int_gender(r, gender, one_masc_jeden);
    }
    if (n < 1000000) {
        i128 q = n / 1000, r = n % 1000;
        u32 head;
        if (q == 1) {
            head = U"tisíc";
        } else if (q >= 2 && q <= 4) {
            head = cs_int_gender(q, CsGender::Masc, true) + U" tisíce";
        } else {
            head = cs_int_gender(q, CsGender::Masc, true) + U" tisíc";
        }
        return r == 0 ? head : head + U" " + cs_int_gender(r, gender, one_masc_jeden);
    }
    if (n < 1000000000) {
        i128 q = n / 1000000, r = n % 1000000;
        u32 head;
        if (q == 1) {
            head = U"milion";
        } else if (q >= 2 && q <= 4) {
            head = cs_int_gender(q, CsGender::Masc, true) + U" miliony";
        } else {
            head = cs_int_gender(q, CsGender::Masc, true) + U" milionů";
        }
        return r == 0 ? head : head + U" " + cs_int_gender(r, gender, one_masc_jeden);
    }
    if (n < i128(1000000000000LL)) {
        i128 q = n / 1000000000, r = n % 1000000000;
        u32 head;
        if (q == 1) {
            head = U"miliarda";
        } else if (q >= 2 && q <= 4) {
            head = cs_int_gender(q, CsGender::Fem, false) + U" miliardy";
        } else {
            head = cs_int_gender(q, CsGender::Fem, false) + U" miliard";
        }
        return r == 0 ? head : head + U" " + cs_int_gender(r, gender, one_masc_jeden);
    }
    return cs_digits_to_words(U(n.to_string()));
}

u32 cs_int_case(const i128& n, CsCase cs_case) {
    if (cs_case == CsCase::Nom || n < 0) {
        return cs_int_to_words(n);
    }
    if (n == 1) {
        return cs_case == CsCase::GenLoc ? U"jednoho" : cs_case == CsCase::Dat ? U"jednomu" : U"jedním";
    }
    if (n == 2) {
        return cs_case == CsCase::GenLoc ? U"dvou" : U"dvěma";
    }
    if (n == 3) {
        return cs_case == CsCase::GenLoc ? U"tří" : cs_case == CsCase::Dat ? U"třem" : U"třemi";
    }
    if (n == 4) {
        return cs_case == CsCase::GenLoc ? U"čtyř" : cs_case == CsCase::Dat ? U"čtyřem" : U"čtyřmi";
    }
    if (n == 5) {
        return U"pěti";
    }
    if (n == 6) {
        return U"šesti";
    }
    if (n == 7) {
        return U"sedmi";
    }
    if (n == 8) {
        return U"osmi";
    }
    if (n == 9) {
        return U"devíti";
    }
    if (n == 10) {
        return U"deseti";
    }
    if (n >= 11 && n <= 19) {
        return u32(CS_ONES[n.idx()]) + U"i";
    }
    if (n == 20) {
        return U"dvaceti";
    }
    if (n == 30) {
        return U"třiceti";
    }
    if (n == 40) {
        return U"čtyřiceti";
    }
    if (n == 50) {
        return U"padesáti";
    }
    if (n == 60) {
        return U"šedesáti";
    }
    if (n == 70) {
        return U"sedmdesáti";
    }
    if (n == 80) {
        return U"osmdesáti";
    }
    if (n == 90) {
        return U"devadesáti";
    }
    if (n >= 21 && n <= 99) {
        i128 q = n / 10, r = n % 10;
        return cs_int_case(q * 10, cs_case) + U" " + cs_int_case(r, cs_case);
    }
    if (n == 100) {
        return U"sto";
    }
    if (n % 1000 == 0 && n < 1000000) {
        i128 q = n / 1000;
        const char32_t* suf = cs_case == CsCase::Dat ? U"tisícům" : cs_case == CsCase::Ins ? U"tisíci" : U"tisíc";
        if (q == 1) {
            return suf;
        }
        if (q == 0) {
            // n == 0 in an oblique case: upstream recurses into cs_int_case(0, case) forever and the Rust
            // process dies of a stack overflow (pokka._native segfaults on e.g. "Ke 0 domům", "x = 0").
            // There is no output to match; fail loudly instead of overflowing the C++ stack.
            throw std::runtime_error("pokka normalizer (cs): cs_int_case(0) recurses without bound upstream "
                                     "(Rust stack overflow); input has no defined normalization");
        }
        return cs_int_case(q, cs_case) + U" " + suf;
    }
    return cs_int_to_words(n);
}

// Compounding prefix for Czech attached adjectives (`5%` -> `pětiprocentní`, `20m` -> `dvacetimetrový`).
std::optional<u32> cs_compound_stem(uint32_t n) {
    static const std::map<uint32_t, const char32_t*> m = {
        {1, U"jedno"},        {2, U"dvou"},       {3, U"tří"},         {4, U"čtyř"},         {5, U"pěti"},
        {6, U"šesti"},        {7, U"sedmi"},      {8, U"osmi"},        {9, U"devíti"},       {10, U"deseti"},
        {11, U"jedenácti"},   {12, U"dvanácti"},  {13, U"třinácti"},   {14, U"čtrnácti"},    {15, U"patnácti"},
        {16, U"šestnácti"},   {17, U"sedmnácti"}, {18, U"osmnácti"},   {19, U"devatenácti"}, {20, U"dvaceti"},
        {25, U"pětadvaceti"}, {30, U"třiceti"},   {40, U"čtyřiceti"},  {50, U"padesáti"},    {60, U"šedesáti"},
        {70, U"sedmdesáti"},  {80, U"osmdesáti"}, {90, U"devadesáti"}, {100, U"sto"},
    };
    auto it = m.find(n);
    if (it == m.end()) {
        return std::nullopt;
    }
    return u32(it->second);
}

u32 cs_ordinal(uint32_t n, CsOrdForm form) {
    // Soft stems (`první`, `třetí`, `tisící`) vs hard stems (`druhý`, `čtvrtý`, `pátý`, ...)
    if (n == 1 || n == 3) {
        u32 base = n == 1 ? U"prvn" : U"třet";
        switch (form) {
        case CsOrdForm::FemNom:
        case CsOrdForm::FemIns:
            return base + U"í";
        case CsOrdForm::GenMasc:
            return base + U"ího";
        case CsOrdForm::LocNeut:
            return base + U"ím";
        default:
            return base + U"ích";
        }
    }
    static const std::map<uint32_t, const char32_t*> hard = {
        {2, U"druh"},     {4, U"čtvrt"},       {5, U"pát"},        {6, U"šest"},      {7, U"sedm"},
        {8, U"osm"},      {9, U"devát"},       {10, U"desát"},     {11, U"jedenáct"}, {12, U"dvanáct"},
        {13, U"třináct"}, {14, U"čtrnáct"},    {15, U"patnáct"},   {16, U"šestnáct"}, {17, U"sedmnáct"},
        {18, U"osmnáct"}, {19, U"devatenáct"}, {20, U"dvacát"},    {30, U"třicát"},   {40, U"čtyřicát"},
        {50, U"padesát"}, {60, U"šedesát"},    {70, U"sedmdesát"}, {80, U"osmdesát"}, {90, U"devadesát"},
    };
    if ((n >= 21 && n <= 29) || n == 31) {
        uint32_t tens = (n / 10) * 10;
        uint32_t ones = n % 10;
        return cs_ordinal(tens, form) + U" " + cs_ordinal(ones, form);
    }
    auto it = hard.find(n);
    if (it != hard.end()) {
        const char32_t* suf;
        switch (form) {
        case CsOrdForm::FemNom:
            suf = U"á";
            break;
        case CsOrdForm::GenMasc:
            suf = U"ého";
            break;
        case CsOrdForm::LocNeut:
            suf = U"ém";
            break;
        case CsOrdForm::FemIns:
            suf = U"ou";
            break;
        default:
            suf = U"ých";
            break;
        }
        return u32(it->second) + suf;
    }
    return cs_int_to_words(i128((long long)n));
}

// Czech plural selection for integer `n`: (1, 2..=4, 0 or 5+)
const u32& cs_plural(const i128& n, const u32& one, const u32& few, const u32& many) {
    i128 a = n.abs();
    if (a == 1) {
        return one;
    }
    if (a >= 2 && a <= 4) {
        return few;
    }
    return many;
}

u32 cs_format_date(uint32_t day, uint32_t month, const long long* year, const u32&) {
    u32 d_w = cs_ordinal(day, CsOrdForm::GenMasc);
    u32 m_w = month < 13 ? u32(CS_MONTHS_GEN[month]) : u32();
    if (year) {
        return d_w + U" " + m_w + U" " + cs_int_to_words(i128(*year));
    }
    return d_w + U" " + m_w;
}

const char* const CS_DIGITS[10] = {"nula", "jedna", "dva", "tři", "čtyři", "pět", "šest", "sedm", "osm", "devět"};

const HardTextLang& cs_hard_cfg() {
    static const HardTextLang cfg = {
        "tečka",
        "tečka",
        "lomeno",
        "zavináč",
        "pomlčka",
        "podtržítko",
        "dvojtečka",
        "plus",
        "číslo",
        CS_DIGITS,
        {U"dne", U"od", U"do", U"ke", U"k", U"před", U"po", U"v", U"ve", U"na"},
        {U"tel", U"telefon", U"volejte", U"číslo"},
        cs_int_to_words,
        cs_format_date,
        CS_LETTERS,
    };
    return cfg;
}

std::optional<uint32_t> cs_roman_to_u32(const u32& s) {
    static const std::map<u32, uint32_t> m = {
        {U"I", 1},  {U"II", 2}, {U"III", 3}, {U"IV", 4},   {U"V", 5},    {U"VI", 6},  {U"VII", 7},  {U"VIII", 8},
        {U"IX", 9}, {U"X", 10}, {U"XI", 11}, {U"XII", 12}, {U"XIV", 14}, {U"XV", 15}, {U"XVI", 16},
    };
    auto it = m.find(s);
    if (it == m.end()) {
        return std::nullopt;
    }
    return it->second;
}

// char::to_uppercase for the first letter of a cs_ordinal() word (ASCII, Latin-1, Latin Extended-A)
u32 upper_first(const u32& w) {
    if (w.empty()) {
        return w;
    }
    u32 o = w;
    uint32_t c = o[0];
    if (pokka_uc::is_ascii_lower(c)) {
        c -= 32;
    } else if (c >= 0xE0 && c <= 0xFE && c != 0xF7) {
        c -= 0x20;
    } else if (c >= 0x100 && c <= 0x17F && pokka_uc::simple_fold(c - 1) == c && c != 0x131 && c != 0x138 &&
               c != 0x149 && c != 0x17F) {
        c -= 1; // Latin Extended-A upper/lower pairs: upper folds to lower
    }
    o[0] = c;
    return o;
}

struct CsUnit {
    u32 one, few, many, dec_gen;
    CsGender gender;
};

struct CsTables {
    std::map<u32, CsUnit> units;
    Regex re_tel{R"((?i)\bTel\.\s*(\d{3})\s+(\d{3})\s+(\d{3})\b)"};
    Regex re_psc{R"(\bPSČ\s+(\d{3})\s+(\d{2})\b)"};
    Regex re_paragraf{R"(§\s*(\d+)(?:\s+odst\.\s*(\d+))?)"};
    Regex re_cislo{R"((?i)\bč\.\s*(\d+)\b)"};
    Regex re_spaced_date_full{R"(\b([1-9]|[12]\d|3[01])\.\s*([1-9]|1[0-2])\.\s*((?:19|20)\d{2})\b)"};
    Regex re_date_range{R"((?i)\b(od)\s+([1-9]|[12]\d|3[01])\.\s+(do)\s+([1-9]|[12]\d|3[01])\.\s*([1-9]|1[0-2])\.)"};
    Regex re_decade{R"(\b([2-9]0)\.\s*(letech|léta|let)\b)"};
    Regex re_pol_stol{R"(\b([12])\.\s*pol\.\s*(\d{1,2})\.\s*stol\.)"};
    Regex re_stol{R"(\b(\d{1,2})\.\s*stol\.)"};
    Regex re_hour_ord_pair{R"((?i)\b(mezi)\s+([1-9]|1\d|2[0-4])\.\s+a\s+([1-9]|1\d|2[0-4])\.\s+(hodinou)\b)"};
    Regex re_day_tohoto{R"(\b([1-9]|[12]\d|3[01])\.\s+(tohoto|příštího|minulého)\s+(měsíce)\b)"};
    Regex re_ord_miste{R"((?i)\b(na|v|ve|o|při)\s+([1-9]|[12]\d|3[01])\.\s+(místě|patře|kole|dni|roce)\b)"};
    Regex re_ord_fem_noun{R"(\b([1-9]|1\d|20)\.\s+(světová|třída|část|polovina|liga|čtvrtina)\b)"};
    Regex re_royal_roman{
        R"((?i)\b(Karla|Jana|Václava|Jiřího|Petra|Františka|Josefa|Ludvíka|Rudolfa|Ferdinanda|Alžběty|Jindřicha)\s+(I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIV|XV|XVI)\.)"};
    Regex re_24_7{R"(\b24/7\b)"};
    Regex re_ratio_map;
    Regex re_div_eq{R"(\b(\d+)\s*:\s*(\d+)\s*=\s*(\d+)\b)"};
    Regex re_sqrt_eq{R"(√(\d+)(?:\s*=\s*(\d+))?)"};
    Regex re_pi_r2_eq{R"(π([a-zA-Z])²(?:\s*=\s*(\d+))?)"};
    Regex re_pow_neg{R"(\b(\d+)⁻([¹²³⁴⁵⁶⁷⁸⁹]))"};
    Regex re_pow_pos{R"(\b(\d+)([²³]))"};
    Regex re_cmp_num{R"(\b([a-zA-Z])\s*(≥|≤)\s*(\d+)\b)"};
    Regex re_math_eq{R"(\s*=\s*(\d+)\b)"};
    Regex re_math_add{R"(\b(\d+)\s+\+\s+(\d+)\b)"};
    Regex re_pm{R"(±\s*(\d+))"};
    Regex re_pi_approx{R"(π\s*≈\s*(\d+(?:,\d+)?))"};
    Regex re_house_slash{R"(\b(\d{1,4})/(\d{1,3})\b)"};
    Regex re_score_colon{R"(\b(\d{1,2}):(\d)\b)"};
    Regex re_colon_time{R"(\b([01]?\d|2[0-3]):([0-5]\d)\b)"};
    Regex re_hour_range{R"(\b([01]?\d|2[0-3])\s*[-–—]\s*([01]?\d|2[0-3])\s*h\b)"};
    Regex re_dur_hm{R"(\b(\d{1,2})\s*h\s*([0-5]?\d)\s*min\b)"};
    Regex re_kc_per_kwh;
    Regex re_mld_kc;
    Regex re_mil_usd;
    Regex re_kc_dash;
    Regex re_kc;
    Regex re_eur;
    Regex re_usd;
    Regex re_pct_attached{R"(\b(\d{1,3})%\s+([a-zA-Zá-žÁ-Ž]))"};
    Regex re_pct;
    Regex re_attached_unit_adj{R"(\b(\d{1,3})(m|V|GB|MB|TB)\s+([a-zA-Zá-žÁ-Ž]+))"};
    Regex re_half_unit{R"(\b(\d+),5\s*(l|km|kg|m|hodin\w*)\b)"};
    Regex re_num_unit;
    Regex re_mult_x{R"(\b(\d+(?:,\d+)?)×)"};
    Regex re_one_of_n{R"(\b1\s+z\s+(\d+)\b)"};
    Regex re_prep_num{R"((?i)\b(s|se|k|ke|bez|o|z|ze|před|mezi)\s+(\d{1,3})\b)"};
    Regex re_alnum_codes{R"(\b(5G|4G|3G|3D|2D|4K|8K)\b)"};
    Regex re_3_plus_kk{R"((?i)\b(\d)\+kk\b)"};
    Regex re_chem{R"(\b(CO₂|H₂O|CO2|H2O))"};
    Regex re_single_letter_num{R"(\b([A-Z])(\d{1,2})\b)"};
    std::vector<std::pair<std::unique_ptr<Regex>, u32>> re_abbrevs;
    Regex re_num;

    static std::string ip() { return R"((?:\d{1,3}(?:[ \u{00a0}]\d{3})+|\d+))"; }

    CsTables()
        : re_ratio_map(R"(\b(\d+)\s+:\s+()" + ip() + R"()\b)"), re_kc_per_kwh("(" + ip() + R"((?:,\d+)?)\s*Kč/kWh\b)"),
          re_mld_kc("(" + ip() + R"((?:,\d+)?)\s*mld\.\s*Kč)"),
          re_mil_usd("(" + ip() + R"((?:,\d+)?)\s*mil\.\s*(Kč|€|\$))"), re_kc_dash("(" + ip() + "),-"),
          re_kc("(-?" + ip() + R"((?:,\d+)?)\s*Kč)"), re_eur("(-?" + ip() + R"((?:,\d+)?)\s*€)"),
          re_usd("(-?" + ip() + R"((?:,\d+)?)\s*\$)"), re_pct("(-?" + ip() + R"((?:,\d+)?)\s*%)"),
          re_num_unit(
              "(-?" + ip() +
              R"((?:,\d+)?)\s*(km/h|m/s²|m/s|°C|℃|°|m²|m³|kWh|GHz|MHz|kHz|Hz|TB|GB|MB|KB|ms|km|cm|mm|kg|mg|ml|kW|dB|m|g|l|V))"),
          re_num("(-?" + ip() + R"()(?:,(\d+))?)") {
        const CsGender M = CsGender::Masc, F = CsGender::Fem;
        // a table built once, after the regexes above
        // cppcheck-suppress useInitializationList
        units = {
            {U"°C", {U"stupeň Celsia", U"stupně Celsia", U"stupňů Celsia", U"stupně Celsia", M}},
            {U"℃", {U"stupeň Celsia", U"stupně Celsia", U"stupňů Celsia", U"stupně Celsia", M}},
            {U"°", {U"stupeň", U"stupně", U"stupňů", U"stupně", M}},
            {U"km/h", {U"kilometr v hodině", U"kilometry v hodině", U"kilometrů v hodině", U"kilometru v hodině", M}},
            {U"m/s²",
             {U"metr za sekundu na druhou", U"metry za sekundu na druhou", U"metrů za sekundu na druhou",
              U"metru za sekundu na druhou", M}},
            {U"m/s", {U"metr za sekundu", U"metry za sekundu", U"metrů za sekundu", U"metru za sekundu", M}},
            {U"m²", {U"metr čtvereční", U"metry čtvereční", U"metrů čtverečních", U"metru čtverečního", M}},
            {U"m³", {U"metr krychlový", U"metry krychlové", U"metrů krychlových", U"metru krychlového", M}},
            {U"kWh", {U"kilowatthodina", U"kilowatthodiny", U"kilowatthodin", U"kilowatthodiny", F}},
            {U"GHz", {U"gigahertz", U"gigahertzy", U"gigahertzů", U"gigahertzu", M}},
            {U"MHz", {U"megahertz", U"megahertzy", U"megahertzů", U"megahertzu", M}},
            {U"kHz", {U"kilohertz", U"kilohertzy", U"kilohertzů", U"kilohertzu", M}},
            {U"Hz", {U"hertz", U"hertzy", U"hertzů", U"hertzu", M}},
            {U"TB", {U"terabajt", U"terabajty", U"terabajtů", U"terabajtu", M}},
            {U"GB", {U"gigabajt", U"gigabajty", U"gigabajtů", U"gigabajtu", M}},
            {U"MB", {U"megabajt", U"megabajty", U"megabajtů", U"megabajtu", M}},
            {U"KB", {U"kilobajt", U"kilobajty", U"kilobajtů", U"kilobajtu", M}},
            {U"ms", {U"milisekunda", U"milisekundy", U"milisekund", U"milisekundy", F}},
            {U"km", {U"kilometr", U"kilometry", U"kilometrů", U"kilometru", M}},
            {U"cm", {U"centimetr", U"centimetry", U"centimetrů", U"centimetru", M}},
            {U"mm", {U"milimetr", U"milimetry", U"milimetrů", U"milimetru", M}},
            {U"kg", {U"kilogram", U"kilogramy", U"kilogramů", U"kilogramu", M}},
            {U"mg", {U"miligram", U"miligramy", U"miligramů", U"miligramu", M}},
            {U"ml", {U"mililitr", U"mililitry", U"mililitrů", U"mililitru", M}},
            {U"kW", {U"kilowatt", U"kilowatty", U"kilowattů", U"kilowattu", M}},
            {U"dB", {U"decibel", U"decibely", U"decibelů", U"decibelu", M}},
            {U"m", {U"metr", U"metry", U"metrů", U"metru", M}},
            {U"g", {U"gram", U"gramy", U"gramů", U"gramu", M}},
            {U"l", {U"litr", U"litry", U"litrů", U"litru", M}},
            {U"V", {U"volt", U"volty", U"voltů", U"voltu", M}},
        };
        const std::pair<const char*, const char32_t*> abbrevs[] = {
            {R"(\bnapř\.)", U"například"}, {R"(\bNapř\.)", U"Například"}, {R"(\bTzv\.)", U"Takzvaná"},
            {R"(\btzv\.)", U"takzvaná"},   {R"(\bodst\.)", U"odstavec"},  {R"(\bTel\.)", U"telefon"},
            {R"(\btel\.)", U"telefon"},    {R"(\bPSČ\b)", U"pé es čé"},
        };
        for (const auto& a : abbrevs) {
            re_abbrevs.emplace_back(std::make_unique<Regex>(a.first), u32(a.second));
        }
    }
};

const CsTables& cs_tables() {
    static const CsTables t;
    return t;
}

u32 cs_speak_money(const u32& num_s, const u32& one, const u32& few, const u32& many, CsGender g, bool jeden,
                   bool with_cents) {
    bool neg = starts_with(num_s, U"-");
    u32 pref = neg ? U"minus " : U"";
    u32 body = strip_space_seps(trim_start_matches(num_s, U"+-"));
    u32 ip, fp;
    if (split_once(body, ',', ip, fp)) {
        i128 n_int = parse_i128_or(ip);
        i128 sub = parse_i128_or(fp);
        const u32& unit = cs_plural(n_int, one, few, many);
        u32 int_w = cs_int_gender(n_int, g, jeden);
        if (sub == 0) {
            return pref + int_w + U" " + unit;
        }
        if (!with_cents) {
            return pref + int_w + U" " + unit + U" " + cs_int_to_words(sub);
        }
        static const u32 c1 = U"cent", c2 = U"centy", c5 = U"centů";
        return pref + int_w + U" " + unit + U" " + cs_int_to_words(sub) + U" " + cs_plural(sub, c1, c2, c5);
    }
    i128 n_int = parse_i128_or(body);
    return pref + cs_int_gender(n_int, g, jeden) + U" " + cs_plural(n_int, one, few, many);
}

u32 cs_speak_kc(const u32& num_s) {
    static const u32 a = U"koruna", b = U"koruny", c = U"korun";
    return cs_speak_money(num_s, a, b, c, CsGender::Fem, false, false);
}
u32 cs_speak_eur(const u32& num_s) {
    static const u32 a = U"euro", b = U"eura", c = U"eur";
    return cs_speak_money(num_s, a, b, c, CsGender::Neut, false, true);
}
u32 cs_speak_usd(const u32& num_s) {
    static const u32 a = U"dolar", b = U"dolary", c = U"dolarů";
    return cs_speak_money(num_s, a, b, c, CsGender::Masc, true, true);
}

} // namespace

u32 cs_int_to_words(const i128& n) {
    return cs_int_gender(n, CsGender::Masc, false);
}

// Czech decimal: `1,5` -> `jedna celá pět`, `0,25` -> `nula celá dvacet pět`, `5,8` -> `pět celých osm`.
u32 cs_decimal_to_words(const u32& num_s) {
    bool neg = starts_with(num_s, U"-");
    u32 body = strip_space_seps(trim_start_matches(num_s, U"+-"));
    uint32_t sep = contains(body, U',') ? ',' : contains(body, U'.') ? '.' : 0;
    u32 val;
    if (sep) {
        u32 ip, fp;
        split_once(body, sep, ip, fp);
        i128 n_int = ip.empty() ? i128(0) : parse_i128_or(ip);
        u32 head;
        const char32_t* cela;
        if (n_int == 0) {
            head = U"nula";
            cela = U"celá";
        } else if (n_int == 1) {
            head = U"jedna";
            cela = U"celá";
        } else if (n_int == 2) {
            head = U"dvě";
            cela = U"celé";
        } else if (n_int == 3 || n_int == 4) {
            head = cs_int_to_words(n_int);
            cela = U"celé";
        } else {
            head = cs_int_to_words(n_int);
            cela = U"celých";
        }
        u32 tail =
            (fp.size() <= 2 && !starts_with(fp, U"0")) ? cs_int_to_words(parse_i128_or(fp)) : cs_digits_to_words(fp);
        val = head + U" " + cela + U" " + tail;
    } else {
        val = cs_int_to_words(parse_i128_or(body));
    }
    return neg ? U"minus " + val : val;
}

u32 normalize_cs(const u32& text) {
    const CsTables& t = cs_tables();
    const HardTextLang& cfg = cs_hard_cfg();

    // 0. Unicode minus, fractions ½/¼/¾, URLs/emails/filenames/versions
    u32 s = normalize_unicode_minus(text);
    s = replace_all_str(s, U"½", U"půl");
    s = replace_all_str(s, U"¼", U"čtvrt");
    s = replace_all_str(s, U"¾", U"tři čtvrtiny");
    s = replace_all_str(s, U"⅓", U"třetina");
    s = replace_all_str(s, U"⅔", U"dvě třetiny");
    s = normalize_web_files_versions(s, cfg);

    // 1. Czech-specific phone (`Tel. 777 123 456`), postal code (`PSČ 110 00`), `§ 12 odst. 3`, `č. 5`
    auto I = [](const Match& c, const u32& in, size_t g, const i128& dflt = 0) {
        return parse_i128_or(c.str(in, g), dflt);
    };
    {
        const u32 in = s;
        s = t.re_tel.replace_all(in, [&](const Match& c) {
            return U"telefon " + cs_int_to_words(I(c, in, 1)) + U", " + cs_int_to_words(I(c, in, 2)) + U", " +
                   cs_int_to_words(I(c, in, 3));
        });
    }
    {
        const u32 in = s;
        s = t.re_psc.replace_all(in, [&](const Match& c) {
            u32 p1 = cs_int_to_words(I(c, in, 1));
            u32 g2 = c.str(in, 2);
            u32 p2 = starts_with(g2, U"0") ? cs_digits_to_words(g2) : cs_int_to_words(I(c, in, 2));
            return U"pé es čé " + p1 + U" " + p2;
        });
    }
    {
        const u32 in = s;
        s = t.re_paragraf.replace_all(in, [&](const Match& c) {
            u32 p = cs_int_to_words(I(c, in, 1));
            if (c.has(2)) {
                return U"paragraf " + p + U", odstavec " + cs_int_to_words(I(c, in, 2));
            }
            return U"paragraf " + p;
        });
    }
    {
        const u32 in = s;
        s = t.re_cislo.replace_all(in, [&](const Match& c) {
            u32 d = c.str(in, 1);
            if (d.size() >= 5 || (d.size() >= 2 && d[0] == '0')) {
                return U"číslo " + cs_digits_to_words(d);
            }
            return U"číslo " + cs_int_to_words(parse_i128_or(d));
        });
    }

    // 2. Spaced Czech dates (`1. 5. 2024`, `Od 3. do 7. 6.`), decades, centuries, ordinal hours/places/royals
    {
        const u32 in = s;
        s = t.re_spaced_date_full.replace_all(in, [&](const Match& c) {
            uint32_t d = parse_u32_or(c.str(in, 1), 1), m = parse_u32_or(c.str(in, 2), 1);
            long long y = I(c, in, 3, 2000).to_ll();
            return cs_format_date(d, m, &y, U"");
        });
    }
    {
        const u32 in = s;
        s = t.re_date_range.replace_all(in, [&](const Match& c) {
            uint32_t d1 = parse_u32_or(c.str(in, 2), 1), d2 = parse_u32_or(c.str(in, 4), 1);
            uint32_t m = parse_u32_or(c.str(in, 5), 1);
            u32 mw = m < 13 ? u32(CS_MONTHS_GEN[m]) : u32();
            return c.str(in, 1) + U" " + cs_ordinal(d1, CsOrdForm::GenMasc) + U" " + c.str(in, 3) + U" " +
                   cs_ordinal(d2, CsOrdForm::GenMasc) + U" " + mw;
        });
    }
    s = normalize_numeric_dates(s, cfg, false);

    {
        const u32 in = s;
        s = t.re_decade.replace_all(in, [&](const Match& c) {
            uint32_t n = parse_u32_or(c.str(in, 1), 90);
            return cs_ordinal(n, CsOrdForm::LocPlur) + U" " + c.str(in, 2);
        });
    }
    {
        const u32 in = s;
        s = t.re_pol_stol.replace_all(in, [&](const Match& c) {
            uint32_t p = parse_u32_or(c.str(in, 1), 1), st = parse_u32_or(c.str(in, 2), 19);
            u32 pw = p == 1 ? U"první" : U"druhé";
            return pw + U" polovině " + cs_ordinal(st, CsOrdForm::GenMasc) + U" století";
        });
    }
    {
        const u32 in = s;
        s = t.re_stol.replace_all(in, [&](const Match& c) {
            uint32_t st = parse_u32_or(c.str(in, 1), 19);
            return cs_ordinal(st, CsOrdForm::GenMasc) + U" století";
        });
    }
    {
        const u32 in = s;
        s = t.re_hour_ord_pair.replace_all(in, [&](const Match& c) {
            uint32_t h1 = parse_u32_or(c.str(in, 2), 1), h2 = parse_u32_or(c.str(in, 3), 2);
            return c.str(in, 1) + U" " + cs_ordinal(h1, CsOrdForm::FemIns) + U" a " +
                   cs_ordinal(h2, CsOrdForm::FemIns) + U" " + c.str(in, 4);
        });
    }
    {
        const u32 in = s;
        s = t.re_day_tohoto.replace_all(in, [&](const Match& c) {
            uint32_t d = parse_u32_or(c.str(in, 1), 1);
            return cs_ordinal(d, CsOrdForm::GenMasc) + U" " + c.str(in, 2) + U" " + c.str(in, 3);
        });
    }
    {
        const u32 in = s;
        s = t.re_ord_miste.replace_all(in, [&](const Match& c) {
            uint32_t n = parse_u32_or(c.str(in, 2), 1);
            return c.str(in, 1) + U" " + cs_ordinal(n, CsOrdForm::LocNeut) + U" " + c.str(in, 3);
        });
    }
    {
        const u32 in = s;
        s = t.re_ord_fem_noun.replace_all(in, [&](const Match& c) {
            uint32_t n = parse_u32_or(c.str(in, 1), 1);
            return cs_ordinal(n, CsOrdForm::FemNom) + U" " + c.str(in, 2);
        });
    }
    {
        const u32 in = s;
        s = t.re_royal_roman.replace_all(in, [&](const Match& c) {
            auto n = cs_roman_to_u32(c.str(in, 2));
            if (n) {
                return c.str(in, 1) + U" " + upper_first(cs_ordinal(*n, CsOrdForm::GenMasc));
            }
            return c.str(in, 0);
        });
    }

    // 3. Codes, phones, `24/7`, chemical formulas, `3+kk`, `5G`/`3D`, `A4`/`D1`
    s = normalize_codes_and_phones(s, cfg);
    s = normalize_zero_padded_hyphen_codes(s, cfg);
    s = t.re_24_7.replace_all(u32(s), U"dvacet čtyři sedm");
    {
        const u32 in = s;
        s = t.re_chem.replace_all(in, [&](const Match& c) {
            u32 k = c.str(in, 1);
            return (k == U"CO₂" || k == U"CO2") ? u32(U"cé ó dvě") : u32(U"há dvě ó");
        });
    }
    {
        const u32 in = s;
        s = t.re_3_plus_kk.replace_all(in,
                                       [&](const Match& c) { return cs_int_to_words(I(c, in, 1)) + U" plus ká ká"; });
    }
    {
        const u32 in = s;
        s = t.re_alnum_codes.replace_all(in, [&](const Match& c) {
            static const std::map<u32, const char32_t*> m = {
                {U"5G", U"pět gé"}, {U"4G", U"čtyři gé"}, {U"3G", U"tři gé"}, {U"3D", U"tři dé"},
                {U"2D", U"dva dé"}, {U"4K", U"čtyři ká"}, {U"8K", U"osm ká"},
            };
            u32 k = c.str(in, 1);
            auto it = m.find(k);
            return it != m.end() ? u32(it->second) : k;
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_single_letter_num, in,
            [](const u32& src, size_t st, size_t en) {
                auto bad = [](uint32_t c) { return pokka_uc::is_alphanumeric(c); };
                return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
            },
            [&](const Match& c) { return cfg.letter_name(c.str(in, 1)[0]) + U" " + cs_int_to_words(I(c, in, 2)); });
    }

    // 4. Math & ratios (from Issue #3)
    {
        const u32 in = s;
        s = t.re_pi_r2_eq.replace_all(in, [&](const Match& c) {
            u32 var = cfg.letter_name(c.str(in, 1)[0]);
            if (c.has(2)) {
                return U"pí " + var + U" na druhou se rovná " + cs_int_case(I(c, in, 2), CsCase::Dat);
            }
            return U"pí " + var + U" na druhou";
        });
    }
    {
        const u32 in = s;
        s = t.re_pi_approx.replace_all(
            in, [&](const Match& c) { return U"pí je přibližně " + cs_decimal_to_words(c.str(in, 1)); });
    }
    {
        const u32 in = s;
        s = t.re_div_eq.replace_all(in, [&](const Match& c) {
            return cs_int_to_words(I(c, in, 1)) + U" děleno " + cs_int_case(I(c, in, 2), CsCase::Ins) + U" se rovná " +
                   cs_int_case(I(c, in, 3), CsCase::Dat);
        });
    }
    {
        const u32 in = s;
        s = t.re_ratio_map.replace_all(in, [&](const Match& c) {
            i128 a = I(c, in, 1, 1);
            i128 b = parse_i128_or(strip_space_seps(c.str(in, 2)));
            return cs_int_to_words(a) + U" ku " + cs_int_case(b, CsCase::Dat);
        });
    }
    {
        const u32 in = s;
        s = t.re_sqrt_eq.replace_all(in, [&](const Match& c) {
            i128 a = I(c, in, 1);
            bool ze = a == 6 || a == 7 || a == 16 || a == 17 || (a >= 60 && a <= 79);
            u32 head = u32(U"odmocnina ") + (ze ? U"ze" : U"z") + U" " + cs_int_case(a, CsCase::GenLoc);
            if (c.has(2)) {
                return head + U" se rovná " + cs_int_case(I(c, in, 2), CsCase::Dat);
            }
            return head;
        });
    }
    {
        const u32 in = s;
        s = t.re_pow_neg.replace_all(in, [&](const Match& c) {
            u32 base = cs_int_to_words(I(c, in, 1));
            static const u32 sup = U"¹²³⁴⁵⁶⁷⁸";
            u32 e = c.str(in, 2);
            size_t p = sup.find(e[0]);
            uint32_t exp = p == u32::npos ? 9 : (uint32_t)p + 1;
            return base + U" na minus " + cs_ordinal(exp, CsOrdForm::FemIns);
        });
    }
    {
        const u32 in = s;
        s = t.re_pow_pos.replace_all(in, [&](const Match& c) {
            u32 base = cs_int_to_words(I(c, in, 1));
            return base + U" na " + (c.str(in, 2) == U"²" ? U"druhou" : U"třetí");
        });
    }
    {
        const u32 in = s;
        s = t.re_cmp_num.replace_all(in, [&](const Match& c) {
            u32 var = cfg.letter_name(c.str(in, 1)[0]);
            const char32_t* op = c.str(in, 2) == U"≥" ? U"je větší nebo rovno" : U"je menší nebo rovno";
            return var + U" " + op + U" " + cs_int_case(I(c, in, 3), CsCase::Dat);
        });
    }
    {
        const u32 in = s;
        s = t.re_math_add.replace_all(in, [&](const Match& c) {
            return cs_int_to_words(I(c, in, 1)) + U" plus " + cs_int_to_words(I(c, in, 2));
        });
    }
    {
        const u32 in = s;
        s = t.re_math_eq.replace_all(
            in, [&](const Match& c) { return U" se rovná " + cs_int_case(I(c, in, 1), CsCase::Dat); });
    }
    {
        const u32 in = s;
        s = t.re_pm.replace_all(in, [&](const Match& c) { return U"plus minus " + c.str(in, 1); });
    }

    // 5. Times, durations, house numbers (`Dlouhá 12/5`), scores (`3:2`)
    {
        const u32 in = s;
        s = t.re_hour_range.replace_all(in, [&](const Match& c) {
            return U"od " + cs_int_case(I(c, in, 1), CsCase::GenLoc) + U" do " +
                   cs_int_case(I(c, in, 2), CsCase::GenLoc) + U" hodin";
        });
    }
    {
        const u32 in = s;
        s = t.re_dur_hm.replace_all(in, [&](const Match& c) {
            i128 h = I(c, in, 1), m = I(c, in, 2);
            u32 hw, mw;
            if (h == 1) {
                hw = U"jednu hodinu";
            } else if (h >= 2 && h <= 4) {
                hw = cs_int_gender(h, CsGender::Fem, false) + U" hodiny";
            } else {
                hw = cs_int_to_words(h) + U" hodin";
            }
            if (m == 1) {
                mw = U"jednu minutu";
            } else if (m >= 2 && m <= 4) {
                mw = cs_int_gender(m, CsGender::Fem, false) + U" minuty";
            } else {
                mw = cs_int_to_words(m) + U" minut";
            }
            return hw + U" " + mw;
        });
    }
    auto colon_ok = [](const u32& src, size_t st, size_t en) {
        auto bad = [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == ':'; };
        return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
    };
    {
        const u32 in = s;
        s = replace_bounded(t.re_colon_time, in, colon_ok, [&](const Match& c) {
            i128 hh = I(c, in, 1), mm = I(c, in, 2);
            u32 hw = cs_int_to_words(hh);
            if (mm == 0) {
                return hw + U" hodin";
            }
            if (mm < 10) {
                return hw + U" nula " + CS_ONES[mm.idx()];
            }
            return hw + U" " + cs_int_to_words(mm);
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_score_colon, in, colon_ok, [&](const Match& c) {
            return cs_int_to_words(I(c, in, 1)) + U" " + cs_int_to_words(I(c, in, 2));
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_house_slash, in,
            [](const u32& src, size_t st, size_t en) {
                auto bad = [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == '/'; };
                return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
            },
            [&](const Match& c) { return cs_int_to_words(I(c, in, 1)) + U" lomeno " + cs_int_to_words(I(c, in, 2)); });
    }

    // 6. Numeric ranges (ascending -> `až`, descending like `3-1` -> score `tři jedna`)
    s = normalize_numeric_ranges(s, U"až", true, cs_decimal_to_words);

    // 7. Currencies (`4,90 Kč/kWh`, `2,5 mld. Kč`, `3 mil. $`, `499,-`, `Kč`, `€`, `$`)
    {
        const u32 in = s;
        s = t.re_kc_per_kwh.replace_all(
            in, [&](const Match& c) { return cs_speak_kc(c.str(in, 1)) + U" za kilowatthodinu"; });
    }
    {
        const u32 in = s;
        s = t.re_mld_kc.replace_all(in, [&](const Match& c) {
            u32 body = strip_space_seps(c.str(in, 1));
            if (ends_with(body, U",5")) {
                i128 n = parse_i128_or(body.substr(0, body.size() - 2));
                return cs_int_gender(n, CsGender::Fem, false) + U" a půl miliardy korun";
            }
            if (contains(body, U',')) {
                return cs_decimal_to_words(body) + U" miliardy korun";
            }
            i128 n = parse_i128_or(body);
            static const u32 a = U"miliarda", b = U"miliardy", d = U"miliard";
            return cs_int_gender(n, CsGender::Fem, false) + U" " + cs_plural(n, a, b, d) + U" korun";
        });
    }
    {
        const u32 in = s;
        s = t.re_mil_usd.replace_all(in, [&](const Match& c) {
            u32 body = strip_space_seps(c.str(in, 1));
            u32 k = c.str(in, 2);
            u32 cur = k == U"Kč" ? U"korun" : k == U"€" ? U"eur" : U"dolarů";
            if (ends_with(body, U",5")) {
                i128 n = parse_i128_or(body.substr(0, body.size() - 2));
                return cs_int_gender(n, CsGender::Masc, true) + U" a půl milionu " + cur;
            }
            if (contains(body, U',')) {
                return cs_decimal_to_words(body) + U" milionu " + cur;
            }
            i128 n = parse_i128_or(body);
            static const u32 a = U"milion", b = U"miliony", d = U"milionů";
            return cs_int_gender(n, CsGender::Masc, true) + U" " + cs_plural(n, a, b, d) + U" " + cur;
        });
    }
    {
        const u32 in = s;
        s = t.re_kc_dash.replace_all(in, [&](const Match& c) { return cs_speak_kc(c.str(in, 1)); });
    }
    auto prev_ok = [](const u32& src, size_t st, size_t) {
        return !some_and(prev_char(src, st), is_latin_alnum_or_slash);
    };
    {
        const u32 in = s;
        s = replace_bounded(t.re_kc, in, prev_ok, [&](const Match& c) { return cs_speak_kc(c.str(in, 1)); });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_eur, in, prev_ok, [&](const Match& c) { return cs_speak_eur(c.str(in, 1)); });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_usd, in, prev_ok, [&](const Match& c) { return cs_speak_usd(c.str(in, 1)); });
    }

    // 8. Percentages (attached adjectival `5% šance` -> `pětiprocentní šance` vs spaced `37 %`)
    {
        const u32 in = s;
        s = t.re_pct_attached.replace_all(in, [&](const Match& c) {
            uint32_t n = parse_u32_or(c.str(in, 1), 0);
            auto stem = cs_compound_stem(n);
            if (stem) {
                return *stem + U"procentní " + c.str(in, 2);
            }
            return cs_int_to_words(i128((long long)n)) + U" procent " + c.str(in, 2);
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(t.re_pct, in, prev_ok, [&](const Match& c) {
            u32 raw = c.str(in, 1);
            if (contains(raw, U',')) {
                return cs_decimal_to_words(raw) + U" procenta";
            }
            i128 n = parse_i128_or(strip_space_seps(raw));
            static const u32 a = U"procento", b = U"procenta", d = U"procent";
            return cs_int_gender(n, CsGender::Neut, false) + U" " + cs_plural(n, a, b, d);
        });
    }

    // 9. Attached compound unit adjectives (`20m bazén`, `12V baterie`, `16GB paměť`)
    {
        const u32 in = s;
        s = t.re_attached_unit_adj.replace_all(in, [&](const Match& c) {
            uint32_t n = parse_u32_or(c.str(in, 1), 0);
            u32 unit = c.str(in, 2), noun = c.str(in, 3);
            auto stem = cs_compound_stem(n);
            if (!stem) {
                return c.str(in, 0);
            }
            uint32_t last = noun.empty() ? 0 : noun.back();
            bool fem = last == U'e' || last == U'a' || last == U'ě' || last == U'ť' || last == U'ž' || last == U'š' ||
                       last == U'č';
            const char32_t* adj;
            if (unit == U"m") {
                adj = fem ? U"metrová" : U"metrový";
            } else if (unit == U"V") {
                adj = fem ? U"voltová" : U"voltový";
            } else if (unit == U"GB") {
                adj = fem ? U"gigabajtová" : U"gigabajtový";
            } else if (unit == U"MB") {
                adj = fem ? U"megabajtová" : U"megabajtový";
            } else {
                adj = fem ? U"terabajtová" : U"terabajtový";
            }
            return *stem + adj + U" " + noun;
        });
    }

    // 10. Natural `1,5 l` -> `jeden a půl litru` and general number + unit
    {
        const u32 in = s;
        s = t.re_half_unit.replace_all(in, [&](const Match& c) {
            i128 n = I(c, in, 1, 1);
            u32 k = c.str(in, 2);
            u32 u = k == U"l"    ? U"litru"
                    : k == U"km" ? U"kilometru"
                    : k == U"kg" ? U"kilogramu"
                    : k == U"m"  ? U"metru"
                                 : k;
            return cs_int_gender(n, CsGender::Masc, true) + U" a půl " + u;
        });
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
                const CsUnit& un = t.units.at(c.str(in, 2));
                if (contains(num_s, U',')) {
                    return cs_decimal_to_words(num_s) + U" " + un.dec_gen;
                }
                i128 n = parse_i128_or(strip_space_seps(num_s));
                return cs_int_gender(n, un.gender, true) + U" " + cs_plural(n, un.one, un.few, un.many);
            });
    }

    // 11. Multipliers (`3×` -> `třikrát`, `2,5×` -> `dvaapůlkrát`) & `1 z 5` -> `jeden z pěti`
    {
        const u32 in = s;
        s = t.re_mult_x.replace_all(in, [&](const Match& c) {
            u32 raw = c.str(in, 1);
            if (raw == U"2,5") {
                return u32(U"dvaapůlkrát");
            }
            if (raw == U"1,5") {
                return u32(U"jedenapůlkrát");
            }
            if (contains(raw, U',')) {
                return cs_decimal_to_words(raw) + U" krát";
            }
            i128 n = parse_i128_or(raw);
            if (n == 1) {
                return u32(U"jednou");
            }
            if (n == 2) {
                return u32(U"dvakrát");
            }
            if (n == 3) {
                return u32(U"třikrát");
            }
            if (n == 4) {
                return u32(U"čtyřikrát");
            }
            if (n == 5) {
                return u32(U"pětkrát");
            }
            return cs_int_to_words(n) + U"krát";
        });
    }
    {
        const u32 in = s;
        s = t.re_one_of_n.replace_all(
            in, [&](const Match& c) { return U"jeden z " + cs_int_case(I(c, in, 1), CsCase::GenLoc); });
    }

    // 12. Preposition + integer declension (`S 5 lidmi`, `Ke 3 domům`, `Bez 2 bodů`, `Před 100 lety`)
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_prep_num, in,
            [](const u32& src, size_t, size_t en) {
                // Do not decline if followed by `,` (decimal like `o 1,5`), `.` (ordinal), or `:`
                return !some_and(next_char(src, en),
                                 [](uint32_t c) { return c == ',' || c == '.' || c == ':' || c == '/'; });
            },
            [&](const Match& c) {
                u32 prep = c.str(in, 1);
                i128 n = I(c, in, 2);
                u32 lp = pokka_uc::to_lower(prep);
                CsCase cc;
                if (lp == U"s" || lp == U"se" || lp == U"před" || lp == U"mezi") {
                    cc = CsCase::Ins;
                } else if (lp == U"k" || lp == U"ke") {
                    cc = CsCase::Dat;
                } else if (lp == U"bez" || lp == U"o" || lp == U"z" || lp == U"ze") {
                    cc = CsCase::GenLoc;
                } else {
                    cc = CsCase::Nom;
                }
                return prep + U" " + cs_int_case(n, cc);
            });
    }

    // 13. Abbreviations (`např.`, `Tzv.`, `odst.`, `Tel.`, `PSČ`)
    for (const auto& ab : t.re_abbrevs) {
        s = ab.first->replace_all(u32(s), ab.second);
    }

    // 14. Remaining numbers & decimals
    {
        const u32 in = s;
        static const std::vector<u32> year_preps = {U"roce", U"roku"};
        s = replace_bounded(
            t.re_num, in,
            [](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), is_latin_alnum_or_slash) &&
                       !some_and(next_char(src, en), is_latin_alnum_or_slash);
            },
            [&](const Match& c) {
                u32 ip = c.str(in, 1);
                if (c.has(2)) {
                    return cs_decimal_to_words(ip + U"," + c.str(in, 2));
                }
                u32 clean = strip_space_seps(ip);
                i128 n = parse_i128_or(clean);
                // Czech years 1800..=1999 after `roce` read naturally as `devatenáct set osmdesát devět`
                if (n >= 1800 && n <= 1999 && !contains(ip, U' ') &&
                    preceded_by_any_word(in.substr(0, c.start()), year_preps)) {
                    i128 hi = n / 100, lo = n % 100;
                    if (lo == 0) {
                        return cs_int_to_words(hi) + U" set";
                    }
                    return cs_int_to_words(hi) + U" set " + cs_int_to_words(lo);
                }
                return cs_int_to_words(n);
            });
    }

    return collapse_ws(s);
}

} // namespace norm
} // namespace pokka_fe
