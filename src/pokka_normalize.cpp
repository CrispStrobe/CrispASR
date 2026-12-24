// pokka_normalize.cpp -- Pokka text normalizer 5.0.2: dispatch, shared passes and the English path.
//
// Line-by-line port of bgub/pokka rust/pokka-core/src/normalizer/{mod.rs, common.rs, en.rs} @ cc510aed.
// The other languages live in pokka_normalize_{fr,es,pt,de,cs,zh}.cpp (pokka_normalize_internal.h).
// Function names and pass order follow the Rust source so a diff against it stays readable; each Rust
// regex is reproduced verbatim (pokka_regex implements the regex-crate semantics they rely on).

#include "pokka_frontend.h"
#include "pokka_frontend_util.h"
#include "pokka_normalize_internal.h"

#include <cmath>
#include <cstdlib>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace pokka_fe {

using namespace util;
using namespace norm;
using pokka_re::Match;
using pokka_re::Regex;

namespace {

// ============================================================================
// i128 on decimal strings (Rust `str::parse::<i128>()` + the arithmetic en.rs does on it)
// ============================================================================

const std::string I128_MAX = "170141183460469231731687303715884105727";
const std::string I128_MIN_MAG = "170141183460469231731687303715884105728";

struct I128 {
    bool neg = false;
    std::string mag = "0"; // no leading zeros
};

int cmp_mag(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) {
        return a.size() < b.size() ? -1 : 1;
    }
    return a.compare(b) < 0 ? -1 : (a.compare(b) > 0 ? 1 : 0);
}

// Rust i128::from_str: optional sign, >= 1 ASCII digit, no overflow. Failure -> nullopt.
std::optional<I128> parse_i128(const std::string& s) {
    size_t i = 0;
    bool neg = false;
    if (!s.empty() && (s[0] == '+' || s[0] == '-')) {
        neg = s[0] == '-';
        i = 1;
    }
    if (i >= s.size()) {
        return std::nullopt;
    }
    for (size_t j = i; j < s.size(); j++) {
        if (s[j] < '0' || s[j] > '9') {
            return std::nullopt;
        }
    }
    size_t k = i;
    while (k + 1 < s.size() && s[k] == '0') {
        k++;
    }
    I128 v;
    v.mag = s.substr(k);
    v.neg = neg && v.mag != "0";
    if (cmp_mag(v.mag, v.neg ? I128_MIN_MAG : I128_MAX) > 0) {
        return std::nullopt;
    }
    return v;
}

I128 parse_i128_or0(const std::string& s) {
    auto v = parse_i128(s);
    return v ? *v : I128{};
}

I128 from_ll(long long n) {
    I128 v;
    v.neg = n < 0;
    unsigned long long m = n < 0 ? (unsigned long long)(-(n + 1)) + 1 : (unsigned long long)n;
    v.mag = std::to_string(m);
    return v;
}

long long small_value(const std::string& mag) { // mag < 1e18
    return std::stoll(mag);
}

const char* const EN_ONES[] = {"zero",     "one",     "two",     "three",     "four",     "five",    "six",
                               "seven",    "eight",   "nine",    "ten",       "eleven",   "twelve",  "thirteen",
                               "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
const char* const EN_TENS[] = {"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};
const char* const EN_SCALES[] = {"", "thousand", "million", "billion", "trillion"};
const char* const EN_MONTHS[] = {"",     "January", "February",  "March",   "April",    "May",     "June",
                                 "July", "August",  "September", "October", "November", "December"};

std::string words_mag(const std::string& mag) {
    if (mag.size() <= 2) {
        int n = std::stoi(mag);
        if (n < 20) {
            return EN_ONES[n];
        }
        int q = n / 10, r = n % 10;
        return r == 0 ? std::string(EN_TENS[q]) : std::string(EN_TENS[q]) + "-" + EN_ONES[r];
    }
    if (mag.size() == 3) {
        int n = std::stoi(mag);
        int q = n / 100, r = n % 100;
        if (r == 0) {
            return std::string(EN_ONES[q]) + " hundred";
        }
        return std::string(EN_ONES[q]) + " hundred " + words_mag(std::to_string(r));
    }
    std::vector<std::string> parts;
    size_t idx = 0;
    for (size_t end = mag.size(); end > 0; idx++) {
        size_t beg = end >= 3 ? end - 3 : 0;
        int chunk = std::stoi(mag.substr(beg, end - beg));
        if (chunk > 0) {
            std::string w = words_mag(std::to_string(chunk));
            const char* sc = idx < 5 ? EN_SCALES[idx] : "";
            parts.push_back(*sc ? w + " " + sc : w);
        }
        end = beg;
    }
    std::string o;
    for (size_t i = parts.size(); i-- > 0;) {
        if (!o.empty()) {
            o += " ";
        }
        o += parts[i];
    }
    return o;
}

std::string int_words(const I128& n, const std::string& neg_word) {
    if (n.neg && n.mag == I128_MIN_MAG) {
        return "-" + n.mag; // i128::MIN.to_string()
    }
    if (n.neg) {
        return neg_word + " " + words_mag(n.mag);
    }
    return words_mag(n.mag);
}

std::string int_words_ll(long long n, const std::string& neg_word = "negative") {
    return int_words(from_ll(n), neg_word);
}

// rsplit_once on a std::string
bool rsplit_once(const std::string& s, char c, std::string& a, std::string& b) {
    size_t p = s.rfind(c);
    if (p == std::string::npos) {
        return false;
    }
    a = s.substr(0, p);
    b = s.substr(p + 1);
    return true;
}

std::string ordinal_words(const I128& n) {
    std::string base = int_words(n, "negative");
    std::string prefix, last;
    std::string sep;
    if (rsplit_once(base, '-', prefix, last)) {
        sep = "-";
    } else if (rsplit_once(base, ' ', prefix, last)) {
        sep = " ";
    } else {
        last = base;
    }
    std::string ord;
    if (last == "one") {
        ord = "first";
    } else if (last == "two") {
        ord = "second";
    } else if (last == "three") {
        ord = "third";
    } else if (last == "five") {
        ord = "fifth";
    } else if (last == "eight") {
        ord = "eighth";
    } else if (last == "nine") {
        ord = "ninth";
    } else if (last == "twelve") {
        ord = "twelfth";
    } else if (!last.empty() && last.back() == 'y') {
        ord = last.substr(0, last.size() - 1) + "ieth";
    } else {
        ord = last + "th";
    }
    return prefix.empty() ? ord : prefix + sep + ord;
}

std::string decimal_words(const std::string& num_str, const std::string& neg_word) {
    bool neg = !num_str.empty() && num_str[0] == '-';
    bool pos = !num_str.empty() && num_str[0] == '+';
    size_t i = 0;
    while (i < num_str.size() && (num_str[i] == '+' || num_str[i] == '-')) {
        i++;
    }
    std::string s;
    for (size_t j = i; j < num_str.size(); j++) {
        if (num_str[j] != ',') {
            s.push_back(num_str[j]);
        }
    }
    std::string val;
    size_t dot = s.find('.');
    if (dot != std::string::npos) {
        std::string ip = s.substr(0, dot), fp = s.substr(dot + 1);
        std::string head = ip.empty() ? std::string("zero") : int_words(parse_i128_or0(ip), neg_word);
        std::string digits;
        bool first = true;
        for (char c : fp) {
            if (c >= '0' && c <= '9') {
                if (!first) {
                    digits += " ";
                }
                digits += EN_ONES[c - '0'];
                first = false;
            }
        }
        val = head + " point " + digits;
    } else {
        val = int_words(parse_i128_or0(s), neg_word);
    }
    if (neg) {
        return neg_word + " " + val;
    }
    if (pos) {
        return "plus " + val;
    }
    return val;
}

std::string year_words(long long year) {
    if (year < 0) {
        return int_words_ll(year);
    }
    if (year == 2000) {
        return "two thousand";
    }
    if (year >= 2001 && year <= 2009) {
        return std::string("two thousand ") + EN_ONES[year - 2000];
    }
    if (year >= 2010 && year <= 2099) {
        return "twenty " + int_words_ll(year - 2000);
    }
    long long hi = year / 100, lo = year % 100;
    if (lo == 0) {
        return int_words_ll(hi) + " hundred";
    }
    if (lo < 10) {
        return int_words_ll(hi) + " oh " + EN_ONES[lo];
    }
    return int_words_ll(hi) + " " + int_words_ll(lo);
}

std::string digits_words(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            if (!o.empty()) {
                o += " ";
            }
            o += EN_ONES[c - '0'];
        }
    }
    return o;
}

// ---- u32 adapters --------------------------------------------------------------------------------------

u32 W(const std::string& s) {
    return U(s);
}
std::string A(const u32& s) {
    return S(s);
}
// Rust `.parse::<i128>().unwrap_or(0)` on a matched digit string
I128 P(const u32& s) {
    return parse_i128_or0(A(s));
}
long long Pll(const u32& s, long long dflt) {
    auto v = parse_i128(A(s));
    if (!v || v->mag.size() > 17) {
        return dflt;
    }
    long long x = small_value(v->mag);
    return v->neg ? -x : x;
}

u32 en_int_default(const I128& n) {
    return W(int_words(n, "negative"));
}

} // namespace

namespace norm {

// ---- boundary & string helpers (common.rs) ---------------------------------------------------------------

bool is_latin_alnum_or_slash(uint32_t c) {
    return pokka_uc::is_alphanumeric(c) || c == '/';
}
bool is_fr_alnum_or_slash(uint32_t c) {
    return pokka_uc::is_ascii_alnum(c) || c == '/' || (c >= 0x00C0 && c <= 0x00FF);
}
bool is_fr_alnum_dot_comma(uint32_t c) {
    return pokka_uc::is_ascii_alnum(c) || c == '.' || c == ',' || (c >= 0x00C0 && c <= 0x00FF);
}
u32 spell_out(const u32& w) {
    u32 s;
    for (size_t i = 0; i < w.size(); i++) {
        if (i > 0) {
            s.push_back(' ');
        }
        s.push_back(w[i]);
    }
    return s;
}
u32 normalize_unicode_minus(const u32& text) {
    if (!contains(text, (uint32_t)0x2212)) {
        return text;
    }
    return replace_all_str(text, U"\u2212", U"-");
}
u32 strip_space_seps(const u32& s) {
    u32 o;
    for (auto c : s) {
        if (c != ' ' && c != 0x00A0 && c != 0x202F) {
            o.push_back(c);
        }
    }
    return o;
}
u32 strip_dot_space_seps(const u32& s) {
    u32 o;
    for (auto c : s) {
        if (c != '.' && c != ' ' && c != 0x00A0 && c != 0x202F) {
            o.push_back(c);
        }
    }
    return o;
}

// ============================================================================
// common.rs
// ============================================================================

u32 HardTextLang::digit_words(const u32& s) const {
    std::vector<u32> parts;
    for (auto c : s) {
        if (pokka_uc::is_ascii_digit(c)) {
            parts.push_back(W(digits[c - '0']));
        }
    }
    return join(parts, U" ");
}
u32 HardTextLang::letter_name(uint32_t ch) const {
    uint32_t up = pokka_uc::ascii_upper(ch);
    if (letters != nullptr && pokka_uc::is_ascii_upper(up)) {
        return W(letters[up - 'A']);
    }
    return u32(1, (char32_t)up);
}
u32 HardTextLang::spell_letters(const u32& s) const {
    std::vector<u32> parts;
    for (auto c : s) {
        if (pokka_uc::is_ascii_alpha(c)) {
            parts.push_back(letter_name(c));
        }
    }
    return join(parts, U" ");
}
u32 HardTextLang::speak_code_segment(const u32& seg) const {
    std::vector<u32> parts;
    size_t i = 0;
    while (i < seg.size()) {
        if (pokka_uc::is_ascii_digit(seg[i])) {
            size_t st = i;
            while (i < seg.size() && pokka_uc::is_ascii_digit(seg[i])) {
                i++;
            }
            parts.push_back(digit_words(seg.substr(st, i - st)));
        } else if (pokka_uc::is_ascii_alpha(seg[i])) {
            size_t st = i;
            while (i < seg.size() && pokka_uc::is_ascii_alpha(seg[i])) {
                i++;
            }
            parts.push_back(spell_letters(seg.substr(st, i - st)));
        } else {
            i++;
        }
    }
    return join(parts, U" ");
}

bool is_pronounceable_tld_or_ext(const u32& s) {
    static const std::set<std::string> k = {
        "com",   "org",  "net",  "edu",  "gov",  "info", "app",  "dev",  "shop", "cloud", "tech", "site", "online",
        "store", "blog", "news", "page", "link", "conf", "json", "yaml", "yml",  "toml",  "zip",  "tar",  "log",
        "doc",   "docx", "wav",  "flac", "gif",  "webp", "bin",  "env",  "ini",  "iso",   "bit"};
    return k.count(A(pokka_uc::ascii_to_lower(s))) > 0;
}

bool all_ascii_digits(const u32& s) {
    for (auto c : s) {
        if (!pokka_uc::is_ascii_digit(c)) {
            return false;
        }
    }
    return true;
}

u32 speak_identifier_token(const u32& tok, const HardTextLang& cfg, bool is_tld_or_ext) {
    if (tok.empty()) {
        return u32();
    }
    if (is_tld_or_ext) {
        if (is_pronounceable_tld_or_ext(tok)) {
            return pokka_uc::ascii_to_lower(tok);
        }
        return cfg.spell_letters(tok);
    }
    if (all_ascii_digits(tok)) {
        if (tok[0] == '0' || tok.size() >= 4) {
            return cfg.digit_words(tok);
        }
        return cfg.int_to_words(parse_i128_or(tok));
    }
    bool has_dig = false, has_alpha = false;
    for (auto c : tok) {
        has_dig |= pokka_uc::is_ascii_digit(c);
        has_alpha |= pokka_uc::is_ascii_alpha(c);
    }
    if (has_dig && has_alpha) {
        bool has_upper_mid = false;
        for (size_t i = 1; i < tok.size(); i++) {
            has_upper_mid |= pokka_uc::is_ascii_upper(tok[i]);
        }
        if (has_upper_mid) {
            return cfg.speak_code_segment(tok);
        }
        std::vector<u32> parts;
        size_t i = 0;
        while (i < tok.size()) {
            if (pokka_uc::is_ascii_digit(tok[i])) {
                size_t s = i;
                while (i < tok.size() && pokka_uc::is_ascii_digit(tok[i])) {
                    i++;
                }
                u32 d = tok.substr(s, i - s);
                if (d[0] == '0' || d.size() >= 4) {
                    parts.push_back(cfg.digit_words(d));
                } else {
                    parts.push_back(cfg.int_to_words(parse_i128_or(d)));
                }
            } else {
                size_t s = i;
                while (i < tok.size() && !pokka_uc::is_ascii_digit(tok[i])) {
                    i++;
                }
                u32 w = tok.substr(s, i - s);
                if (w.size() == 1) {
                    parts.push_back(cfg.letter_name(w[0]));
                } else {
                    parts.push_back(w);
                }
            }
        }
        return join(parts, U" ");
    }
    if (tok.size() == 1 && pokka_uc::is_ascii_alpha(tok[0])) {
        return cfg.letter_name(tok[0]);
    }
    return tok;
}

u32 speak_delimited_ident(const u32& s, const HardTextLang& cfg, bool last_dot_is_ext) {
    std::vector<u32> out;
    int64_t last_dot = -1;
    if (last_dot_is_ext) {
        size_t p = s.rfind(U'.');
        if (p != u32::npos) {
            last_dot = (int64_t)p;
        }
    }
    size_t start = 0;
    for (size_t idx = 0; idx < s.size(); idx++) {
        const char* sym = nullptr;
        switch (s[idx]) {
        case '/':
            sym = cfg.slash;
            break;
        case '.':
            sym = cfg.dot;
            break;
        case '_':
            sym = cfg.underscore;
            break;
        case '-':
            sym = cfg.dash;
            break;
        case '@':
            sym = cfg.at;
            break;
        case ':':
            sym = cfg.colon;
            break;
        default:
            break;
        }
        if (sym) {
            if (idx > start) {
                bool is_ext = last_dot >= 0 && (int64_t)start == last_dot + 1;
                out.push_back(speak_identifier_token(s.substr(start, idx - start), cfg, is_ext));
            }
            out.push_back(W(sym));
            start = idx + 1;
        }
    }
    if (start < s.size()) {
        bool is_ext = last_dot >= 0 && (int64_t)start == last_dot + 1;
        out.push_back(speak_identifier_token(s.substr(start), cfg, is_ext));
    }
    std::vector<u32> keep;
    for (auto& p : out) {
        if (!p.empty()) {
            keep.push_back(p);
        }
    }
    return join(keep, U" ");
}

u32 speak_url(const u32& raw, const HardTextLang& cfg) {
    std::vector<u32> out;
    u32 rest;
    if (starts_with(raw, U"https://") || starts_with(raw, U"HTTPS://")) {
        out.push_back(cfg.spell_letters(U"https"));
        out.push_back(W(cfg.colon));
        out.push_back(W(cfg.slash));
        out.push_back(W(cfg.slash));
        rest = raw.substr(8);
    } else if (starts_with(raw, U"http://") || starts_with(raw, U"HTTP://")) {
        out.push_back(cfg.spell_letters(U"http"));
        out.push_back(W(cfg.colon));
        out.push_back(W(cfg.slash));
        out.push_back(W(cfg.slash));
        rest = raw.substr(7);
    } else {
        rest = raw;
    }
    rest = trim_end_matches(rest, U"/");
    size_t sl = rest.find(U'/');
    if (sl != u32::npos) {
        u32 host = rest.substr(0, sl), path = rest.substr(sl + 1);
        out.push_back(speak_delimited_ident(host, cfg, true));
        if (!path.empty()) {
            out.push_back(W(cfg.slash));
            out.push_back(speak_delimited_ident(path, cfg, false));
        }
    } else {
        out.push_back(speak_delimited_ident(rest, cfg, true));
    }
    return join(out, U" ");
}

bool preceded_by_any_word(const u32& prefix, const std::vector<u32>& words) {
    u32 t = trim_end(prefix);
    if (t.empty() || t.size() == prefix.size()) {
        return false;
    }
    // rsplit(|c| !c.is_alphabetic() && c != '\'').next()
    size_t j = t.size();
    while (j > 0 && (pokka_uc::is_alphabetic(t[j - 1]) || t[j - 1] == '\'')) {
        j--;
    }
    u32 last = t.substr(j);
    if (last.empty()) {
        return false;
    }
    u32 lower = pokka_uc::to_lower(last);
    for (const auto& w : words) {
        if (w == lower) {
            return true;
        }
    }
    return false;
}

bool followed_by_currency_or_unit(const u32& rest) {
    u32 t = trim_start(rest);
    if (t.empty()) {
        return false;
    }
    uint32_t first = t[0];
    if (first == U'€' || first == '$' || first == U'£' || first == U'¥' || first == '%' || first == U'°') {
        return true;
    }
    u32 w;
    for (auto c : t) {
        if (pokka_uc::is_alphabetic(c) || c == U'č' || c == U'Č') {
            w.push_back(c);
        } else {
            break;
        }
    }
    static const std::set<u32> k = {
        U"euro",        U"euros",     U"dollar",    U"dollars",    U"dólar",      U"dólares",    U"real",
        U"reais",       U"kč",        U"korun",     U"koruny",     U"pound",      U"pounds",     U"libra",
        U"libras",      U"pfund",     U"chf",       U"usd",        U"eur",        U"gbp",        U"km",
        U"kg",          U"hektarů",   U"hectares",  U"kilometers", U"kilometres", U"kilomètres", U"kilómetros",
        U"quilômetros", U"kilometer", U"kilometrů", U"million",    U"millions",   U"billion",    U"billions",
        U"mil",         U"mld",       U"mio",       U"mrd",        U"tsd",        U"milliard",   U"milliards"};
    return k.count(pokka_uc::to_lower(w)) > 0;
}

bool is_space_thousands_shape(const u32& s) {
    auto groups = split_whitespace(s);
    if (groups.size() < 2) {
        return false;
    }
    if (groups[0].size() > 3) {
        return false;
    }
    for (size_t i = 1; i < groups.size(); i++) {
        if (groups[i].size() != 3) {
            return false;
        }
    }
    return true;
}

u32 speak_version_parts(const u32& ver, const HardTextLang& cfg) {
    std::vector<u32> parts;
    size_t i = 0;
    while (true) {
        size_t j = ver.find(U'.', i);
        u32 part = ver.substr(i, j == u32::npos ? u32::npos : j - i);
        if (part.size() > 1 && part[0] == '0') {
            parts.push_back(cfg.digit_words(part));
        } else {
            parts.push_back(cfg.int_to_words(parse_i128_or(part)));
        }
        if (j == u32::npos) {
            break;
        }
        i = j + 1;
    }
    return join(parts, U" " + W(cfg.version_dot) + U" ");
}

bool next_is_dot_alnum(const u32& s, size_t end) {
    return end < s.size() && s[end] == '.' && end + 1 < s.size() && pokka_uc::is_ascii_alnum(s[end + 1]);
}

const u32 TRAIL_PUNCT = U".,;:)]!?";

u32 normalize_web_files_versions(const u32& text, const HardTextLang& cfg) {
    static const Regex re_url(R"((?i)\b(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+)");
    static const Regex re_email(R"(\b([A-Za-z0-9][A-Za-z0-9._%+\-]*)@([A-Za-z0-9][A-Za-z0-9.\-]*\.[A-Za-z]{2,10})\b)");
    static const Regex re_bare_domain(
        R"(\b([A-Za-z0-9][A-Za-z0-9\-]{1,61}(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?)*)\.(com|org|net|edu|gov|io|ai|dev|app|co|uk|fr|de|es|pt|cz|eu|br|ch|at|ca|au|jp|cn|info|cloud|tech|shop|sh|ly|me|gg|to|tv|cc|nl|it|pl|be|se|no|dk|fi|nz|in|kr|tw|hk|sg|mx|ar|cl|xyz|site|online|store|blog|news|page|link|so|gl)\b(?:/[A-Za-z0-9\-._~%!$&'()*+,;=:@/]*)?)");
    static const Regex re_filepath(
        R"((?:(?:/[A-Za-z0-9._@\-]+){2,}|[A-Za-z][A-Za-z0-9._@\-]*/[A-Za-z0-9._@/\-]+\.[A-Za-z0-9]{1,6})\b)");
    static const Regex re_filename(
        R"((?i)\b([A-Za-z0-9][A-Za-z0-9._@\-]*)\.(pdf|png|jpe?g|gif|svg|webp|mp3|mp4|wav|flac|zip|tar|gz|tgz|csv|tsv|json|ya?ml|toml|xml|html?|css|jsx?|tsx?|py|rs|sh|txt|md|docx?|xlsx?|pptx?|conf|cfg|ini|log|sql|env|dmg|apk|ipa|exe|iso|bin)\b)");
    static const Regex re_version_3plus(R"(\b([vV])?(\d{1,6}(?:\.\d{1,6}){2,4})(?:-(\d{1,4}|[a-zA-Z]{1,6}\d*))?\b)");
    static const Regex re_version_ctx(R"((?i)\b(version|verze|versão|versión|release|v\.?)\s*(\d{1,3})\.(\d{1,3})\b)");

    auto trail_split = [](const u32& full, u32& trimmed, u32& trail) {
        trimmed = trim_end_matches(full, TRAIL_PUNCT);
        trail = full.substr(trimmed.size());
    };
    // 1a. URLs
    u32 s = re_url.replace_all(text, [&](const Match& c) {
        u32 tr, tl;
        trail_split(c.str(text, 0), tr, tl);
        return speak_url(tr, cfg) + tl;
    });
    // 1b. Emails
    {
        const u32 in = s;
        s = re_email.replace_all(in, [&](const Match& c) {
            u32 user = speak_delimited_ident(c.str(in, 1), cfg, false);
            u32 host = speak_delimited_ident(c.str(in, 2), cfg, true);
            return user + U" " + W(cfg.at) + U" " + host;
        });
    }
    // 1c. Bare domains with optional paths
    {
        const u32 in = s;
        s = replace_bounded(
            re_bare_domain, in,
            [](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), [](uint32_t c) { return c == '@' || c == '/'; }) &&
                       !some_and(next_char(src, en), [](uint32_t c) { return c == '\''; });
            },
            [&](const Match& c) {
                u32 tr, tl;
                trail_split(c.str(in, 0), tr, tl);
                return speak_url(tr, cfg) + tl;
            });
    }
    // 1d. Filepaths
    {
        const u32 in = s;
        s = replace_bounded(
            re_filepath, in,
            [](const u32& src, size_t st, size_t) {
                return !some_and(prev_char(src, st),
                                 [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == '@' || c == ':'; });
            },
            [&](const Match& c) {
                u32 tr, tl;
                trail_split(c.str(in, 0), tr, tl);
                return speak_delimited_ident(tr, cfg, true) + tl;
            });
    }
    // 1e. Standalone filenames
    {
        const u32 in = s;
        s = replace_bounded(
            re_filename, in,
            [](const u32& src, size_t st, size_t) {
                return !some_and(prev_char(src, st), [](uint32_t c) { return c == '/' || c == '@'; });
            },
            [&](const Match& c) {
                u32 stem = speak_delimited_ident(c.str(in, 1), cfg, false);
                u32 ext = speak_identifier_token(c.str(in, 2), cfg, true);
                return stem + U" " + W(cfg.dot) + U" " + ext;
            });
    }
    // 1f. 3+ part dotted versions & IPv4
    {
        const u32 in = s;
        s = replace_bounded(
            re_version_3plus, in,
            [](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st),
                             [](uint32_t c) { return c == '/' || c == '.' || pokka_uc::is_ascii_alnum(c); })) {
                    return false;
                }
                if (some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); }) ||
                    next_is_dot_alnum(src, en)) {
                    return false;
                }
                u32 m = src.substr(st, en - st);
                if (!(m[0] == 'v' || m[0] == 'V') && !contains(m, U'-')) {
                    std::vector<u32> parts;
                    size_t i = 0;
                    while (true) {
                        size_t j = m.find(U'.', i);
                        parts.push_back(m.substr(i, j == u32::npos ? u32::npos : j - i));
                        if (j == u32::npos) {
                            break;
                        }
                        i = j + 1;
                    }
                    if (parts.size() == 3 && parts[2].size() == 4) {
                        uint32_t d, mo, y;
                        if (parse_u32(parts[0], d) && parse_u32(parts[1], mo) && parse_u32(parts[2], y)) {
                            if (d >= 1 && d <= 31 && mo >= 1 && mo <= 12 && y >= 1900 && y <= 2099) {
                                return false;
                            }
                        }
                    }
                }
                return true;
            },
            [&](const Match& c) {
                u32 out;
                if (c.has(1)) {
                    out += cfg.letter_name('V');
                    out += U" ";
                }
                out += speak_version_parts(c.str(in, 2), cfg);
                if (c.has(3)) {
                    out += U" ";
                    out += W(cfg.dash);
                    out += U" ";
                    out += speak_identifier_token(c.str(in, 3), cfg, false);
                }
                return out;
            });
    }
    // 1g. Context-gated 2-part versions
    {
        const u32 in = s;
        s = replace_bounded(
            re_version_ctx, in,
            [](const u32& src, size_t, size_t en) {
                return !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_digit(c); }) &&
                       !next_is_dot_alnum(src, en);
            },
            [&](const Match& c) {
                u32 label = c.str(in, 1);
                u32 spoken = (eq_ignore_ascii_case(label, U"v") || eq_ignore_ascii_case(label, U"v."))
                                 ? cfg.letter_name('V')
                                 : label;
                u32 ver = c.str(in, 2) + U"." + c.str(in, 3);
                return spoken + U" " + speak_version_parts(ver, cfg);
            });
    }
    return s;
}

bool split_once(const u32& s, uint32_t c, u32& a, u32& b) {
    size_t p = s.find((char32_t)c);
    if (p == u32::npos) {
        return false;
    }
    a = s.substr(0, p);
    b = s.substr(p + 1);
    return true;
}

u32 normalize_numeric_dates(const u32& text, const HardTextLang& cfg, bool allow_en_mdy_fallback) {
    static const Regex re_iso_date(R"(\b((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b)");
    static const Regex re_slash_ref(R"(\b(\d{2,6})/(\d{3,6})/(\d{1,6})\b)");
    static const Regex re_slash_date_full(R"(\b(0?[1-9]|[12]\d|3[01])/(0?[1-9]|1[0-2])/((?:19|20)\d{2})\b)");
    static const Regex re_slash_date_short(R"(\b(0?[1-9]|[12]\d|3[01])/(0?[1-9]|1[0-2])\b)");
    static const Regex re_expiry_mmyy(R"(\b(0[1-9]|1[0-2])/(2[4-9]|3[0-9]|4[0-9])\b)");
    static const Regex re_dot_date_full(R"(\b(0?[1-9]|[12]\d|3[01])\.(0?[1-9]|1[0-2])\.((?:19|20)\d{2})\b)");
    static const Regex re_dot_date_short(R"(\b(0?[1-9]|[12]\d|3[01])\.(0?[1-9]|1[0-2])\.)");

    auto u32v = [](const u32& s, uint32_t dflt) {
        uint32_t v;
        return parse_u32(s, v) ? v : dflt;
    };
    auto alnum_dash_slash = [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || c == '-' || c == '/'; };
    auto alnum_slash = [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || c == '/'; };

    // 2a. ISO
    u32 s = replace_bounded(
        re_iso_date, text,
        [&](const u32& src, size_t st, size_t en) {
            return !some_and(prev_char(src, st), alnum_dash_slash) && !some_and(next_char(src, en), alnum_dash_slash);
        },
        [&](const Match& c) {
            long long y = Pll(c.str(text, 1), 2000);
            uint32_t m = u32v(c.str(text, 2), 1), d = u32v(c.str(text, 3), 1);
            return cfg.format_date(d, m, &y, text.substr(0, c.start()));
        });
    // 2b. 3-part slash reference
    {
        const u32 in = s;
        s = replace_bounded(
            re_slash_ref, in,
            [&](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), alnum_slash) && !some_and(next_char(src, en), alnum_slash);
            },
            [&](const Match& c) {
                return cfg.digit_words(c.str(in, 1)) + U" " + W(cfg.slash) + U" " + cfg.digit_words(c.str(in, 2)) +
                       U" " + W(cfg.slash) + U" " + cfg.digit_words(c.str(in, 3));
            });
    }
    // 2c. DD/MM/YYYY
    {
        const u32 in = s;
        s = replace_bounded(
            re_slash_date_full, in,
            [&](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), alnum_slash) && !some_and(next_char(src, en), alnum_slash);
            },
            [&](const Match& c) {
                uint32_t a = u32v(c.str(in, 1), 1), b = u32v(c.str(in, 2), 1);
                long long y = Pll(c.str(in, 3), 2000);
                uint32_t d = a, m = b;
                if (allow_en_mdy_fallback && a <= 12 && b > 12) {
                    d = b;
                    m = a;
                }
                return cfg.format_date(d, m, &y, in.substr(0, c.start()));
            });
    }
    // 2d. DD.MM.YYYY
    {
        const u32 in = s;
        s = replace_bounded(
            re_dot_date_full, in,
            [&](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st),
                                 [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || c == '.'; }) &&
                       !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); }) &&
                       !next_is_dot_alnum(src, en);
            },
            [&](const Match& c) {
                uint32_t d = u32v(c.str(in, 1), 1), m = u32v(c.str(in, 2), 1);
                long long y = Pll(c.str(in, 3), 2000);
                return cfg.format_date(d, m, &y, in.substr(0, c.start()));
            });
    }
    // 2e. MM/YY expiry
    {
        const u32 in = s;
        s = replace_bounded(
            re_expiry_mmyy, in,
            [&](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), alnum_slash) && !some_and(next_char(src, en), alnum_slash);
            },
            [&](const Match& c) { return cfg.digit_words(c.str(in, 1)) + U", " + cfg.digit_words(c.str(in, 2)); });
    }
    // 2f. DD/MM
    {
        const u32 in = s;
        s = replace_bounded(
            re_slash_date_short, in,
            [&](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st), alnum_slash) || some_and(next_char(src, en), alnum_slash)) {
                    return false;
                }
                u32 m = src.substr(st, en - st);
                if (m == U"24/7") {
                    return false;
                }
                u32 as, bs;
                split_once(m, '/', as, bs);
                uint32_t a = u32v(as, 0), b = u32v(bs, 0);
                if (!(a >= 1 && a <= 31) || !(b >= 1 && b <= 12)) {
                    return false;
                }
                if (as[0] == '0' || bs[0] == '0' || a > 12 || (a >= 10 && b >= 10)) {
                    return true;
                }
                return preceded_by_any_word(src.substr(0, st), cfg.date_preps);
            },
            [&](const Match& c) {
                uint32_t d = u32v(c.str(in, 1), 1), m = u32v(c.str(in, 2), 1);
                return cfg.format_date(d, m, nullptr, in.substr(0, c.start()));
            });
    }
    // 2g. DD.MM.
    {
        const u32 in = s;
        s = replace_bounded(
            re_dot_date_short, in,
            [&](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || c == '.'; }) ||
                    some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_digit(c) || c == '.'; })) {
                    return false;
                }
                u32 m = src.substr(st, en - 1 - st);
                u32 as, bs;
                if (!split_once(m, '.', as, bs)) {
                    return false;
                }
                uint32_t a = u32v(as, 0), b = u32v(bs, 0);
                if (!(a >= 1 && a <= 31) || !(b >= 1 && b <= 12)) {
                    return false;
                }
                return as[0] == '0' || bs[0] == '0' || a > 12 ||
                       preceded_by_any_word(src.substr(0, st), cfg.date_preps);
            },
            [&](const Match& c) {
                uint32_t d = u32v(c.str(in, 1), 1), m = u32v(c.str(in, 2), 1);
                u32 rest = in.substr(c.end());
                u32 rt = trim_start(rest);
                bool keep_dot = trim(rest).empty() ||
                                (!rest.empty() && rest[0] == ' ' && !rt.empty() && pokka_uc::is_uppercase(rt[0]));
                u32 f = cfg.format_date(d, m, nullptr, in.substr(0, c.start()));
                return keep_dot ? f + U"." : f;
            });
    }
    return s;
}

u32 normalize_codes_and_phones(const u32& text, const HardTextLang& cfg) {
    static const Regex re_tracking_code(
        R"(\b(?:1Z(?:\s+[A-Z0-9]{2,4}){2,6}|[A-Z]{2}\s+\d{3,4}(?:\s+\d{3,4}){1,3}(?:\s+[A-Z]{2})?)\b)");
    static const Regex re_hash_code(R"(#([A-Z0-9]+(?:-[A-Z0-9]+)*)\b)");
    static const Regex re_hyphen_code(R"(\b([A-Z0-9]{1,5}(?:-[A-Z0-9]{1,6})+)\b)");
    static const Regex re_plate_code(R"(\b([A-Z]{2,4}\d{1,3}[A-Z]{1,3}\d{1,4})\b)");
    static const Regex re_intl_phone(R"(\+(\d{1,3})((?:[\s.\-]\(?\d{1,9}\)?){2,6})\b)");
    static const Regex re_nat_zero_phone(R"(\b(0\d{1,4})((?:[\s\-]\d{2,8}){1,5})\b)");
    static const Regex re_grouped_id(R"(\b(\d{2,4}(?:\s+\d{1,4}){2,5})\b)");
    static const Regex re_helpline(R"(\b(\d{3})\s+(\d{3})\b)");
    static const Regex re_long_id(R"(\b(\d{6,16})\b)");
    static const Regex re_leading_zero(R"(\b(0\d{1,9})\b)");
    auto alnum = [](uint32_t c) { return pokka_uc::is_alphanumeric(c); };
    auto count_digits = [](const u32& m) {
        size_t n = 0;
        for (auto c : m) {
            n += pokka_uc::is_ascii_digit(c) ? 1 : 0;
        }
        return n;
    };

    // 3a. tracking codes
    u32 s = re_tracking_code.replace_all(text, [&](const Match& c) {
        std::vector<u32> parts;
        for (auto& tok : split_whitespace(c.str(text, 0))) {
            parts.push_back(cfg.speak_code_segment(tok));
        }
        return join(parts, U", ");
    });
    // 3b. #code
    {
        const u32 in = s;
        s = replace_bounded(
            re_hash_code, in, [&](const u32& src, size_t st, size_t) { return !some_and(prev_char(src, st), alnum); },
            [&](const Match& c) {
                u32 body = c.str(in, 1);
                u32 spoken;
                if (all_ascii_digits(body)) {
                    if (body.size() >= 5 || (body.size() >= 2 && body[0] == '0')) {
                        spoken = cfg.digit_words(body);
                    } else {
                        spoken = cfg.int_to_words(parse_i128_or(body));
                    }
                } else {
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
                    spoken = join(segs, U", ");
                }
                return W(cfg.number_word) + U" " + spoken;
            });
    }
    auto split_dash_join = [&](const u32& body) {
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
        return join(segs, U", ");
    };
    // 3c. hyphenated alphanumeric codes
    {
        const u32 in = s;
        s = replace_bounded(
            re_hyphen_code, in,
            [&](const u32& src, size_t st, size_t en) {
                auto bad = [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == '-'; };
                if (some_and(prev_char(src, st), bad) || some_and(next_char(src, en), bad)) {
                    return false;
                }
                u32 m = src.substr(st, en - st);
                bool dig = false, up = false;
                for (auto c : m) {
                    dig |= pokka_uc::is_ascii_digit(c);
                    up |= pokka_uc::is_ascii_upper(c);
                }
                if (!dig || !up) {
                    return false;
                }
                if (starts_with(m, U"COVID-")) {
                    return false;
                }
                return true;
            },
            [&](const Match& c) { return split_dash_join(c.str(in, 1)); });
    }
    // 3d. plates
    {
        const u32 in = s;
        s = replace_bounded(
            re_plate_code, in,
            [&](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), alnum) && !some_and(next_char(src, en), alnum);
            },
            [&](const Match& c) { return cfg.speak_code_segment(c.str(in, 1)); });
    }
    // 3e. international phones
    {
        const u32 in = s;
        s = replace_bounded(
            re_intl_phone, in,
            [&](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st), alnum) || some_and(next_char(src, en), alnum)) {
                    return false;
                }
                return count_digits(src.substr(st, en - st)) >= 7;
            },
            [&](const Match& c) {
                u32 cc = cfg.digit_words(c.str(in, 1));
                u32 g = c.str(in, 2);
                std::vector<u32> groups;
                u32 cur;
                for (auto ch : g) {
                    if (ws(ch) || ch == '-' || ch == '.' || ch == '(' || ch == ')') {
                        if (!cur.empty()) {
                            groups.push_back(cfg.digit_words(cur));
                        }
                        cur.clear();
                    } else {
                        cur.push_back(ch);
                    }
                }
                if (!cur.empty()) {
                    groups.push_back(cfg.digit_words(cur));
                }
                return W(cfg.plus) + U" " + cc + U", " + join(groups, U", ");
            });
    }
    // 3f. national leading-zero phones
    {
        const u32 in = s;
        s = replace_bounded(
            re_nat_zero_phone, in,
            [&](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st), [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == '+'; }) ||
                    some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_alphanumeric(c); })) {
                    return false;
                }
                return count_digits(src.substr(st, en - st)) >= 7;
            },
            [&](const Match& c) {
                std::vector<u32> groups{cfg.digit_words(c.str(in, 1))};
                u32 cur;
                for (auto ch : c.str(in, 2)) {
                    if (ws(ch) || ch == '-') {
                        if (!cur.empty()) {
                            groups.push_back(cfg.digit_words(cur));
                        }
                        cur.clear();
                    } else {
                        cur.push_back(ch);
                    }
                }
                if (!cur.empty()) {
                    groups.push_back(cfg.digit_words(cur));
                }
                return join(groups, U", ");
            });
    }
    // 3g. grouped IDs
    {
        const u32 in = s;
        s = replace_bounded(
            re_grouped_id, in,
            [&](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st),
                             [](uint32_t c) {
                                 return pokka_uc::is_alphanumeric(c) || c == '+' || c == '$' || c == U'€' || c == U'£';
                             }) ||
                    some_and(next_char(src, en),
                             [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == ',' || c == '.'; })) {
                    return false;
                }
                u32 m = src.substr(st, en - st);
                size_t total = count_digits(m);
                if (total < 7 || followed_by_currency_or_unit(src.substr(en))) {
                    return false;
                }
                if (!is_space_thousands_shape(m)) {
                    return true;
                }
                return total == 9 && !ends_with(m, U"000");
            },
            [&](const Match& c) {
                std::vector<u32> parts;
                for (auto& g : split_whitespace(c.str(in, 1))) {
                    parts.push_back(cfg.digit_words(g));
                }
                return join(parts, U", ");
            });
    }
    // 3h. helplines
    {
        const u32 in = s;
        s = replace_bounded(
            re_helpline, in,
            [&](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st), alnum) || some_and(next_char(src, en), [](uint32_t c) {
                        return pokka_uc::is_alphanumeric(c) || c == ',' || c == '.';
                    })) {
                    return false;
                }
                u32 m = src.substr(st, en - st);
                return !ends_with(m, U"000") && !followed_by_currency_or_unit(src.substr(en)) &&
                       preceded_by_any_word(src.substr(0, st), cfg.phone_preps);
            },
            [&](const Match& c) { return cfg.digit_words(c.str(in, 1)) + U", " + cfg.digit_words(c.str(in, 2)); });
    }
    // 3i. long IDs
    {
        const u32 in = s;
        s = replace_bounded(
            re_long_id, in,
            [&](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st), [](uint32_t c) {
                        return pokka_uc::is_alphanumeric(c) || c == '$' || c == U'€' || c == U'£' || c == U'¥' ||
                               c == '.' || c == ',' || c == '+' || c == '-';
                    })) {
                    return false;
                }
                if (some_and(next_char(src, en),
                             [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == '.' || c == ','; })) {
                    return false;
                }
                u32 d = src.substr(st, en - st);
                return !ends_with(d, U"000") && !followed_by_currency_or_unit(src.substr(en));
            },
            [&](const Match& c) { return cfg.digit_words(c.str(in, 1)); });
    }
    // 3j. leading-zero codes
    {
        const u32 in = s;
        s = replace_bounded(
            re_leading_zero, in,
            [&](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st),
                             [](uint32_t c) {
                                 return pokka_uc::is_alphanumeric(c) || c == ':' || c == '.' || c == ',' || c == '/' ||
                                        c == '+' || c == '-';
                             }) ||
                    some_and(next_char(src, en), [](uint32_t c) {
                        return pokka_uc::is_alphanumeric(c) || c == ':' || c == '.' || c == ',' || c == '/' || c == '%';
                    })) {
                    return false;
                }
                if (en - st == 3) {
                    u32 before = trim_end_matches(src.substr(0, st), U"   ");
                    if (before.size() < st && !before.empty() && pokka_uc::is_ascii_digit(before.back())) {
                        return false;
                    }
                }
                return true;
            },
            [&](const Match& c) { return cfg.digit_words(c.str(in, 1)); });
    }
    return s;
}

double parse_f64(const u32& s) {
    std::string a = A(s);
    if (a.empty()) {
        return 0.0;
    }
    char* end = nullptr;
    double v = std::strtod(a.c_str(), &end);
    if (end == nullptr || *end != '\0') {
        return 0.0;
    }
    return v;
}

u32 normalize_numeric_ranges(const u32& text, const u32& range_word, bool score_when_desc,
                             u32 (*decimal_fn)(const u32&)) {
    static const Regex re(R"((\d+(?:[,.]\d+)?)\s*[-–—]\s*(\d+(?:[,.]\d+)?))");
    auto bad = [](uint32_t c) {
        return pokka_uc::is_alphanumeric(c) || c == '-' || c == U'–' || c == U'—' || c == ':' || c == '/' || c == '.';
    };
    return replace_bounded(
        re, text,
        [&](const u32& src, size_t st, size_t en) {
            if (some_and(prev_char(src, st), bad) || some_and(next_char(src, en), bad)) {
                return false;
            }
            u32 m = src.substr(st, en - st);
            size_t p = m.find_first_of(U"-–—");
            if (p != u32::npos) {
                u32 rhs = trim(m.substr(p + 1));
                if (rhs.size() >= 2 && rhs[0] == '0' && !starts_with(rhs, U"0.") && !starts_with(rhs, U"0,")) {
                    return false;
                }
            }
            return true;
        },
        [&](const Match& c) {
            u32 as = c.str(text, 1), bs = c.str(text, 2);
            double af = parse_f64(replace_all_str(as, U",", U".")), bf = parse_f64(replace_all_str(bs, U",", U"."));
            u32 left = decimal_fn(as);
            if (score_when_desc && af > bf) {
                return left + U" " + bs;
            }
            return left + U" " + range_word + U" " + bs;
        });
}


u32 normalize_fractions_and_math(const u32& text, const MathFracWords& w, bool expand_ascii_fracs) {
    static const Regex mixed_half(R"((\d+)½)");
    static const Regex ascii_frac(R"(\b(1/2|1/3|2/3|1/4|3/4)\b)");
    static const Regex pm(R"(±\s*(\d))");
    static const Regex plus(R"((\d)\s+\+\s+(\d))");
    static const Regex minus(R"((\d)\s+-\s+(\d))");
    static const Regex dim_x(R"(\s+×\s+)");
    static const Regex num_x(R"((\d+(?:[,.]\d+)?)×)");
    static const Regex x_num(R"(×(\d+(?:[,.]\d+)?))");
    static const Regex times(R"((\d)\s*×\s*(\d))");
    static const Regex eq_num(R"((\d)\s*=\s*(-?\d))");
    static const Regex eq_word(R"(\s+=\s+)");
    u32 s = mixed_half.replace_all(text, [&](const Match& c) { return c.str(text, 1) + U" " + W(w.and_half); });
    if (expand_ascii_fracs) {
        const u32 in = s;
        s = replace_bounded(
            ascii_frac, in,
            [](const u32& src, size_t st, size_t en) {
                auto bad = [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == '/'; };
                return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
            },
            [&](const Match& c) {
                u32 f = c.str(in, 1);
                if (f == U"1/2") {
                    return W(w.half);
                }
                if (f == U"1/3") {
                    return W(w.third);
                }
                if (f == U"2/3") {
                    return W(w.two_thirds);
                }
                if (f == U"1/4") {
                    return W(w.quarter);
                }
                return W(w.three_quarters);
            });
    }
    s = replace_all_str(s, U"½", W(w.half));
    s = replace_all_str(s, U"¼", W(w.quarter));
    s = replace_all_str(s, U"¾", W(w.three_quarters));
    s = replace_all_str(s, U"⅓", W(w.third));
    s = replace_all_str(s, U"⅔", W(w.two_thirds));
    s = replace_all_str(s, U"≥", U" " + W(w.gte) + U" ");
    s = replace_all_str(s, U"≤", U" " + W(w.lte) + U" ");
    auto rep2 = [&](const Regex& re, const u32& in, const char* word) {
        return re.replace_all(in, [&](const Match& c) { return c.str(in, 1) + U" " + W(word) + U" " + c.str(in, 2); });
    };
    {
        const u32 in = s;
        s = pm.replace_all(in, [&](const Match& c) { return W(w.plus_minus) + U" " + c.str(in, 1); });
    }
    s = rep2(plus, u32(s), w.plus);
    s = rep2(minus, u32(s), w.minus);
    s = rep2(times, u32(s), w.times);
    {
        const u32 in = s;
        s = num_x.replace_all(in, [&](const Match& c) { return c.str(in, 1) + U" " + W(w.times); });
    }
    {
        const u32 in = s;
        s = x_num.replace_all(in, [&](const Match& c) { return W(w.times) + U" " + c.str(in, 1); });
    }
    s = dim_x.replace_all(u32(s), U" " + W(w.by) + U" ");
    s = rep2(eq_num, u32(s), w.equals);
    s = eq_word.replace_all(u32(s), U" " + W(w.equals) + U" ");
    return s;
}

u32 normalize_zero_padded_hyphen_codes(const u32& text, const HardTextLang& cfg) {
    static const Regex re(R"(\b(\d{2,4})-(0\d{2,6})\b)");
    return replace_bounded(
        re, text,
        [](const u32& src, size_t st, size_t en) {
            auto bad = [](uint32_t c) { return pokka_uc::is_alphanumeric(c) || c == '-'; };
            return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
        },
        [&](const Match& c) { return cfg.digit_words(c.str(text, 1)) + U", " + cfg.digit_words(c.str(text, 2)); });
}

u32 normalize_short_model_codes(const u32& text, const HardTextLang& cfg) {
    static const Regex re(R"(\b([A-Z]{1,2})(\d{1,2})\b)");
    return replace_bounded(
        re, text,
        [](const u32& src, size_t st, size_t en) {
            auto bad = [](uint32_t c) { return pokka_uc::is_alphanumeric(c); };
            return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
        },
        [&](const Match& c) {
            return cfg.spell_letters(c.str(text, 1)) + U" " + cfg.int_to_words(parse_i128_or(c.str(text, 2)));
        });
}

} // namespace norm

namespace {

// ============================================================================
// en.rs
// ============================================================================

u32 en_format_date(uint32_t day, uint32_t month, const long long* year, const u32&) {
    std::string m_name = month < 13 ? EN_MONTHS[month] : "";
    std::string d_ord = ordinal_words(from_ll(day));
    if (year) {
        return W(m_name + " " + d_ord + ", " + year_words(*year));
    }
    return W(m_name + " " + d_ord);
}

const char* const EN_DIGITS[10] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"};

u32 en_int_cfg(const i128& n) {
    return en_int_default(parse_i128_or0(n.to_string()));
}

const HardTextLang& en_hard_cfg() {
    static const HardTextLang cfg = {
        "dot",
        "point",
        "slash",
        "at",
        "dash",
        "underscore",
        "colon",
        "plus",
        "number",
        EN_DIGITS,
        {U"on", U"by", U"until", U"before", U"after", U"since", U"from", U"dated", U"due"},
        {U"call", U"dial", U"phone", U"text", U"ring", U"at", U"number"},
        en_int_cfg,
        en_format_date,
    };
    return cfg;
}

u32 en_unit_code_digits_to_words(const u32& digits) {
    if (digits.size() >= 2 && digits[0] == '0') {
        std::vector<u32> parts;
        for (auto c : digits) {
            if (pokka_uc::is_ascii_digit(c)) {
                parts.push_back(c == '0' ? U"oh" : W(EN_ONES[c - '0']));
            }
        }
        return join(parts, U" ");
    }
    long long n = Pll(digits, 0);
    if (digits.size() <= 2) {
        return W(int_words_ll(n));
    }
    long long hi = n / 100, lo = n % 100;
    std::string hi_words;
    if (digits.size() == 3) {
        hi_words = EN_ONES[hi];
    } else if (lo == 0 && hi % 10 == 0) {
        return W(std::string(EN_ONES[hi / 10]) + " thousand");
    } else {
        hi_words = int_words_ll(hi);
    }
    if (lo == 0) {
        return W(hi_words + " hundred");
    }
    if (lo < 10) {
        return W(hi_words + " oh " + EN_ONES[lo]);
    }
    return W(hi_words + " " + int_words_ll(lo));
}

enum class TitleCond { Always, FollowedByUpper, StreetSuffix, FollowedByDigit, NotFollowedByAlnum };

struct EnTables {
    std::unordered_set<u32> initialisms, pronounceable, short_caps;
    std::unordered_map<u32, u32> alnum_map, compound_units;
    std::unordered_map<u32, std::pair<u32, u32>> units_sp;
    Regex re_phone{R"(\b(\d{3})-(\d{3})-(\d{4})\b)"};
    Regex re_duration_hm{R"(\b(\d{1,2})\s*h\s*([0-5]\d)(?:\s*m(?:in)?)?\b)"};
    Regex re_time_range{R"(\b([01]?\d|2[0-3]):([0-5]\d)\s*[-–—]\s*([01]?\d|2[0-3]):([0-5]\d)\b)"};
    Regex re_time{R"((?i)\b([01]?\d|2[0-3]):([0-5]\d)(?:\s*(a\.?m\.?|p\.?m\.?))?)"};
    Regex re_hour_ampm{R"((?i)\b([1-9]|1[0-2])\s*(a\.?m\.?|p\.?m\.?))"};
    Regex re_currency_range{
        R"(([$€£¥])\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*[-–—]\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\b)"};
    Regex re_currency{
        R"((?i)([+-])?(?:(US|CA|AU|HK|NZ))?([$€£¥])\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s*(million|billion|trillion|thousand|bn|tn|m|k|b))?\b)"};
    Regex re_percent{R"(([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+)(?:\.(\d+))?\s*%)"};
    Regex re_day_range{
        R"(\b(Mon|Tues?|Wed|Thurs?|Thu|Fri|Sat|Sun)\.?\s*[-–—]\s*(Mon|Tues?|Wed|Thurs?|Thu|Fri|Sat|Sun)(\.?))"};
    Regex re_month_range{
        R"(\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?\s*[-–—]\s*(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)(\.?))"};
    Regex re_month_abbrev{R"(\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)(\.?))"};
    Regex re_day_abbrev{R"(\b(Mon|Tues?|Wed|Thurs?|Thu|Fri|Sat|Sun)(\.?))"};
    Regex re_month_day_ord{
        R"(\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+([1-9]|[12]\d|3[01])\b)"};
    Regex re_ordinal{R"((?i)\b(\d+)(st|nd|rd|th)\b)"};
    Regex re_decade{R"(\b(1[5-9]\d0|20[0-2]0)s\b)"};
    Regex re_num_unit{
        R"(([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+(?:\.\d+)?)(?:\s*(km/h|m/s²|m/s|mph|kph|°C|℃|°F|℉|°|m²|m³|km²|kWh|Wh|kHz|MHz|GHz|Hz|KB|MB|GB|TB|Mbps|Gbps|kW|MW|GW|dB|km|cm|mm|kg|mg|ml|ms|oz|lbs|lb|ft|yd)|\s+(m)))"};
    Regex re_unit_compound{R"((?i)\b(km/h|kph|mph|m/s²|m/s|ft/s|mi/h|g/cm3|kg/m3)\b)"};
    Regex re_alnum{R"(\b(Q[1-4]|F1|MP3|MP4|CO2|H2O|B2B|B2C|3D|4K|5G|4G|3G|2D|8K|FP16|FP32|BF16|INT8)\b)"};
    Regex re_unit_code_ctx{
        R"(\b((?i:Suites?|Ste\.?|Apt\.?|Apartments?|Rooms?|Rm\.?|Units?|Gates?|Buildings?|Bldg\.?|Floors?|Fl\.?|Terminals?|Concourses?|Sections?|Sec\.?|Lots?|Box(?:es)?|Numbers?|Flights?|Rows?|Seats?|Aisles?|Bays?|Docks?|Piers?|Tracks?|Platforms?|Cabins?|Wards?|Halls?|Wings?|Blocks?|Towers?|Levels?|Lockers?|Desks?|Exits?|Routes?|Spaces?|Stalls?|Zones?|Doors?))\s+(?:(\d{1,4})([A-Z])|([A-Z])(\d{1,4})))"};
    Regex re_fraction{R"(\b([1-9])/(2|3|4|5|6|8|10)\b)"};
    Regex re_24_7{R"(\b24/7\b)"};
    Regex re_number{R"(([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+)(?:\.(\d+))?)"};
    Regex re_dotted_init{R"(\b(?:[A-Z]\.){2,5})"};
    Regex re_allcaps{R"(\b([A-Z]{2,6})\b)"};
    Regex re_alpha2{R"([A-Za-z]{2,})"};
    struct Title {
        std::unique_ptr<Regex> re;
        u32 repl;
        TitleCond cond;
    };
    std::vector<Title> titles;

    EnTables() {
        for (const char* w :
             {"AI",   "API",   "ATM",  "AWS",  "BBC",  "BGP",   "BPM",  "BYU",  "CBS",  "CD",  "CDC", "CEO",  "CFO",
              "CIA",  "CLI",   "CNN",  "COO",  "CPU",  "CSS",   "CST",  "CTO",  "CVS",  "DC",  "DDP", "DIY",  "DMV",
              "DNA",  "DNS",   "DOJ",  "DOT",  "DVD",  "ECG",   "EEG",  "EKG",  "EMA",  "EMT", "EPA", "ESPN", "EST",
              "ETA",  "EU",    "FAA",  "FAQ",  "FBI",  "FCC",   "FDA",  "FDIC", "FM",   "FPS", "FTC", "FYI",  "GCP",
              "GDP",  "GMT",   "GOP",  "GPS",  "GPU",  "GUI",   "HBO",  "HD",   "HDD",  "HIV", "HMO", "HR",   "HTML",
              "HTTP", "HTTPS", "IBM",  "ICU",  "ID",   "IMF",   "IPO",  "IQ",   "IRA",  "IRS", "ISP", "JFK",  "KGB",
              "KPI",  "KPH",   "LCD",  "LED",  "LGBT", "LLC",   "LLM",  "LP",   "MBA",  "MD",  "MIT", "ML",   "MLB",
              "MLS",  "MPH",   "MRI",  "MST",  "MTV",  "NAACP", "NBA",  "NBC",  "NCAA", "NFL", "NGO", "NHL",  "NIH",
              "NLP",  "NPR",   "NSA",  "NSF",  "NY",   "NYC",   "NYPD", "NYU",  "PBS",  "PC",  "PCM", "PDF",  "PGA",
              "PHD",  "PHP",   "POW",  "PR",   "PST",  "PTSD",  "PVC",  "RGB",  "RNA",  "ROI", "RPM", "RSVP", "RTX",
              "RV",   "SDK",   "SEC",  "SF",   "SMS",  "SQL",   "SSD",  "SSH",  "SSL",  "SUV", "TBA", "TBD",  "TCP",
              "TLS",  "TMI",   "TSA",  "TTS",  "TV",   "UCLA",  "UDP",  "UFO",  "UK",   "UN",  "UPS", "URL",  "US",
              "USA",  "USB",   "USDA", "USPS", "UTC",  "UV",    "VA",   "VC",   "VCR",  "VHS", "VIP", "VPN",  "VS",
              "WHO",  "WTO",   "WWII", "XML"}) {
            initialisms.insert(W(w));
        }
        for (const char* w :
             {"AIDS",  "ASAP",    "ASCII", "AWOL",   "BASIC",  "COBOL", "COVID", "DARPA",  "FEMA",  "FIFA",
              "FLAC",  "FORTRAN", "GIF",   "ICANN",  "JPEG",   "LASER", "NAFTA", "NASA",   "NATO",  "NORAD",
              "OPEC",  "OSHA",    "PIN",   "POTUS",  "RADAR",  "RAM",   "ROM",   "SCOTUS", "SCUBA", "SIM",
              "SONAR", "STEM",    "SWAT",  "UNESCO", "UNICEF", "YAML",  "ZIP"}) {
            pronounceable.insert(W(w));
        }
        for (const char* w :
             {"A",       "I",    "AM",    "AN",     "AS",     "AT",    "BE",   "BY",   "DO",    "GO",   "HE",   "HI",
              "IF",      "IN",   "IS",    "IT",     "ME",     "MY",    "NO",   "OF",   "OH",    "OK",   "ON",   "OR",
              "SO",      "TO",   "UP",    "WE",     "ALL",    "AND",   "ANY",  "ARE",  "BAD",   "BIG",  "BUT",  "CAN",
              "DAY",     "DID",  "END",   "FAR",    "FOR",    "GET",   "GOD",  "GOT",  "HAD",   "HAS",  "HER",  "HIM",
              "HIS",     "HOT",  "HOW",   "ITS",    "LET",    "MAN",   "MAY",  "NEW",  "NOT",   "NOW",  "OFF",  "OLD",
              "ONE",     "OUR",  "OUT",   "OWN",    "PUT",    "RAN",   "RED",  "RUN",  "SAW",   "SAY",  "SEA",  "SEE",
              "SET",     "SHE",  "SIT",   "SIX",    "SUN",    "TEN",   "THE",  "TOO",  "TOP",   "TRY",  "TWO",  "USE",
              "WAR",     "WAS",  "WAY",   "WHO",    "WHY",    "WIN",   "WON",  "YES",  "YET",   "YOU",  "ACT",  "BOOK",
              "CHAPTER", "PART", "SCENE", "STOP",   "HELP",   "WAIT",  "LOOK", "HERE", "THERE", "WHAT", "WHEN", "WHERE",
              "LOVE",    "LIVE", "GOOD",  "BEST",   "FREE",   "REAL",  "TRUE", "NEWS", "TIME",  "LIFE", "WORK", "HOME",
              "BACK",    "DOWN", "OVER",  "JUST",   "ONLY",   "VERY",  "MUCH", "MORE", "MOST",  "SOME", "SUCH", "THAN",
              "THAT",    "THEM", "THEN",  "THEY",   "THIS",   "WANT",  "WELL", "WERE", "WILL",  "WITH", "YOUR", "FROM",
              "HAVE",    "BEEN", "INTO",  "LIKE",   "MAKE",   "MADE",  "SAID", "SAYS", "TOLD",  "CALL", "CAME", "COME",
              "DONE",    "EACH", "EVEN",  "EVER",   "FIND",   "FIVE",  "FOUR", "GAVE", "GIVE",  "GOES", "GONE", "HALF",
              "HAND",    "HARD", "HEAD",  "HEAR",   "HIGH",   "HOLD",  "KEEP", "KIND", "KNEW",  "KNOW", "LAST", "LEFT",
              "LESS",    "LONG", "MEAN",  "MIND",   "MOVE",   "MUST",  "NAME", "NEAR", "NEED",  "NEXT", "NINE", "NONE",
              "ONCE",    "OPEN", "PLAY",  "READ",   "REST",   "ROOM",  "SAME", "SEEM", "SEEN",  "SEND", "SENT", "SHOW",
              "SIDE",    "SOON", "SURE",  "TAKE",   "TALK",   "TELL",  "TOOK", "TURN", "UPON",  "USED", "YEAR", "ZERO",
              "OKAY",    "YEAH", "HELLO", "PLEASE", "THANKS", "SORRY", "NEVER"}) {
            short_caps.insert(W(w));
        }
        const std::pair<const char*, const char*> am[] = {
            {"Q1", "Q one"},         {"Q2", "Q two"},      {"Q3", "Q three"},       {"Q4", "Q four"},
            {"F1", "F one"},         {"MP3", "M P three"}, {"MP4", "M P four"},     {"CO2", "C O two"},
            {"H2O", "H two O"},      {"B2B", "B two B"},   {"B2C", "B two C"},      {"3D", "three D"},
            {"2D", "two D"},         {"4K", "four K"},     {"8K", "eight K"},       {"5G", "five G"},
            {"4G", "four G"},        {"3G", "three G"},    {"FP16", "F P sixteen"}, {"FP32", "F P thirty-two"},
            {"BF16", "B F sixteen"}, {"INT8", "int eight"}};
        for (const auto& p : am) {
            alnum_map[W(p.first)] = W(p.second);
        }
        const std::pair<const char*, const char*> cu[] = {{"km/h", "kilometers per hour"},
                                                          {"kph", "kilometers per hour"},
                                                          {"mph", "miles per hour"},
                                                          {"mi/h", "miles per hour"},
                                                          {"m/s", "meters per second"},
                                                          {"m/s²", "meters per second squared"},
                                                          {"ft/s", "feet per second"},
                                                          {"g/cm3", "grams per cubic centimeter"},
                                                          {"kg/m3", "kilograms per cubic meter"}};
        for (const auto& p : cu) {
            compound_units[W(p.first)] = W(p.second);
        }
        const char* const us[][3] = {{"°C", "degree Celsius", "degrees Celsius"},
                                     {"℃", "degree Celsius", "degrees Celsius"},
                                     {"°F", "degree Fahrenheit", "degrees Fahrenheit"},
                                     {"℉", "degree Fahrenheit", "degrees Fahrenheit"},
                                     {"°", "degree", "degrees"},
                                     {"km/h", "kilometer per hour", "kilometers per hour"},
                                     {"kph", "kilometer per hour", "kilometers per hour"},
                                     {"mph", "mile per hour", "miles per hour"},
                                     {"m/s²", "meter per second squared", "meters per second squared"},
                                     {"m/s", "meter per second", "meters per second"},
                                     {"m²", "square meter", "square meters"},
                                     {"m³", "cubic meter", "cubic meters"},
                                     {"km²", "square kilometer", "square kilometers"},
                                     {"kWh", "kilowatt hour", "kilowatt hours"},
                                     {"Wh", "watt hour", "watt hours"},
                                     {"km", "kilometer", "kilometers"},
                                     {"cm", "centimeter", "centimeters"},
                                     {"mm", "millimeter", "millimeters"},
                                     {"kg", "kilogram", "kilograms"},
                                     {"mg", "milligram", "milligrams"},
                                     {"ml", "milliliter", "milliliters"},
                                     {"ms", "millisecond", "milliseconds"},
                                     {"Hz", "hertz", "hertz"},
                                     {"kHz", "kilohertz", "kilohertz"},
                                     {"MHz", "megahertz", "megahertz"},
                                     {"GHz", "gigahertz", "gigahertz"},
                                     {"KB", "kilobyte", "kilobytes"},
                                     {"MB", "megabyte", "megabytes"},
                                     {"GB", "gigabyte", "gigabytes"},
                                     {"TB", "terabyte", "terabytes"},
                                     {"Mbps", "megabit per second", "megabits per second"},
                                     {"Gbps", "gigabit per second", "gigabits per second"},
                                     {"kW", "kilowatt", "kilowatts"},
                                     {"MW", "megawatt", "megawatts"},
                                     {"GW", "gigawatt", "gigawatts"},
                                     {"dB", "decibel", "decibels"},
                                     {"oz", "ounce", "ounces"},
                                     {"lb", "pound", "pounds"},
                                     {"lbs", "pound", "pounds"},
                                     {"ft", "foot", "feet"},
                                     {"yd", "yard", "yards"},
                                     {"m", "meter", "meters"}};
        for (const auto& u : us) {
            units_sp[W(u[0])] = {W(u[1]), W(u[2])};
        }
        const struct {
            const char* re;
            const char* repl;
            TitleCond cond;
        } ta[] = {
            {R"(\bDr\.)", "Doctor", TitleCond::FollowedByUpper},
            {R"(\bMr\.)", "Mister", TitleCond::FollowedByUpper},
            {R"(\bMrs\.)", "Missus", TitleCond::FollowedByUpper},
            {R"(\bMs\.)", "Miz", TitleCond::FollowedByUpper},
            {R"(\bProf\.)", "Professor", TitleCond::FollowedByUpper},
            {R"(\bRev\.)", "Reverend", TitleCond::FollowedByUpper},
            {R"(\bGen\.)", "General", TitleCond::FollowedByUpper},
            {R"(\bCol\.)", "Colonel", TitleCond::FollowedByUpper},
            {R"(\bCapt\.)", "Captain", TitleCond::FollowedByUpper},
            {R"(\bLt\.)", "Lieutenant", TitleCond::FollowedByUpper},
            {R"(\bSgt\.)", "Sergeant", TitleCond::FollowedByUpper},
            {R"(\bSen\.)", "Senator", TitleCond::FollowedByUpper},
            {R"(\bRep\.)", "Representative", TitleCond::FollowedByUpper},
            {R"(\bGov\.)", "Governor", TitleCond::FollowedByUpper},
            {R"(\bPres\.)", "President", TitleCond::FollowedByUpper},
            {R"(\bSt\.)", "Saint", TitleCond::FollowedByUpper},
            {R"(\s+St\.)", " Street", TitleCond::StreetSuffix},
            {R"(\s+Ave\.)", " Avenue", TitleCond::StreetSuffix},
            {R"(\s+Blvd\.)", " Boulevard", TitleCond::StreetSuffix},
            {R"(\s+Rd\.)", " Road", TitleCond::StreetSuffix},
            {R"(\bJr\.)", "Junior", TitleCond::Always},
            {R"(\bSr\.)", "Senior", TitleCond::Always},
            {R"((?i)\bvs\.)", "versus", TitleCond::Always},
            {R"((?i)\betc\.)", "et cetera", TitleCond::Always},
            {R"((?i)\be\.g\.)", "for example", TitleCond::Always},
            {R"((?i)\bi\.e\.)", "that is", TitleCond::Always},
            {R"((?i)\bapprox\.)", "approximately", TitleCond::Always},
            {R"(\bNo\.)", "Number", TitleCond::FollowedByDigit},
            {R"(\bno\.)", "number", TitleCond::FollowedByDigit},
            {R"(\bVol\.)", "Volume", TitleCond::FollowedByDigit},
            {R"(\bFig\.)", "Figure", TitleCond::FollowedByDigit},
            {R"(\bPh\.D\.)", "P H D", TitleCond::NotFollowedByAlnum},
            {R"(\bInc\.)", "Incorporated", TitleCond::Always},
            {R"(\bCorp\.)", "Corporation", TitleCond::Always},
            {R"(\bLtd\.)", "Limited", TitleCond::Always},
        };
        for (const auto& t : ta) {
            titles.push_back({std::make_unique<Regex>(t.re), W(t.repl), t.cond});
        }
    }
};

const EnTables& en_tables() {
    static const EnTables t;
    return t;
}

u32 expand_en_month(const u32& a) {
    static const std::unordered_map<u32, const char*> m = {
        {U"Jan", "January"}, {U"Feb", "February"}, {U"Mar", "March"},   {U"Apr", "April"},     {U"May", "May"},
        {U"Jun", "June"},    {U"Jul", "July"},     {U"Aug", "August"},  {U"Sep", "September"}, {U"Sept", "September"},
        {U"Oct", "October"}, {U"Nov", "November"}, {U"Dec", "December"}};
    auto it = m.find(a);
    return it == m.end() ? u32() : W(it->second);
}

u32 expand_en_day(const u32& a) {
    static const std::unordered_map<u32, const char*> m = {
        {U"Mon", "Monday"},   {U"Tue", "Tuesday"},   {U"Tues", "Tuesday"},   {U"Wed", "Wednesday"},
        {U"Thu", "Thursday"}, {U"Thur", "Thursday"}, {U"Thurs", "Thursday"}, {U"Fri", "Friday"},
        {U"Sat", "Saturday"}, {U"Sun", "Sunday"}};
    auto it = m.find(a);
    return it == m.end() ? u32() : W(it->second);
}

bool en_full_month_prefix(const u32& s) {
    for (int i = 1; i <= 12; i++) {
        u32 m = W(EN_MONTHS[i]);
        if (starts_with(s, m)) {
            if (!(s.size() > m.size() && pokka_uc::is_ascii_alnum(s[m.size()]))) {
                return true;
            }
        }
    }
    return false;
}

bool followed_by_day_or_year(const u32& rest) {
    u32 t = trim_start(rest);
    if (rest.size() == t.size()) {
        return false;
    }
    size_t dl = 0;
    while (dl < t.size() && pokka_uc::is_ascii_digit(t[dl])) {
        dl++;
    }
    if (dl == 0) {
        return false;
    }
    u32 num = t.substr(0, dl), after = t.substr(dl);
    if (!after.empty() && after[0] == '.' && after.size() > 1 && pokka_uc::is_ascii_digit(after[1])) {
        return false;
    }
    if (!after.empty() && (after[0] == '%' || after[0] == ':' || after[0] == '/')) {
        return false;
    }
    if (dl <= 2) {
        bool valid_ord = after.empty() || !pokka_uc::is_ascii_alnum(after[0]);
        if (!valid_ord) {
            for (const char32_t* suf : {U"st", U"nd", U"rd", U"th"}) {
                if (after.size() >= 2 && eq_ignore_ascii_case(after.substr(0, 2), suf) &&
                    !(after.size() > 2 && pokka_uc::is_ascii_alnum(after[2]))) {
                    valid_ord = true;
                    break;
                }
            }
        }
        uint32_t d;
        return valid_ord && parse_u32(num, d) && d >= 1 && d <= 31;
    }
    if (dl == 4) {
        bool boundary = after.empty() || !pokka_uc::is_ascii_alnum(after[0]);
        uint32_t y;
        return boundary && parse_u32(num, y) && y >= 1500 && y <= 2099;
    }
    return false;
}

bool preceded_by_day_num(const u32& prefix) {
    u32 s = trim_end(prefix);
    if (s.size() == prefix.size()) {
        return false;
    }
    u32 before_of;
    if (ends_with(s, U"of") || ends_with(s, U"OF")) {
        before_of = s.substr(0, s.size() - 2);
        if (!before_of.empty() && ws(before_of.back())) {
            s = trim_end(before_of);
        }
    }
    for (const char32_t* suf : {U"st", U"nd", U"rd", U"th", U"ST", U"ND", U"RD", U"TH"}) {
        u32 sf(suf);
        if (ends_with(s, sf)) {
            u32 stem = s.substr(0, s.size() - sf.size());
            if (!stem.empty() && pokka_uc::is_ascii_digit(stem.back())) {
                s = stem;
                break;
            }
        }
    }
    size_t i = s.size();
    while (i > 0 && pokka_uc::is_ascii_digit(s[i - 1])) {
        i--;
    }
    u32 digits = s.substr(i);
    if (digits.empty() || digits.size() > 2) {
        return false;
    }
    if (i > 0 && (pokka_uc::is_ascii_alnum(s[i - 1]) || s[i - 1] == '/' || s[i - 1] == '.')) {
        return false;
    }
    uint32_t d;
    return parse_u32(digits, d) && d >= 1 && d <= 31;
}

bool preceded_by_word_in(const u32& prefix, const std::vector<u32>& words) {
    u32 t = trim_end(prefix);
    if (t.size() == prefix.size()) {
        return false;
    }
    size_t i = t.size();
    while (i > 0 && pokka_uc::is_ascii_alpha(t[i - 1])) {
        i--;
    }
    if (i > 0 && pokka_uc::is_ascii_alnum(t[i - 1])) {
        return false;
    }
    u32 w = t.substr(i);
    for (const auto& c : words) {
        if (eq_ignore_ascii_case(w, c)) {
            return true;
        }
    }
    return false;
}

bool keep_sentence_period(bool has_dot, const u32& rest) {
    if (!has_dot) {
        return false;
    }
    u32 t = trim_start(rest);
    if (t.empty()) {
        return true;
    }
    if (rest.size() > t.size()) {
        if (pokka_uc::is_ascii_upper(t[0]) && !en_full_month_prefix(t)) {
            return true;
        }
    }
    return false;
}

bool followed_by_at_time(const u32& rest) {
    u32 t = trim_start(rest);
    if (t.size() == rest.size()) {
        return false;
    }
    u32 after_at;
    if (starts_with(t, U"at") || starts_with(t, U"At")) {
        after_at = t.substr(2);
    } else {
        return false;
    }
    u32 after_sp = trim_start(after_at);
    if (after_sp.size() == after_at.size()) {
        return false;
    }
    if (!after_sp.empty() && pokka_uc::is_ascii_digit(after_sp[0])) {
        return true;
    }
    size_t wl = 0;
    while (wl < after_sp.size() && pokka_uc::is_ascii_alpha(after_sp[wl])) {
        wl++;
    }
    u32 w = after_sp.substr(0, wl);
    for (const char32_t* tw : {U"noon", U"midnight", U"one", U"two", U"three", U"four", U"five", U"six", U"seven",
                               U"eight", U"nine", U"ten", U"eleven", U"twelve"}) {
        if (eq_ignore_ascii_case(w, tw)) {
            return true;
        }
    }
    return false;
}

u32 expand_en_calendar_abbrevs(const u32& input, const EnTables& t) {
    auto range_check = [](const u32& src, size_t st, size_t en) {
        return !some_and(prev_char(src, st), is_ascii_alnum_or_slash) &&
               !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); });
    };
    u32 s = replace_bounded(t.re_day_range, input, range_check, [&](const Match& c) {
        bool has_dot = !c.str(input, 3).empty();
        u32 rest = input.substr(c.end());
        u32 dot = keep_sentence_period(has_dot, rest) ? U"." : U"";
        return expand_en_day(c.str(input, 1)) + U" through " + expand_en_day(c.str(input, 2)) + dot;
    });
    {
        const u32 in = s;
        s = replace_bounded(t.re_month_range, in, range_check, [&](const Match& c) {
            bool has_dot = !c.str(in, 3).empty();
            u32 rest = in.substr(c.end());
            u32 dot = keep_sentence_period(has_dot, rest) ? U"." : U"";
            return expand_en_month(c.str(in, 1)) + U" through " + expand_en_month(c.str(in, 2)) + dot;
        });
    }
    static const std::vector<u32> MONTH_PREPS = {U"in",    U"by",     U"on",    U"of",     U"from",    U"since",
                                                 U"until", U"before", U"after", U"during", U"through", U"for"};
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_month_abbrev, in,
            [&](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st), is_ascii_alnum_or_slash) ||
                    some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); })) {
                    return false;
                }
                u32 matched = src.substr(st, en - st);
                bool has_dot = !matched.empty() && matched.back() == '.';
                u32 abbr = trim_end_matches(matched, U".");
                u32 prefix = src.substr(0, st), rest = src.substr(en);
                if (followed_by_day_or_year(rest) || preceded_by_day_num(prefix)) {
                    return true;
                }
                if (has_dot) {
                    if (abbr == U"Jan" || abbr == U"Jun" || abbr == U"Mar") {
                        return preceded_by_word_in(prefix, MONTH_PREPS);
                    }
                    return true;
                }
                return false;
            },
            [&](const Match& c) {
                u32 full = expand_en_month(c.str(in, 1));
                bool has_dot = !c.str(in, 2).empty();
                u32 rest = in.substr(c.end());
                return keep_sentence_period(has_dot, rest) ? full + U"." : full;
            });
    }
    static const std::vector<u32> DAY_PREPS = {U"on", U"every", U"next",   U"last", U"this",
                                               U"by", U"until", U"before", U"after"};
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_day_abbrev, in,
            [&](const u32& src, size_t st, size_t en) {
                if (some_and(prev_char(src, st), is_ascii_alnum_or_slash) ||
                    some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); })) {
                    return false;
                }
                u32 matched = src.substr(st, en - st);
                bool has_dot = !matched.empty() && matched.back() == '.';
                u32 abbr = trim_end_matches(matched, U".");
                u32 prefix = src.substr(0, st), rest = src.substr(en);
                u32 after_comma = (!rest.empty() && rest[0] == ',') ? rest.substr(1) : rest;
                u32 after_sep = trim_start(after_comma);
                bool has_sep = after_sep.size() < after_comma.size();
                if (has_sep && en_full_month_prefix(after_sep)) {
                    return true;
                }
                if (!rest.empty() && rest[0] == ',' && followed_by_day_or_year(after_comma)) {
                    return true;
                }
                if (followed_by_at_time(rest)) {
                    return true;
                }
                if (has_dot && (abbr == U"Mon" || abbr == U"Tue" || abbr == U"Tues" || abbr == U"Thu" ||
                                abbr == U"Thur" || abbr == U"Thurs" || abbr == U"Fri")) {
                    return true;
                }
                return preceded_by_word_in(prefix, DAY_PREPS);
            },
            [&](const Match& c) {
                u32 full = expand_en_day(c.str(in, 1));
                bool has_dot = !c.str(in, 2).empty();
                u32 rest = in.substr(c.end());
                return keep_sentence_period(has_dot, rest) ? full + U"." : full;
            });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_month_day_ord, in,
            [](const u32& src, size_t, size_t en) {
                if (some_and(next_char(src, en), [](uint32_t c) {
                        return pokka_uc::is_ascii_alnum(c) || c == '%' || c == ':' || c == '/' || c == U'°';
                    })) {
                    return false;
                }
                if (en < src.size() && src[en] == '.' && en + 1 < src.size() && pokka_uc::is_ascii_digit(src[en + 1])) {
                    return false;
                }
                return true;
            },
            [&](const Match& c) {
                auto day = parse_i128(A(c.str(in, 2)));
                return c.str(in, 1) + U" " + W(ordinal_words(day ? *day : from_ll(1)));
            });
    }
    return s;
}

u32 en_decimal_default(const u32& s) {
    return W(decimal_words(A(s), "negative"));
}

u32 normalize_en(const u32& text, const std::function<bool(const std::string&)>& is_known_word,
                 const std::string& variety) {
    const EnTables& t = en_tables();
    const HardTextLang& cfg = en_hard_cfg();
    const std::string neg_word = (variety == "en-GB" || variety == "en-AU") ? "minus" : "negative";

    // 0. Unicode minus, URLs/emails/filenames/versions, numeric dates
    u32 s = contains(text, U'−') ? replace_all_str(text, U"−", U"-") : text;
    s = normalize_web_files_versions(s, cfg);
    s = normalize_numeric_dates(s, cfg, true);

    // 1. Phone numbers
    {
        const u32 in = s;
        s = t.re_phone.replace_all(in, [&](const Match& c) {
            return W(digits_words(A(c.str(in, 1))) + ", " + digits_words(A(c.str(in, 2))) + ", " +
                     digits_words(A(c.str(in, 3))));
        });
    }
    s = normalize_codes_and_phones(s, cfg);
    s = normalize_zero_padded_hyphen_codes(s, cfg);

    // 2. Durations, time ranges, times
    {
        const u32 in = s;
        s = t.re_duration_hm.replace_all(in, [&](const Match& c) {
            long long h = Pll(c.str(in, 1), 0), m = Pll(c.str(in, 2), 0);
            std::string h_unit = h == 1 ? "hour" : "hours";
            std::string m_w = m == 0 ? std::string() : " " + int_words_ll(m);
            return W(int_words_ll(h) + " " + h_unit + m_w);
        });
    }
    {
        const u32 in = s;
        s = t.re_time_range.replace_all(in, [&](const Match& c) {
            return c.str(in, 1) + U":" + c.str(in, 2) + U" to " + c.str(in, 3) + U":" + c.str(in, 4);
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_time, in,
            [](const u32& src, size_t, size_t en) {
                return !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); });
            },
            [&](const Match& c) {
                long long hh = Pll(c.str(in, 1), 0), mm = Pll(c.str(in, 2), 0);
                std::string hw = int_words_ll(hh);
                std::string out;
                if (mm == 0) {
                    out = c.has(3) ? hw : hw + " o'clock";
                } else if (mm < 10) {
                    out = hw + " oh " + EN_ONES[mm];
                } else {
                    out = hw + " " + int_words_ll(mm);
                }
                if (c.has(3)) {
                    u32 ap = c.str(in, 3);
                    out += pokka_uc::ascii_lower(ap[0]) == 'a' ? " A M" : " P M";
                }
                return W(out);
            });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_hour_ampm, in,
            [](const u32& src, size_t, size_t en) {
                return !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); });
            },
            [&](const Match& c) {
                long long hh = Pll(c.str(in, 1), 0);
                const char* suf = pokka_uc::ascii_lower(c.str(in, 2)[0]) == 'a' ? "A M" : "P M";
                return W(int_words_ll(hh) + " " + suf);
            });
    }

    // 2.5. Currency ranges, numeric ranges, math
    {
        const u32 in = s;
        s = t.re_currency_range.replace_all(in, [&](const Match& c) {
            u32 sym = c.str(in, 1);
            const char* plur = sym == U"$" ? "dollars" : sym == U"€" ? "euros" : sym == U"£" ? "pounds" : "yen";
            return W(decimal_words(A(c.str(in, 2)), neg_word) + " to " + decimal_words(A(c.str(in, 3)), neg_word) +
                     " " + plur);
        });
    }
    s = normalize_numeric_ranges(s, U"to", false, en_decimal_default);
    static const MathFracWords EN_MATH = {"and a half",
                                          "one half",
                                          "one quarter",
                                          "three quarters",
                                          "one third",
                                          "two thirds",
                                          "plus",
                                          "minus",
                                          "times",
                                          "by",
                                          "equals",
                                          "plus or minus",
                                          "greater than or equal to",
                                          "less than or equal to"};
    s = normalize_fractions_and_math(s, EN_MATH, false);

    // 3. Currencies
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_currency, in,
            [](const u32& src, size_t st, size_t) { return !some_and(prev_char(src, st), is_ascii_alnum_or_slash); },
            [&](const Match& c) {
                std::string prefix;
                if (c.has(1)) {
                    prefix = c.str(in, 1) == U"-" ? neg_word + " " : "plus ";
                }
                std::string cur_adj;
                if (c.has(2)) {
                    u32 cp = c.str(in, 2);
                    for (auto& ch : cp) {
                        ch = pokka_uc::ascii_upper(ch);
                    }
                    cur_adj = cp == U"US"   ? "U S "
                              : cp == U"CA" ? "Canadian "
                              : cp == U"AU" ? "Australian "
                              : cp == U"HK" ? "Hong Kong "
                              : cp == U"NZ" ? "New Zealand "
                                            : "";
                }
                u32 sym = c.str(in, 3);
                const char *sing, *plur, *sub_s, *sub_p;
                if (sym == U"$") {
                    sing = "dollar", plur = "dollars", sub_s = "cent", sub_p = "cents";
                } else if (sym == U"€") {
                    sing = "euro", plur = "euros", sub_s = "cent", sub_p = "cents";
                } else if (sym == U"£") {
                    sing = "pound", plur = "pounds", sub_s = "penny", sub_p = "pence";
                } else {
                    sing = "yen", plur = "yen", sub_s = "", sub_p = "";
                }
                u32 int_part = c.str(in, 4);
                I128 n_int = P(replace_all_str(int_part, U",", U""));
                bool n_is_one = !n_int.neg && n_int.mag == "1";
                if (c.has(6)) {
                    u32 sc_raw = pokka_uc::ascii_to_lower(c.str(in, 6));
                    std::string sc = A(sc_raw);
                    if (sc == "k" || sc == "thousand") {
                        sc = "thousand";
                    } else if (sc == "m" || sc == "million") {
                        sc = "million";
                    } else if (sc == "b" || sc == "bn" || sc == "billion") {
                        sc = "billion";
                    } else if (sc == "tn" || sc == "trillion") {
                        sc = "trillion";
                    }
                    std::string num = c.has(5) ? A(int_part) + "." + A(c.str(in, 5)) : A(int_part);
                    return W(prefix + decimal_words(num, neg_word) + " " + sc + " " + cur_adj + plur);
                }
                if (c.has(5)) {
                    u32 fp = c.str(in, 5);
                    if (*sub_p && fp.size() == 2) {
                        I128 cents = P(fp);
                        const char* unit = n_is_one ? sing : plur;
                        if (cents.mag == "0") {
                            return W(prefix + int_words(n_int, neg_word) + " " + cur_adj + unit);
                        }
                        const char* c_unit = cents.mag == "1" ? sub_s : sub_p;
                        if (n_int.mag == "0") {
                            return W(prefix + int_words(cents, neg_word) + " " + c_unit);
                        }
                        return W(prefix + int_words(n_int, neg_word) + " " + cur_adj + unit + " and " +
                                 int_words(cents, neg_word) + " " + c_unit);
                    }
                    return W(prefix + decimal_words(A(int_part) + "." + A(fp), neg_word) + " " + cur_adj + plur);
                }
                const char* unit = n_is_one ? sing : plur;
                return W(prefix + int_words(n_int, neg_word) + " " + cur_adj + unit);
            });
    }

    // 4. Percentages
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_percent, in,
            [](const u32& src, size_t st, size_t) { return !some_and(prev_char(src, st), is_ascii_alnum_or_slash); },
            [&](const Match& c) {
                std::string num = c.has(2) ? A(c.str(in, 1)) + "." + A(c.str(in, 2)) : A(c.str(in, 1));
                return W(decimal_words(num, neg_word) + " percent");
            });
    }

    // 4.5. calendar
    s = expand_en_calendar_abbrevs(s, t);

    // 5. Ordinals
    {
        const u32 in = s;
        s = t.re_ordinal.replace_all(in, [&](const Match& c) { return W(ordinal_words(P(c.str(in, 1)))); });
    }
    // 6. Decades
    {
        const u32 in = s;
        s = t.re_decade.replace_all(in, [&](const Match& c) {
            long long yr = Pll(c.str(in, 1), 0);
            long long hi = yr / 100, lo = yr % 100;
            if (lo == 0) {
                return W(int_words_ll(hi) + " hundreds");
            }
            std::string tens = EN_TENS[lo / 10];
            std::string pl =
                (!tens.empty() && tens.back() == 'y') ? tens.substr(0, tens.size() - 1) + "ies" : tens + "s";
            return W(int_words_ll(hi) + " " + pl);
        });
    }
    // 7. Number + unit
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_num_unit, in,
            [](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), is_ascii_alnum_or_slash) &&
                       !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); });
            },
            [&](const Match& c) {
                u32 num_s = c.str(in, 1);
                u32 unit = c.has(2) ? c.str(in, 2) : c.str(in, 3);
                const auto& sp = t.units_sp.at(unit);
                double val = parse_f64(replace_all_str(num_s, U",", U""));
                u32 words = W(decimal_words(A(num_s), neg_word));
                const u32& label = std::fabs(std::fabs(val) - 1.0) < 1e-9 ? sp.first : sp.second;
                return words + U" " + label;
            });
    }
    // 8. Standalone compound units
    {
        const u32 in = s;
        s = t.re_unit_compound.replace_all(in, [&](const Match& c) {
            u32 k = pokka_uc::ascii_to_lower(c.str(in, 1));
            auto it = t.compound_units.find(k);
            return it == t.compound_units.end() ? c.str(in, 1) : it->second;
        });
    }
    // 9. Contextual abbreviations
    for (const auto& ti : t.titles) {
        const u32 in = s;
        const TitleCond cond = ti.cond;
        s = replace_bounded(
            *ti.re, in,
            [cond](const u32& src, size_t st, size_t en) {
                switch (cond) {
                case TitleCond::Always:
                    return true;
                case TitleCond::FollowedByUpper: {
                    u32 rest = src.substr(en), tr = trim_start(rest);
                    return rest.size() > tr.size() && !tr.empty() && pokka_uc::is_ascii_upper(tr[0]);
                }
                case TitleCond::StreetSuffix: {
                    if (!some_and(prev_char(src, st), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); })) {
                        return false;
                    }
                    int64_t n = next_char(src, en);
                    if (n == NONE) {
                        return true;
                    }
                    uint32_t c = (uint32_t)n;
                    return ws(c) || c == ',' || c == ';' || c == ':' || c == ')';
                }
                case TitleCond::FollowedByDigit: {
                    u32 rest = trim_start(src.substr(en));
                    return !rest.empty() && pokka_uc::is_ascii_digit(rest[0]);
                }
                case TitleCond::NotFollowedByAlnum:
                    return !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); });
                }
                return false;
            },
            [&](const Match&) { return ti.repl; });
    }

    // 10. Acronyms, dotted initialisms, alphanumeric codes
    auto alpha_words = t.re_alpha2.find_all(s);
    bool shouted = false;
    if (alpha_words.size() >= 3) {
        size_t upper = 0;
        for (const auto& m : alpha_words) {
            bool all = true;
            for (int i = m.start(); i < m.end(); i++) {
                all &= pokka_uc::is_ascii_upper(s[i]);
            }
            upper += all ? 1 : 0;
        }
        shouted = (double)upper / (double)alpha_words.size() >= 0.6;
    }
    auto spell_out = [](const u32& w) {
        u32 o;
        for (size_t i = 0; i < w.size(); i++) {
            if (i) {
                o.push_back(' ');
            }
            o.push_back(w[i]);
        }
        return o;
    };
    {
        const u32 in = s;
        s = t.re_dotted_init.replace_all(in, [&](const Match& c) {
            u32 letters;
            for (auto ch : c.str(in, 0)) {
                if (ch != '.') {
                    letters.push_back(ch);
                }
            }
            return spell_out(letters);
        });
    }
    {
        const u32 in = s;
        s = t.re_alnum.replace_all(in, [&](const Match& c) {
            auto it = t.alnum_map.find(c.str(in, 1));
            return it == t.alnum_map.end() ? c.str(in, 1) : it->second;
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_unit_code_ctx, in,
            [](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), is_ascii_alnum_or_slash) &&
                       !some_and(next_char(src, en), is_ascii_alnum_or_slash);
            },
            [&](const Match& c) {
                u32 label = c.str(in, 1);
                if (c.has(2) && c.has(3)) {
                    return label + U" " + en_unit_code_digits_to_words(c.str(in, 2)) + U" " + c.str(in, 3);
                }
                return label + U" " + c.str(in, 4) + U" " + en_unit_code_digits_to_words(c.str(in, 5));
            });
    }
    s = normalize_short_model_codes(s, cfg);
    {
        const u32 in = s;
        s = t.re_allcaps.replace_all(in, [&](const Match& c) {
            u32 w = c.str(in, 1);
            if (t.pronounceable.count(w)) {
                return w;
            }
            if (t.initialisms.count(w)) {
                if (shouted && (w == U"ID" || w == U"US" || w == U"VS")) {
                    return w;
                }
                return spell_out(w);
            }
            if (shouted || t.short_caps.count(w)) {
                return w;
            }
            if (is_known_word(A(w)) || is_known_word(A(pokka_uc::ascii_to_lower(w)))) {
                return w;
            }
            bool vowel = false;
            for (auto ch : w) {
                vowel |= ch == 'A' || ch == 'E' || ch == 'I' || ch == 'O' || ch == 'U' || ch == 'Y';
            }
            if (!vowel) {
                return spell_out(w);
            }
            return w;
        });
    }

    // 11. 24/7 and simple fractions
    s = t.re_24_7.replace_all(u32(s), U"twenty-four seven");
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_fraction, in,
            [](const u32& src, size_t st, size_t en) {
                bool bad_prev = st >= 2 && src[st - 1] == '/' && pokka_uc::is_ascii_digit(src[st - 2]);
                bool bad_next = next_char(src, en) == (int64_t)'/';
                return !bad_prev && !bad_next;
            },
            [&](const Match& c) {
                long long num = Pll(c.str(in, 1), 1), den = Pll(c.str(in, 2), 2);
                const char *sing, *plur;
                switch (den) {
                case 2:
                    sing = "half", plur = "halves";
                    break;
                case 3:
                    sing = "third", plur = "thirds";
                    break;
                case 4:
                    sing = "quarter", plur = "quarters";
                    break;
                case 5:
                    sing = "fifth", plur = "fifths";
                    break;
                case 6:
                    sing = "sixth", plur = "sixths";
                    break;
                case 8:
                    sing = "eighth", plur = "eighths";
                    break;
                default:
                    sing = "tenth", plur = "tenths";
                    break;
                }
                return W(int_words_ll(num) + " " + (num == 1 ? sing : plur));
            });
    }

    // 12. Remaining numbers, decimals, bare years
    {
        const u32 in = s;
        s = replace_bounded(
            t.re_number, in,
            [](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), is_ascii_alnum_or_slash) &&
                       !some_and(next_char(src, en), is_ascii_alnum_or_slash);
            },
            [&](const Match& c) {
                u32 int_part = c.str(in, 1);
                if (c.has(2)) {
                    return W(decimal_words(A(int_part) + "." + A(c.str(in, 2)), neg_word));
                }
                if (!contains(int_part, U',') && int_part[0] != '-' && int_part[0] != '+' && int_part.size() == 4) {
                    auto yr = parse_i128(A(int_part));
                    if (yr) {
                        long long y = small_value(yr->mag);
                        if (y >= 1500 && y <= 2099) {
                            return W(year_words(y));
                        }
                    }
                }
                bool pos = int_part[0] == '+';
                I128 n = P(replace_all_str(int_part, U",", U""));
                if (cmp_mag(n.mag, "1000000000000000") >= 0) {
                    return W(digits_words(A(int_part)));
                }
                std::string words = int_words(n, neg_word);
                return W(pos ? "plus " + words : words);
            });
    }
    return collapse_ws(s);
}

// ============================================================================
// mod.rs
// ============================================================================

uint32_t ascii_decimal(uint32_t c) {
    if (c < 0x80 || pokka_uc::general_category(c) != pokka_uc::GC_ND) {
        return c;
    }
    uint32_t first = c;
    while (first > 0 && pokka_uc::general_category(first - 1) == pokka_uc::GC_ND) {
        first--;
    }
    return '0' + (c - first) % 10;
}

u32 clean_text_u(const u32& text, const std::string& language) {
    static const std::set<std::string> joiners = {"fa", "ur", "ar", "hi", "bn", "th"};
    static const std::set<std::string> latin = {"en", "fr", "es", "de", "it", "pt", "nl",
                                                "cs", "pl", "sv", "tr", "id", "vi"};
    const bool keep_joiners = joiners.count(language) > 0;
    const bool latin_apos = latin.count(language) > 0;
    static const Regex emoji(
        "\\p{Extended_Pictographic}[\\u{fe0e}\\u{fe0f}\\p{Emoji_Modifier}]*(?:\\u{200d}\\p{Extended_Pictographic}[\\u{"
        "fe0e}\\u{fe0f}\\p{Emoji_Modifier}]*)+|[#*0-9]\\u{fe0f}?\\u{20e3}|[\\p{Extended_Pictographic}\\p{Regional_"
        "Indicator}\\p{Emoji_Modifier}\\u{2700}-\\u{27bf}\\u{fe0e}\\u{fe0f}\\u{0640}]");
    u32 nfc = emoji.replace_all(pokka_uc::nfc(text), u32());
    u32 step1;
    step1.reserve(nfc.size());
    for (auto ch : nfc) {
        if (pokka_uc::is_control(ch) || pokka_uc::is_format(ch)) {
            if (keep_joiners && (ch == 0x200C || ch == 0x200D)) {
                step1.push_back(ch);
            } else if (ws(ch)) {
                step1.push_back(' ');
            }
            continue;
        }
        if (latin_apos && (ch == 0x2019 || ch == 0x2018)) {
            step1.push_back('\'');
        } else {
            step1.push_back(ch);
        }
    }
    return pokka_uc::nfc(collapse_ws(step1));
}

u32 normalize_conservative_percent_units(const u32& text, const std::string& language) {
    static const Regex re_kmh(R"((?i)\bkm/h\b)");
    static const Regex re_ru_kmh(R"((?i)\b(?:km/h|км/ч)\b)");
    static const Regex re_pct(R"((\d+(?:[,.]\d+)?)\s*%)");
    u32 s;
    if (language == "it") {
        u32 a = re_kmh.replace_all(text, U"chilometri all'ora");
        s = re_pct.replace_all(a, [&](const Match& c) { return c.str(a, 1) + U" per cento"; });
    } else if (language == "ru") {
        s = re_ru_kmh.replace_all(text, U"километров в час");
    } else {
        s = text;
    }
    return collapse_ws(s);
}

} // namespace

// ============================================================================
// public API
// ============================================================================

std::string clean_text(const std::string& text, const std::string& language) {
    return S(clean_text_u(U(text), language));
}

std::string normalize_text(const std::string& text, const std::string& language,
                           const std::function<bool(const std::string&)>& en_is_known, const std::string& variety,
                           bool preserve_overrides) {
    static const Regex re_reserved(R"(<(?:\||zh:|ja:|ko:|yue:|en:|fr:)[^>\s]{1,32}>)");
    static const Regex re_en_fr_ov(R"(\[[^\[\]]+\]\(/[^/]+/\))");
    static const Regex re_cjk_ov(R"(\[(?:[a-züê:]+[1-6]|[ぁ-ゖァ-ヺー]+)\])");

    u32 s = clean_text_u(U(text), language);
    if (s.empty()) {
        return std::string();
    }
    std::vector<std::pair<u32, u32>> saved;
    auto stash = [&](const Regex& re, const u32& in) {
        return re.replace_all(in, [&](const Match& m) {
            size_t idx = saved.size();
            u32 tag;
            tag.push_back(0xE000);
            for (int shift : {12, 8, 4, 0}) {
                tag.push_back(0xE010 + (uint32_t)((idx >> shift) & 0xF));
            }
            tag.push_back(0xE001);
            saved.emplace_back(tag, m.str(in, 0));
            return tag;
        });
    };
    if (contains(s, U'<')) {
        s = stash(re_reserved, u32(s));
    }
    if (preserve_overrides) {
        s = stash((language == "en" || language == "fr") ? re_en_fr_ov : re_cjk_ov, u32(s));
    }
    static const std::set<std::string> ascii_dec_langs = {"en", "fr", "es", "pt", "de", "cs", "zh", "yue"};
    if (ascii_dec_langs.count(language) && !is_ascii(s)) {
        for (auto& c : s) {
            c = ascii_decimal(c);
        }
    }
    if (language == "en") {
        s = normalize_en(s, en_is_known, variety);
    } else if (language == "fr") {
        s = normalize_fr(s);
    } else if (language == "es") {
        s = normalize_es(s);
    } else if (language == "pt") {
        s = normalize_pt(s);
    } else if (language == "de") {
        s = normalize_de(s);
    } else if (language == "cs") {
        s = normalize_cs(s);
    } else if (language == "zh") {
        s = normalize_zh(s);
    } else if (language == "yue") {
        s = normalize_yue(s);
    } else if (language == "it" || language == "ru") {
        s = normalize_conservative_percent_units(s, language);
    }
    for (const auto& kv : saved) {
        s = replace_all_str(s, kv.first, kv.second);
    }
    return S(s);
}

std::string en_int_to_words(const std::string& n, const std::string& neg_word) {
    return int_words(parse_i128_or0(n), neg_word);
}
std::string en_ordinal_to_words(const std::string& n) {
    return ordinal_words(parse_i128_or0(n));
}
std::string en_decimal_to_words(const std::string& num, const std::string& neg_word) {
    return decimal_words(num, neg_word);
}
std::string en_year_to_words(long long year) {
    return year_words(year);
}
std::string en_digits_to_words(const std::string& s) {
    return digits_words(s);
}

} // namespace pokka_fe
