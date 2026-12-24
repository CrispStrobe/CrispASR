// pokka_normalize_zh.cpp -- Mandarin (zh) and Cantonese (yue) text normalizers: line-by-line port of
// bgub/pokka rust/pokka-core/src/normalizer/zh.rs (normalizer 5.0.2).

#include "pokka_normalize_internal.h"

namespace pokka_fe {
namespace norm {

using namespace util;
using pokka_re::Match;
using pokka_re::Regex;

namespace {

const char32_t ZH_DIGITS[10] = {U'零', U'一', U'二', U'三', U'四', U'五', U'六', U'七', U'八', U'九'};

u32 cjk_int_to_words(const i128& n, bool is_yue) {
    const char32_t* neg_ch = is_yue ? U"負" : U"负";
    const char32_t* wan_ch = is_yue ? U"萬" : U"万";
    const char32_t* yi_ch = is_yue ? U"億" : U"亿";
    auto D = [](const i128& v) { return u32(1, ZH_DIGITS[v.idx()]); };
    if (n == i128::min_value()) {
        return U(n.to_string());
    }
    if (n < 0) {
        return neg_ch + cjk_int_to_words(-n, is_yue);
    }
    if (n < 10) {
        return D(n);
    }
    if (n < 20) {
        if (n == 10) {
            return U"十";
        }
        return U"十" + D(n - 10);
    }
    if (n < 100) {
        i128 q = n / 10, r = n % 10;
        if (r == 0) {
            return D(q) + U"十";
        }
        return D(q) + U"十" + D(r);
    }
    if (n < 1000) {
        i128 q = n / 100, r = n % 100;
        if (r == 0) {
            return D(q) + U"百";
        }
        if (r < 10) {
            return D(q) + U"百零" + D(r);
        }
        if (r < 20) {
            u32 tail = r > 10 ? D(r - 10) : u32();
            return D(q) + U"百一十" + tail;
        }
        return D(q) + U"百" + cjk_int_to_words(r, is_yue);
    }
    if (n < 10000) {
        i128 q = n / 1000, r = n % 1000;
        if (r == 0) {
            return D(q) + U"千";
        }
        if (r < 100) {
            return D(q) + U"千零" + cjk_int_to_words(r, is_yue);
        }
        return D(q) + U"千" + cjk_int_to_words(r, is_yue);
    }
    if (n < 100000000) {
        i128 q = n / 10000, r = n % 10000;
        u32 head = cjk_int_to_words(q, is_yue) + wan_ch;
        if (r == 0) {
            return head;
        }
        if (r < 1000) {
            return head + U"零" + cjk_int_to_words(r, is_yue);
        }
        return head + cjk_int_to_words(r, is_yue);
    }
    i128 q = n / 100000000, r = n % 100000000;
    u32 head = cjk_int_to_words(q, is_yue) + yi_ch;
    if (r == 0) {
        return head;
    }
    if (r < 10000000) {
        return head + U"零" + cjk_int_to_words(r, is_yue);
    }
    return head + cjk_int_to_words(r, is_yue);
}

u32 digits_str(const u32& s) {
    u32 o;
    for (auto c : s) {
        if (pokka_uc::is_ascii_digit(c)) {
            o.push_back(ZH_DIGITS[c - '0']);
        }
    }
    return o;
}

u32 cjk_decimal(const u32& s, bool is_yue) {
    u32 clean = replace_all_str(s, U",", U"");
    bool neg = starts_with(clean, U"-");
    u32 body = trim_start_matches(clean, U"+-");
    const char32_t* neg_ch = is_yue ? U"負" : U"负";
    const char32_t* dot_ch = is_yue ? U"點" : U"点";
    u32 out;
    u32 ip, fp;
    if (split_once(body, '.', ip, fp)) {
        out = cjk_int_to_words(parse_i128_or(ip), is_yue) + dot_ch + digits_str(fp);
    } else {
        out = cjk_int_to_words(parse_i128_or(body), is_yue);
    }
    return neg ? neg_ch + out : out;
}

bool cjk_num_boundary_ok(const u32& src, size_t start, size_t end) {
    bool bad_prev_char =
        some_and(prev_char(src, start), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || c == '.'; });
    bool bad_prev_latin_sp = start >= 2 && ws(src[start - 1]) && pokka_uc::is_ascii_alpha(src[start - 2]);
    bool bad_next_char = some_and(next_char(src, end), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || c == '.'; });
    bool bad_next_sp_latin = end + 1 < src.size() && ws(src[end]) && pokka_uc::is_ascii_alpha(src[end + 1]);
    return !bad_prev_char && !bad_prev_latin_sp && !bad_next_char && !bad_next_sp_latin;
}

struct CjkRes {
    Regex yr_range{R"((\d{4})\s*[-–—~]\s*(\d{4})年)"};
    Regex iso_date{R"((\d{4})[/-](\d{1,2})[/-](\d{1,2}))"};
    Regex yr{R"((\d{4})年)"};
    Regex time_hms{R"((\d{1,2}):(\d{2}):(\d{2}))"};
    Regex time_hm{R"((\d{1,2}):(\d{2}))"};
    Regex temp{R"((-?\d+(?:\.\d+)?)\s*(°C|℃|°F|℉))"};
    Regex currency{R"((HK\$|US\$|¥|￥|\$)(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?))"};
    Regex unit{R"((-?\d+(?:\.\d+)?)\s*(km/h|km|kg|mg|ml|cm|mm))"};
    Regex pct_range{R"((-?\d+(?:\.\d+)?)\s*%\s*[-–—~]\s*(-?\d+(?:\.\d+)?)\s*%)"};
    Regex pct{R"((-?\d+(?:\.\d+)?)\s*%)"};
    Regex frac{R"((\d+)/(\d+))"};
    Regex num_range{R"((\d+(?:\.\d+)?)\s*[-–—~]\s*(\d+(?:\.\d+)?))"};
    Regex two_clf{
        R"(2(个|個|位|名|家|间|間|件|本|张|張|条|條|只|隻|辆|輛|台|臺|部|架|座|栋|棟|棵|朵|杯|瓶|碗|盘|盤|盒|包|袋|箱|块|塊|片|段|次|遍|回|趟|场|場|顿|頓|天|周|週|岁|歲|年|倍|种|種|类|類|项|項|点|點|小时|小時|分钟|分鐘|公里|米|厘米|公斤|斤|克|元|蚊|美元|港元|万|萬|亿|億|千|百))"};
    Regex num{R"((-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?))"};
    Regex yue_d{R"(([多快好少大細早遲平貴靚近遠高矮長短新舊有呢嗰果邊乜仲慢靜輕重甜淡醒叻])[dD])"};
};

const CjkRes& cjk_res() {
    static const CjkRes r;
    return r;
}

u32 normalize_cjk_chinese(const u32& text, bool is_yue) {
    const CjkRes& re = cjk_res();
    const char32_t* dot_ch = is_yue ? U"點" : U"点";
    const char32_t* two_ch = is_yue ? U"兩" : U"两";
    const char32_t* neg_ch = is_yue ? U"負" : U"负";
    auto W = [&](const i128& v) { return cjk_int_to_words(v, is_yue); };

    // 1. Year ranges & ISO dates & 4-digit years
    u32 s = re.yr_range.replace_all(text, [&](const Match& c) {
        return digits_str(c.str(text, 1)) + U"到" + digits_str(c.str(text, 2)) + U"年";
    });
    {
        const u32 in = s;
        s = replace_bounded(
            re.iso_date, in,
            [](const u32& src, size_t st, size_t en) {
                auto bad = [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || c == '/' || c == '-'; };
                return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
            },
            [&](const Match& c) {
                uint32_t mo = parse_u32_or(c.str(in, 2), 0), dy = parse_u32_or(c.str(in, 3), 0);
                if (mo >= 1 && mo <= 12 && dy >= 1 && dy <= 31) {
                    return digits_str(c.str(in, 1)) + U"年" + W(i128((long long)mo)) + U"月" + W(i128((long long)dy)) +
                           U"日";
                }
                return c.str(in, 0);
            });
    }
    {
        const u32 in = s;
        s = re.yr.replace_all(in, [&](const Match& c) { return digits_str(c.str(in, 1)) + U"年"; });
    }

    // 2. Clock times (HH:MM:SS and HH:MM)
    auto colon_ok = [](const u32& src, size_t st, size_t en) {
        auto bad = [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || c == ':'; };
        return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
    };
    {
        const u32 in = s;
        s = replace_bounded(re.time_hms, in, colon_ok, [&](const Match& c) {
            i128 hh = parse_i128_or(c.str(in, 1), 99), mm = parse_i128_or(c.str(in, 2), 99),
                 ss = parse_i128_or(c.str(in, 3), 99);
            if (hh >= 0 && hh <= 23 && mm >= 0 && mm <= 59 && ss >= 0 && ss <= 59) {
                u32 mm_s = (mm > 0 && mm < 10) ? U"零" + W(mm) : W(mm);
                u32 ss_s = (ss > 0 && ss < 10) ? U"零" + W(ss) : W(ss);
                return W(hh) + dot_ch + mm_s + U"分" + ss_s + U"秒";
            }
            return c.str(in, 0);
        });
    }
    {
        const u32 in = s;
        s = replace_bounded(re.time_hm, in, colon_ok, [&](const Match& c) {
            i128 hh = parse_i128_or(c.str(in, 1), 99), mm = parse_i128_or(c.str(in, 2), 99);
            if (hh >= 0 && hh <= 23 && mm >= 0 && mm <= 59) {
                u32 h_w = hh == 2 ? u32(two_ch) : W(hh);
                if (mm == 0) {
                    return h_w + dot_ch + U"整";
                }
                if (mm < 10) {
                    return h_w + dot_ch + U"零" + W(mm) + U"分";
                }
                return h_w + dot_ch + W(mm) + U"分";
            }
            return c.str(in, 0);
        });
    }

    // 3. Temperatures (-5°C / 25℃ / 72°F)
    {
        const u32 in = s;
        s = re.temp.replace_all(in, [&](const Match& c) {
            u32 raw = c.str(in, 1);
            u32 k = c.str(in, 2);
            const char32_t* unit;
            if (k == U"°C" || k == U"℃") {
                unit = is_yue ? U"攝氏度" : U"摄氏度";
            } else {
                unit = is_yue ? U"華氏度" : U"华氏度";
            }
            if (starts_with(raw, U"-")) {
                return U"零下" + cjk_decimal(raw.substr(1), is_yue) + unit;
            }
            return cjk_decimal(raw, is_yue) + unit;
        });
    }

    // 4. Currency (HK$, US$, $, ¥, ￥)
    {
        const u32 in = s;
        s = replace_bounded(
            re.currency, in,
            [](const u32& src, size_t st, size_t en) {
                auto bad = [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); };
                return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
            },
            [&](const Match& c) {
                u32 k = c.str(in, 1);
                const char32_t* unit = k == U"HK$" ? U"港元" : (k == U"US$" || k == U"$") ? U"美元" : U"元";
                return cjk_decimal(c.str(in, 2), is_yue) + unit;
            });
    }

    // 5. Common metric units attached to numbers (before Latin guard skips them)
    {
        const u32 in = s;
        s = replace_bounded(
            re.unit, in,
            [](const u32& src, size_t st, size_t en) {
                return !some_and(prev_char(src, st), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || c == '.'; }) &&
                       !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); });
            },
            [&](const Match& c) {
                u32 k = c.str(in, 2);
                u32 u;
                if (k == U"km/h") {
                    u = is_yue ? U"公里每小時" : U"公里每小时";
                } else if (k == U"km") {
                    u = U"公里";
                } else if (k == U"kg") {
                    u = U"公斤";
                } else if (k == U"mg") {
                    u = U"毫克";
                } else if (k == U"ml") {
                    u = U"毫升";
                } else if (k == U"cm") {
                    u = U"厘米";
                } else if (k == U"mm") {
                    u = U"毫米";
                } else {
                    u = k;
                }
                return cjk_decimal(c.str(in, 1), is_yue) + u;
            });
    }

    // 6. Percentage ranges & percentages
    {
        const u32 in = s;
        s = re.pct_range.replace_all(in, [&](const Match& c) {
            return U"百分之" + cjk_decimal(c.str(in, 1), is_yue) + U"到百分之" + cjk_decimal(c.str(in, 2), is_yue);
        });
    }
    {
        const u32 in = s;
        s = re.pct.replace_all(in, [&](const Match& c) {
            u32 raw = c.str(in, 1);
            if (starts_with(raw, U"-")) {
                return neg_ch + (U"百分之" + cjk_decimal(raw.substr(1), is_yue));
            }
            return U"百分之" + cjk_decimal(raw, is_yue);
        });
    }

    // 7. Fractions (a/b -> b分之a)
    {
        const u32 in = s;
        s = replace_bounded(
            re.frac, in,
            [](const u32& src, size_t st, size_t en) {
                auto bad = [](uint32_t c) { return pokka_uc::is_ascii_alnum(c) || c == '/' || c == '.'; };
                return !some_and(prev_char(src, st), bad) && !some_and(next_char(src, en), bad);
            },
            [&](const Match& c) {
                return W(parse_i128_or(c.str(in, 2))) + U"分之" + W(parse_i128_or(c.str(in, 1)));
            });
    }

    // 8. Numeric ranges (10-20 -> 十到二十)
    {
        const u32 in = s;
        s = replace_bounded(
            re.num_range, in,
            [](const u32& src, size_t st, size_t en) {
                return cjk_num_boundary_ok(src, st, en) &&
                       !some_and(prev_char(src, st), [](uint32_t c) { return c == '-' || c == '/'; }) &&
                       !some_and(next_char(src, en), [](uint32_t c) { return c == '-' || c == '/'; });
            },
            [&](const Match& c) {
                return cjk_decimal(c.str(in, 1), is_yue) + U"到" + cjk_decimal(c.str(in, 2), is_yue);
            });
    }

    // 9. Standalone "2" before common classifiers -> 两 / 兩 (not 第2, 12, 2.5, etc.)
    {
        const u32 in = s;
        s = replace_bounded(
            re.two_clf, in,
            [](const u32& src, size_t st, size_t) {
                return !some_and(prev_char(src, st), [](uint32_t c) {
                    return pokka_uc::is_ascii_alnum(c) || c == '.' || c == '-' || c == U'第';
                });
            },
            [&](const Match& c) { return two_ch + c.str(in, 1); });
    }

    // 10. Remaining numbers (including comma-grouped integers like 1,200)
    {
        const u32 in = s;
        s = replace_bounded(re.num, in, cjk_num_boundary_ok, [&](const Match& c) {
            u32 raw = c.str(in, 1);
            u32 body = trim_start_matches(raw, U"-");
            if (!contains(raw, U'.') && !contains(raw, U',') &&
                ((starts_with(body, U"0") && body.size() >= 2) || body.size() > 9)) {
                u32 pref = starts_with(raw, U"-") ? u32(neg_ch) : u32();
                return pref + digits_str(body);
            }
            return cjk_decimal(raw, is_yue);
        });
    }

    // 11. Cantonese colloquial HK shorthand: 多d / 快d / 呢d -> 多啲 / 快啲 / 呢啲
    if (is_yue) {
        const u32 in = s;
        s = replace_bounded(
            re.yue_d, in,
            [](const u32& src, size_t, size_t en) {
                return !some_and(next_char(src, en), [](uint32_t c) { return pokka_uc::is_ascii_alnum(c); });
            },
            [&](const Match& c) { return c.str(in, 1) + U"啲"; });
    }

    return collapse_ws(s);
}

} // namespace

u32 zh_int_to_words(const i128& n) {
    return cjk_int_to_words(n, false);
}

u32 normalize_zh(const u32& text) {
    return normalize_cjk_chinese(text, false);
}

u32 normalize_yue(const u32& text) {
    return normalize_cjk_chinese(text, true);
}

} // namespace norm
} // namespace pokka_fe
