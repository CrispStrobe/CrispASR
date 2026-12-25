// pokka_ja.cpp -- see pokka_ja.h. Line-by-line ports are marked with their source:
//   P: pyopenjtalk-plus 0.4.1.post11 pyopenjtalk/openjtalk.pyx      I: pyopenjtalk/__init__.py
//   U: pyopenjtalk/utils.py                                          C: pokka/frontend/cjk.py (pokka-tts 1.0.5)

#include "pokka_ja.h"
#include "pokka_ja_internal.h"

#include "pokka_ja_nani.h"
#include "pokka_ja_sudachi.h"
#include "pokka_ja_tables.h"
#include "pokka_unicode.h"

// Open JTalk headers are not self-contained: the core types first, then the stages that use them.
// clang-format off
#include "mecab.h"
#include "njd.h"
#include "jpcommon.h"
#include "mecab2njd.h"
#include "njd2jpcommon.h"
#include "njd_set_accent_phrase.h"
#include "njd_set_accent_type.h"
#include "njd_set_digit.h"
#include "njd_set_long_vowel.h"
#include "njd_set_pronunciation.h"
#include "njd_set_unvoiced_vowel.h"
#include "text2mecab.h"
// clang-format on

#include <algorithm>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

namespace pokka_ja {

namespace {

using u32 = std::u32string;

u32 U(const std::string& s) {
    return pokka_uc::from_utf8(s);
}
std::string S(const u32& s) {
    return pokka_uc::to_utf8(s);
}
size_t ulen(const std::string& s) {
    return U(s).size();
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    size_t i = 0;
    while (true) {
        const size_t j = s.find(sep, i);
        if (j == std::string::npos) {
            out.push_back(s.substr(i));
            return out;
        }
        out.push_back(s.substr(i, j - i));
        i = j + 1;
    }
}

std::string join(const std::vector<std::string>& v, const std::string& sep, size_t from = 0) {
    std::string out;
    for (size_t i = from; i < v.size(); i++) {
        if (i > from)
            out += sep;
        out += v[i];
    }
    return out;
}

bool starts_with(const std::string& s, const std::string& p) {
    return s.compare(0, p.size(), p) == 0;
}
bool ends_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}
// Python `ch in "..."` for one code point
bool in_set(char32_t c, const char32_t* set) {
    for (; *set; set++)
        if (*set == c)
            return true;
    return false;
}
// Python `s in "..."` (substring test, "" is always contained)
bool substr_of(const std::string& s, const char* hay) {
    return std::string(hay).find(s) != std::string::npos;
}

bool is_katakana_word(const std::string& t) { // P/_kana_utils.py
    const u32 u = U(t);
    if (u.empty())
        return false;
    for (char32_t c : u)
        if (!((c >= U'ァ' && c <= U'ヴ') || c == U'ー' || c == U'ヽ' || c == U'ヾ'))
            return false;
    return true;
}
bool contains_hiragana(const std::string& t) { // P/_kana_utils.py
    for (char32_t c : U(t))
        if (c >= U'ぁ' && c <= U'ゖ')
            return true;
    return false;
}
bool py_isalnum(char32_t c) { // Python str.isalnum for one code point: L* or N*
    return pokka_uc::is_letter(c) || pokka_uc::is_numeric(c);
}

// ---- NJD <-> Feature (P: node2feature / njd2feature / feature2njd) ----------------------------------------

std::vector<Feature> njd2feature(NJD* njd) {
    std::vector<Feature> out;
    for (NJDNode* n = njd->head; n; n = n->next) {
        Feature f;
        f.uid = detail::next_uid();
        f.string = NJDNode_get_string(n);
        f.pos = NJDNode_get_pos(n);
        f.pos_group1 = NJDNode_get_pos_group1(n);
        f.pos_group2 = NJDNode_get_pos_group2(n);
        f.pos_group3 = NJDNode_get_pos_group3(n);
        f.ctype = NJDNode_get_ctype(n);
        f.cform = NJDNode_get_cform(n);
        f.orig = NJDNode_get_orig(n);
        f.read = NJDNode_get_read(n);
        f.pron = NJDNode_get_pron(n);
        f.acc = NJDNode_get_acc(n);
        f.mora_size = NJDNode_get_mora_size(n);
        f.chain_rule = NJDNode_get_chain_rule(n);
        f.chain_flag = NJDNode_get_chain_flag(n);
        out.push_back(std::move(f));
    }
    return out;
}

void feature2njd(NJD* njd, const std::vector<Feature>& fs) {
    for (const auto& f : fs) {
        NJDNode* n = (NJDNode*)calloc(1, sizeof(NJDNode));
        if (!n)
            throw std::bad_alloc();
        NJDNode_initialize(n);
        NJDNode_set_string(n, f.string.c_str());
        NJDNode_set_pos(n, f.pos.c_str());
        NJDNode_set_pos_group1(n, f.pos_group1.c_str());
        NJDNode_set_pos_group2(n, f.pos_group2.c_str());
        NJDNode_set_pos_group3(n, f.pos_group3.c_str());
        NJDNode_set_ctype(n, f.ctype.c_str());
        NJDNode_set_cform(n, f.cform.c_str());
        NJDNode_set_orig(n, f.orig.c_str());
        NJDNode_set_read(n, f.read.c_str());
        NJDNode_set_pron(n, f.pron.c_str());
        NJDNode_set_acc(n, f.acc);
        NJDNode_set_mora_size(n, f.mora_size);
        NJDNode_set_chain_rule(n, f.chain_rule.c_str());
        NJDNode_set_chain_flag(n, f.chain_flag);
        NJD_push_node(njd, n);
    }
}

// ---- P: _expand_symbol_feature / _mark_numeral_space_boundaries ------------------------------------------
std::vector<std::string> expand_symbol_feature(const std::string& feat) {
    const auto cols = split(feat, ',');
    const u32 surface = U(cols[0]);
    bool chunk = cols.size() == 8 && surface.size() > 1;
    if (chunk) {
        bool any_pause = false;
        for (char32_t c : surface) {
            if (py_isalnum(c)) {
                chunk = false;
                break;
            }
            any_pause |= (c == U'！' || c == U'？');
        }
        chunk = chunk && any_pause;
    }
    if (!chunk)
        return {feat};
    std::vector<std::string> out;
    for (char32_t c : surface) {
        const std::string ch = S(u32(1, c));
        const char* known = tables::known_symbol_feature(ch);
        if (known)
            out.push_back(ch + "," + known);
        else
            out.push_back(ch + "," + join(cols, ",", 1));
    }
    return out;
}

std::vector<std::string> mark_numeral_space_boundaries(const std::vector<std::string>& feats) {
    std::vector<std::string> result;
    bool previous_was_number = false, number_space = false;
    for (std::string feature : feats) {
        auto cols = split(feature, ',');
        if (feature.find("記号,空白") != std::string::npos) {
            number_space = previous_was_number;
            continue;
        }
        const bool is_number = cols.size() > 2 && cols[1] == "名詞" && cols[2] == "数";
        if (number_space && is_number) {
            if (cols.size() == 12)
                cols.push_back("0");
            else if (cols.size() > 12)
                cols[12] = "0";
            feature = join(cols, ",");
        }
        result.push_back(feature);
        previous_was_number = is_number;
        number_space = false;
    }
    return result;
}

// ---- P: _restore_unknown_katakana_features ----------------------------------------------------------------
void restore_unknown_katakana_features(std::vector<Feature>& fs, const std::vector<std::string>& mecab_features) {
    std::map<std::string, std::vector<std::vector<std::string>>> unknown;
    for (const auto& mf : mecab_features) {
        const auto fields = split(mf, ',');
        if (fields.size() < 5 || fields.size() >= 12)
            continue;
        unknown[fields[0]].push_back({fields[1], fields[2], fields[3], fields[4]});
    }
    for (auto& f : fs) {
        if (f.pos != "フィラー" || !is_katakana_word(f.string))
            continue;
        auto it = unknown.find(f.string);
        if (it == unknown.end())
            continue;
        const auto pos = it->second.front();
        it->second.erase(it->second.begin());
        if (it->second.empty())
            unknown.erase(it);
        f.pos = pos[0];
        f.pos_group1 = pos[1];
        f.pos_group2 = pos[2];
        f.pos_group3 = pos[3];
        std::vector<u32> moras;
        for (char32_t c : U(f.pron)) {
            if (in_set(c, U"ャュョァィゥェォ") && !moras.empty())
                moras.back() += c;
            else
                moras.push_back(u32(1, c));
        }
        if (moras.size() <= 3) {
            f.acc = 1;
        } else {
            size_t ai = moras.size() - 3;
            while (ai > 0 && (moras[ai] == U"ー" || moras[ai] == U"ン" || moras[ai] == U"ッ"))
                ai--;
            f.acc = (int)ai + 1;
        }
    }
}

const char* const kDigitChars = "０１２３４５６７８９〇零一二三四五六七八九";
const char* const kSeparators = "−－ー‐‑‒–—-";

bool is_digit_char_feature(const Feature& f) {
    return ulen(f.string) == 1 && substr_of(f.string, kDigitChars) && f.pos_group3 != "読み保護" &&
           (f.pos_group1 == "数" || (f.string == "〇" && f.pos == "記号"));
}

int count_mora_chars(const std::string& pron) { // sum(ch not in "ャュョァィゥェォ’")
    int n = 0;
    for (char32_t c : U(pron))
        n += !in_set(c, U"ャュョァィゥェォ’");
    return n;
}

bool skipped(const Options* opt, const char* pass) {
    if (!opt)
        return false;
    for (const auto& s : opt->skip)
        if (s == pass)
            return true;
    return false;
}
thread_local const Options* g_opt = nullptr; // passes reached from inside run_njd_from_mecab

// U: split_prefix_accent_phrase
void split_prefix_accent_phrase(std::vector<Feature>& fs) {
    if (skipped(g_opt, "split_prefix_accent_phrase"))
        return;
    for (size_t i = 1; i < fs.size(); i++)
        if (fs[i].chain_flag != 0 && fs[i - 1].pos == "接頭詞" &&
            tables::set_independent_prefixes().count(fs[i - 1].string))
            fs[i].chain_flag = 0;
}

// I: modify_filler_accent
void modify_filler_accent(std::vector<Feature>& fs) {
    for (auto& f : fs)
        if (f.pos == "フィラー" && f.acc > f.mora_size)
            f.acc = 0;
}

std::string last_char(const std::string& s) {
    const u32 u = U(s);
    return u.empty() ? "" : S(u32(1, u.back()));
}
std::string rstrip_chars(std::string s, const std::string& ch) { // str.rstrip(ch) for one character
    while (ends_with(s, ch))
        s.erase(s.size() - ch.size());
    return s;
}
const std::string* dan(const std::string& ch) {
    auto it = tables::map_dan_map().find(ch);
    return it == tables::map_dan_map().end() ? nullptr : &it->second;
}

// U: is_high_confidence_nani_context
bool is_high_confidence_nani_context(const Feature* nf) {
    if (!nf)
        return false;
    const std::string& o = nf->orig;
    return o == "を" || o == "が" || o == "に" || o == "も" || o == "より" || o == "する" ||
           (nf->string == "で" && nf->pos == "助動詞" && nf->ctype == "特殊・ダ");
}

// yomi_model/nani_predict.py predict([next_feature]): one-hot (nani_enc.onnx) -> random forest (nani_model.onnx),
// 0 = ナニ, 1 = ナン. pyopenjtalk-plus with ONNX Runtime installed (without it, predict() always returns 0 and the
// package warns that the prediction is disabled).
int nani_predict(const Feature* nf) {
    if (!nf)
        return 0;
    using namespace nani;
    static const auto index = [] { // (tree, node id) -> kNodes index; leaves -> kLeaves indices
        std::map<std::pair<int, int>, int> node_at;
        std::map<std::pair<int, int>, std::vector<int>> leaves_at;
        for (int k = 0; k < (int)(sizeof(kNodes) / sizeof(kNodes[0])); k++)
            node_at[{kNodes[k].tree, kNodes[k].node}] = k;
        for (int k = 0; k < (int)(sizeof(kLeaves) / sizeof(kLeaves[0])); k++)
            leaves_at[{kLeaves[k].tree, kLeaves[k].node}].push_back(k);
        return std::make_pair(node_at, leaves_at);
    }();
    const std::string* vals[6] = {&nf->pos, &nf->pos_group1, &nf->pos_group2, &nf->pron, &nf->ctype, &nf->cform};
    std::vector<float> x(kDim, 0.0f);
    for (int c = 0; c < 6; c++)
        for (int j = 0; j < kColumns[c].n; j++)
            if (*vals[c] == kColumns[c].cats[j]) {
                x[kColumns[c].offset + j] = 1.0f;
                break;
            }
    float score[2] = {0.0f, 0.0f};
    int max_tree = 0;
    for (const auto& n : kNodes)
        max_tree = std::max(max_tree, n.tree);
    for (int t = 0; t <= max_tree; t++) {
        int k = index.first.at({t, 0});
        while (!kNodes[k].leaf)
            k = index.first.at({t, x[kNodes[k].feature] <= kNodes[k].value ? kNodes[k].t : kNodes[k].f});
        for (int l : index.second.at({t, kNodes[k].node}))
            score[kLeaves[l].cls] += kLeaves[l].w;
    }
    return score[1] > score[0] ? 1 : 0; // np.argmax: first maximum
}

// U: predict_nani_reading
void predict_nani_reading(std::vector<Feature>& fs) {
    bool any = false;
    for (const auto& f : fs)
        any |= f.orig == "何";
    if (!any)
        return;
    static const std::set<std::string> general_noun_counters = {
        "機種", "区画",     "区間",   "グループ",   "市",     "種目", "選",   "センチメートル", "家族",     "カップ",
        "系統", "工程",     "項目",   "シーベルト", "世帯",   "打席", "段階", "チーム",         "地区",     "地点",
        "店舗", "フィート", "ヘルツ", "場所",       "ユーロ", "役",   "玉",   "レーン",         "アンダー", "部屋",
        "試合", "里",       "ＤＫ",   "ＬＤＫ"};
    for (size_t i = 0; i < fs.size(); i++) {
        Feature& cur = fs[i];
        if (cur.orig != "何")
            continue;
        const Feature* nxt = i + 1 < fs.size() ? &fs[i + 1] : nullptr;
        const bool high = is_high_confidence_nani_context(nxt);
        const bool keep_nan = nxt && nxt->orig == "で" && nxt->pos == "助詞" && nxt->pos_group1 == "格助詞";
        const bool fraction_numerator = i >= 2 && fs[i - 1].string == "の" && ends_with(fs[i - 2].string, "分") &&
                                        ends_with(fs[i - 2].pron, "ブン");
        const bool counter_after = nxt && (nxt->pos_group2 == "助数詞" || general_noun_counters.count(nxt->string));
        const bool counter_nan = cur.pos_group1 == "数" && cur.read == "ナン" && cur.chain_flag != 1 && counter_after &&
                                 nxt && nxt->chain_flag == 1;
        int nan;
        if (fraction_numerator || counter_nan)
            nan = 1;
        else if (high)
            nan = 0;
        else if (keep_nan)
            nan = 1;
        else
            nan = nani_predict(nxt);
        cur.read = cur.pron = nan == 1 ? "ナン" : "ナニ";
    }
}

// U: suppress_unnatural_auxiliary_u_long_vowel
void suppress_unnatural_auxiliary_u_long_vowel(std::vector<Feature>& fs) {
    if (fs.size() < 2)
        return;
    for (size_t i = 0; i + 1 < fs.size(); i++) {
        Feature& nxt = fs[i + 1];
        if (nxt.pron != "ー" || nxt.read != "ウ")
            continue;
        const std::string cur = rstrip_chars(fs[i].pron, "’");
        if (cur.empty())
            continue;
        const std::string* d = dan(last_char(cur));
        if (d && (*d == "a" || *d == "i" || *d == "e"))
            nxt.pron = "ウ";
    }
}

} // namespace

// U: split_kana_mora
std::vector<std::string> detail::split_kana_mora(const std::string& text) {
    const u32 c = U(text);
    std::vector<std::string> out;
    for (size_t i = 0; i < c.size();) {
        if (i + 1 < c.size() && tables::set_small_kana().count(S(u32(1, c[i + 1])))) {
            out.push_back(S(c.substr(i, 2)));
            i += 2;
        } else {
            out.push_back(S(u32(1, c[i])));
            i++;
        }
    }
    return out;
}

long detail::next_uid() { // a new Python dict object
    static long uid = 0;
    return ++uid;
}

size_t detail::ulen(const std::string& s) {
    return pokka_uc::from_utf8(s).size();
}

std::string detail::usub(const std::string& s, long from, long to) {
    const std::u32string u = pokka_uc::from_utf8(s);
    const long n = (long)u.size();
    if (from < 0)
        from = std::max(0L, n + from);
    if (to < 0 || to > n)
        to = n;
    if (from >= to)
        return "";
    return pokka_uc::to_utf8(u.substr(from, to - from));
}

namespace {

using detail::split_kana_mora;

// _loanword.py restore_loanword_kana
struct Seg {
    int start, collapsed, original;
};
bool restore_spelling(const u32& surface, const u32& pron, u32& out, std::vector<Seg>& segs) {
    static const std::vector<std::pair<u32, u32>> kRestore = {
        {U"ヴャ", U"ビャ"}, {U"ヴュ", U"ビュ"}, {U"ヴョ", U"ビョ"}, {U"ヴァ", U"バ"},   {U"ヴィ", U"ビ"},
        {U"ヴェ", U"ベ"},   {U"ヴォ", U"ボ"},   {U"ヴ", U"ブ"},     {U"スィ", U"シ"},   {U"ズィ", U"ジ"},
        {U"テュ", U"チュ"}, {U"デュ", U"ヂュ"}, {U"イェ", U"イエ"}, {U"シィ", U"シー"}, {U"リェ", U"リエ"},
        {U"ニェ", U"ニエ"}, {U"ヒェ", U"ヒエ"}, {U"ミェ", U"ミエ"}, {U"ビェ", U"ビエ"}, {U"ピェ", U"ピエ"},
        {U"キェ", U"ケ"},   {U"ギェ", U"ゲ"},   {U"グゥ", U"グウ"}, {U"クゥ", U"クウ"}};
    auto starts_at = [](const u32& s, const u32& p, size_t off) { return s.compare(off, p.size(), p) == 0; };
    out.clear();
    segs.clear();
    size_t so = 0, po = 0;
    bool changed = false;
    while (so < surface.size()) {
        if (po < pron.size() && pron[po] == U'’') {
            out += U'’';
            po++;
            continue;
        }
        const std::pair<u32, u32>* hit = nullptr;
        for (const auto& r : kRestore)
            if (starts_at(surface, r.first, so) && starts_at(pron, r.second, po)) {
                hit = &r;
                break;
            }
        if (hit) {
            u32 before;
            for (size_t k = 0; k < po; k++)
                if (pron[k] != U'’')
                    before += pron[k];
            segs.push_back({(int)split_kana_mora(S(before)).size(), (int)split_kana_mora(S(hit->second)).size(),
                            (int)split_kana_mora(S(hit->first)).size()});
            out += hit->first;
            so += hit->first.size();
            po += hit->second.size();
            changed = true;
            continue;
        }
        const char32_t sc = surface[so];
        if ((sc == U'イ' || sc == U'ウ') && po < pron.size() && pron[po] == U'ー') {
            out += U'ー';
            so++;
            po++;
            continue;
        }
        if (!(po < pron.size() && pron[po] == sc))
            return false;
        out += sc;
        so++;
        po++;
    }
    if (po < pron.size() && pron[po] == U'’') {
        out += U'’';
        po++;
    }
    return po == pron.size() && changed;
}

void restore_loanword_kana(std::vector<Feature>& fs) {
    long head = -1;
    int phrase_mora_offset = 0;
    for (size_t index = 0; index < fs.size(); index++) {
        Feature& f = fs[index];
        if (head < 0 || f.chain_flag != 1) {
            head = (long)index;
            phrase_mora_offset = 0;
        } else {
            phrase_mora_offset += fs[index - 1].mora_size;
        }
        if (f.is_reading_protected || !is_katakana_word(f.string))
            continue;
        const u32 surface = U(f.string);
        u32 r;
        std::vector<Seg> segs;
        if (restore_spelling(surface, U(f.read), r, segs))
            f.read = S(r);
        if (!restore_spelling(surface, U(f.pron), r, segs))
            continue;
        f.pron = S(r);
        u32 bare;
        for (char32_t c : r)
            if (c != U'’')
                bare += c;
        f.mora_size = (int)split_kana_mora(S(bare)).size();
        int shift = 0, phrase_shift = 0;
        for (const Seg& g : segs) {
            if (f.acc > g.start + g.collapsed)
                shift += g.collapsed - g.original;
            else if (f.acc > g.start) {
                const int o = f.acc - g.start;
                shift += o - std::min(o, g.original);
            }
            if ((size_t)head != index) {
                const int ps = phrase_mora_offset + g.start;
                const int hacc = fs[head].acc;
                if (hacc > ps + g.collapsed)
                    phrase_shift += g.collapsed - g.original;
                else if (hacc > ps) {
                    const int o = hacc - ps;
                    phrase_shift += o - std::min(o, g.original);
                }
            }
        }
        f.acc -= shift;
        fs[head].acc -= phrase_shift;
    }
}

bool is_unknown_kanji_char(char32_t c) { // _unknown_kanji.py _is_kanji
    return (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF) ||
           (c >= 0x20000 && c <= 0x3FFFF);
}

// _unknown_kanji.py read_unknown_kanji(njd_features, text): a word reading from Sudachi first (sudachi == nullptr:
// text=None, the Unihan-only behaviour), else the per-character Unihan kJapanese readings.
void read_unknown_kanji(std::vector<Feature>& fs, const Sudachi* sudachi, const u32& text) {
    auto to_pron = [](const std::string& reading) { // _reading_to_pronunciation
        std::string out;
        std::string prev; // previous vowel, "" = None
        for (const auto& mora : split_kana_mora(reading)) {
            if ((prev == "o" && (mora == "ウ" || mora == "オ")) || (prev == "u" && mora == "ウ") ||
                (prev == "e" && mora == "イ")) {
                out += "ー";
                continue;
            }
            out += mora;
            if (mora != "ー") {
                auto it = tables::map_vowel_by_last_kana().find(last_char(mora));
                prev = it == tables::map_vowel_by_last_kana().end() ? "" : it->second;
            }
        }
        return out;
    };
    std::vector<size_t> unknown; // NJD turned them into 記号,読点; real punctuation and known words stay
    for (size_t i = 0; i < fs.size(); i++) {
        const Feature& f = fs[i];
        if (f.pos != "記号" || f.pos_group1 != "読点")
            continue;
        bool has_kanji = false;
        for (char32_t c : U(f.string))
            has_kanji |= is_unknown_kanji_char(c);
        if (has_kanji)
            unknown.push_back(i);
    }
    if (unknown.empty())
        return;
    // surface -> readings of Sudachi's mode C morphemes whose reading differs from the surface (set semantics)
    std::map<u32, std::set<u32>> by_surface;
    if (sudachi)
        for (const auto& m : sudachi->tokenize(S(text)))
            if (m.reading != m.surface)
                by_surface[U(m.surface)].insert(U(m.reading));
    auto find_sudachi_reading = [&](size_t fi) -> u32 { // _find_sudachi_reading ("" = None)
        const u32 unknown_surface = U(fs[fi].string);
        size_t max_len = 0;
        for (const auto& kv : by_surface)
            if (kv.first.find(unknown_surface) != u32::npos)
                max_len = std::max(max_len, kv.first.size());
        if (max_len == 0)
            return u32();
        for (long cs = (long)fi; cs >= 0; cs--) {
            u32 preceding_surface, preceding_read;
            for (size_t k = (size_t)cs; k < fi; k++) {
                preceding_surface += U(fs[k].string);
                preceding_read += U(fs[k].read);
            }
            if (preceding_surface.size() + unknown_surface.size() > max_len)
                break;
            u32 cand = preceding_surface;
            for (size_t ce = fi + 1; ce <= fs.size(); ce++) {
                cand += U(fs[ce - 1].string);
                if (cand.size() > max_len)
                    break;
                auto it = by_surface.find(cand);
                if (it == by_surface.end() || it->second.size() != 1)
                    continue;
                u32 following_read;
                for (size_t k = fi + 1; k < ce; k++)
                    following_read += U(fs[k].read);
                const u32& r = *it->second.begin();
                if (r.compare(0, preceding_read.size(), preceding_read) != 0 || r.size() < preceding_read.size())
                    continue;
                if (!following_read.empty() &&
                    (r.size() < following_read.size() ||
                     r.compare(r.size() - following_read.size(), following_read.size(), following_read) != 0))
                    continue;
                // candidate_reading[len(preceding_read) : len(candidate_reading) - len(following_read)]
                const long b = (long)preceding_read.size(), e = (long)r.size() - (long)following_read.size();
                const u32 extracted = e > b ? r.substr((size_t)b, (size_t)(e - b)) : u32();
                if (!extracted.empty())
                    return extracted;
            }
        }
        return u32();
    };
    for (size_t fi : unknown) {
        Feature& f = fs[fi];
        std::string reading = S(find_sudachi_reading(fi));
        bool ok = true;
        if (reading.empty()) { // no word reading: only when every character has a unique Unihan reading
            for (char32_t c : U(f.string)) {
                const std::string ch = S(u32(1, c));
                auto it = tables::map_unihan_readings().find(ch);
                if (it != tables::map_unihan_readings().end())
                    reading += it->second;
                else if (!is_unknown_kanji_char(c))
                    reading += ch;
                else {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok || reading.empty())
            continue;
        f.read = reading;
        f.pron = to_pron(reading);
        f.pos = "名詞";
        f.pos_group1 = "一般";
        f.pos_group2 = "*";
        f.pos_group3 = "*";
        f.mora_size = (int)split_kana_mora(f.pron).size();
        f.acc = 0;
        f.chain_flag = -1;
    }
}

bool is_cjk_ideograph(char32_t c) { // U: _is_cjk_ideograph
    return is_unknown_kanji_char(c);
}
bool is_variation_selector(char32_t c) { // U: is_variation_selector
    return (c >= 0xFE00 && c <= 0xFE0F) || (c >= 0xE0100 && c <= 0xE01EF);
}

// U: normalize_kanji_iteration_marks (no user dictionary: no positions are kept)
u32 normalize_kanji_iteration_marks(const u32& text) {
    if (text.find(U'〻') == u32::npos)
        return text;
    u32 out;
    char32_t previous = 0; // "" = 0
    for (char32_t c : text) {
        if (c == U'〻' && previous != 0 && (is_cjk_ideograph(previous) || previous == U'々'))
            c = U'々';
        out += c;
        if (!is_variation_selector(c))
            previous = c;
    }
    return out;
}

// U: normalize_roman_numerals -- acts only on U+2160..U+217F (Latin script), which never occur in the
// Japanese-script spans Pokka passes here; any other input is left unchanged and such a character is an error.
u32 normalize_roman_numerals(const u32& text) {
    for (char32_t c : text)
        if (c >= 0x2160 && c <= 0x217F)
            throw std::logic_error("pokka_ja: Roman numeral characters are not supported in a Japanese span");
    return text;
}

// U: modify_old_province_yomi
void modify_old_province_yomi(std::vector<Feature>& fs) {
    for (size_t i = 1; i < fs.size(); i++) {
        Feature& f = fs[i];
        if (f.string != "国" || f.pos_group1 != "接尾" || !tables::set_old_province_names().count(fs[i - 1].string))
            continue;
        f.read = f.pron = "ノクニ";
        f.mora_size = 3;
    }
}

// U: retreat_acc_nuc
void retreat_acc_nuc(std::vector<Feature>& fs) {
    if (fs.empty())
        return;
    int acc = 0;
    size_t head = 0;
    for (size_t index = 0; index < fs.size(); index++) {
        const Feature& njd = fs[index];
        if (njd.chain_flag == 0 || njd.chain_flag == -1) {
            head = index;
            acc = njd.acc;
        }
        u32 pron;
        for (char32_t c : U(njd.pron))
            if (!tables::set_small_kana().count(S(u32(1, c))) && c != U'’')
                pron.push_back(c);
        if (pron.empty())
            pron = U(njd.pron);
        if (acc > 0) {
            if (acc <= njd.mora_size) {
                const bool is_c3_boundary = acc == njd.mora_size && index + 1 < fs.size() &&
                                            fs[index + 1].chain_flag == 1 && fs[index + 1].chain_rule == "C3";
                char32_t nuc;
                if ((size_t)(acc - 1) < pron.size())
                    nuc = pron[acc - 1];
                else if (!pron.empty())
                    nuc = pron[0];
                else
                    throw std::out_of_range("retreat_acc_nuc: empty pronunciation"); // Python IndexError
                u32 bare;
                for (char32_t c : U(njd.pron))
                    if (c != U'’')
                        bare.push_back(c);
                const std::string previous_kana = bare.size() >= 2 ? S(u32(1, bare[bare.size() - 2])) : "";
                const std::string* pd = dan(previous_kana);
                const bool quasi =
                    (pron.size() >= 2 && nuc == U'イ' && ((pd && *pd == "a") || previous_kana == "ャ")) ||
                    ends_with(njd.pron, "’");
                if (nuc == U'ー' || nuc == U'ッ' || nuc == U'ン' || (is_c3_boundary && quasi))
                    fs[head].acc += -1;
                acc = -1;
            } else {
                acc = acc - njd.mora_size;
            }
        }
    }
}

// U: modify_acc_after_chaining
void modify_acc_after_chaining(std::vector<Feature>& fs) {
    if (fs.empty())
        return;
    int acc = 0, phase_len = 0;
    bool is_after_nuc = false;
    size_t head = 0;
    for (size_t index = 0; index < fs.size(); index++) {
        const Feature& njd = fs[index];
        if (njd.chain_flag == 0 || njd.chain_flag == -1) {
            is_after_nuc = false;
            head = index;
            acc = njd.acc;
            phase_len = 0;
        }
        if (acc == 0)
            continue;
        if (is_after_nuc) {
            if (njd.ctype == "特殊・マス")
                fs[head].acc = njd.cform != "未然形" ? phase_len + 1 : phase_len + 2;
            else if (njd.ctype == "特殊・ナイ")
                fs[head].acc = phase_len;
            else if (njd.orig == "れる" || njd.orig == "られる" || njd.orig == "すぎる" || njd.orig == "せる" ||
                     njd.orig == "させる")
                fs[head].acc = phase_len + njd.acc;
            else {
                is_after_nuc = false;
                acc = 0;
            }
            phase_len += njd.mora_size;
        } else {
            phase_len += njd.mora_size;
            if (acc <= njd.mora_size)
                is_after_nuc = true;
            else
                acc = acc - njd.mora_size;
        }
    }
}

// Passes not ported yet: always identity. The parity tool runs the oracle with the same set disabled.
const char* const kUnported[] = {""}; // every pass is ported (kept as an explicit, empty list)

// ---- P: _apply_original_rule_before_chaining ---------------------------------------------------------------
void apply_original_rule_before_chaining(std::vector<Feature>& njd, bool modify_numeral_reading) {
    std::set<size_t> numeral_zero;
    size_t index = 0;
    while (index < njd.size()) {
        const size_t start = index;
        while (index < njd.size() && is_digit_char_feature(njd[index]))
            index++;
        if (index == start) {
            index++;
            continue;
        }
        bool is_number = false;
        for (size_t k = start; k < index; k++)
            is_number |= njd[k].string != "〇";
        if (index < njd.size()) {
            const Feature& following = njd[index];
            is_number = is_number || following.pos_group2 == "助数詞";
            if (substr_of(following.string, kSeparators) && index + 1 < njd.size())
                is_number = is_number || is_digit_char_feature(njd[index + 1]);
        }
        if (start >= 2 && substr_of(njd[start - 1].string, "−－ー‐‑‒–—-，"))
            is_number = is_number || is_digit_char_feature(njd[start - 2]);
        if (is_number && index - start > 1) {
            for (size_t z = start; z < index; z++) {
                Feature& zero = njd[z];
                if (zero.string == "〇") {
                    numeral_zero.insert(z);
                    zero.pos = "名詞";
                    zero.pos_group1 = "数";
                    zero.read = zero.pron = "ゼロ";
                    zero.mora_size = 2;
                }
            }
        }
    }
    for (size_t i = 0; i + 1 < njd.size(); i++) {
        Feature& cur = njd[i];
        Feature& nxt = njd[i + 1];
        if (cur.pos == "助動詞" && cur.orig == "ない" &&
            (nxt.pos == "助詞" || (nxt.pos == "名詞" && nxt.pos_group1 == "非自立")) &&
            (nxt.orig == "の" || nxt.orig == "と")) {
            std::vector<std::string> keep;
            for (const auto& r : split(nxt.chain_rule, '/'))
                if (!starts_with(r, "助動詞%"))
                    keep.push_back(r);
            nxt.chain_rule = "助動詞%F1/" + join(keep, "/");
        }
        if (cur.string == "放っ" &&
            ((nxt.string == "て" && i + 2 < njd.size() && njd[i + 2].orig == "おく" && njd[i + 2].pos == "動詞") ||
             (nxt.orig == "とく" && nxt.pos == "動詞")))
            cur.acc = 0;
        if (cur.pos == "動詞" && cur.cform == "未然ウ接続" && nxt.pos == "助動詞" && nxt.orig == "う") {
            const bool flat_before_to_suru = cur.acc == 0 && i + 3 < njd.size() && njd[i + 2].string == "と" &&
                                             (njd[i + 3].orig == "する" || njd[i + 3].orig == "思う");
            if (!flat_before_to_suru)
                nxt.chain_rule = "動詞%F4@0/特殊助動詞%F2@0";
        }
        if (cur.pos == "動詞" && cur.pos_group1 == "自立" && cur.acc == 0 && nxt.pos == "動詞" &&
            nxt.pos_group1 == "接尾" && (nxt.orig == "せる" || nxt.orig == "させる") && i + 2 < njd.size() &&
            njd[i + 2].pos == "助動詞" && njd[i + 2].orig == "ない") {
            nxt.acc = 0;
            std::vector<std::string> rules = split(njd[i + 2].chain_rule, '/');
            for (auto& r : rules)
                if (starts_with(r, "動詞%"))
                    r = "動詞%F1";
            njd[i + 2].chain_rule = join(rules, "/");
        }
        if (cur.pos == "動詞" && cur.pos_group1 == "自立" && cur.acc == 0 && nxt.pos == "動詞" &&
            nxt.pos_group1 == "接尾" && (nxt.orig == "せる" || nxt.orig == "させる") && nxt.cform == "基本形")
            nxt.acc = 0;
        if (cur.pos == "名詞" && nxt.string == "湖" && nxt.pron == "ミズウミ") {
            int preceding = 0;
            for (size_t p = i + 1; p-- > 0;) {
                const Feature& pf = njd[p];
                if (pf.pos != "名詞")
                    break;
                preceding += pf.mora_size;
                if (pf.chain_flag == 0)
                    break;
            }
            if (preceding + 1 >= 4)
                nxt.chain_rule = "C3";
        }
        if (cur.pos == "名詞" && nxt.string == "不足" && nxt.pron == "フソク") {
            nxt.read = "ブソク";
            nxt.pron = "ブソク";
        }
        bool is_fraction_denominator = false;
        if (i + 2 < njd.size() && nxt.string == "の") {
            Feature& following = njd[i + 2];
            const u32 cs = U(cur.string);
            bool numer_ok = false;
            if (ends_with(cur.string, "分")) {
                bool all_digits = cs.size() > 1;
                if (all_digits)
                    for (size_t k = 0; k + 1 < cs.size(); k++)
                        if (!substr_of(S(u32(1, cs[k])), "０１２３４５６７８９〇零一二三四五六七八九十百千万何"))
                            all_digits = false;
                numer_ok = all_digits || (i > 0 && njd[i - 1].pos_group1 == "数");
            }
            if (modify_numeral_reading && numer_ok && following.string == "何" && following.pos_group1 != "数" &&
                (i + 3 >= njd.size() || njd[i + 3].string != "も") &&
                !(i + 4 < njd.size() && njd[i + 3].string == "が" && njd[i + 4].string == "し")) {
                following.pos = "名詞";
                following.pos_group1 = "数";
                following.pos_group2 = "*";
                following.pos_group3 = "*";
                following.read = following.pron = "ナン";
                following.acc = 1;
                following.mora_size = 2;
                following.chain_rule = "C3";
            }
            is_fraction_denominator = following.pos_group1 == "数";
        }
        if (modify_numeral_reading && is_fraction_denominator && ends_with(cur.string, "分")) {
            if (ends_with(cur.pron, "フン") || ends_with(cur.pron, "プン")) {
                const u32 r = U(cur.read), p = U(cur.pron);
                cur.read = S(r.substr(0, r.size() >= 2 ? r.size() - 2 : 0)) + "ブン";
                cur.pron = S(p.substr(0, p.size() - 2)) + "ブン";
            } else if (ends_with(cur.pron, "ブ")) {
                cur.read += "ン";
                cur.pron += "ン";
            }
            cur.mora_size = count_mora_chars(cur.pron);
            if (cur.string == "分" && i > 0 && njd[i - 1].pos_group1 == "数")
                cur.chain_rule = "F5";
            else
                cur.acc = 0;
            nxt.chain_flag = 1;
            njd[i + 2].chain_flag = 1;
            njd[i + 2].chain_rule = "C1";
        }
        if (modify_numeral_reading && i > 0 && i + 2 < njd.size() && cur.string == "分" &&
            njd[i - 1].pos_group1 == "数" && nxt.string == "の" && njd[i + 2].pos_group1 == "数") {
            cur.read = cur.pron = "ブン";
            cur.mora_size = 2;
        }
        const std::string following_string = i + 2 < njd.size() ? njd[i + 2].string : "";
        const u32 fs32 = U(following_string);
        const bool op_follows = !fs32.empty() && in_set(fs32[0], U"＋−－＝×÷＊＜＞+-=*<>");
        if (modify_numeral_reading && cur.pos_group1 == "数" && nxt.pos == "記号" && nxt.pos_group3 != "読み保護" &&
            !op_follows) {
            const tables::UnitCounter* uc = tables::unit_letter_counter(nxt.string);
            if (uc) {
                nxt.pos = "名詞";
                nxt.pos_group1 = "接尾";
                nxt.pos_group2 = "助数詞";
                nxt.pos_group3 = "*";
                nxt.read = nxt.pron = uc->read;
                nxt.acc = uc->acc;
                nxt.mora_size = uc->mora_size;
                nxt.chain_rule = uc->chain_rule;
            }
        }
        if (modify_numeral_reading && cur.string == "〇" && nxt.string == "〇" && cur.pos_group3 != "読み保護" &&
            nxt.pos_group3 != "読み保護" && !numeral_zero.count(i) && !numeral_zero.count(i + 1)) {
            for (Feature* ph : {&cur, &nxt}) {
                ph->pos = "名詞";
                ph->pos_group1 = "一般";
                ph->read = ph->pron = "マル";
                ph->acc = 0;
                ph->mora_size = 2;
            }
        }
        if (nxt.string == "球" && nxt.pos == "名詞" && nxt.pos_group1 == "接尾" && nxt.pron == "キュー") {
            bool has_kanji = false;
            for (char32_t c : U(cur.string))
                has_kanji |= (c >= U'一' && c <= U'鿿');
            if (has_kanji && contains_hiragana(cur.string)) {
                nxt.read = nxt.pron = "ダマ";
                nxt.acc = 1;
                nxt.mora_size = 2;
                nxt.chain_rule = "C4";
            }
        }
        if ((cur.pos_group1 == "サ変接続" || cur.pos_group1 == "格助詞" || cur.pos_group1 == "接続助詞" ||
             (cur.pos == "名詞" && cur.pos_group1 == "一般") || cur.pos == "副詞") &&
            nxt.ctype == "サ変・スル")
            nxt.chain_flag = 1;
        if ((cur.string == "お" || cur.string == "御" || cur.string == "ご") && cur.chain_rule == "P1") {
            if (nxt.acc == 0 || nxt.acc == nxt.mora_size) {
                nxt.chain_rule = "C4";
                nxt.acc = 0;
            } else {
                nxt.chain_rule = "C1";
            }
        }
        if (cur.pos == "動詞" && nxt.pos == "動詞")
            nxt.chain_rule = nxt.acc != 0 ? "C1" : "C4";
        if ((cur.cform == "連用形" || cur.cform == "連用タ接続" || cur.cform == "連用ゴザイ接続" ||
             cur.cform == "連用テ接続") &&
            cur.acc == cur.mora_size && cur.mora_size > 1)
            cur.acc -= 1;
        if ((cur.orig == "れる" || cur.orig == "られる" || cur.orig == "せる" || cur.orig == "させる" ||
             cur.orig == "ちゃう") &&
            nxt.string == "た")
            nxt.chain_rule = "F2@1";
        if (cur.pos == "形容詞" && (nxt.orig == "なる" || nxt.orig == "する"))
            nxt.chain_flag = 1;
    }
    for (size_t i = 0; i < njd.size(); i++) {
        if (njd[i].pos != "フィラー")
            continue;
        njd[i].chain_flag = 0;
        if (i + 1 < njd.size() && njd[i + 1].pos == "名詞")
            njd[i + 1].chain_flag = 0;
    }
    if (modify_numeral_reading)
        split_prefix_accent_phrase(njd);
}

// ---- C: fullcontext_tokens / _kana_tokens -------------------------------------------------------------------
const std::map<std::string, std::string>& mora_table() {
    static const std::map<std::string, std::string> m = [] {
        std::map<std::string, std::string> t;
        const std::vector<std::pair<std::string, std::string>> rows = {
            {"", "ア イ ウ エ オ"},           {"k", "カ キ ク ケ コ"},          {"g", "ガ ギ グ ゲ ゴ"},
            {"s", "サ スィ ス セ ソ"},        {"z", "ザ ズィ ズ ゼ ゾ"},        {"t", "タ ティ トゥ テ ト"},
            {"d", "ダ ディ ドゥ デ ド"},      {"n", "ナ ニ ヌ ネ ノ"},          {"h", "ハ ヒ フ ヘ ホ"},
            {"b", "バ ビ ブ ベ ボ"},          {"p", "パ ピ プ ペ ポ"},          {"m", "マ ミ ム メ モ"},
            {"r", "ラ リ ル レ ロ"},          {"y", "ヤ イ ユ イェ ヨ"},        {"w", "ワ ウィ ウ ウェ ウォ"},
            {"f", "ファ フィ フ フェ フォ"},  {"v", "ヴァ ヴィ ヴ ヴェ ヴォ"},  {"ts", "ツァ ツィ ツ ツェ ツォ"},
            {"sh", "シャ シ シュ シェ ショ"}, {"ch", "チャ チ チュ チェ チョ"}, {"j", "ジャ ジ ジュ ジェ ジョ"},
            {"kw", "クヮ クィ ク クェ クォ"}, {"gw", "グヮ グィ グ グェ グォ"},
        };
        const char* vowels = "aiueo";
        for (const auto& r : rows) {
            const auto kana = split(r.second, ' ');
            for (int v = 0; v < 5; v++)
                t[r.first + vowels[v]] = kana[v];
        }
        const u32 cons = U"kgtdnhbpmrfv";
        const u32 base = U"キギテデニヒビピミリフヴ";
        const u32 small_kana = U"ャュェョ";
        const char* sv = "aueo";
        for (size_t k = 0; k < cons.size(); k++) {
            const std::string c = S(u32(1, cons[k]));
            t[c + "yi"] = S(u32(1, base[k]));
            for (int v = 0; v < 4; v++)
                t[c + "y" + sv[v]] = S(u32(1, base[k]) + u32(1, small_kana[v]));
        }
        t["N"] = "ン";
        t["cl"] = "ッ";
        return t;
    }();
    return m;
}

// re.search(r"-([^+]+)\+", label)
bool search_phone(const std::string& label, std::string& phone) {
    for (size_t i = 0; i < label.size(); i++) {
        if (label[i] != '-')
            continue;
        const size_t j = label.find('+', i + 1);
        if (j == std::string::npos)
            return false;
        if (j > i + 1) {
            phone = label.substr(i + 1, j - i - 1);
            return true;
        }
    }
    return false;
}

bool parse_uint(const std::string& s, size_t& i, long& out) {
    const size_t b = i;
    long v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9')
        v = v * 10 + (s[i++] - '0');
    out = v;
    return i > b;
}

// re.search(r"/A:-?\d+\+(\d+)\+(\d+)", label)
bool search_a(const std::string& label, long& a1, long& a2) {
    for (size_t p = label.find("/A:"); p != std::string::npos; p = label.find("/A:", p + 1)) {
        size_t i = p + 3;
        long x;
        if (i < label.size() && label[i] == '-')
            i++;
        if (!parse_uint(label, i, x) || i >= label.size() || label[i] != '+')
            continue;
        i++;
        if (!parse_uint(label, i, a1) || i >= label.size() || label[i] != '+')
            continue;
        i++;
        if (!parse_uint(label, i, a2))
            continue;
        return true;
    }
    return false;
}

// re.search(r"/F:\d+_(\d+)#", label)
bool search_f(const std::string& label, long& nucleus) {
    for (size_t p = label.find("/F:"); p != std::string::npos; p = label.find("/F:", p + 1)) {
        size_t i = p + 3;
        long x;
        if (!parse_uint(label, i, x) || i >= label.size() || label[i] != '_')
            continue;
        i++;
        if (!parse_uint(label, i, nucleus) || i >= label.size() || label[i] != '#')
            continue;
        return true;
    }
    return false;
}

bool is_vowel(const std::string& lower) {
    return lower == "a" || lower == "i" || lower == "u" || lower == "e" || lower == "o";
}

std::string lower_ascii(std::string s) {
    for (auto& c : s)
        if (c >= 'A' && c <= 'Z')
            c = (char)(c - 'A' + 'a');
    return s;
}

} // namespace

std::vector<std::string> unported_passes() {
    std::vector<std::string> out;
    for (const char* p : kUnported)
        if (*p)
            out.push_back(p);
    return out;
}

std::vector<std::string> fullcontext_tokens(const std::vector<std::string>& labels) {
    std::vector<std::string> out;
    std::string consonant;
    for (const auto& label : labels) {
        std::string phone;
        if (!search_phone(label, phone))
            continue;
        if (phone == "sil" || phone == "pau") {
            consonant.clear();
            continue;
        }
        if (!is_vowel(lower_ascii(phone)) && phone != "N" && phone != "cl") {
            consonant = phone;
            continue;
        }
        const std::string key = consonant + (phone == "N" ? phone : lower_ascii(phone));
        consonant.clear();
        const auto& mt = mora_table();
        auto it = mt.find(key);
        if (it == mt.end())
            throw std::out_of_range("Unmapped Open JTalk mora: " + key);
        for (char32_t c : U(it->second))
            out.push_back("<ja:" + S(u32(1, c)) + ">");
        long a1, a2, nucleus;
        if (search_a(label, a1, a2) && search_f(label, nucleus)) {
            if (a2 == 1)
                out.push_back("<ja:/>");
            else if (a1 == nucleus)
                out.push_back("<ja:↓>");
        }
    }
    return out;
}

std::vector<std::string> kana_tokens(const std::string& reading) {
    std::vector<std::string> out;
    for (char32_t c : U(reading)) {
        const char32_t k = (c >= U'ぁ' && c <= U'ゖ') ? (char32_t)(c + 96) : c;
        out.push_back("<ja:" + S(u32(1, k)) + ">");
    }
    return out;
}

// P: _run_mecab_detailed (only the morph fields the ported normalizers read)
struct Morph {
    std::string surface;
    int span_begin = 0, span_end = 0; // characters of the text2mecab-normalized sentence
    bool is_unknown = false;
    int dictionary_index = 0;
};

std::string text2mecab_str(const std::string& text_in) { // P: normalize_for_mecab
    std::string text;
    for (char c : text_in)
        if (c != '\0')
            text.push_back(c);
    static const size_t kBuf = 16384;
    std::vector<char> buff(kBuf);
    const text2mecab_result_t r = text2mecab(buff.data(), kBuf, text.c_str());
    if (r != TEXT2MECAB_RESULT_SUCCESS)
        throw std::runtime_error(r == TEXT2MECAB_RESULT_RANGE_ERROR ? "Input text is too long after normalization"
                                                                    : "text2mecab failed");
    return std::string(buff.data());
}

std::vector<Morph> run_mecab_detailed(Mecab* mecab, const std::string& text) {
    const std::string sentence_buf = text2mecab_str(text);
    std::vector<int> b2c(sentence_buf.size() + 1, 0); // P: _build_byte_to_char_offsets
    int ci = 0;
    for (size_t b = 0; b < sentence_buf.size(); b++) {
        if (((unsigned char)sentence_buf[b] & 0xC0) != 0x80)
            ci++;
        b2c[b + 1] = ci;
    }
    struct Refresh {
        Mecab* m;
        ~Refresh() { Mecab_refresh(m); }
    } guard{mecab};
    if (Mecab_analysis(mecab, sentence_buf.c_str()) != 1 || !mecab->lattice)
        throw std::runtime_error("Failed to run MeCab analysis");
    mecab_lattice_t* lattice = (mecab_lattice_t*)mecab->lattice;
    const char* sentence = mecab_lattice_get_sentence(lattice);
    std::vector<Morph> out;
    for (const mecab_node_t* node = mecab_lattice_get_bos_node(lattice); node; node = node->next) {
        if (node->stat == 2 || node->stat == 3)
            continue;
        Morph m;
        if (node->surface && node->length > 0)
            m.surface.assign(node->surface, node->length);
        m.is_unknown = node->stat == 1;
        m.dictionary_index = node->dictionary_index;
        if (sentence && node->surface && node->surface >= sentence) {
            const size_t off = (size_t)(node->surface - sentence);
            if (off < b2c.size() && node->length < b2c.size() - off) {
                m.span_begin = b2c[off];
                m.span_end = b2c[off + node->length];
            }
        }
        // P: _expand_symbol_morphs
        const u32 su = U(m.surface);
        bool split_chunk = m.is_unknown && su.size() > 1;
        if (split_chunk)
            for (char32_t c : su)
                if (py_isalnum(c)) {
                    split_chunk = false;
                    break;
                }
        if (!split_chunk) {
            out.push_back(m);
            continue;
        }
        for (size_t k = 0; k < su.size(); k++) {
            Morph e;
            e.surface = S(u32(1, su[k]));
            const bool known = tables::known_symbol_feature(e.surface) != nullptr;
            e.span_begin = m.span_begin + (int)k;
            e.span_end = e.span_begin + 1;
            e.is_unknown = !known;
            e.dictionary_index = known ? 0 : m.dictionary_index;
            out.push_back(e);
        }
    }
    return out;
}

// U: _mecab_index_by_original_index; false = None
bool mecab_index_by_original_index(const u32& source, std::vector<int>& idx) {
    std::vector<std::pair<int, u32>> chunks;
    size_t i = 0;
    while (i < source.size()) {
        size_t end = i + 1;
        if (end < source.size() && in_set(source[end], U"ﾞﾟ゙゚"))
            end++;
        while (end < source.size() && is_variation_selector(source[end]))
            end++;
        chunks.push_back({(int)(end - i), U(text2mecab_str(S(source.substr(i, end - i))))});
        i = end;
    }
    u32 joined;
    for (const auto& c : chunks)
        joined += c.second;
    if (joined != U(text2mecab_str(S(source))))
        return false;
    idx.clear();
    int mi = 0;
    for (const auto& c : chunks) {
        if ((size_t)c.first == c.second.size())
            for (int k = 0; k < c.first; k++)
                idx.push_back(mi + k);
        else
            for (int k = 0; k < c.first; k++)
                idx.push_back(mi);
        mi += (int)c.second.size();
    }
    return true;
}

// U: normalize_unknown_itaiji
u32 normalize_unknown_itaiji(Mecab* mecab, const u32& text) {
    const auto& vm = tables::map_variant_map();
    bool any = false;
    for (char32_t c : text)
        any |= vm.count(S(u32(1, c))) > 0;
    if (!any)
        return text;
    const std::vector<Morph> original = run_mecab_detailed(mecab, S(text));
    std::vector<int> mecab_indices;
    if (!mecab_index_by_original_index(text, mecab_indices))
        return text;
    std::set<int> unknown_idx;
    for (const auto& m : original)
        if (m.is_unknown)
            for (int k = m.span_begin; k < m.span_end; k++)
                unknown_idx.insert(k);
    std::map<size_t, char32_t> replacements;
    for (size_t i = 0; i < text.size(); i++) {
        auto it = vm.find(S(u32(1, text[i])));
        if (it != vm.end() && unknown_idx.count(mecab_indices[i]))
            replacements[i] = U(it->second)[0];
    }
    auto resolved = [&](size_t index, const std::vector<Morph>& cand) {
        const int mi = mecab_indices[index];
        const Morph* morph = nullptr;
        for (const auto& c : cand)
            if (c.span_begin <= mi && mi < c.span_end) {
                morph = &c;
                break;
            }
        if (!morph || morph->is_unknown)
            return false;
        if (morph->span_end - morph->span_begin == 1)
            return (index == 0 || !is_cjk_ideograph(text[index - 1])) &&
                   (index + 1 == text.size() || !is_cjk_ideograph(text[index + 1]));
        if (morph->dictionary_index != 0)
            return false;
        for (const auto& o : original) {
            if (o.span_end <= morph->span_begin || o.span_begin >= morph->span_end)
                continue;
            if (o.is_unknown)
                continue;
            if (o.dictionary_index != 0 || o.span_begin < morph->span_begin || o.span_end > morph->span_end)
                return false;
        }
        return true;
    };
    for (int round = 0; round < 2; round++) {
        if (replacements.empty())
            break;
        u32 cand_text = text;
        for (const auto& r : replacements)
            cand_text[r.first] = r.second;
        std::vector<int> cand_idx;
        if (!mecab_index_by_original_index(cand_text, cand_idx) || cand_idx != mecab_indices)
            break;
        const std::vector<Morph> cand = run_mecab_detailed(mecab, S(cand_text));
        std::map<size_t, char32_t> retained;
        for (const auto& r : replacements)
            if (resolved(r.first, cand))
                retained[r.first] = r.second;
        if (retained.size() == replacements.size())
            return cand_text;
        replacements = retained;
    }
    return text;
}

// U: detect_odori_unit (-1 = None)
int detect_odori_unit(const std::string& read) {
    std::string seion;
    for (char32_t c : U(read)) {
        const std::string ch = S(u32(1, c));
        auto it = tables::map_seion_char_map().find(ch);
        seion += it == tables::map_seion_char_map().end() ? ch : it->second;
    }
    const auto moras = split_kana_mora(seion);
    const int n = (int)moras.size();
    if (n < 2)
        return -1;
    for (int period = 1; period <= n / 2; period++) {
        bool eq = true;
        for (int k = 0; k < period; k++)
            eq &= moras[n - period * 2 + k] == moras[n - period + k];
        if (eq)
            return period;
    }
    return -1;
}

std::string repeat(const std::string& s, size_t n) {
    std::string out;
    for (size_t k = 0; k < n; k++)
        out += s;
    return out;
}

void make_plain_noun(Feature& f) {
    f.pos = "名詞";
    f.pos_group1 = "一般";
    f.pos_group2 = f.pos_group3 = f.ctype = f.cform = "*";
}

// _kaomoji.py find_kaomoji_parts only starts at characters outside the Han / Hiragana / Katakana scripts (">＞눈ᓀ/(（ʕ"
// and the _PAIRS openers "(（⎛꒰₍ʕ∪⎝|｜"), so for Pokka's Japanese-script spans it never finds a kaomoji and the
// kaomoji path of run_frontend is not taken. Guard the assumption instead of silently diverging.
void assert_no_kaomoji_trigger(const u32& text) {
    for (char32_t c : text)
        if (in_set(c, U">＞눈ᓀ/(（ʕ⎛꒰₍∪⎝|｜"))
            throw std::logic_error("pokka_ja: kaomoji detection is not ported (input outside Japanese script)");
}

// ---- Analyzer ----------------------------------------------------------------------------------------------
struct Analyzer::Impl {
    Mecab mecab;
    NJD njd;
    JPCommon jpcommon;
    std::unique_ptr<Sudachi> sudachi; // optional: without it, use_sudachi_kanji_yomi=False and Unihan-only kanji
    bool ok = false;
    Impl() {
        Mecab_initialize(&mecab);
        NJD_initialize(&njd);
        JPCommon_initialize(&jpcommon);
    }
    ~Impl() {
        Mecab_clear(&mecab);
        NJD_clear(&njd);
        JPCommon_clear(&jpcommon);
    }
};

Analyzer::Analyzer() : d_(new Impl) {}
Analyzer::~Analyzer() = default;

bool Analyzer::load_sudachi(const std::string& dir, std::string* err) {
    auto s = std::make_unique<Sudachi>();
    if (!s->load(dir, err))
        return false;
    d_->sudachi = std::move(s);
    return true;
}

bool Analyzer::has_sudachi() const {
    return d_->sudachi != nullptr;
}

bool Analyzer::load(const std::string& dict_dir, std::string* err) {
    d_->ok = Mecab_load(&d_->mecab, dict_dir.c_str()) == 1;
    if (!d_->ok && err)
        *err = "failed to load the Open JTalk dictionary from '" + dict_dir + "'";
    return d_->ok;
}

bool Analyzer::loaded() const {
    return d_->ok;
}

std::vector<std::string> Analyzer::run_mecab(const std::string& text_in) {
    std::string text;
    for (char c : text_in)
        if (c != '\0')
            text.push_back(c);
    static const size_t kBuf = 16384; // P: TEXT2MECAB_BUFFER_SIZE
    std::vector<char> buff(kBuf);
    const text2mecab_result_t r = text2mecab(buff.data(), kBuf, text.c_str());
    if (r != TEXT2MECAB_RESULT_SUCCESS)
        throw std::runtime_error(r == TEXT2MECAB_RESULT_RANGE_ERROR ? "Input text is too long after normalization"
                                                                    : "text2mecab failed");
    std::vector<std::string> morphs;
    const int ok = Mecab_analysis(&d_->mecab, buff.data());
    const int n = Mecab_get_size(&d_->mecab);
    char** feats = Mecab_get_feature(&d_->mecab);
    if (ok != 1 || n < 0 || (n > 0 && !feats)) {
        Mecab_refresh(&d_->mecab);
        throw std::runtime_error("Failed to run MeCab analysis");
    }
    for (int i = 0; i < n; i++)
        for (auto& e : expand_symbol_feature(feats[i]))
            morphs.push_back(std::move(e));
    Mecab_refresh(&d_->mecab);
    return mark_numeral_space_boundaries(morphs);
}

std::vector<Feature> Analyzer::run_njd_from_mecab(const std::vector<std::string>& mecab_features,
                                                  bool restore_unknown_katakana, bool modify_numeral_reading) {
    if (mecab_features.empty())
        return {};
    std::vector<std::string> expanded;
    static const char* readings[] = {"ゼロ", "イチ", "ニ", "サン", "ヨン", "ゴ", "ロク", "ナナ", "ハチ", "キュー"};
    static const int moras[] = {2, 2, 1, 2, 2, 1, 2, 2, 2, 2};
    for (const auto& mf : mecab_features) {
        const auto cols = split(mf, ',');
        const u32 surface = U(cols[0]);
        bool digit_run = cols.size() == 8 && surface.size() > 1;
        bool any_digit = false;
        if (digit_run) {
            for (char32_t c : surface) {
                if (!in_set(c, U"０１２３４５６７８９〇零一二三四五六七八九−－ー‐‑‒–—-")) {
                    digit_run = false;
                    break;
                }
                any_digit |= in_set(c, U"０１２３４５６７８９零一二三四五六七八九");
            }
        }
        if (!(digit_run && any_digit)) {
            expanded.push_back(mf);
            continue;
        }
        for (char32_t c : surface) {
            const std::string ch = S(u32(1, c));
            if (in_set(c, U"−－ー‐‑‒–—-")) {
                expanded.push_back(ch + ",記号,一般,*,*,*,*," + ch + ",、,、,0/0,*");
                continue;
            }
            const u32 fw = U"０１２３４５６７８９", kj = U"〇一二三四五六七八九";
            int di = (int)fw.find(c);
            if (di < 0)
                di = c != U'零' ? (int)kj.find(c) : 0;
            const std::string rd = readings[di];
            expanded.push_back(ch + ",名詞,数,*,*,*,*," + ch + "," + rd + "," + rd + ",0/" + std::to_string(moras[di]) +
                               ",C3");
        }
    }
    std::vector<std::vector<char>> bufs;
    std::vector<char*> ptrs;
    for (const auto& e : expanded) {
        bufs.emplace_back(e.begin(), e.end());
        bufs.back().push_back('\0');
    }
    for (auto& b : bufs)
        ptrs.push_back(b.data());
    NJD* njd = &d_->njd;
    struct Refresh {
        NJD* n;
        ~Refresh() { NJD_refresh(n); }
    } guard{njd};
    mecab2njd(njd, ptrs.data(), (int)ptrs.size());
    njd_set_pronunciation(njd);
    std::vector<Feature> feature = njd2feature(njd);
    if (restore_unknown_katakana)
        restore_unknown_katakana_features(feature, mecab_features);
    apply_original_rule_before_chaining(feature, modify_numeral_reading);
    std::vector<Feature> bounded;
    bool has_number_boundary = false;
    for (size_t i = 0; i < feature.size(); i++) {
        const Feature& cur = feature[i];
        if (i > 0 && cur.pos_group1 == "数" && feature[i - 1].pos_group1 == "数" && cur.chain_flag == 0) {
            Feature b = cur;
            b.string = "";
            b.orig = "";
            b.read = "*";
            b.pron = "空白境界";
            b.pos_group1 = "一般";
            b.pos_group3 = "空白境界";
            b.acc = 0;
            b.mora_size = 0;
            b.chain_rule = "*";
            bounded.push_back(b);
            has_number_boundary = true;
        }
        bounded.push_back(cur);
    }
    NJD_refresh(njd);
    feature2njd(njd, bounded);
    njd_set_digit(njd);
    if (has_number_boundary) {
        std::vector<Feature> f2;
        bool after = false;
        for (Feature cur : njd2feature(njd)) {
            if (cur.pos_group3 == "空白境界") {
                after = true;
                continue;
            }
            if (after) {
                const bool place_after_place =
                    !f2.empty() && (f2.back().string == "十" || f2.back().string == "百" || f2.back().string == "千") &&
                    (cur.string == "万" || cur.string == "億" || cur.string == "兆" || cur.string == "京");
                cur.chain_flag = place_after_place ? 1 : 0;
                after = false;
            }
            f2.push_back(cur);
        }
        NJD_refresh(njd);
        feature2njd(njd, f2);
    }
    njd_set_accent_phrase(njd);
    njd_set_accent_type(njd);
    njd_set_unvoiced_vowel(njd);
    njd_set_long_vowel(njd);
    return njd2feature(njd);
}

// utils.py modify_kanji_yomi(text, njd, _MULTI_READ_KANJI_SET_EXCLUDING_NANI): Sudachi's mode C readings of the
// multi-reading kanji, matched to the NJD morphemes from the end; any mismatch leaves the features unchanged.
static void modify_kanji_yomi(Mecab* mecab, const Sudachi& sudachi, const u32& text, std::vector<Feature>& fs,
                              const std::function<std::vector<Feature>(const std::vector<std::string>&)>& njd) {
    const auto& targets = tables::set_multi_read_kanji_excluding_nani();
    bool any = false;
    for (const auto& f : fs)
        any |= targets.count(f.orig) > 0;
    if (!any)
        return;
    // sudachi_analyze: text.replace("ー", "") -> [[surface, reading_form]] of morphemes whose surface is a target
    u32 t2;
    for (char32_t c : text)
        if (c != U'ー')
            t2.push_back(c);
    std::vector<SudachiMorpheme> yomi;
    for (auto& m : sudachi.tokenize(S(t2)))
        if (targets.count(m.surface))
            yomi.push_back(std::move(m));
    std::vector<Feature> corrected = fs;
    for (long i = (long)corrected.size() - 1; i >= 0; i--) {
        Feature& f = corrected[(size_t)i];
        if (!targets.count(f.orig))
            continue;
        if (yomi.empty())
            return;
        const SudachiMorpheme cy = yomi.back();
        yomi.pop_back();
        if (cy.surface != f.orig)
            return;
        // a reading Open JTalk fixed as a suffix (接尾) reflects the joined word: keep it, but consume the candidate
        if (f.pos_group1 == "接尾")
            continue;
        std::string corrected_pron = cy.reading;
        if (f.read != cy.reading && f.mora_size != (int)split_kana_mora(cy.reading).size() && f.chain_flag != 1) {
            // a phrase head whose mora count changes takes a fresh dictionary row: its pronunciation, and the
            // accent NJD computes for it with the following chained words
            const std::string surface = text2mecab_str(f.orig); // normalize_for_mecab
            struct Refresh {
                Mecab* m;
                ~Refresh() { Mecab_refresh(m); }
            } guard{mecab};
            if (Mecab_analysis(mecab, surface.c_str()) != 1 || !mecab->lattice)
                throw std::runtime_error("Failed to run MeCab Lattice analysis");
            mecab_lattice_t* lattice = (mecab_lattice_t*)mecab->lattice;
            // analyze_mecab_candidates(surface, ((0, len(surface)),)): every node spanning the whole input, in
            // begin_nodes order (all of them connect to BOS and EOS); "nodes" keeps those with > 9 columns
            const mecab_node_t* best = nullptr;
            std::vector<std::string> best_cols;
            bool best_mismatch = true;
            long best_cost = 0;
            for (const mecab_node_t* node = mecab_lattice_get_begin_nodes(lattice, 0); node; node = node->bnext) {
                if (node->stat == 2 || node->stat == 3 || node->stat == 4 || node->stat == 1) // BOS/EOS/EON, unknown
                    continue;
                const std::string node_surface(node->surface, node->length);
                if (node_surface != surface)
                    continue;
                std::vector<std::string> cols;
                {
                    const std::string all = node_surface + "," + (node->feature ? node->feature : "");
                    size_t st = 0;
                    for (;;) {
                        const size_t c = all.find(',', st);
                        cols.push_back(all.substr(st, c == std::string::npos ? std::string::npos : c - st));
                        if (c == std::string::npos)
                            break;
                        st = c + 1;
                    }
                }
                if (cols.size() <= 9 || cols[8] != cy.reading)
                    continue;
                const bool mismatch = !(cols[1] == f.pos && cols[2] == f.pos_group1 && cols[3] == f.pos_group2 &&
                                        cols[4] == f.pos_group3);
                const long cost = node->wcost;
                if (!best || std::make_pair(mismatch, cost) < std::make_pair(best_mismatch, best_cost)) {
                    best = node;
                    best_cols = cols;
                    best_mismatch = mismatch;
                    best_cost = cost;
                }
            }
            if (best) {
                corrected_pron = best_cols[9];
                std::string joined;
                for (size_t k = 0; k < best_cols.size(); k++)
                    joined += (k ? "," : "") + best_cols[k];
                std::vector<std::string> phrase{joined};
                for (size_t k = (size_t)i + 1; k < corrected.size(); k++) {
                    const Feature& g = corrected[k];
                    if (g.chain_flag != 1)
                        break;
                    phrase.push_back(g.string + "," + g.pos + "," + g.pos_group1 + "," + g.pos_group2 + "," +
                                     g.pos_group3 + "," + g.ctype + "," + g.cform + "," + g.orig + "," + g.read + "," +
                                     g.pron + "," + std::to_string(g.acc) + "/" + std::to_string(g.mora_size) + "," +
                                     g.chain_rule + "," + std::to_string(g.chain_flag));
                }
                f.acc = njd(phrase).at(0).acc;
            }
        }
        // Sudachi's ホウ stays the orthographic reading; only the pronunciation becomes the long vowel ホー
        if (cy.surface == "方" && cy.reading == "ホウ") {
            f.read = "ホウ";
            f.pron = "ホー";
        } else {
            f.read = cy.reading;
            f.pron = corrected_pron;
        }
        f.mora_size = (int)split_kana_mora(f.pron).size();
    }
    if (!yomi.empty()) // targets left over on the Sudachi side: the boundaries do not match
        return;
    fs = std::move(corrected);
}

std::vector<Feature> Analyzer::run_frontend(const std::string& text, bool use_vanilla, const Options& opt) {
    if (use_vanilla) // I: run_frontend(use_vanilla=True): no normalizers, no restore / numeral rules, no passes
        return run_njd_from_mecab(run_mecab(text), false, false);
    // I: run_frontend: the pre-normalizers, then MeCab/NJD. The kaomoji path is not ported: it cannot start inside
    // Pokka's Japanese-script spans, which assert_no_kaomoji_trigger enforces.
    u32 t = U(text);
    assert_no_kaomoji_trigger(t);
    if (!skipped(&opt, "normalize_kanji_iteration_marks"))
        t = normalize_kanji_iteration_marks(t);
    if (!skipped(&opt, "normalize_unknown_itaiji"))
        t = normalize_unknown_itaiji(&d_->mecab, t);
    if (!skipped(&opt, "normalize_roman_numerals"))
        t = normalize_roman_numerals(t);
    g_opt = &opt;
    std::vector<Feature> f;
    try {
        f = run_njd_from_mecab(run_mecab(S(t)), true, true);
    } catch (...) {
        g_opt = nullptr;
        throw;
    }
    g_opt = nullptr;
    // I: apply_postprocessing with upstream's defaults (Sudachi when loaded; no marine / iu / pron reverts, which are
    // off by default; no protected readings without a user dictionary)
    struct Before {
        std::string read, pron;
    };
    std::map<long, Before> before;
    for (const auto& x : f)
        before[x.uid] = {x.read, x.pron};
    if (!skipped(&opt, "modify_filler_accent"))
        modify_filler_accent(f);
    if (!skipped(&opt, "predict_nani_reading"))
        predict_nani_reading(f);
    if (d_->sudachi && !skipped(&opt, "modify_kanji_yomi"))
        modify_kanji_yomi(&d_->mecab, *d_->sudachi, t, f,
                          [this](const std::vector<std::string>& ph) { return run_njd_from_mecab(ph, false, true); });
    if (!skipped(&opt, "suppress_unnatural_auxiliary_u_long_vowel"))
        suppress_unnatural_auxiliary_u_long_vowel(f);
    if (!skipped(&opt, "modify_context_reading"))
        detail::modify_context_reading(f);
    if (!skipped(&opt, "modify_old_province_yomi"))
        modify_old_province_yomi(f);
    if (!skipped(&opt, "restore_loanword_kana"))
        restore_loanword_kana(f);
    if (!skipped(&opt, "read_unknown_kanji"))
        read_unknown_kanji(f, d_->sudachi.get(), t);
    std::vector<size_t> rewritten;
    for (size_t i = 0; i < f.size(); i++) {
        auto it = before.find(f[i].uid);
        if (it == before.end() || f[i].read != it->second.read)
            f[i].is_reading_rewritten = true;
        if (it == before.end() || f[i].read != it->second.read || f[i].pron != it->second.pron)
            rewritten.push_back(i); // and not is_reading_protected (always false here)
    }
    if (!rewritten.empty()) {
        auto strip_all = [](std::string& s) {
            for (size_t k; (k = s.find("’")) != std::string::npos;)
                s.erase(k, std::strlen("’"));
        };
        for (size_t i : rewritten) {
            strip_all(f[i].pron);
            if (i > 0 && ends_with(f[i - 1].pron, "’"))
                f[i - 1].pron.erase(f[i - 1].pron.size() - std::strlen("’"));
        }
        const std::vector<Feature> revoiced = set_unvoiced_vowel(f);
        for (size_t i : rewritten)
            for (size_t t : {i - 1, i})
                if (t < f.size() && (t != i - 1 || i > 0))
                    f[t].pron = revoiced[t].pron;
    }
    if (!skipped(&opt, "retreat_acc_nuc"))
        retreat_acc_nuc(f);
    if (!skipped(&opt, "modify_acc_after_chaining"))
        modify_acc_after_chaining(f);
    if (!skipped(&opt, "process_odori_features"))
        process_odori_features(f);
    return f;
}

// U: process_odori_features (with jtalk: the re-analysis runs OpenJTalk.run_frontend(kanji), i.e. restore_unknown_
// katakana=False, modify_numeral_reading=True)
void Analyzer::process_odori_features(std::vector<Feature>& f) {
    auto is_dancing = [](const std::string& orig) {
        if (orig.empty())
            return false;
        for (char32_t c : U(orig))
            if (c != U'々')
                return false;
        return true;
    };
    auto is_odoriji = [](const std::string& orig) { // set(orig) <= {...}: "" is True
        for (char32_t c : U(orig))
            if (!in_set(c, U"ゝゞヽヾ"))
                return false;
        return true;
    };
    auto is_kanji_token = [](const Feature& t) {
        if (t.pos == "記号")
            return false;
        for (char32_t c : U(t.orig))
            if (is_cjk_ideograph(c))
                return true;
        return false;
    };
    auto is_single_kanji_token = [](const Feature& t) {
        const u32 o = U(t.orig);
        return t.pos != "記号" && o.size() == 1 && is_cjk_ideograph(o[0]);
    };
    auto reanalyze = [&](const std::string& kanji) { return run_njd_from_mecab(run_mecab(kanji), false, true); };
    auto split_small = [](const std::string& s) { // the odoriji helper's own split: ャュョァィゥェォ (no ヮ)
        const u32 c = U(s);
        std::vector<std::string> out;
        for (size_t k = 0; k < c.size();) {
            if (k + 1 < c.size() && in_set(c[k + 1], U"ャュョァィゥェォ")) {
                out.push_back(S(c.substr(k, 2)));
                k += 2;
            } else {
                out.push_back(S(u32(1, c[k])));
                k++;
            }
        }
        return out;
    };
    auto process_odoriji = [&](Feature& odori, const Feature& prev) {
        static const std::map<std::string, std::string> dakuten = {
            {"カ", "ガ"},     {"キ", "ギ"},     {"ク", "グ"},     {"ケ", "ゲ"},     {"コ", "ゴ"},     {"サ", "ザ"},
            {"シ", "ジ"},     {"ス", "ズ"},     {"セ", "ゼ"},     {"ソ", "ゾ"},     {"タ", "ダ"},     {"チ", "ヂ"},
            {"ツ", "ヅ"},     {"テ", "デ"},     {"ト", "ド"},     {"ハ", "バ"},     {"ヒ", "ビ"},     {"フ", "ブ"},
            {"ヘ", "ベ"},     {"ホ", "ボ"},     {"か", "が"},     {"き", "ぎ"},     {"く", "ぐ"},     {"け", "げ"},
            {"こ", "ご"},     {"さ", "ざ"},     {"し", "じ"},     {"す", "ず"},     {"せ", "ぜ"},     {"そ", "ぞ"},
            {"た", "だ"},     {"ち", "ぢ"},     {"つ", "づ"},     {"て", "で"},     {"と", "ど"},     {"は", "ば"},
            {"ひ", "び"},     {"ふ", "ぶ"},     {"へ", "べ"},     {"ほ", "ぼ"},     {"キャ", "ギャ"}, {"キュ", "ギュ"},
            {"キョ", "ギョ"}, {"シャ", "ジャ"}, {"シュ", "ジュ"}, {"ショ", "ジョ"}, {"チャ", "ヂャ"}, {"チュ", "ヂュ"},
            {"チョ", "ヂョ"}, {"ヒャ", "ビャ"}, {"ヒュ", "ビュ"}, {"ヒョ", "ビョ"}, {"きゃ", "ぎゃ"}, {"きゅ", "ぎゅ"},
            {"きょ", "ぎょ"}, {"しゃ", "じゃ"}, {"しゅ", "じゅ"}, {"しょ", "じょ"}, {"ちゃ", "ぢゃ"}, {"ちゅ", "ぢゅ"},
            {"ちょ", "ぢょ"}, {"ひゃ", "びゃ"}, {"ひゅ", "びゅ"}, {"ひょ", "びょ"}};
        static const std::map<std::string, std::string> reverse = [] {
            std::map<std::string, std::string> r;
            for (const auto& kv : dakuten)
                r[kv.second] = kv.first;
            return r;
        }();
        const auto read_chars = split_small(prev.read);
        std::string pron_src = detail::strip_all(prev.pron, "’");
        if (pron_src.empty())
            pron_src = prev.read;
        const auto pron_chars = split_small(pron_src);
        if (read_chars.empty())
            throw std::domain_error("process_odoriji: empty reading"); // Python ZeroDivisionError
        const double mora_per_char = (double)prev.mora_size / (double)read_chars.size();
        const std::string prev_read = read_chars.back();
        const std::string prev_pron = pron_chars.empty() ? "" : pron_chars.back();
        bool forced_voiced = false;
        for (char32_t c : U(odori.orig)) {
            if (c == U'ゞ' || c == U'ヾ') {
                forced_voiced = true;
                break;
            }
            if (c == U'ゝ' || c == U'ヽ')
                break;
        }
        bool single_grapheme = true;
        for (char32_t c : U(prev_read))
            single_grapheme &= !tables::set_small_kana().count(S(u32(1, c)));
        auto get_or = [](const std::map<std::string, std::string>& m, const std::string& k) {
            auto it = m.find(k);
            return it == m.end() || it->second.empty() ? k : it->second;
        };
        if (forced_voiced) {
            odori.read = get_or(dakuten, prev_read);
            odori.pron = get_or(dakuten, prev_pron);
        } else if (single_grapheme) {
            odori.read = get_or(reverse, prev_read);
            odori.pron = get_or(reverse, prev_pron);
        } else {
            odori.read = prev_read;
            odori.pron = prev_pron;
        }
        odori.mora_size = (int)mora_per_char; // int() truncates
        if (odori.pos == "記号")
            make_plain_noun(odori);
    };
    long i = 0;
    while (i < (long)f.size()) {
        if (f[i].is_reading_protected) {
            i++;
            continue;
        }
        if (is_dancing(f[i].orig)) {
            const long start = i;
            long end = i;
            size_t total = 0;
            while (end < (long)f.size() && is_dancing(f[end].orig) && !f[end].is_reading_protected) {
                total += U(f[end].orig).size();
                end++;
            }
            if (total == 1 && i > 0) {
                const Feature* next = i + 1 < (long)f.size() ? &f[i + 1] : nullptr;
                if (next && next->is_reading_protected)
                    next = nullptr;
                // needs_reanalysis(f[i], f[i-1], next)
                bool flag = false;
                std::string target, next_kanji;
                bool has_next_kanji = false;
                const Feature& prev = f[i - 1];
                if (U(f[i].orig).size() == 1 && is_kanji_token(prev) && U(prev.orig).size() > 1) {
                    const u32 po = U(prev.orig);
                    if (is_cjk_ideograph(po.back())) {
                        flag = true;
                        target = S(u32(1, po.back()));
                        if (next && is_single_kanji_token(*next)) {
                            has_next_kanji = true;
                            next_kanji = next->orig;
                        }
                    }
                }
                if (flag) {
                    if (has_next_kanji) {
                        std::vector<Feature> analyzed = reanalyze(target + next_kanji);
                        if (!analyzed.empty())
                            analyzed[0].chain_flag = 1;
                        const long stop = std::min<long>(i + 2, (long)f.size());
                        f.erase(f.begin() + i, f.begin() + stop);
                        f.insert(f.begin() + i, analyzed.begin(), analyzed.end());
                        i += (long)analyzed.size();
                        continue;
                    }
                    std::vector<Feature> analyzed = reanalyze(target);
                    if (analyzed.empty())
                        throw std::out_of_range("process_odori_features: empty re-analysis"); // Python IndexError
                    f[i] = analyzed[0];
                    f[i].chain_flag = 1;
                    make_plain_noun(f[i]);
                    i++;
                    continue;
                }
            }
            if (i > 0 && ends_with(f[i - 1].orig, "々")) {
                const Feature prev = f[i - 1];
                const int period = detect_odori_unit(prev.read);
                if (period >= 0) {
                    const auto rr = split_kana_mora(prev.read);
                    const auto rp = split_kana_mora(prev.pron);
                    if ((int)rr.size() >= period && !rr.empty()) {
                        std::string unit_read, unit_pron;
                        for (size_t k = rr.size() - period; k < rr.size(); k++)
                            unit_read += rr[k];
                        for (size_t k = rp.size() >= (size_t)period ? rp.size() - period : 0; k < rp.size(); k++)
                            unit_pron += rp[k];
                        const int unit_mora = (prev.mora_size / (int)rr.size()) * period;
                        for (long k = start; k < end; k++) {
                            Feature& cur = f[k];
                            const size_t n = U(cur.orig).size();
                            cur.read = repeat(unit_read, n);
                            cur.pron = repeat(unit_pron, n);
                            cur.mora_size = unit_mora * (int)n;
                            cur.acc = prev.acc;
                            cur.chain_flag = 1;
                            if (cur.pos == "記号")
                                make_plain_noun(cur);
                        }
                        i = end;
                        continue;
                    }
                }
            }
            std::vector<long> normal;
            size_t collected = 0;
            const size_t needed = std::min<size_t>(total, 8);
            for (long j = start - 1; j >= 0; j--) {
                const Feature& t = f[j];
                if (detail::one_of(t.pos, {"記号", "フィラー", "感動詞"}))
                    break;
                if (!is_kanji_token(t))
                    break;
                normal.push_back(j);
                collected += U(t.orig).size();
                if (collected >= needed)
                    break;
            }
            std::reverse(normal.begin(), normal.end());
            if (normal.empty()) {
                i = end;
                continue;
            }
            const bool single = normal.size() == 1 && U(f[normal[0]].orig).size() == 1;
            std::string base_read, base_pron;
            int base_mora = 0;
            for (long j : normal) {
                base_read += f[j].read;
                base_pron += f[j].pron;
                base_mora += f[j].mora_size;
            }
            const int base_acc = f[normal[0]].acc;
            for (long j = start; j < end; j++) {
                const size_t n = U(f[j].orig).size();
                if (single) {
                    f[j].read = repeat(base_read, n);
                    f[j].pron = repeat(base_pron, n);
                    f[j].mora_size = base_mora * (int)n;
                } else {
                    f[j].read = base_read;
                    f[j].pron = base_pron;
                    f[j].mora_size = base_mora;
                }
                f[j].acc = base_acc;
                f[j].chain_flag = 1;
                if (f[j].pos == "記号")
                    make_plain_noun(f[j]);
            }
            i = end;
        } else if (is_odoriji(f[i].orig)) {
            if (i > 0 && f[i - 1].pos != "記号") {
                long pi = i - 1;
                while (pi >= 0) {
                    if (f[pi].pos != "記号" && f[pi].mora_size > 0)
                        break;
                    pi--;
                }
                if (pi >= 0)
                    process_odoriji(f[i], f[pi]);
            }
            i++;
        } else {
            i++;
        }
    }
}

std::vector<Feature> Analyzer::set_unvoiced_vowel(const std::vector<Feature>& features) {
    NJD* njd = &d_->njd;
    struct Refresh {
        NJD* n;
        ~Refresh() { NJD_refresh(n); }
    } guard{njd};
    feature2njd(njd, features);
    njd_set_unvoiced_vowel(njd);
    std::vector<Feature> out = njd2feature(njd);
    for (size_t i = 0; i < out.size() && i < features.size(); i++) {
        out[i].is_reading_protected = features[i].is_reading_protected;
        out[i].is_reading_rewritten = features[i].is_reading_rewritten;
    }
    return out;
}

std::vector<std::string> Analyzer::make_label(const std::vector<Feature>& features) {
    std::vector<Feature> fs;
    for (const auto& f : features)
        if (!f.pron.empty())
            fs.push_back(f);
    if (fs.empty())
        return {};
    NJD* njd = &d_->njd;
    JPCommon* jp = &d_->jpcommon;
    struct Refresh {
        NJD* n;
        JPCommon* j;
        ~Refresh() {
            JPCommon_refresh(j);
            NJD_refresh(n);
        }
    } guard{njd, jp};
    feature2njd(njd, fs);
    njd2jpcommon(jp, njd);
    JPCommon_make_label(jp);
    const int n = JPCommon_get_label_size(jp);
    char** lf = JPCommon_get_label_feature(jp);
    std::vector<std::string> labels;
    for (int i = 0; i < n; i++)
        labels.emplace_back(lf[i] ? lf[i] : "");
    return labels;
}

std::vector<std::string> Analyzer::tokens(const std::string& span, bool use_vanilla, const Options& opt) {
    const std::vector<Feature> f = run_frontend(span, use_vanilla, opt);
    std::vector<std::string> t;
    try {
        t = fullcontext_tokens(make_label(f));
    } catch (const std::out_of_range&) {
        t.clear();
    }
    if (!t.empty())
        return t;
    std::string prons; // P: OpenJTalk.g2p(kana=True) on the same features
    for (const auto& n : f) {
        std::string p = n.pos == "記号" ? n.string : n.pron;
        for (size_t k; (k = p.find("’")) != std::string::npos;)
            p.erase(k, std::strlen("’"));
        prons += p;
    }
    return kana_tokens(prons);
}

} // namespace pokka_ja
