// pokka_ja_context.cpp -- line-by-line port of pyopenjtalk-plus 0.4.1.post11 pyopenjtalk/_context_reading.py
// (modify_context_reading: readings decided by the neighbouring morphemes). Each function keeps the Python name.

#include "pokka_ja_internal.h"
#include "pokka_ja_tables.h"

#include <algorithm>
#include <set>
#include <string>
#include <vector>

namespace pokka_ja {
namespace detail {

namespace {

using FS = std::vector<Feature>;

const Feature* feature_at(const FS& f, long position) { // _feature_at
    return position >= 0 && position < (long)f.size() ? &f[position] : nullptr;
}

void set_reading(FS& f, long index, const std::string& reading, const std::string* pronunciation = nullptr) {
    Feature& feature = f[index];
    if (feature.is_reading_protected)
        return;
    const std::string new_pron = pronunciation ? *pronunciation : reading;
    if (feature.read == reading && strip_all(feature.pron, "’") == new_pron)
        return;
    const int old_mora = feature.mora_size;
    const std::string old_pron = strip_all(feature.pron, "’");
    feature.read = reading;
    feature.pron = new_pron;
    feature.mora_size = (int)split_kana_mora(feature.pron).size();
    if (feature.mora_size != old_mora) {
        long head = index;
        while (head > 0 && f[head].chain_flag == 1)
            head--;
        int preceding = 0;
        for (long k = head; k < index; k++)
            preceding += f[k].mora_size;
        const int accent = f[head].acc;
        if (accent > preceding + old_mora) {
            f[head].acc += feature.mora_size - old_mora;
        } else if (accent > preceding) {
            if (feature.string == "湖" && old_pron == "ミズウミ" && new_pron == "コ" &&
                preceding + feature.mora_size <= 3 && accent > preceding + feature.mora_size)
                f[head].acc = preceding;
            else
                f[head].acc = preceding + std::min(accent - preceding, feature.mora_size);
        }
    }
}
void set_reading(FS& f, long index, const std::string& reading, const std::string& pronunciation) {
    set_reading(f, index, reading, &pronunciation);
}

// str.partition
void partition(const std::string& s, const std::string& sep, std::string& a, bool& found, std::string& b) {
    const size_t k = s.find(sep);
    found = k != std::string::npos;
    a = found ? s.substr(0, k) : s;
    b = found ? s.substr(k + sep.size()) : "";
}

void set_accent(FS& f, long index, int accent) {
    Feature& feature = f[index];
    feature.acc = accent;
    int phrase_mora = feature.mora_size;
    for (long cursor = index + 1; cursor < (long)f.size(); cursor++) {
        const Feature& node = f[cursor];
        if (node.chain_flag != 1 || !one_of(node.pos, {"助詞", "助動詞"}))
            break;
        size_t from = 0;
        while (true) { // for rule in node["chain_rule"].split("/") ... break after the first applicable
            const size_t to = node.chain_rule.find('/', from);
            const std::string rule =
                node.chain_rule.substr(from, to == std::string::npos ? std::string::npos : to - from);
            std::string pos, suffix, name, offset;
            bool sep, sep2;
            partition(rule, "%", pos, sep, suffix);
            if (sep && !contains(f[cursor - 1].pos, pos)) {
                if (to == std::string::npos)
                    break;
                from = to + 1;
                continue;
            }
            partition(sep ? suffix : rule, "@", name, sep2, offset);
            if ((name == "F2" && feature.acc == 0) || (name == "F3" && feature.acc != 0) || name == "F4")
                feature.acc = phrase_mora + (offset.empty() ? 0 : std::stoi(offset));
            else if (name == "F5" || name == "C4")
                feature.acc = 0;
            break;
        }
        phrase_mora += node.mora_size;
    }
}

std::set<std::string> sentence_words(const FS& f, long index) { // _sentence_words
    long start = index;
    while (start > 0 && !one_of(f[start - 1].string, {"。", "！", "？"}))
        start--;
    long end = index + 1;
    while (end < (long)f.size() && !one_of(f[end].string, {"。", "！", "？"}))
        end++;
    std::set<std::string> out;
    for (long k = start; k < end; k++)
        out.insert(f[k].orig);
    return out;
}

bool is_hair_tying_motoyui(const FS& f, long position) {
    std::string paragraph;
    for (const auto& n : f)
        paragraph += n.string;
    if (contains(paragraph, "もっとい") || contains(paragraph, "モットイ"))
        return false;
    auto boundary = [](const std::string& s) { return one_of(s, {"。", "？", "！", "?", "!", "\n", "\r", "\r\n"}); };
    long start = position;
    while (start > 0 && !boundary(f[start - 1].string))
        start--;
    long end = position + 1;
    while (end < (long)f.size() && !boundary(f[end].string))
        end++;
    for (long k = start; k < end; k++)
        if (one_of(f[k].orig,
                   {"髷", "髻", "髪", "黒髪", "頭髪", "長髪", "結髪", "髪結い", "髪結", "結う", "侍", "力士"}))
            return true;
    return false;
}

void read_hair_tying_motoyui(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    if (feature.string == "元結" && feature.pos == "名詞" && feature.pos_group1 == "一般" &&
        (!previous || !one_of(previous->pos, {"名詞", "接頭詞"})) && !feature.is_reading_protected &&
        is_hair_tying_motoyui(f, index)) {
        set_reading(f, index, "モトユイ");
        set_accent(f, index, 3);
    }
}

void read_verdict_kokubyaku(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "黒白" && following && one_of(following->string, {"を", "が"}) &&
        index + 2 < (long)f.size() &&
        ((following->string == "を" && one_of(f[index + 2].orig, {"つける", "付ける", "争う", "決める"})) ||
         f[index + 2].string == "明らか") &&
        !feature.is_reading_protected) {
        set_reading(f, index, "コクビャク");
        set_accent(f, index, 0);
    }
}

void read_awakening_kaigen(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "開眼" && (!following || !one_of(following->string, {"（", "("})) &&
        ((previous && previous->string == "に" && pp &&
          one_of(pp->string,
                 {"真髄", "技芸", "悟り", "境地", "禅", "音楽", "芸術", "剣術", "書道", "茶道", "ワイン", "ゴルフ"})) ||
         (previous && previous->string == "て" && index >= 4 && f[index - 2].orig == "得る" &&
          f[index - 3].string == "を" && f[index - 4].string == "悟り")) &&
        !feature.is_reading_protected) {
        set_reading(f, index, "カイゲン");
        set_accent(f, index, 0);
    }
}

void read_sonohoka(FS& f, long index) {
    const Feature* following = feature_at(f, index + 1);
    if (f[index].string == "その他" && following && following->string == "に" &&
        (index + 2 == (long)f.size() ||
         !one_of(f[index + 2].orig, {"分類", "区分", "分類する", "区分する", "含める", "入れる"})))
        set_reading(f, index, "ソノホカ");
}

void read_comparative_yoi(FS& f, long index) {
    const std::string& surface = f[index].string;
    const Feature* previous = feature_at(f, index - 1);
    if (surface == "より良い")
        set_reading(f, index, "ヨリヨイ");
    else if (surface == "良い" && previous && previous->string == "より" && previous->pos == "副詞")
        set_reading(f, index, "ヨイ");
}

void read_figurative_asu(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "明日" && following && following->string == "の" && index + 2 < (long)f.size() &&
        one_of(f[index + 2].string, {"日本", "社会", "未来", "国", "世界"}) &&
        (index + 3 == (long)f.size() || one_of(f[index + 3].pos, {"助詞", "助動詞", "記号"})) &&
        !feature.is_reading_protected) {
        set_reading(f, index, "アス");
        set_accent(f, index, 2);
    }
}

void read_petal_kaben(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "花弁" && following && one_of(following->pos, {"助詞", "助動詞"}) &&
        !feature.is_reading_protected) {
        const bool has_particle_accent = feature.acc > feature.mora_size;
        set_reading(f, index, "カベン");
        if (!has_particle_accent)
            set_accent(f, index, 0);
    }
}

void read_dull_niburu(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    if (feature.orig == "鈍る" && previous && one_of(previous->string, {"が", "は", "も"}) && pp &&
        pp->string == "切れ味" && starts_with(feature.read, "ナマ"))
        set_reading(f, index, "ニブ" + usub(feature.read, 2));
}

void read_water_surface_omote(FS& f, long index) {
    const Feature& feature = f[index];
    const std::string surface = feature.string;
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    const Feature* following = feature_at(f, index + 1);
    if (((surface == "水の面" && (!previous || !one_of(previous->pos, {"名詞", "接頭詞"}))) ||
         (surface == "面" && previous && previous->string == "の" && pp && pp->string == "水" &&
          feature.pos_group1 == "一般")) &&
        following && one_of(following->string, {"に", "を", "が", "は"}) && !feature.is_reading_protected) {
        for (long k = index + 2; k < (long)f.size(); k++) {
            const Feature& node = f[k];
            if (node.pos == "記号")
                break;
            if (node.pos == "動詞" && node.pos_group1 == "自立") {
                if (one_of(node.orig, {"映る", "浮かぶ", "揺れる", "覆う", "蔽う", "見つめる", "眺める"})) {
                    set_reading(f, index, surface == "水の面" ? "ミズノオモテ" : "オモテ");
                    set_accent(f, index, surface == "水の面" ? 6 : 3);
                }
                break;
            }
        }
    }
}

void read_ametsuchi(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "天地" && following && following->string == "の" && index + 2 < (long)f.size() &&
        f[index + 2].string == "道" && f[index + 2].pos_group1 == "一般" &&
        (index + 3 == (long)f.size() || one_of(f[index + 3].pos, {"助詞", "助動詞", "記号"})) &&
        !feature.is_reading_protected) {
        set_reading(f, index, "アメツチ");
        set_accent(f, index, 1);
    }
}

bool is_municipal_enumeration(const FS& f, long position) {
    std::set<std::string> names = {f[position].string};
    for (long step : {-1L, 1L}) {
        long cursor = position + step;
        while (0 <= cursor + step && cursor + step < (long)f.size()) {
            const Feature& separator = f[cursor];
            const Feature& node = f[cursor + step];
            if (!one_of(separator.string, {"、", "・"}) || !one_of(node.string, {"市", "町", "村"}) ||
                node.pos != "名詞" || node.pos_group1 != "一般")
                break;
            names.insert(node.string);
            cursor += 2 * step;
        }
    }
    return names.count("市") && names.size() > 1;
}

void read_municipal_enumeration(FS& f, long index) {
    const Feature& feature = f[index];
    const std::string surface = feature.string;
    if (one_of(surface, {"町", "村"}) && feature.pos_group1 == "一般" && is_municipal_enumeration(f, index) &&
        !feature.is_reading_protected) {
        set_reading(f, index, surface == "町" ? "チョウ" : "ソン", std::string(surface == "町" ? "チョー" : "ソン"));
        set_accent(f, index, 1);
    }
}

void read_origin_moto(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "本" && feature.pos == "名詞" && !feature.is_reading_protected && following &&
        following->string == "を" && index + 2 < (long)f.size() && f[index + 2].orig == "正す") {
        set_reading(f, index, "モト");
        if (f[index].chain_flag != 1)
            set_accent(f, index, 2);
    }
}

void read_water_master_nushi(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    if (feature.string == "主として" && feature.pos == "副詞" && !feature.is_reading_protected && previous &&
        previous->string == "の" && previous->pos_group1 == "連体化" && pp && pp->pos == "名詞" &&
        (one_of(pp->string, {"湖", "沼", "池"}) || ends_with(pp->string, "湖"))) {
        set_reading(f, index, "ヌシトシテ");
        if (f[index].chain_flag != 1)
            set_accent(f, index, 1);
    }
}

void read_musashi_name(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    if (!(f[index].string == "六" && index + 2 < (long)f.size() && f[index + 1].string == "三" &&
          f[index + 2].string == "四"))
        return;
    for (long k = index; k < index + 3; k++)
        if (f[k].pos_group1 != "数" || f[k].is_reading_protected)
            return;
    const long n = (long)f.size();
    if ((previous && previous->pos_group1 == "数") || !(index + 3 == n || f[index + 3].pos_group1 != "数"))
        return;
    const bool ctx =
        (previous && one_of(previous->string, {"は", "が"}) && pp && one_of(pp->string, {"名前", "氏名", "名"})) ||
        (index + 3 < n && one_of(f[index + 3].string, {"くん", "君", "さん"}) && f[index + 3].pos_group1 == "接尾") ||
        (index + 5 < n && f[index + 3].string == "と" && f[index + 4].orig == "いう" &&
         one_of(f[index + 5].string, {"名前", "氏名", "名"}));
    if (!ctx)
        return;
    const char* readings[] = {"ム", "サ", "シ"};
    for (int offset = 0; offset < 3; offset++) {
        Feature& node = f[index + offset];
        node.read = node.pron = readings[offset];
        node.mora_size = 1;
        node.acc = offset == 0 ? 1 : 0;
        if (offset > 0)
            node.chain_flag = 1;
    }
}

void read_old_loom_hata(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    if (feature.string == "機" && feature.pos == "名詞" && feature.pos_group1 != "接尾" && previous &&
        previous->orig == "古い" && !feature.is_reading_protected) {
        set_reading(f, index, "ハタ");
        if (f[index].chain_flag != 1)
            set_accent(f, index, 2);
    }
}

void read_central_kaname(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "要" && feature.pos == "名詞" && previous && previous->string == "の" &&
        previous->pos == "助詞" && pp && pp->pos == "名詞" && following && following->string == "と" &&
        !feature.is_reading_protected) {
        set_reading(f, index, "カナメ");
        if (f[index].chain_flag != 1)
            set_accent(f, index, 0);
    }
}

void read_melodic_fushi(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    if (feature.string == "節" && feature.pos == "名詞" && previous && previous->string == "の" && pp &&
        one_of(pp->string, {"歌", "唄"}) && !feature.is_reading_protected) {
        set_reading(f, index, "フシ");
        if (f[index].chain_flag != 1)
            set_accent(f, index, 2);
    }
}

void read_enduring_taeru(FS& f, long index) {
    const Feature& feature = f[index];
    if (!(feature.orig == "堪える" && feature.pos == "動詞" &&
          (starts_with(feature.read, "コタエ") || starts_with(feature.read, "コラエ")) &&
          !feature.is_reading_protected))
        return;
    long cursor = index - 1;
    while (cursor >= 0 && (f[cursor].pos == "副詞" || (f[cursor].string == "も" && f[cursor].pos == "助詞")))
        cursor--;
    if (cursor > 0 && f[cursor].string == "に" && f[cursor].pos == "助詞" &&
        one_of(f[cursor - 1].orig, {"痛み", "苦しみ", "苦痛", "苦難"})) {
        const int original_accent = f[index].acc;
        set_reading(f, index, "タエ" + usub(f[index].read, 3));
        if (f[index].chain_flag != 1 && original_accent > 0)
            f[index].acc = original_accent - 1;
    }
}

bool intersects(const std::set<std::string>& a, std::initializer_list<const char*> b) {
    for (const char* x : b)
        if (a.count(x))
            return true;
    return false;
}

void read_shrine_yashiro(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "社" && feature.pos == "名詞" && previous && previous->pos == "連体詞" &&
        one_of(previous->string, {"この", "その", "あの"}) && following && following->pos == "助詞" &&
        !feature.is_reading_protected) {
        const auto w = sentence_words(f, index);
        if (intersects(w, {"神社", "社殿", "鳥居", "祭祀", "祀る", "神", "屋根神"}) &&
            !intersects(w, {"会社", "企業", "創業", "社員", "新聞", "出版", "記者", "営業", "売上"}))
            set_reading(f, index, "ヤシロ");
    }
}

void read_impurity_kegare(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "汚れ" && feature.pos == "名詞" && following && following->string == "を" &&
        following->pos == "助詞" && index + 2 < (long)f.size() && f[index + 2].orig == "祓う" &&
        !feature.is_reading_protected) {
        set_reading(f, index, "ケガレ");
        if (f[index].chain_flag != 1)
            set_accent(f, index, 0);
    }
}

void read_giving_up_ne(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "音" && feature.pos == "名詞" && following && following->string == "を" &&
        index + 2 < (long)f.size() && f[index + 2].orig == "上げる" && !feature.is_reading_protected) {
        const auto w = sentence_words(f, index);
        if (intersects(w, {"訓練", "厳しい", "苦しい", "苦痛", "疲れる", "疲れ", "限界", "寒さ", "暑さ", "辛い"}) &&
            !intersects(w, {"音量", "ボリューム", "スピーカー", "録画", "音楽", "雑音", "聞こえる", "鳴る", "イヤホン",
                            "オーディオ", "テレビ", "ラジオ", "再生", "大音量", "サウンド", "BGM"})) {
            set_reading(f, index, "ネ");
            if (f[index].chain_flag != 1)
                set_accent(f, index, 0);
        }
    }
}

void read_cloth_beniiro(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "紅色" && following && following->string == "の" && index + 2 < (long)f.size() &&
        one_of(f[index + 2].string, {"敷物", "着物", "布", "衣", "袴", "旗", "衣装", "ドレス"}) &&
        !feature.is_reading_protected) {
        set_reading(f, index, "ベニイロ");
        if (f[index].chain_flag != 1)
            set_accent(f, index, 0);
        else if (index > 0 && f[index - 1].string == "薄" && f[index - 1].pos == "接頭詞" &&
                 f[index - 1].chain_flag != 1)
            f[index - 1].acc = 0;
    }
}

bool is_disability_enumeration(const FS& f, long index) {
    const auto& terms = tables::set_ctx_disability_enumeration_terms();
    for (long direction : {-1L, 1L}) {
        const long separator = index + direction;
        if (!(0 <= separator && separator < (long)f.size()) || f[separator].pos != "記号" ||
            !one_of(f[separator].string, {"・", "、"}))
            continue;
        long cursor = separator + direction;
        std::string term;
        while (0 <= cursor && cursor < (long)f.size() && f[cursor].pos == "名詞") {
            const std::string& surface = f[cursor].string;
            term = direction < 0 ? surface + term : term + surface;
            if (terms.count(term))
                return true;
            bool any = false;
            for (const auto& c : terms)
                any |= direction < 0 ? ends_with(c, term) : starts_with(c, term);
            if (!any)
                break;
            cursor += direction;
        }
    }
    return false;
}

void read_disability_enumeration(FS& f, long index) {
    const Feature& feature = f[index];
    const std::string surface = feature.string;
    if (one_of(surface, {"盲", "聾"}) && feature.pos == "名詞" && !feature.is_reading_protected &&
        is_disability_enumeration(f, index)) {
        set_reading(f, index, surface == "盲" ? "モウ" : "ロウ", std::string(surface == "盲" ? "モー" : "ロー"));
        set_accent(f, index, 1);
    }
}

void read_ichiban_suki(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    if (feature.string == "好き" && feature.pos_group1 == "接尾" && feature.pos_group2 == "形容動詞語幹" && previous &&
        previous->string == "一番")
        set_reading(f, index, "スキ");
}

bool is_negative_nannimo_context(const FS& f, long start) {
    bool predicate_found = false, sahen_found = false;
    for (long index = start; index < (long)f.size(); index++) {
        const Feature& feature = f[index];
        if (feature.pos == "記号")
            return false;
        if (!predicate_found) {
            if (index == start && feature.string == "しない" && feature.pos == "名詞")
                return true;
            if (feature.pos_group1 == "接続助詞")
                return false;
            if (!one_of(feature.pos, {"動詞", "形容詞", "助動詞"})) {
                sahen_found |= feature.pos_group1 == "サ変接続";
                continue;
            }
            if (!tables::set_ctx_nannimo_predicates().count(feature.orig) || (feature.orig == "する" && sahen_found))
                return false;
            predicate_found = true;
        } else if (one_of(feature.string, {"こと", "事"}) && feature.pos_group1 == "非自立" &&
                   index + 2 < (long)f.size() && f[index + 1].string == "が" &&
                   one_of(f[index + 2].string, {"でき", "出来"})) {
            return is_negative_nannimo_context(f, index + 2);
        } else if (!(feature.pos == "助動詞" || (feature.pos == "動詞" && feature.pos_group1 == "非自立") ||
                     (feature.pos == "助詞" && one_of(feature.string, {"て", "で", "は", "も"})))) {
            return false;
        }
        if (one_of(feature.pos, {"助動詞", "形容詞"}) && tables::set_ctx_negative_originals().count(feature.orig))
            return true;
    }
    return false;
}

bool read_nannimo(FS& f, long index) {
    const Feature& feature = f[index];
    if (feature.string == "何" && feature.pos == "名詞" && index + 2 < (long)f.size() && f[index + 1].string == "に" &&
        f[index + 1].pos_group1 == "格助詞" && f[index + 2].string == "も" && f[index + 2].pos_group1 == "係助詞" &&
        is_negative_nannimo_context(f, index + 3)) {
        set_reading(f, index, "ナン");
        return true;
    }
    return false;
}

bool read_body_karada(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* following = feature_at(f, index + 1);
    const Feature* predicate = feature_at(f, index + 2);
    const auto& m = tables::mapset_ctx_body_karada_successors();
    if (!(feature.string == "身体" && !feature.is_reading_protected && following && m.count(following->string) &&
          predicate && m.at(following->string).count(predicate->orig)))
        return false;
    set_reading(f, index, "カラダ");
    set_accent(f, index, 0);
    return true;
}

bool sentence_break(const std::string& s) {
    return one_of(s, {"。", "！", "？", "!", "?", "「", "」"});
}

bool read_face_omote(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    const Feature* following = feature_at(f, index + 1);
    if (!(feature.string == "面" && feature.pos == "名詞" &&
          ((feature.pos_group1 == "一般" && feature.chain_flag != 1) ||
           (feature.pos_group1 == "接尾" && previous && previous->string == "あまり" && pp &&
            pp->pos_group1 == "連体化")) &&
          !feature.is_reading_protected && (!previous || previous->pos_group1 != "連体化") && following &&
          following->string == "を" && following->pos_group1 == "格助詞" && index + 2 < (long)f.size() &&
          f[index + 2].pos == "動詞" && one_of(f[index + 2].orig, {"伏せる", "上げる"})))
        return false;
    const Feature& predicate = f[index + 2];
    bool movement = predicate.orig == "上げる" && predicate.cform == "命令ｙｏ";
    for (long k = index - 1; k >= 0; k--) {
        if (sentence_break(f[k].string))
            break;
        if (one_of(f[k].orig, {"恥ずかしい", "恥じる", "恥じらう", "照れる", "号令"})) {
            movement = true;
            break;
        }
    }
    if (movement) {
        if (f[index].pos_group1 == "接尾")
            f[index].chain_flag = 0;
        set_reading(f, index, "オモテ");
        set_accent(f, index, 3);
    }
    return true;
}

bool read_capsized_kutsugae(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    if (!(feature.string == "覆っ" && feature.pos == "動詞" && feature.orig == "覆う" && previous &&
          previous->string == "が" && previous->pos_group1 == "格助詞" && pp &&
          one_of(pp->string, {"船", "舟", "ボート"}) && pp->pos == "名詞" && !feature.is_reading_protected))
        return false;
    bool covering = false;
    for (long k = index - 3; k >= 0; k--) {
        const Feature& p = f[k];
        if (one_of(p.pos, {"動詞", "形容詞"}) || sentence_break(p.string))
            break;
        if (p.string == "を" && p.pos_group1 == "格助詞") {
            covering = true;
            break;
        }
    }
    long ending = index + 1;
    while (ending < (long)f.size()) {
        const Feature& node = f[ending];
        if (!(node.pos == "助動詞" || (node.pos == "動詞" && node.pos_group1 == "非自立") ||
              (node.string == "て" && node.pos_group1 == "接続助詞" && ending + 1 < (long)f.size() &&
               f[ending + 1].pos == "動詞" && f[ending + 1].pos_group1 == "非自立")))
            break;
        ending++;
    }
    if (ending < (long)f.size() && f[ending].pos == "名詞" && f[ending].pos_group1 != "非自立")
        covering = true;
    if (!covering) {
        set_reading(f, index, "クツガエッ");
        f[index].orig = "覆る";
        f[index].ctype = "五段・ラ行";
        f[index].acc = 3;
    }
    return true;
}

bool read_edge_kiwa(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    if (!(feature.string == "際" && feature.pos == "名詞" && previous && previous->string == "の" &&
          previous->pos_group1 == "連体化" && pp && one_of(pp->string, {"崖", "淵", "水"}) && pp->pos == "名詞" &&
          !feature.is_reading_protected))
        return false;
    if (feature.chain_flag == 1) {
        long head = index - 1;
        while (head > 0 && f[head].chain_flag == 1)
            head--;
        int preceding = 0;
        for (long k = head; k < index; k++)
            preceding += f[k].mora_size;
        if (f[head].acc > preceding)
            f[head].acc = 0;
    }
    set_reading(f, index, "キワ");
    f[index].pos_group1 = "一般";
    f[index].pos_group2 = "*";
    f[index].chain_rule = "C3";
    f[index].chain_flag = 0;
    set_accent(f, index, 2);
    return true;
}

bool read_chanted_shomyo(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* following = feature_at(f, index + 1);
    if (!(feature.string == "声明" && feature.pos == "名詞" && following && one_of(following->string, {"を", "が"}) &&
          following->pos_group1 == "格助詞" && index + 2 < (long)f.size() && f[index + 2].pos == "動詞" &&
          f[index + 2].orig == "唱える" &&
          (following->string == "を" ||
           (index + 3 < (long)f.size() && f[index + 3].orig == "られる" && f[index + 3].pos_group1 == "接尾")) &&
          !feature.is_reading_protected))
        return false;
    set_reading(f, index, "ショウミョウ", std::string("ショーミョー"));
    set_accent(f, index, 1);
    return true;
}

bool read_hemp_cloth_asanuno(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    const Feature* following = feature_at(f, index + 1);
    if (!(feature.string == "麻布" && feature.pos == "名詞" && !feature.is_reading_protected))
        return false;
    const bool modifier = previous && previous->string == "の" && previous->pos_group1 == "連体化" && pp &&
                          one_of(pp->string, {"生成り", "織り"});
    long pi = index + 1;
    if (following && following->string == "など")
        pi++;
    bool processing = false;
    const long n = (long)f.size();
    if (pi + 1 < n && f[pi].pos == "助詞" && one_of(f[pi].string, {"を", "は"})) {
        const Feature& predicate = f[pi + 1];
        processing = (predicate.pos == "動詞" && one_of(predicate.orig, {"染める", "織る"})) ||
                     (predicate.string == "染色" && predicate.pos_group1 == "サ変接続" && pi + 2 < n &&
                      f[pi + 2].orig == "する" && f[pi + 2].pos == "動詞") ||
                     (predicate.string == "漆" && predicate.pos == "名詞" && pi + 2 < n && f[pi + 2].string == "で" &&
                      f[pi + 2].pos_group1 == "格助詞");
    }
    if (modifier || processing) {
        const int old_mora = f[index].mora_size;
        set_reading(f, index, "アサヌノ");
        if (f[index].acc <= old_mora)
            set_accent(f, index, 0);
    }
    return true;
}

bool read_age_before_twenty(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* following = feature_at(f, index + 1);
    const long n = (long)f.size();
    if (!(feature.string == "二" && feature.pos_group1 == "数" && following && following->string == "十" &&
          following->pos_group1 == "数" && following->chain_flag == 1 && index + 2 < n && f[index + 2].string == "前" &&
          f[index + 2].pos_group1 == "接尾" && f[index + 2].read == "マエ" && f[index + 2].chain_flag == 1 &&
          (!previous || previous->pos_group1 != "数") && !feature.is_reading_protected &&
          !following->is_reading_protected &&
          (index + 3 == n || !(starts_with(f[index + 3].string, "半") || starts_with(f[index + 3].string, "後")))))
        return false;
    f[index].read = f[index].pron = "ハタ";
    f[index].mora_size = 2;
    f[index + 1].read = f[index + 1].pron = "チ";
    f[index + 1].mora_size = 1;
    return true;
}

bool is_age_past_twenty_context(const FS& f, long start) {
    if (start >= 2 && one_of(f[start - 1].string, {":", "："}) && f[start - 2].pos_group1 == "数")
        return false;
    for (long k = start - 1; k >= 0; k--) {
        const Feature& node = f[k];
        if (node.pos == "記号")
            break;
        if (node.pos != "名詞")
            continue;
        if (one_of(node.string, {"年齢", "齢", "歳", "才"}))
            return true;
        if (one_of(node.string, {"回数", "得点", "点数", "スコア", "数", "人数", "個数", "数量", "件数", "時刻", "時間",
                                 "分", "秒", "カウント", "打数", "失点", "年数", "番号", "ページ"}))
            return false;
    }
    return true;
}

bool read_age_past_twenty(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* following = feature_at(f, index + 1);
    if (!(feature.string == "二" && feature.pos_group1 == "数" && following && following->string == "十" &&
          following->pos_group1 == "数" && following->chain_flag == 1 && index + 3 < (long)f.size() &&
          f[index + 2].string == "を" && f[index + 3].orig == "過ぎる" && (!previous || previous->pos_group1 != "数") &&
          !feature.is_reading_protected && !following->is_reading_protected && is_age_past_twenty_context(f, index)))
        return false;
    f[index].read = f[index].pron = "ハタ";
    f[index].mora_size = 2;
    f[index].acc = 1;
    f[index + 1].read = f[index + 1].pron = "チ";
    f[index + 1].mora_size = 1;
    return true;
}

bool read_counted_too(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "十" && feature.pos_group1 == "数" && previous &&
        (previous->string == "九つ" || (previous->string == "、" && pp && pp->string == "九つ")) &&
        (!following || (following->pos_group1 != "数" && following->pos_group2 != "助数詞"))) {
        set_reading(f, index, "トオ", std::string("トー"));
        return true;
    }
    return false;
}

bool all_year_numeral_chars(const std::string& s) {
    for (char32_t c : U(s))
        if (!tables::set_ctx_year_numeral_characters().count(S(u32(1, c))))
            return false;
    return true;
}

bool is_year_numeral_feature(const Feature& feature) {
    return feature.pos_group1 == "数" || (!feature.string.empty() && all_year_numeral_chars(feature.string));
}

bool read_ninety_nine_before_parenthetical_year(FS& f, long index) {
    const Feature& feature = f[index];
    if (feature.string != "九十九" || feature.is_reading_protected)
        return false;
    const Feature* opening = feature_at(f, index + 1);
    const Feature* annotation = feature_at(f, index + 2);
    if (!opening || !one_of(opening->string, {"（", "("}) || !annotation || !starts_with(annotation->string, "同"))
        return false;
    const std::string number = usub(annotation->string, 1);
    if (!all_year_numeral_chars(number))
        return false;
    bool has_number = !number.empty();
    long cursor = index + 3;
    while (cursor < (long)f.size()) {
        if (!is_year_numeral_feature(f[cursor]))
            break;
        has_number = true;
        cursor++;
    }
    const Feature* closing = feature_at(f, cursor);
    const Feature* year = feature_at(f, cursor + 1);
    if (!has_number || !closing || !one_of(closing->string, {"）", ")"}) || !year ||
        !tables::set_ctx_calendar_year_surfaces().count(year->string) || year->pos != "名詞")
        return false;
    set_reading(f, index, "キュウジュウキュウ", std::string("キュージューキュー"));
    f[index].chain_flag = 0;
    set_accent(f, index, 5);
    return true;
}

bool split_same_year_one(FS& f, long index) {
    const Feature& feature = f[index];
    if (feature.string != "同一" || feature.read != "ドウイツ" || feature.is_reading_protected)
        return false;
    const Feature* preceding_year = feature_at(f, index - 2);
    const Feature* opening = feature_at(f, index - 1);
    const Feature* closing = feature_at(f, index + 1);
    const Feature* year = feature_at(f, index + 2);
    if (!preceding_year || !is_year_numeral_feature(*preceding_year) || !opening ||
        !one_of(opening->string, {"（", "("}) || !closing || !one_of(closing->string, {"）", ")"}) || !year ||
        !tables::set_ctx_calendar_year_surfaces().count(year->string) || year->pos != "名詞")
        return false;
    Feature prefix = feature; // feature.copy(): a new object
    prefix.uid = next_uid();
    prefix.string = prefix.orig = "同";
    prefix.pos = "接頭詞";
    prefix.pos_group1 = "名詞接続";
    prefix.pos_group2 = prefix.pos_group3 = "*";
    prefix.read = "ドウ";
    prefix.pron = "ドー";
    prefix.mora_size = 2;
    prefix.chain_rule = "P2";
    prefix.chain_flag = 0;
    Feature numeral = feature;
    numeral.uid = next_uid();
    numeral.string = numeral.orig = "一";
    numeral.pos_group1 = "数";
    numeral.pos_group2 = numeral.pos_group3 = "*";
    numeral.read = numeral.pron = "イチ";
    numeral.mora_size = 2;
    numeral.chain_rule = "C3";
    numeral.chain_flag = 0;
    f[index] = prefix;
    f.insert(f.begin() + index + 1, numeral);
    set_accent(f, index, 1);
    set_accent(f, index + 1, 2);
    return true;
}

bool read_all_day_juu(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* before_day = feature_at(f, index - 2);
    if (feature.string == "中" && feature.read == "チュウ" && previous && previous->string == "一日" &&
        previous->read == "イチニチ" && (!before_day || before_day->pos_group1 != "数")) {
        set_reading(f, index, "ジュウ", std::string("ジュー"));
        return true;
    }
    return false;
}

bool read_kin(FS& f, long index) {
    if (f[index].string != "金")
        return false;
    const Feature* previous = feature_at(f, index - 1);
    const Feature* following = feature_at(f, index + 1);
    const Feature* range_start = feature_at(f, index - 2);
    if (previous && one_of(previous->string, {"〜", "～", "ー", "－", "−"}) && range_start &&
        one_of(range_start->string, {"月", "火", "水", "木", "土", "日"})) {
        set_reading(f, index, "キン");
        return true;
    }
    if (following && following->string == "型" && (!previous || previous->string != "返戻")) {
        set_reading(f, index, "カナ");
        return true;
    }
    if (following && following->pos == "名詞" &&
        (following->pos_group1 == "数" || one_of(following->string, {"壱", "参", "伍"}))) {
        set_reading(f, index, "キン");
        return true;
    }
    return false;
}

bool read_mae_after_sahen_noun(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    const Feature* following = feature_at(f, index + 1);
    if (f[index].string == "前" && previous && previous->pos == "名詞" && previous->pos_group1 == "サ変接続" &&
        following && following->pos == "助詞") {
        set_reading(f, index, "マエ");
        return true;
    }
    return false;
}

bool read_by_adjacent_word(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* following = feature_at(f, index + 1);
    const auto& m = tables::ctx_adjacent_word_readings();
    auto it = m.find(feature.string);
    if (it == m.end())
        return false;
    for (const auto& r : it->second) {
        if ((!r.pos_group1 || feature.pos_group1 == r.pos_group1) &&
            (!r.has_previous || (previous && r.previous.count(previous->string))) &&
            (!r.has_following || (following && r.following.count(following->string)))) {
            if (r.pron)
                set_reading(f, index, r.reading, std::string(r.pron));
            else
                set_reading(f, index, r.reading);
            return true;
        }
    }
    return false;
}

bool read_futsu_parenthetical_country(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    const Feature* country = feature_at(f, index - 2);
    const Feature* following = feature_at(f, index + 1);
    if (f[index].string == "仏" && previous && one_of(previous->string, {"（", "("}) && country &&
        one_of(country->string, {"ルモンド", "マルセイユ"}) && following && one_of(following->string, {"）", ")"})) {
        set_reading(f, index, "フツ");
        set_accent(f, index, 1);
        return true;
    }
    return false;
}

bool read_kamei_after_person_name(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    const Feature* person = feature_at(f, index - 2);
    const Feature* following = feature_at(f, index + 1);
    if (f[index].string == "仮名" && previous && one_of(previous->string, {"（", "("}) && person &&
        person->pos_group2 == "人名" && following && one_of(following->string, {"）", ")"})) {
        set_reading(f, index, "カメイ", std::string("カメー"));
        return true;
    }
    return false;
}

bool read_to_administration(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    const Feature* following = feature_at(f, index + 1);
    if (!(f[index].string == "都" && (!previous || one_of(previous->string, {"。", "！", "？", "!", "?"})) &&
          following && following->string == "は"))
        return false;
    for (long k = index + 2; k < (long)f.size(); k++) {
        if (one_of(f[k].string, {"。", "！", "？", "!", "?"}))
            break;
        if (f[k].orig == "助成") {
            set_reading(f, index, "ト");
            set_accent(f, index, 1);
            return true;
        }
    }
    return false;
}

bool read_you_auxiliary(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    const Feature* following = feature_at(f, index + 1);
    if (f[index].string == "様" && previous && one_of(previous->pos, {"動詞", "形容詞", "助動詞"}) &&
        one_of(previous->cform, {"基本形", "連体形"}) && following &&
        ((following->string == "に" && following->pos == "助詞") ||
         (following->string == "な" && following->pos == "助動詞"))) {
        set_reading(f, index, "ヨウ", std::string("ヨー"));
        return true;
    }
    return false;
}

bool read_kami_era_yo(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    const Feature* following = feature_at(f, index + 1);
    if (feature.string == "代" && feature.pos == "名詞" && feature.pos_group1 == "一般" && previous &&
        previous->string == "の" && previous->pos == "助詞" && previous->pos_group1 == "連体化" && pp &&
        pp->string == "神" && pp->pos == "名詞" && pp->pos_group1 == "一般" &&
        (!following || one_of(following->pos, {"助詞", "助動詞", "記号"}))) {
        set_reading(f, index, "ヨ");
        return true;
    }
    return false;
}

bool read_abstract_moto(FS& f, long index) {
    const Feature& feature = f[index];
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    if (feature.string == "下" && feature.pos_group1 == "一般" && previous && previous->string == "の" && pp &&
        tables::set_ctx_abstract_no_predecessors().count(pp->string)) {
        set_reading(f, index, "モト");
        return true;
    }
    return false;
}

bool read_digit_position(FS& f, long index) {
    const std::string surface = f[index].string;
    const Feature* following = feature_at(f, index + 1);
    if (one_of(surface, {"下", "上"}) && following && following->pos_group1 == "数" && index + 2 < (long)f.size() &&
        f[index + 2].string == "桁") {
        set_reading(f, index, surface == "下" ? "シモ" : "カミ");
        return true;
    }
    return false;
}

bool read_bashi_suffix(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    if (f[index].string == "橋" && f[index].pos_group1 == "接尾" && previous && previous->pos == "名詞") {
        set_reading(f, index, "バシ");
        return true;
    }
    return false;
}

bool read_mono(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    if (f[index].string == "者" && previous && previous->pos_group1 == "自立" && ulen(previous->string) > 1) {
        set_reading(f, index, "モノ");
        return true;
    }
    return false;
}

bool read_compound_iru(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    if (f[index].string == "入っ" && previous && previous->pos == "動詞" && previous->cform == "連用形" &&
        tables::set_ctx_iru_compound_predecessors().count(previous->string)) {
        set_reading(f, index, "イッ");
        return true;
    }
    return false;
}

bool read_leave_houtte(FS& f, long index) {
    const Feature* following = feature_at(f, index + 1);
    const Feature* auxiliary = feature_at(f, index + 2);
    if (f[index].string != "放っ" || !following)
        return false;
    if ((following->string == "て" && auxiliary && auxiliary->orig == "おく" && auxiliary->pos == "動詞") ||
        (following->orig == "とく" && following->pos == "動詞")) {
        set_reading(f, index, "ホウッ", std::string("ホーッ"));
        return true;
    }
    return false;
}

bool read_ooyake(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    if (f[index].string == "公" && f[index].pos_group1 == "一般" && previous && previous->pos_group1 == "副詞可能") {
        set_reading(f, index, "オオヤケ", std::string("オーヤケ"));
        return true;
    }
    return false;
}

bool read_handle_e_or_tsuka(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    if (!(f[index].string == "柄" && previous && previous->string == "の" && pp))
        return false;
    if (tables::set_ctx_tool_handle_predecessors().count(pp->string))
        set_reading(f, index, "エ");
    else if (tables::set_ctx_sword_hilt_predecessors().count(pp->string))
        set_reading(f, index, "ツカ");
    return true;
}

bool read_rim_fuchi(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    if (f[index].string == "縁" && previous && previous->string == "の" && pp &&
        tables::set_ctx_fuchi_predecessors().count(pp->string)) {
        set_reading(f, index, "フチ");
        return true;
    }
    return false;
}

bool read_teahouse_jaya(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    if (f[index].string == "茶屋" && previous && previous->pos == "名詞" &&
        one_of(previous->pos_group1, {"一般", "固有名詞", "サ変接続"})) {
        set_reading(f, index, "ジャヤ");
        return true;
    }
    return false;
}

bool read_honorific_ou(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    if (f[index].string == "翁" && previous && previous->pos == "名詞" &&
        one_of(previous->pos_group1, {"一般", "固有名詞", "サ変接続"})) {
        set_reading(f, index, "オウ", std::string("オー"));
        return true;
    }
    return false;
}

bool read_tokoro(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    if (f[index].string == "処" && previous && (previous->pos_group1 == "自立" || previous->pos == "助動詞")) {
        set_reading(f, index, "トコロ");
        return true;
    }
    return false;
}

bool read_shiita(FS& f, long index) {
    const Feature* following = feature_at(f, index + 1);
    if (f[index].string == "強い" && f[index].pos == "形容詞" && following && following->pos == "助動詞" &&
        following->string == "た") {
        set_reading(f, index, "シイ");
        return true;
    }
    return false;
}

bool read_sourou(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    if (f[index].string == "候" && previous && previous->pos == "動詞" && previous->cform == "連用形") {
        set_reading(f, index, "ソウロウ", std::string("ソーロー"));
        return true;
    }
    return false;
}

bool read_hoka(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    const Feature* pp = feature_at(f, index - 2);
    if (!(f[index].string == "外" && previous && previous->string == "より" && pp &&
          (pp->pos == "動詞" || pp->pos_group1 == "代名詞")))
        return false;
    for (long k = index + 1; k < (long)f.size(); k++) {
        if (one_of(f[k].string, {"。", "．", "！", "？"}))
            break;
        if (tables::set_ctx_negative_originals().count(f[k].orig)) {
            set_reading(f, index, "ホカ");
            break;
        }
    }
    return true;
}

bool read_compound_suffix(FS& f, long index) {
    const Feature& feature = f[index];
    const std::string surface = feature.string;
    const Feature* previous = feature_at(f, index - 1);
    const auto& m = tables::ctx_compound_suffix_readings();
    auto it = m.find(surface);
    if (it == m.end() || !previous || previous->pos != "名詞")
        return false;
    if (surface == "部屋" && previous->pos_group1 == "数")
        return false;
    if (surface == "付" && ends_with(previous->string, "日")) {
        bool digits = ulen(previous->string) > 1;
        if (digits) {
            const u32 p = U(previous->string);
            const u32 allowed = U"一二三四五六七八九十〇零0123456789０１２３４５６７８９";
            for (size_t k = 0; k + 1 < p.size(); k++)
                if (allowed.find(p[k]) == u32::npos)
                    digits = false;
        }
        if (previous->pos_group2 == "助数詞" || digits)
            return false;
    }
    const auto& r = it->second;
    if (!r.pos_group1 || feature.pos_group1 == r.pos_group1) {
        if (r.pron)
            set_reading(f, index, r.reading, std::string(r.pron));
        else
            set_reading(f, index, r.reading);
    }
    return true;
}

bool read_ra_or_tou(FS& f, long index) {
    const Feature* previous = feature_at(f, index - 1);
    if (f[index].string != "等" || !previous)
        return false;
    if (previous->pos_group1 == "代名詞") {
        set_reading(f, index, "ラ");
        return true;
    }
    if (one_of(previous->pos_group1, {"一般", "サ変接続", "固有名詞", "接尾"})) {
        set_reading(f, index, "トウ", std::string("トー"));
        return true;
    }
    return false;
}

} // namespace

void modify_context_reading(std::vector<Feature>& f) {
    using Indep = void (*)(FS&, long);
    using Excl = bool (*)(FS&, long);
    static const Indep independent[] = {read_hair_tying_motoyui,
                                        read_verdict_kokubyaku,
                                        read_awakening_kaigen,
                                        read_sonohoka,
                                        read_comparative_yoi,
                                        read_figurative_asu,
                                        read_petal_kaben,
                                        read_dull_niburu,
                                        read_water_surface_omote,
                                        read_ametsuchi,
                                        read_municipal_enumeration,
                                        read_origin_moto,
                                        read_water_master_nushi,
                                        read_musashi_name,
                                        read_old_loom_hata,
                                        read_central_kaname,
                                        read_melodic_fushi,
                                        read_enduring_taeru,
                                        read_shrine_yashiro,
                                        read_impurity_kegare,
                                        read_giving_up_ne,
                                        read_cloth_beniiro,
                                        read_disability_enumeration,
                                        read_ichiban_suki};
    static const Excl exclusive[] = {read_nannimo,
                                     read_body_karada,
                                     read_face_omote,
                                     read_capsized_kutsugae,
                                     read_edge_kiwa,
                                     read_chanted_shomyo,
                                     read_hemp_cloth_asanuno,
                                     read_age_before_twenty,
                                     read_age_past_twenty,
                                     read_counted_too,
                                     read_ninety_nine_before_parenthetical_year,
                                     split_same_year_one,
                                     read_all_day_juu,
                                     read_kin,
                                     read_mae_after_sahen_noun,
                                     read_by_adjacent_word,
                                     read_futsu_parenthetical_country,
                                     read_kamei_after_person_name,
                                     read_to_administration,
                                     read_you_auxiliary,
                                     read_kami_era_yo,
                                     read_abstract_moto,
                                     read_digit_position,
                                     read_bashi_suffix,
                                     read_mono,
                                     read_compound_iru,
                                     read_leave_houtte,
                                     read_ooyake,
                                     read_handle_e_or_tsuka,
                                     read_rim_fuchi,
                                     read_teahouse_jaya,
                                     read_honorific_ou,
                                     read_tokoro,
                                     read_shiita,
                                     read_sourou,
                                     read_hoka,
                                     read_compound_suffix,
                                     read_ra_or_tou};
    static_assert(sizeof(independent) / sizeof(independent[0]) == 24, "_context_reading.py: 24 independent rules");
    static_assert(sizeof(exclusive) / sizeof(exclusive[0]) == 38, "_context_reading.py: 38 exclusive rules");
    for (long index = 0; index < (long)f.size(); index++) {
        for (Indep r : independent)
            r(f, index);
        for (Excl r : exclusive)
            if (r(f, index))
                break;
    }
}

namespace {} // namespace

} // namespace detail
} // namespace pokka_ja
