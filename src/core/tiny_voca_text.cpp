// src/core/tiny_voca_text.cpp — see tiny_voca_text.h.
#include "core/tiny_voca_text.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <set>

namespace tiny_voca_text {
namespace {

// ---------------------------------------------------------------------------
// UTF-8 helpers
// ---------------------------------------------------------------------------

std::u32string decode(const std::string& s) {
    std::u32string out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp;
        int n;
        if (c < 0x80) {
            cp = c;
            n = 1;
        } else if ((c >> 5) == 6) {
            cp = c & 0x1F;
            n = 2;
        } else if ((c >> 4) == 14) {
            cp = c & 0x0F;
            n = 3;
        } else if ((c >> 3) == 30) {
            cp = c & 0x07;
            n = 4;
        } else {
            i++;
            continue;
        }
        if (i + n > s.size())
            break;
        for (int k = 1; k < n; k++)
            cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        out.push_back(cp);
        i += n;
    }
    return out;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80)
        out.push_back((char)cp);
    else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

std::string encode(const std::u32string& s) {
    std::string out;
    for (uint32_t cp : s)
        append_utf8(out, cp);
    return out;
}

// ---------------------------------------------------------------------------
// Arabic codepoints and tables (arabic_frontend.py / text.py)
// ---------------------------------------------------------------------------

constexpr uint32_t FATHA = 0x064E, DAMMA = 0x064F, KASRA = 0x0650, SUKUN = 0x0652, SHADDA = 0x0651;
constexpr uint32_t FATHATAN = 0x064B, DAMMATAN = 0x064C, KASRATAN = 0x064D, DAGGER = 0x0670;
constexpr uint32_t CP_ALEF = 0x0627, CP_ALEF_MADDA = 0x0622, CP_ALEF_MAKSURA = 0x0649;
constexpr uint32_t CP_TEH_MARBUTA = 0x0629, CP_MEEM = 0x0645, CP_HAH = 0x062D, CP_JEEM = 0x062C;
constexpr uint32_t CP_ALEF_WASLA = 0x0671, CP_TATWEEL = 0x0640;
constexpr uint32_t CP_HAMZA = 0x0621, CP_ALEF_HAMZA_ABOVE = 0x0623, CP_WAW_HAMZA = 0x0624;
constexpr uint32_t CP_ALEF_HAMZA_BELOW = 0x0625, CP_YEH_HAMZA = 0x0626, CP_WAW = 0x0648, CP_YEH = 0x064A;
constexpr uint32_t CP_LAM = 0x0644, CP_TEH = 0x062A, CP_THEH = 0x062B, CP_DAL = 0x062F, CP_THAL = 0x0630;
constexpr uint32_t CP_REH = 0x0631, CP_ZAIN = 0x0632, CP_SEEN = 0x0633, CP_SHEEN = 0x0634, CP_SAD = 0x0635;
constexpr uint32_t CP_DAD = 0x0636, CP_TAH = 0x0637, CP_ZAH = 0x0638, CP_NOON = 0x0646, CP_FA = 0x0641;
constexpr uint32_t CP_QAF = 0x0642, CP_KAF = 0x0643, CP_BEH = 0x0628;

bool is_mark(uint32_t c) {
    return c == FATHA || c == DAMMA || c == KASRA || c == SUKUN || c == SHADDA || c == FATHATAN || c == DAMMATAN ||
           c == KASRATAN || c == DAGGER;
}

// Marks after a letter attach to it; letters are ء..ي and ٱ (arabic_frontend.letters).
bool is_ar_letter_cp(uint32_t c) {
    return (c >= 0x0621 && c <= 0x064A) || c == CP_ALEF_WASLA;
}

bool is_sun(uint32_t c) {
    switch (c) {
    case 0x062A:
    case 0x062B:
    case 0x062F:
    case 0x0630:
    case 0x0631:
    case 0x0632:
    case 0x0633:
    case 0x0634:
    case 0x0635:
    case 0x0636:
    case 0x0637:
    case 0x0638:
    case 0x0644:
    case 0x0646:
        return true;
    default:
        return false;
    }
}

const char* ar_cons(uint32_t c) {
    switch (c) {
    case 0x0621:
    case 0x0623:
    case 0x0625:
    case 0x0624:
    case 0x0626:
        return "ʔ";
    case 0x0628:
        return "b";
    case 0x062A:
        return "t";
    case 0x062B:
        return "θ";
    case 0x062C:
        return "dʒ";
    case 0x062D:
        return "ħ";
    case 0x062E:
        return "x";
    case 0x062F:
        return "d";
    case 0x0630:
        return "ð";
    case 0x0631:
        return "r";
    case 0x0632:
        return "z";
    case 0x0633:
        return "s";
    case 0x0634:
        return "ʃ";
    case 0x0635:
        return "sˤ";
    case 0x0636:
        return "dˤ";
    case 0x0637:
        return "tˤ";
    case 0x0638:
        return "ðˤ";
    case 0x0639:
        return "ʕ";
    case 0x063A:
        return "ɣ";
    case 0x0641:
        return "f";
    case 0x0642:
        return "q";
    case 0x0643:
        return "k";
    case 0x0644:
        return "l";
    case 0x0645:
        return "m";
    case 0x0646:
        return "n";
    case 0x0647:
        return "h";
    case 0x0648:
        return "w";
    case 0x064A:
        return "j";
    case 0x0629:
        return "t";
    default:
        return nullptr;
    }
}

bool is_ar_vowel(const std::string& p) {
    return p == "a" || p == "i" || p == "u" || p == "aː" || p == "iː" || p == "uː" || p == "ɑ" || p == "ɑː";
}
bool is_long_vowel(const std::string& p) {
    return p == "aː" || p == "iː" || p == "uː" || p == "ɑː";
}
bool is_emphatic(const std::string& p) {
    return p == "sˤ" || p == "dˤ" || p == "tˤ" || p == "ðˤ" || p == "q" || p == "lˤ";
}
bool is_backing_before(const std::string& p) {
    return p == "x" || p == "ɣ" || p == "r";
}

// LEXICON of arabic_frontend.py: bare spelling -> phones.
struct LexEntry {
    const char* bare; // UTF-8
    std::vector<const char*> phones;
};
const std::vector<LexEntry>& ar_lexicon() {
    static const std::vector<LexEntry> table = {
        {"هذا", {"h", "aː", "ð", "aː"}},
        {"هذه", {"h", "aː", "ð", "i", "h", "i"}},
        {"هذان", {"h", "aː", "ð", "aː", "n", "i"}},
        {"هذين", {"h", "aː", "ð", "a", "j", "n", "i"}},
        {"هؤلاء", {"h", "aː", "ʔ", "u", "l", "aː", "ʔ", "i"}},
        {"ذلك", {"ð", "aː", "l", "i", "k", "a"}},
        {"ذلكم", {"ð", "aː", "l", "i", "k", "u", "m"}},
        {"تلك", {"t", "i", "l", "k", "a"}},
        {"لكن", {"l", "aː", "k", "i", "n"}},
        {"لكنه", {"l", "aː", "k", "i", "n", "n", "a", "h", "u"}},
        {"لكنها", {"l", "aː", "k", "i", "n", "n", "a", "h", "aː"}},
        {"لكنني", {"l", "aː", "k", "i", "n", "n", "a", "n", "iː"}},
        {"لكني", {"l", "aː", "k", "i", "n", "n", "iː"}},
        {"أولئك", {"ʔ", "u", "l", "aː", "ʔ", "i", "k", "a"}},
        {"هكذا", {"h", "aː", "k", "a", "ð", "aː"}},
        {"الله", {"ʔ", "a", "lˤ", "aː", "h"}},
        {"والله", {"w", "a", "lˤ", "aː", "h", "i"}},
        {"بالله", {"b", "i", "l", "l", "aː", "h", "i"}},
        {"لله", {"l", "i", "l", "l", "aː", "h", "i"}},
        {"الرحمن", {"ʔ", "a", "r", "r", "a", "ħ", "m", "aː", "n"}},
        {"إله", {"ʔ", "i", "l", "aː", "h"}},
        {"طه", {"tˤ", "aː", "h", "aː"}},
        {"داود", {"d", "aː", "w", "uː", "d"}},
        {"عمرو", {"ʕ", "a", "m", "r"}},
        {"مئة", {"m", "i", "ʔ", "a"}},
        {"مائة", {"m", "i", "ʔ", "a"}},
    };
    return table;
}

std::u32string strip_marks(const std::u32string& s) {
    std::u32string out;
    for (uint32_t c : s)
        if (!is_mark(c))
            out.push_back(c);
    return out;
}

struct PhoneOpt {
    std::string p;
    bool optional = false;
};

struct ArLetter {
    uint32_t cp;
    std::set<uint32_t> marks;
};

// arabic_frontend.letters(): marks attach to the preceding letter.
std::vector<ArLetter> split_letters(const std::u32string& word) {
    std::vector<ArLetter> out;
    for (uint32_t ch : word) {
        if (is_mark(ch) && !out.empty())
            out.back().marks.insert(ch);
        else if (is_ar_letter_cp(ch))
            out.push_back({ch, {}});
    }
    return out;
}

char short_vowel(uint32_t m) {
    switch (m) {
    case FATHA:
        return 'a';
    case DAMMA:
        return 'u';
    case KASRA:
        return 'i';
    default:
        return 0;
    }
}

const char* short_str(uint32_t m) {
    switch (m) {
    case FATHA:
        return "a";
    case DAMMA:
        return "u";
    case KASRA:
        return "i";
    default:
        return nullptr;
    }
}

const char* tanween_str(uint32_t m) {
    switch (m) {
    case FATHATAN:
        return "a";
    case DAMMATAN:
        return "u";
    case KASRATAN:
        return "i";
    default:
        return nullptr;
    }
}

struct WordPhones {
    std::vector<PhoneOpt> phones;
    bool wasl = false;
};

// arabic_frontend.word_phones()
WordPhones word_phones(const std::u32string& word, bool first_in_phrase, bool last_in_phrase) {
    WordPhones result;
    std::u32string bare = strip_marks(word);
    for (const LexEntry& e : ar_lexicon()) {
        if (decode(e.bare) != bare)
            continue;
        std::vector<std::string> seq;
        for (const char* p : e.phones)
            seq.push_back(p);
        if (bare.size() >= 2 && bare[0] == CP_ALEF && bare[1] == CP_LAM && !first_in_phrase && seq.size() >= 2)
            seq.erase(seq.begin(), seq.begin() + 2);
        bool short_end = !seq.empty() && (seq.back() == "a" || seq.back() == "i" || seq.back() == "u");
        bool mark_last = !last_in_phrase && short_end && seq.size() > 1;
        for (size_t i = 0; i < seq.size(); i++)
            result.phones.push_back({seq[i], mark_last ? (i == seq.size() - 1) : false});
        result.wasl = bare.size() >= 2 && bare[0] == CP_ALEF && bare[1] == CP_LAM;
        return result;
    }

    std::vector<ArLetter> L = split_letters(word);
    if (L.empty())
        return result;
    std::vector<PhoneOpt> out;
    bool wasl = false;
    size_t i = 0;
    // proclitics و ف ب ك before ال
    bool pro_active = false;
    ArLetter pro_letter{};
    if (L.size() > 2 && (L[0].cp == CP_WAW || L[0].cp == CP_FA || L[0].cp == CP_BEH || L[0].cp == CP_KAF) &&
        L[1].cp == CP_ALEF && L[2].cp == CP_LAM) {
        pro_active = true;
        pro_letter = L[0];
        i = 1;
    }
    bool art_l = false;
    if (i == 0 && L.size() > 2 && L[0].cp == CP_LAM && L[1].cp == CP_LAM && L[0].marks.count(SUKUN) == 0) {
        out.push_back({"l", false});
        out.push_back({"i", false});
        i = 1;
        art_l = true;
    }
    if (pro_active) {
        const char* pc = ar_cons(pro_letter.cp);
        out.push_back({pc ? pc : "", false});
        uint32_t sv = 0;
        for (uint32_t m : pro_letter.marks)
            if (short_vowel(m)) {
                sv = m;
                break;
            }
        out.push_back({sv ? short_str(sv) : (pro_letter.cp == CP_BEH ? "i" : "a"), false});
    }
    if (!art_l && i + 1 < L.size() && (L[i].cp == CP_ALEF || L[i].cp == CP_ALEF_WASLA) && L[i + 1].cp == CP_LAM) {
        uint32_t nxt = (i + 2 < L.size()) ? L[i + 2].cp : 0;
        if (!pro_active) {
            wasl = true;
            if (first_in_phrase) {
                out.push_back({"ʔ", false});
                out.push_back({"a", false});
            }
        }
        i += 1;
        if (nxt && is_sun(nxt)) {
            i += 1;
            if (L[i].cp != CP_LAM && L[i].marks.count(SHADDA) == 0)
                L[i].marks.insert(SHADDA);
        } else {
            out.push_back({"l", false});
            i += 1;
        }
    } else if (art_l) {
        i = 1;
        uint32_t nxt = L.size() > 2 ? L[2].cp : 0;
        if (nxt && is_sun(nxt) && nxt != CP_LAM) {
            i = 2;
            if (L[2].marks.count(SHADDA) == 0)
                L[2].marks.insert(SHADDA);
        } else {
            out.push_back({"l", false});
            i = 2;
        }
    } else if (i == 0 && (L[0].cp == CP_ALEF || L[0].cp == CP_ALEF_WASLA)) {
        wasl = true;
        uint32_t sv = 0;
        for (uint32_t m : L[0].marks)
            if (short_vowel(m)) {
                sv = m;
                break;
            }
        if (first_in_phrase) {
            out.push_back({"ʔ", false});
            out.push_back({sv ? short_str(sv) : "i", false});
        }
        i = 1;
    }

    const size_t n = L.size();
    while (i < n) {
        uint32_t c = L[i].cp;
        std::set<uint32_t>& m = L[i].marks;
        bool last = (i == n - 1);
        const ArLetter* nxt = (i + 1 < n) ? &L[i + 1] : nullptr;
        std::string prev_v = out.empty() ? "" : out.back().p;
        if (c == CP_ALEF) {
            bool prev_is_a = prev_v == "a" || prev_v == "ɑ";
            bool i_prev_fathatan = (i > 0 && L[i - 1].marks.count(FATHATAN));
            if (prev_is_a)
                out.back().p = "aː";
            else if (last && n > 1 && L[i - 1].cp == CP_WAW) { /* silent alif after plural waw */
            } else if (i_prev_fathatan) {                      /* skip */
            } else
                out.push_back({"aː", false});
            i++;
            continue;
        }
        if (c == CP_ALEF_MADDA) {
            out.push_back({"ʔ", false});
            out.push_back({"aː", false});
            i++;
            continue;
        }
        if (c == CP_ALEF_MAKSURA) {
            if (prev_v == "a" || prev_v == "ɑ" || prev_v.empty()) {
                if (!out.empty())
                    out.back().p = "aː";
                else
                    out.push_back({"aː", false});
            } else if (prev_v == "i") {
                out.back().p = "iː";
            } else {
                out.push_back({"aː", false});
            }
            i++;
            continue;
        }
        if ((c == CP_WAW || c == CP_YEH) && !m.count(FATHA) && !m.count(DAMMA) && !m.count(KASRA) &&
            !m.count(FATHATAN) && !m.count(DAMMATAN) && !m.count(KASRATAN) && !m.count(SHADDA)) {
            const char* lv_short = (c == CP_WAW) ? "u" : "i";
            const char* lv_long = (c == CP_WAW) ? "uː" : "iː";
            if (prev_v == lv_short) {
                out.back().p = lv_long;
                i++;
                continue;
            }
            if ((prev_v == "a" || prev_v == "ɑ") && m.count(SUKUN)) {
                out.push_back({ar_cons(c), false});
                i++;
                continue;
            }
            if (prev_v.empty() || is_ar_vowel(prev_v)) {
                if (!m.count(SUKUN) && m.empty() && !is_ar_vowel(prev_v)) {
                    out.push_back({lv_long, false});
                    i++;
                    continue;
                }
            }
        }
        const char* cons = nullptr;
        if (c == CP_TEH_MARBUTA) {
            if (last_in_phrase) {
                i++;
                continue;
            }
            cons = "t";
        } else {
            cons = ar_cons(c);
        }
        if (!cons) {
            i++;
            continue;
        }
        out.push_back({cons, false});
        if ((c == CP_ALEF_HAMZA_ABOVE || c == CP_ALEF_HAMZA_BELOW) && !m.count(FATHA) && !m.count(DAMMA) &&
            !m.count(KASRA) && !m.count(FATHATAN) && !m.count(DAMMATAN) && !m.count(KASRATAN) && !m.count(SUKUN) &&
            nxt != nullptr && nxt->cp != CP_ALEF && nxt->cp != CP_WAW && nxt->cp != CP_YEH) {
            m.insert(c == CP_ALEF_HAMZA_BELOW ? KASRA : FATHA);
        }
        if (m.count(SHADDA))
            out.push_back({cons, false});
        if (m.count(DAGGER))
            out.push_back({"aː", false});
        uint32_t tv = 0, sv = 0;
        for (uint32_t x : m) {
            if (!tv && tanween_str(x))
                tv = x;
            if (!sv && short_str(x))
                sv = x;
        }
        if (tv) {
            const char* v = tanween_str(tv);
            if (last_in_phrase) {
                if (std::strcmp(v, "a") == 0 && c != CP_TEH_MARBUTA)
                    out.push_back({"aː", false});
            } else {
                out.push_back({v, true});
                out.push_back({"n", true});
            }
        } else if (sv) {
            const char* v = short_str(sv);
            if (last && last_in_phrase) { /* pausal: final short vowel dropped */
            } else
                out.push_back({v, last});
        }
        i++;
    }
    result.phones = std::move(out);
    result.wasl = wasl;
    return result;
}

// arabic_frontend.emphasis(): back a/aː near emphatics or after x ɣ r.
std::vector<std::string> emphasis(const std::vector<std::string>& seq) {
    std::vector<std::string> out = seq;
    for (size_t k = 0; k < out.size(); k++) {
        const std::string& p = out[k];
        if (p != "a" && p != "aː")
            continue;
        std::string prev = k ? out[k - 1] : "";
        std::string nxt = (k + 1 < out.size()) ? out[k + 1] : "";
        if (is_emphatic(prev) || is_backing_before(prev) || is_emphatic(nxt))
            out[k] = (p == "a") ? "ɑ" : "ɑː";
    }
    return out;
}

// arabic_frontend.syllable_stress(): index of the stressed vowel, by weight.
int syllable_stress(const std::vector<std::string>& phones) {
    std::vector<int> vidx;
    for (size_t k = 0; k < phones.size(); k++)
        if (is_ar_vowel(phones[k]))
            vidx.push_back((int)k);
    if (vidx.empty())
        return -1;
    std::vector<std::pair<int, int>> syl;
    for (size_t j = 0; j < vidx.size(); j++) {
        int k = vidx[j];
        int coda = (j + 1 < vidx.size()) ? (vidx[j + 1] - k - 2) : ((int)phones.size() - k - 1);
        if (coda < 0)
            coda = 0;
        bool lng = is_long_vowel(phones[k]);
        int w = (!lng && coda == 0) ? 1 : (((lng ? 1 : 0) + coda) == 1 ? 2 : 3);
        syl.push_back({k, w});
    }
    if (syl.size() == 1)
        return syl[0].first;
    if (syl[syl.size() - 1].second == 3)
        return syl[syl.size() - 1].first;
    if (syl[syl.size() - 2].second >= 2 || syl.size() == 2)
        return syl[syl.size() - 2].first;
    return syl[syl.size() - 3].first;
}

// ---------------------------------------------------------------------------
// Vowelization (the CATT stand-in)
// ---------------------------------------------------------------------------

bool has_ar_marks(const std::string& word) {
    for (uint32_t c : decode(word))
        if (is_mark(c))
            return true;
    return false;
}

std::string diacritize_word(const Lexicon& lex, const std::string& word) {
    if (has_ar_marks(word))
        return word;
    auto it = lex.ar.find(word);
    if (it != lex.ar.end())
        return it->second;

    // Longest prefix first, then look the stem up.
    struct Prefix {
        const char* bare;
        const char* vowelled;
    };
    static const Prefix prefixes[] = {
        {"وال", "وَال"}, {"فال", "فَال"}, {"بال", "بِال"}, {"كال", "كَال"}, {"لل", "لِل"}, {"ال", "ال"},
        {"و", "وَ"},     {"ف", "فَ"},     {"ب", "بِ"},     {"ك", "كَ"},     {"ل", "لِ"},
    };
    /* Arabic letters are 2 bytes in UTF-8, so prefix lengths are even. */
    for (const Prefix& p : prefixes) {
        size_t n = std::strlen(p.bare);
        if (word.size() <= n + 1)
            continue;
        if (word.compare(0, n, p.bare) != 0)
            continue;
        std::string rest = word.substr(n);
        auto st = lex.ar.find(rest);
        if (st == lex.ar.end())
            continue;
        return std::string(p.vowelled) + st->second;
    }

    // Default rule: fatha on consonants, sukun on a final consonant, long-vowel
    // letters and ta marbuta unmarked; waw/yeh after their homorganic vowel stay
    // unmarked (long vowel), after fatha they take sukun (diphthong).
    std::u32string cps = decode(word);
    std::u32string marked;
    char prev_vowel = 0;
    size_t last_letter = 0;
    for (size_t k = 0; k < cps.size(); k++)
        if (is_ar_letter_cp(cps[k]))
            last_letter = k;
    for (size_t k = 0; k < cps.size(); k++) {
        uint32_t c = cps[k];
        if (!is_ar_letter_cp(c)) {
            marked.push_back(c);
            continue;
        }
        bool last = k == last_letter;
        uint32_t mark = 0;
        if (c == CP_ALEF || c == CP_ALEF_MADDA || c == CP_ALEF_MAKSURA || c == CP_TEH_MARBUTA || c == CP_HAMZA ||
            c == CP_ALEF_HAMZA_ABOVE || c == CP_ALEF_HAMZA_BELOW || c == CP_WAW_HAMZA || c == CP_YEH_HAMZA) {
            mark = 0;
        } else if (c == CP_WAW || c == CP_YEH) {
            if (k == 0)
                mark = (last && cps.size() == 1) ? 0 : FATHA;
            else if (c == CP_WAW && prev_vowel == 'u')
                mark = 0;
            else if (c == CP_YEH && prev_vowel == 'i')
                mark = 0;
            else if (prev_vowel == 'a')
                mark = last ? 0 : SUKUN;
            else
                mark = last ? 0 : FATHA;
        } else {
            mark = last ? SUKUN : FATHA;
        }
        marked.push_back(c);
        if (mark) {
            marked.push_back(mark);
            char sv = short_vowel(mark);
            prev_vowel = sv ? sv : 0;
        } else {
            prev_vowel = 0;
        }
    }
    return encode(marked);
}

// ---------------------------------------------------------------------------
// Small string helpers shared by the rest of the front end
// ---------------------------------------------------------------------------

std::vector<std::string> split_spaces(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'))
            i++;
        size_t j = i;
        while (j < s.size() && !(s[j] == ' ' || s[j] == '\t' || s[j] == '\n' || s[j] == '\r'))
            j++;
        if (j > i)
            out.push_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

std::string trim_spaces(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a]))
        a++;
    while (b > a && std::isspace((unsigned char)s[b - 1]))
        b--;
    return s.substr(a, b - a);
}

bool is_ascii_alnum_cp(uint32_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}
bool is_ascii_alpha_cp(uint32_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
bool is_ascii_latin_or_digit_cp(uint32_t c) {
    return is_ascii_alnum_cp(c);
}

bool has_ar_letter_cp(const std::string& s) {
    for (uint32_t c : decode(s))
        if ((c >= 0x0621 && c <= 0x064A) || c == CP_ALEF_WASLA)
            return true;
    return false;
}

bool has_ascii_alnum(const std::string& s) {
    for (unsigned char c : s)
        if (std::isalnum(c))
            return true;
    return false;
}

// ---------------------------------------------------------------------------
// Arabic phonemization of one run (arabic_frontend.phonemize + text._arabic)
// ---------------------------------------------------------------------------

struct ArWord {
    std::vector<std::string> phones;
    std::vector<int> stress;
    std::vector<int> optional;
};

std::vector<ArWord> arabic_run(const Lexicon&, const std::string& run, const std::string& diacritized) {
    (void)run;
    std::vector<std::string> words = split_spaces(diacritized);
    struct PW {
        std::vector<PhoneOpt> seq;
        bool wasl = false;
    };
    std::vector<PW> pw;
    for (size_t j = 0; j < words.size(); j++) {
        WordPhones wp = word_phones(decode(words[j]), j == 0, j + 1 == words.size());
        pw.push_back({wp.phones, wp.wasl});
    }
    // Elision across words: a wasl after a long vowel shortens it; after a
    // consonant it gets a helping vowel; before a case ending it becomes plain.
    static const char* uk_words[] = {"هم", "أنتم", "لكم", "عليهم", "بكم", "منهم"};
    for (size_t j = 1; j < pw.size(); j++) {
        if (!pw[j].wasl || pw[j - 1].seq.empty())
            continue;
        auto& prev = pw[j - 1].seq;
        const std::string last = prev.back().p;
        if (is_long_vowel(last)) {
            const char* s = last == "aː" ? "a" : last == "iː" ? "i" : last == "uː" ? "u" : "ɑ";
            prev.back() = {s, false};
        } else if (!is_ar_vowel(last)) {
            std::u32string bare_prev = strip_marks(decode(words[j - 1]));
            std::string bp = encode(bare_prev);
            const char* helper = "i";
            for (const char* u : uk_words)
                if (bp == u) {
                    helper = "u";
                    break;
                }
            if (bp == encode(decode("من")))
                helper = "a";
            prev.push_back({helper, false});
        } else if (prev.back().optional) {
            prev.back().optional = false;
        }
    }
    for (size_t j = 1; j < pw.size(); j++) {
        if (strip_marks(decode(words[j])) == decode("الله") && !pw[j - 1].seq.empty() &&
            pw[j - 1].seq.back().p == "i") {
            for (auto& ph : pw[j].seq)
                if (ph.p == "lˤ")
                    ph.p = "l";
        }
    }
    std::vector<ArWord> out;
    for (size_t j = 0; j < pw.size(); j++) {
        if (pw[j].seq.empty())
            continue;
        std::vector<std::string> raw;
        for (const auto& ph : pw[j].seq)
            raw.push_back(ph.p);
        std::vector<std::string> ps = emphasis(raw);
        int st = syllable_stress(ps);
        ArWord w;
        for (size_t k = 0; k < ps.size(); k++) {
            w.phones.push_back(ps[k]);
            w.stress.push_back((int)k == st ? 1 : 0);
            w.optional.push_back(pw[j].seq[k].optional ? 1 : 0);
        }
        out.push_back(w);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Numbers -> Arabic words (tiny_voca/numbers.py)
// ---------------------------------------------------------------------------

const char* const NUM_ONES[] = {"صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة"};
const char* const NUM_TEENS[] = {"عشرة",     "أحد عشر", "اثنا عشر", "ثلاثة عشر",  "أربعة عشر",
                                 "خمسة عشر", "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر"};
const char* const NUM_TENS[] = {"", "", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون"};
const char* const NUM_HUNDREDS[] = {"",        "مائة",   "مئتان",   "ثلاثمائة", "أربعمائة",
                                    "خمسمائة", "ستمائة", "سبعمائة", "ثمانمائة", "تسعمائة"};
struct NumScale {
    long long value;
    const char* one;
    const char* two;
    const char* few;
};
const NumScale NUM_SCALES[] = {
    {1000000000LL, "مليار", "ملياران", "مليارات"},
    {1000000LL, "مليون", "مليونان", "ملايين"},
    {1000LL, "ألف", "ألفان", "آلاف"},
};

std::string join_and(const std::vector<std::string>& parts) {
    std::string out;
    for (size_t i = 0; i < parts.size(); i++) {
        if (i)
            out += " و";
        out += parts[i];
    }
    return out;
}

std::string below_1000(int n) {
    std::vector<std::string> parts;
    int h = n / 100, rest = n % 100;
    if (h)
        parts.push_back(NUM_HUNDREDS[h]);
    if (rest) {
        if (rest < 10)
            parts.push_back(NUM_ONES[rest]);
        else if (rest < 20)
            parts.push_back(NUM_TEENS[rest - 10]);
        else {
            int t = rest / 10, o = rest % 10;
            if (o)
                parts.push_back(std::string(NUM_ONES[o]) + " و" + NUM_TENS[t]);
            else
                parts.push_back(NUM_TENS[t]);
        }
    }
    return join_and(parts);
}

std::string number_words_digits(const std::string& digits) {
    if (digits.size() > 12) {
        std::vector<std::string> parts;
        for (char c : digits)
            parts.push_back(NUM_ONES[c - '0']);
        return join_and(parts);
    }
    long long n = std::stoll(digits);
    if (n == 0)
        return NUM_ONES[0];
    std::vector<std::string> parts;
    for (const NumScale& s : NUM_SCALES) {
        long long k = n / s.value;
        n %= s.value;
        if (!k)
            continue;
        if (k == 1)
            parts.push_back(s.one);
        else if (k == 2)
            parts.push_back(s.two);
        else if (k <= 10)
            parts.push_back(below_1000((int)k) + " " + s.few);
        else
            parts.push_back(below_1000((int)k) + " " + s.one);
    }
    if (n)
        parts.push_back(below_1000((int)n));
    return join_and(parts);
}

std::string expand_numbers(const std::string& in) {
    std::u32string t = decode(in);
    for (auto& c : t) {
        if (c >= 0x0660 && c <= 0x0669)
            c = (uint32_t)('0' + (c - 0x0660));
        else if (c >= 0x06F0 && c <= 0x06F9)
            c = (uint32_t)('0' + (c - 0x06F0));
    }
    std::u32string out;
    auto is_digit = [](uint32_t c) { return c >= '0' && c <= '9'; };
    size_t i = 0;
    while (i < t.size()) {
        size_t j = i;
        bool neg = false;
        if (j < t.size() && t[j] == '-') {
            neg = true;
            j++;
        }
        size_t d0 = j;
        while (d0 < t.size() && is_digit(t[d0]))
            d0++;
        if (d0 == j) {
            out.push_back(t[i]);
            i++;
            continue;
        }
        // thousands form: 1..3 digits then (,|٬ + 3 digits)+
        size_t whole_end = d0;
        size_t first = std::min<size_t>(3, d0 - j);
        if (first >= 1) {
            size_t k = j + first;
            size_t groups = 0;
            while (k < t.size() && (t[k] == ',' || t[k] == 0x066C)) {
                size_t g = k + 1;
                size_t cnt = 0;
                while (g < t.size() && is_digit(t[g]) && cnt < 3) {
                    g++;
                    cnt++;
                }
                if (cnt != 3)
                    break;
                groups++;
                k = g;
            }
            if (groups > 0)
                whole_end = k;
        }
        std::string whole;
        for (size_t k = j; k < whole_end; k++)
            if (is_digit(t[k]))
                whole.push_back((char)t[k]);
        size_t k = whole_end;
        std::string frac;
        if (k + 1 < t.size() && (t[k] == '.' || t[k] == 0x066B) && is_digit(t[k + 1])) {
            k++;
            while (k < t.size() && is_digit(t[k]))
                frac.push_back((char)t[k++]);
        }
        size_t pk = k;
        while (pk < t.size() && (t[pk] == ' ' || t[pk] == '\t'))
            pk++;
        bool pct = false;
        if (pk < t.size() && (t[pk] == '%' || t[pk] == 0x066A)) {
            pct = true;
            k = pk + 1;
        }
        std::string words;
        if (neg)
            words += "سالب ";
        words += number_words_digits(whole);
        if (!frac.empty()) {
            words += " فاصلة ";
            if (frac[0] == '0') {
                std::vector<std::string> parts;
                for (char c : frac)
                    parts.push_back(NUM_ONES[c - '0']);
                words += join_and(parts);
            } else {
                words += number_words_digits(frac);
            }
        }
        if (pct)
            words += " في المائة";
        out.push_back(' ');
        out += decode(words);
        out.push_back(' ');
        i = k;
    }
    // collapse spaces/tabs, trim
    std::u32string o;
    bool pend = false;
    for (uint32_t c : out) {
        if (c == ' ' || c == '\t') {
            if (!o.empty())
                pend = true;
            continue;
        }
        if (pend) {
            o.push_back(' ');
            pend = false;
        }
        o.push_back(c);
    }
    return encode(o);
}

// ---------------------------------------------------------------------------
// normalize / split_phrases / runs (tiny_voca/text.py)
// ---------------------------------------------------------------------------

bool isspace_cp(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0xFEFF;
}

std::string normalize_text(const std::string& text_in) {
    std::u32string s = decode(text_in);
    for (auto& c : s)
        if (c == 0x2019 || c == 0x2018)
            c = '\'';
    // tatweel: removed unless followed by \s*[A-Za-z0-9]
    {
        std::u32string o;
        for (size_t i = 0; i < s.size(); i++) {
            if (s[i] == CP_TATWEEL) {
                size_t j = i + 1;
                while (j < s.size() && isspace_cp(s[j]))
                    j++;
                if (j < s.size() && is_ascii_alnum_cp(s[j]))
                    o.push_back(s[i]);
                continue;
            }
            o.push_back(s[i]);
        }
        s.swap(o);
    }
    // (?<=[A-Za-z0-9])\+\+ -> " plus plus"
    {
        std::u32string o;
        for (size_t i = 0; i < s.size(); i++) {
            if (s[i] == '+' && i + 1 < s.size() && s[i + 1] == '+' && !o.empty() && is_ascii_alnum_cp(o.back())) {
                for (const char* p = " plus plus"; *p; p++)
                    o.push_back((unsigned char)*p);
                i++;
                continue;
            }
            o.push_back(s[i]);
        }
        s.swap(o);
    }
    // (?<=[A-Za-z0-9])\s*\+\s*(?=[A-Za-z0-9]) -> " plus "
    {
        std::u32string o;
        size_t i = 0;
        while (i < s.size()) {
            if (s[i] == '+') {
                size_t q = o.size();
                while (q > 0 && isspace_cp(o[q - 1]))
                    q--;
                size_t r = i + 1;
                while (r < s.size() && isspace_cp(s[r]))
                    r++;
                if (q > 0 && is_ascii_alnum_cp(o[q - 1]) && r < s.size() && is_ascii_alnum_cp(s[r])) {
                    o.resize(q);
                    for (const char* p = " plus "; *p; p++)
                        o.push_back((unsigned char)*p);
                    i = r;
                    continue;
                }
            }
            o.push_back(s[i]);
            i++;
        }
        s.swap(o);
    }
    // (?<=[A-Za-z])\s*&\s*(?=[A-Za-z]) -> " and "
    {
        std::u32string o;
        size_t i = 0;
        while (i < s.size()) {
            if (s[i] == '&') {
                size_t q = o.size();
                while (q > 0 && isspace_cp(o[q - 1]))
                    q--;
                size_t r = i + 1;
                while (r < s.size() && isspace_cp(s[r]))
                    r++;
                if (q > 0 && is_ascii_alpha_cp(o[q - 1]) && r < s.size() && is_ascii_alpha_cp(s[r])) {
                    o.resize(q);
                    for (const char* p = " and "; *p; p++)
                        o.push_back((unsigned char)*p);
                    i = r;
                    continue;
                }
            }
            o.push_back(s[i]);
            i++;
        }
        s.swap(o);
    }
    // & -> " و "
    {
        std::u32string o;
        for (uint32_t c : s) {
            if (c == '&') {
                o.push_back(' ');
                o.push_back(0x0648);
                o.push_back(' ');
            } else {
                o.push_back(c);
            }
        }
        s.swap(o);
    }
    // digits inside English names stay for the English reader; the rest are numbered
    std::vector<std::u32string> protected_parts;
    {
        std::u32string o;
        size_t i = 0;
        while (i < s.size()) {
            size_t end = 0;
            if (is_ascii_alpha_cp(s[i])) {
                size_t j = i + 1;
                while (j < s.size() && (is_ascii_alpha_cp(s[j]) || s[j] == '\'' || s[j] == '.'))
                    j++;
                size_t groups = 0;
                size_t q = j;
                while (q < s.size()) {
                    size_t r = q;
                    if (s[r] == ' ' || s[r] == '-')
                        r++;
                    if (r < s.size() && s[r] >= '0' && s[r] <= '9') {
                        while (r < s.size() && s[r] >= '0' && s[r] <= '9')
                            r++;
                        if (r + 1 < s.size() && s[r] == '.' && s[r + 1] >= '0' && s[r + 1] <= '9') {
                            r++;
                            while (r < s.size() && s[r] >= '0' && s[r] <= '9')
                                r++;
                        }
                        groups++;
                        q = r;
                    } else {
                        break;
                    }
                }
                if (groups > 0) {
                    while (q < s.size() && is_ascii_alpha_cp(s[q]))
                        q++;
                    end = q;
                }
            } else if (s[i] >= '0' && s[i] <= '9') {
                size_t r = i;
                while (r < s.size() && s[r] >= '0' && s[r] <= '9')
                    r++;
                size_t q = r;
                while (q < s.size() && is_ascii_alpha_cp(s[q]))
                    q++;
                if (q > r)
                    end = q;
            }
            if (end > i) {
                protected_parts.push_back(s.substr(i, end - i));
                o.push_back(0xE100 + (uint32_t)protected_parts.size() - 1);
                i = end;
            } else {
                o.push_back(s[i]);
                i++;
            }
        }
        s.swap(o);
    }
    std::string t = expand_numbers(encode(s));
    {
        s = decode(t);
        std::u32string o;
        for (uint32_t c : s) {
            if (c >= 0xE100 && c - 0xE100 < (uint32_t)protected_parts.size()) {
                o += protected_parts[c - 0xE100];
            } else {
                o.push_back(c);
            }
        }
        s.swap(o);
    }
    // ["«»“”()\[\]{}<>*_~`|/\\] -> space
    {
        std::u32string o;
        for (uint32_t c : s) {
            if (c == '"' || c == '\'' || c == 0xAB || c == 0xBB || c == 0x201C || c == 0x201D || c == '(' || c == ')' ||
                c == '[' || c == ']' || c == '{' || c == '}' || c == '<' || c == '>' || c == '*' || c == '_' ||
                c == '~' || c == '`' || c == '|' || c == '/' || c == '\\')
                o.push_back(' ');
            else
                o.push_back(c);
        }
        s.swap(o);
    }
    // (?<=[A-Za-z0-9])-(?=[A-Za-z0-9]) -> space
    {
        std::u32string o;
        for (size_t i = 0; i < s.size(); i++) {
            if (s[i] == '-' && !o.empty() && is_ascii_alnum_cp(o.back()) && i + 1 < s.size() &&
                is_ascii_alnum_cp(s[i + 1]))
                o.push_back(' ');
            else
                o.push_back(s[i]);
        }
        s.swap(o);
    }
    // \s*-\s* -> space
    {
        std::u32string o;
        size_t i = 0;
        while (i < s.size()) {
            if (s[i] == '-') {
                while (!o.empty() && isspace_cp(o.back()))
                    o.pop_back();
                size_t r = i + 1;
                while (r < s.size() && isspace_cp(s[r]))
                    r++;
                o.push_back(' ');
                i = r;
                continue;
            }
            o.push_back(s[i]);
            i++;
        }
        s.swap(o);
    }
    // (?<=[A-Za-z])\.(?=[A-Za-z]) -> " dot "
    {
        std::u32string o;
        for (size_t i = 0; i < s.size(); i++) {
            if (s[i] == '.' && !o.empty() && is_ascii_alpha_cp(o.back()) && i + 1 < s.size() &&
                is_ascii_alpha_cp(s[i + 1])) {
                for (const char* p = " dot "; *p; p++)
                    o.push_back((unsigned char)*p);
            } else {
                o.push_back(s[i]);
            }
        }
        s.swap(o);
    }
    // (?<=[0-9])\.(?=[0-9]) -> " point "
    {
        std::u32string o;
        for (size_t i = 0; i < s.size(); i++) {
            if (s[i] == '.' && !o.empty() && o.back() >= '0' && o.back() <= '9' && i + 1 < s.size() &&
                s[i + 1] >= '0' && s[i + 1] <= '9') {
                for (const char* p = " point "; *p; p++)
                    o.push_back((unsigned char)*p);
            } else {
                o.push_back(s[i]);
            }
        }
        s.swap(o);
    }
    // ـ\s* -> "ـ "
    {
        std::u32string o;
        size_t i = 0;
        while (i < s.size()) {
            if (s[i] == CP_TATWEEL) {
                o.push_back(CP_TATWEEL);
                o.push_back(' ');
                i++;
                while (i < s.size() && isspace_cp(s[i]))
                    i++;
                continue;
            }
            o.push_back(s[i]);
            i++;
        }
        s.swap(o);
    }
    // collapse whitespace, trim
    {
        std::u32string o;
        bool pend = false;
        for (uint32_t c : s) {
            if (isspace_cp(c)) {
                if (!o.empty())
                    pend = true;
                continue;
            }
            if (pend) {
                o.push_back(' ');
                pend = false;
            }
            o.push_back(c);
        }
        s.swap(o);
    }
    return encode(s);
}

bool is_pause_punct_cp(uint32_t c) {
    switch (c) {
    case 0x060C:
    case ',':
    case '.':
    case 0x061F:
    case '?':
    case '!':
    case ':':
    case ';':
    case 0x061B:
    case 0x2026:
        return true;
    default:
        return false;
    }
}

struct Phrase {
    std::string text;
    std::string punct; // UTF-8 first char or ""
};

std::vector<Phrase> split_phrases(const std::string& text) {
    std::u32string s = decode(normalize_text(text));
    std::vector<Phrase> out;
    size_t i = 0;
    size_t start = 0;
    auto flush = [&](size_t a, size_t b, size_t pstart, size_t pend) {
        std::string ph = encode(s.substr(a, b - a));
        ph = trim_spaces(ph);
        std::string pu;
        if (pend > pstart)
            pu = encode(s.substr(pstart, 1));
        if (!ph.empty() && (has_ar_letter_cp(ph) || has_ascii_alnum(ph))) {
            out.push_back({ph, pu});
        } else if (!pu.empty() && !out.empty()) {
            if (out.back().punct.empty())
                out.back().punct = pu;
        }
    };
    while (i < s.size()) {
        if (is_pause_punct_cp(s[i])) {
            size_t pstart = i;
            while (i < s.size() && is_pause_punct_cp(s[i]))
                i++;
            flush(start, pstart, pstart, i);
            start = i;
        } else {
            i++;
        }
    }
    flush(start, i, i, i);
    return out;
}

struct Run {
    std::string kind; // "ar" | "en"
    std::string text;
    bool article = false;
    std::string pre, al;
};

bool is_latin_token(const std::string& w) {
    if (w.empty())
        return false;
    for (unsigned char c : w)
        if (!(std::isalnum(c) || c == '\''))
            return false;
    return true;
}

// _ARTICLE = ^(?P<pre>[وف]?[بك]?)(?P<al>ال|لل)ـ$   (UTF-8: each Arabic letter 2 bytes)
bool match_article(const std::string& word, std::string& pre, std::string& al) {
    static const char* TATWEEL_UTF8 = "\xD9\x80";
    if (word.size() < 5)
        return false;
    if (word.compare(word.size() - 2, 2, TATWEEL_UTF8) != 0)
        return false;
    std::string body = word.substr(0, word.size() - 2);
    // try [وف]?[بك]? + (ال|لل)
    const char* waw = "\xD9\x88";
    const char* fa = "\xD9\x81";
    const char* beh = "\xD8\xA8";
    const char* kaf = "\xD9\x83";
    const char* al_utf8 = "\xD8\xA7\xD9\x84";
    const char* lil_utf8 = "\xD9\x84\xD9\x84";
    const char* firsts[] = {"", waw, fa};
    const char* seconds[] = {"", beh, kaf};
    for (const char* f1 : firsts) {
        for (const char* f2 : seconds) {
            for (int which = 0; which < 2; which++) {
                std::string tail = which == 0 ? al_utf8 : lil_utf8;
                if (body == std::string(f1) + f2 + tail) {
                    pre = std::string(f1) + f2;
                    al = which == 0 ? "ال" : "لل";
                    return true;
                }
            }
        }
    }
    return false;
}

std::vector<Run> runs(const std::string& phrase) {
    struct Raw {
        std::string kind;
        std::string text;
        bool article = false;
        std::string pre, al;
    };
    std::vector<Raw> out;
    for (std::string w : split_spaces(phrase)) {
        std::string pre, al;
        if (match_article(w, pre, al)) {
            out.push_back({"art", "", false, pre, al});
            continue;
        }
        std::string kind;
        if (is_latin_token(w))
            kind = "en";
        else if (has_ar_letter_cp(w))
            kind = "ar";
        else
            continue;
        if (!out.empty() && out.back().kind == kind) {
            out.back().text += " " + w;
        } else {
            bool has_article = false;
            std::string apre, aal;
            if (!out.empty() && out.back().kind == "art") {
                has_article = true;
                apre = out.back().pre;
                aal = out.back().al;
                out.pop_back();
            }
            if (has_article && kind != "en") {
                w = apre + aal + w;
                has_article = false;
            }
            out.push_back({kind, w, has_article, apre, aal});
        }
    }
    std::vector<Run> res;
    for (auto& r : out)
        if (r.kind != "art")
            res.push_back({r.kind, r.text, r.article, r.pre, r.al});
    return res;
}

// ---------------------------------------------------------------------------
// English: lexicon lookup + letter-name fallback (dizione stand-in)
// ---------------------------------------------------------------------------

using WordT = std::vector<std::tuple<std::string, int, int>>; // phone, stress, optional

const std::vector<std::pair<char, std::vector<std::pair<const char*, int>>>>& letter_names() {
    static const std::vector<std::pair<char, std::vector<std::pair<const char*, int>>>> table = {
        {'a', {{"eɪ", 1}}},
        {'b', {{"b", 0}, {"iː", 1}}},
        {'c', {{"s", 0}, {"iː", 1}}},
        {'d', {{"d", 0}, {"iː", 1}}},
        {'e', {{"iː", 1}}},
        {'f', {{"ɛ", 1}, {"f", 0}}},
        {'g', {{"dʒ", 0}, {"iː", 1}}},
        {'h', {{"eɪ", 1}, {"tʃ", 0}}},
        {'i', {{"aɪ", 1}}},
        {'j', {{"dʒ", 0}, {"eɪ", 1}}},
        {'k', {{"k", 0}, {"eɪ", 1}}},
        {'l', {{"ɛ", 1}, {"l", 0}}},
        {'m', {{"ɛ", 1}, {"m", 0}}},
        {'n', {{"ɛ", 1}, {"n", 0}}},
        {'o', {{"oʊ", 1}}},
        {'p', {{"p", 0}, {"iː", 1}}},
        {'q', {{"k", 0}, {"j", 0}, {"uː", 1}}},
        {'r', {{"ɑːɹ", 1}}},
        {'s', {{"ɛ", 1}, {"s", 0}}},
        {'t', {{"t", 0}, {"iː", 1}}},
        {'u', {{"j", 0}, {"uː", 1}}},
        {'v', {{"v", 0}, {"iː", 1}}},
        {'w', {{"d", 0}, {"ʌ", 1}, {"b", 0}, {"əl", 0}, {"j", 0}, {"uː", 1}}},
        {'x', {{"ɛ", 1}, {"k", 0}, {"s", 0}}},
        {'y', {{"w", 0}, {"aɪ", 1}}},
        {'z', {{"z", 0}, {"iː", 1}}},
    };
    return table;
}

WordT spell_letters(const std::string& word) {
    WordT out;
    std::vector<char> letters;
    for (char c : word) {
        char lc = (char)std::tolower((unsigned char)c);
        if (lc >= 'a' && lc <= 'z')
            letters.push_back(lc);
    }
    for (size_t idx = 0; idx < letters.size(); idx++) {
        bool last = idx + 1 == letters.size();
        for (const auto& entry : letter_names()) {
            if (entry.first != letters[idx])
                continue;
            for (const auto& ph : entry.second) {
                int st = ph.second;
                if (!last && st > 0)
                    st = 2;
                out.push_back({ph.first, st, 0});
            }
            break;
        }
    }
    return out;
}

// English cardinals for digits inside English words ("at 10", "iPhone 15", "5G").
// dizione expands these with its own normalizer; the C++ runtime has a small table.
std::string en_below_1000(unsigned n) {
    static const char* const one[] = {"zero",     "one",     "two",     "three",     "four",     "five",    "six",
                                      "seven",    "eight",   "nine",    "ten",       "eleven",   "twelve",  "thirteen",
                                      "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
    static const char* const tens[] = {"",      "",      "twenty",  "thirty", "forty",
                                       "fifty", "sixty", "seventy", "eighty", "ninety"};
    std::string out;
    if (n >= 100) {
        out = std::string(one[n / 100]) + " hundred";
        n %= 100;
        if (n)
            out += " ";
    }
    if (n >= 20) {
        out += tens[n / 10];
        if (n % 10)
            out += std::string(" ") + one[n % 10];
    } else if (n) {
        out += one[n];
    }
    return out;
}

std::string en_number_words(unsigned long long n) {
    if (n == 0)
        return "zero";
    struct Scale {
        unsigned long long v;
        const char* name;
    };
    static const Scale scales[] = {{1000000000ULL, "billion"}, {1000000ULL, "million"}, {1000ULL, "thousand"}};
    std::string out;
    for (const Scale& s : scales) {
        if (n >= s.v) {
            if (!out.empty())
                out += " ";
            out += en_below_1000((unsigned)(n / s.v)) + " " + s.name;
            n %= s.v;
        }
    }
    if (n) {
        if (!out.empty())
            out += " ";
        out += en_below_1000((unsigned)n);
    }
    return out;
}

// Split a token into dictionary words: digits become English cardinals, a
// trailing letter run stays a word ("15" -> "fifteen", "5G" -> "five" + "g").
std::vector<std::string> en_word_tokens(const std::string& token) {
    std::vector<std::string> out;
    size_t i = 0;
    size_t d0 = i;
    while (d0 < token.size() && token[d0] >= '0' && token[d0] <= '9')
        d0++;
    if (d0 == 0) {
        out.push_back(token);
        return out;
    }
    if (d0 > 15)
        d0 = 15; // clamp absurd digit runs
    unsigned long long n = 0;
    for (size_t k = i; k < d0; k++)
        n = n * 10 + (unsigned)(token[k] - '0');
    for (const std::string& w : split_spaces(en_number_words(n)))
        out.push_back(w);
    if (d0 < token.size())
        out.push_back(token.substr(d0));
    return out;
}

std::vector<WordT> english_run(const Lexicon& lex, const std::string& run) {
    std::vector<WordT> words;
    for (std::string raw_token : split_spaces(run)) {
        if (raw_token.empty())
            continue;
        std::string lowered_raw;
        for (unsigned char c : raw_token)
            lowered_raw.push_back((char)std::tolower(c));
        for (const std::string& token : en_word_tokens(lowered_raw)) {
            if (token.empty())
                continue;
            const std::string& lower = token;
            const std::vector<std::pair<std::string, int>>* entry = nullptr;
            auto find = [&](const std::string& w) -> const std::vector<std::pair<std::string, int>>* {
                auto it = lex.en.find(w);
                return it == lex.en.end() ? nullptr : &it->second;
            };
            entry = find(lower);
            if (!entry && lower.size() > 2 && lower.compare(lower.size() - 2, 2, "'s") == 0)
                entry = find(lower.substr(0, lower.size() - 2));
            if (!entry && lower.size() > 3 && lower.compare(lower.size() - 3, 3, "ing") == 0)
                entry = find(lower.substr(0, lower.size() - 3));
            if (!entry && lower.size() > 3 && lower.compare(lower.size() - 2, 2, "ed") == 0)
                entry = find(lower.substr(0, lower.size() - 2));
            if (!entry && lower.size() > 3 && lower.compare(lower.size() - 2, 2, "es") == 0)
                entry = find(lower.substr(0, lower.size() - 2));
            if (!entry && lower.size() > 2 && lower.back() == 's')
                entry = find(lower.substr(0, lower.size() - 1));
            WordT word;
            if (entry) {
                for (const auto& ph : *entry)
                    word.push_back({ph.first, ph.second, 0});
            } else {
                word = spell_letters(lower);
            }
            words.push_back(std::move(word));
        }
    }
    return words;
}

// text._article(): phones and optional flags of the Arabic article before an English word.
void article_prefix(const std::string& pre, const std::string& al, const std::string& first_phone, bool phrase_initial,
                    WordT& out) {
    auto push_pairs = [&](std::vector<std::pair<const char*, int>> ph) {
        for (const auto& p : ph)
            out.push_back({p.first, 0, p.second});
    };
    for (char ch : pre) {
        if (ch == 'w') { /* unreachable: pre is UTF-8 */
        }
    }
    // pre is a UTF-8 string of و / ف / ب / ك
    for (size_t i = 0; i < pre.size();) {
        unsigned char c = (unsigned char)pre[i];
        uint32_t cp = 0;
        int n = 1;
        if (c < 0x80)
            cp = c;
        else if ((c >> 5) == 6) {
            cp = c & 0x1F;
            n = 2;
        } else if ((c >> 4) == 14) {
            cp = c & 0x0F;
            n = 3;
        }
        if (i + n <= pre.size())
            for (int k = 1; k < n; k++)
                cp = (cp << 6) | ((unsigned char)pre[i + k] & 0x3F);
        i += n;
        switch (cp) {
        case CP_WAW:
            push_pairs({{"w", 0}, {"a", 0}});
            break;
        case CP_FA:
            push_pairs({{"f", 0}, {"a", 0}});
            break;
        case CP_BEH:
            push_pairs({{"b", 0}, {"i", 0}});
            break;
        case CP_KAF:
            push_pairs({{"k", 0}, {"a", 0}});
            break;
        default:
            break;
        }
    }
    if (al == "لل") {
        push_pairs({{"l", 0}, {"i", 0}});
    } else if (pre.empty()) {
        if (phrase_initial)
            push_pairs({{"ʔ", 1}, {"a", 0}});
        else
            push_pairs({{"a", 1}});
    }
    static const char* SUN_EN[] = {"t", "d", "s", "z", "n", "l", "ɹ", "ʃ", "θ", "ð"};
    bool sun = false;
    for (const char* s : SUN_EN)
        if (first_phone == s)
            sun = true;
    push_pairs({{sun ? first_phone.c_str() : "l", 0}});
}

// ---------------------------------------------------------------------------
// Public helpers / lexicon plumbing
// ---------------------------------------------------------------------------

} // namespace

int Lexicon::id(const std::string& symbol) const {
    auto it = symbol_to_id.find(symbol);
    return it == symbol_to_id.end() ? -1 : it->second;
}
bool Lexicon::phone(const std::string& s) const {
    int i = id(s);
    return i >= 0 && i < (int)is_phone.size() && is_phone[i];
}

void Lexicon::finalize() {
    symbol_to_id.clear();
    is_phone.assign(symbols.size(), 0);
    is_vowel.assign(symbols.size(), 0);
    is_long.assign(symbols.size(), 0);
    static const char* const VOWELS[] = {"a",  "i",  "u",  "aː",  "iː",  "uː", "ɑ",  "ɑː",  "ə",   "ɐ",
                                         "ɚ",  "ᵻ",  "ɪ",  "ɛ",   "æ",   "ʌ",  "ɔ",  "ɔː",  "ʊ",   "ɜː",
                                         "eɪ", "aɪ", "ɔɪ", "oʊ",  "aʊ",  "iə", "oː", "ɑːɹ", "ɔːɹ", "oːɹ",
                                         "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩"};
    static const char* const LONGS[] = {"aː", "iː", "uː", "ɑː"};
    for (size_t i = 0; i < symbols.size(); i++) {
        symbol_to_id[symbols[i]] = (int)i;
        is_phone[i] = (i >= 12 || symbols[i] == "<unk>") ? 1 : 0;
        for (const char* v : VOWELS)
            if (symbols[i] == v)
                is_vowel[i] = 1;
        for (const char* v : LONGS)
            if (symbols[i] == v)
                is_long[i] = 1;
    }
}

size_t parse_english_lexicon(const std::string& blob, Lexicon& lex) {
    size_t ok = 0;
    size_t pos = 0;
    while (pos < blob.size()) {
        size_t nl = blob.find('\n', pos);
        if (nl == std::string::npos)
            nl = blob.size();
        std::string line = blob.substr(pos, nl - pos);
        pos = nl + 1;
        size_t tab = line.find('\t');
        if (tab == std::string::npos)
            continue;
        std::string word = line.substr(0, tab);
        std::vector<std::pair<std::string, int>> phones;
        bool good = true;
        for (const std::string& unit : split_spaces(line.substr(tab + 1))) {
            int stress = 0;
            std::string phone = unit;
            if (phone.compare(0, 2, "ˈ") == 0) { // ˈ U+02C8 (2 bytes)
                stress = 1;
                phone = phone.substr(2);
            } else if (phone.compare(0, 2, "ˌ") == 0) { // ˌ U+02CC
                stress = 2;
                phone = phone.substr(2);
            }
            if (lex.id(phone) < 0) {
                good = false;
                break;
            }
            phones.push_back({phone, stress});
        }
        if (!good || phones.empty())
            continue;
        lex.en[word] = std::move(phones);
        ok++;
    }
    return ok;
}

size_t parse_arabic_glossary(const std::string& blob, Lexicon& lex) {
    size_t ok = 0;
    size_t pos = 0;
    while (pos < blob.size()) {
        size_t nl = blob.find('\n', pos);
        if (nl == std::string::npos)
            nl = blob.size();
        std::string line = blob.substr(pos, nl - pos);
        pos = nl + 1;
        size_t tab = line.find('\t');
        if (tab == std::string::npos)
            continue;
        lex.ar[line.substr(0, tab)] = line.substr(tab + 1);
        ok++;
    }
    return ok;
}

std::string diacritize_phrase(const Lexicon& lex, const std::string& phrase) {
    std::string out;
    for (const std::string& w : split_spaces(phrase)) {
        if (!out.empty())
            out += " ";
        out += diacritize_word(lex, w);
    }
    return out;
}

bool phonemize(const Lexicon& lex, const std::string& text, Phonemized& out, std::string& err) {
    out = Phonemized();
    std::vector<Phrase> parts = split_phrases(text);
    if (parts.empty()) {
        err = "the text has nothing to pronounce";
        return false;
    }
    auto sym_id = [&](const std::string& s) { return lex.id(s); };
    auto is_punct_sym = [&](const std::string& s) {
        return s == "," || s == "." || s == "?" || s == "!" || s == ";" || s == ":" || s == "…";
    };
    std::vector<std::string> symbols;
    std::vector<int32_t> stress, optional;
    auto add = [&](const std::string& sym, int st = 0, int op = 0) {
        if (sym_id(sym) < 0)
            return;
        symbols.push_back(sym);
        stress.push_back(st);
        optional.push_back(op);
    };
    add("<bos>");
    for (const Phrase& part : parts) {
        std::vector<Run> rs = runs(part.text);
        bool first = true;
        for (const Run& run : rs) {
            std::vector<WordT> words;
            if (run.kind == "ar") {
                std::string dia = diacritize_phrase(lex, run.text);
                out.diacritized.push_back(dia);
                std::vector<ArWord> ar = arabic_run(lex, run.text, dia);
                for (const ArWord& w : ar) {
                    WordT ww;
                    for (size_t k = 0; k < w.phones.size(); k++)
                        ww.push_back({w.phones[k], w.stress[k], w.optional[k]});
                    words.push_back(std::move(ww));
                }
                std::vector<std::string> first_words = split_spaces(run.text);
                std::string first_word = first_words.empty() ? "" : first_words[0];
                if (!words.empty() && first_word == "و") {
                    words[0].clear();
                    words[0].push_back({"w", 0, 0});
                    words[0].push_back({"a", 0, 0});
                } else if (!words.empty() && first_word == "ف") {
                    words[0].clear();
                    words[0].push_back({"f", 0, 0});
                    words[0].push_back({"a", 0, 0});
                } else if (!words.empty() && !first && first_word.compare(0, 2, "ا") == 0 && words[0].size() > 1 &&
                           std::get<0>(words[0][0]) == "ʔ") {
                    std::get<2>(words[0][0]) = 1;
                    std::get<2>(words[0][1]) = 1;
                }
            } else {
                words = english_run(lex, run.text);
                out.diacritized.push_back(run.text);
                if (!words.empty() && !words[0].empty() && run.article) {
                    WordT pfx;
                    article_prefix(run.pre, run.al, std::get<0>(words[0][0]), first, pfx);
                    pfx.insert(pfx.end(), words[0].begin(), words[0].end());
                    words[0] = std::move(pfx);
                }
            }
            for (const WordT& w : words) {
                if (w.empty())
                    continue;
                if (symbols.back() != "<bos>" && !is_punct_sym(symbols.back()))
                    add("<sp>");
                for (const auto& ph : w) {
                    const std::string& p = std::get<0>(ph);
                    if (lex.phone(p))
                        add(p, std::get<1>(ph), std::get<2>(ph));
                    else {
                        out.unknown.push_back(p);
                        add("<unk>");
                    }
                }
                first = false;
            }
        }
        if (!part.punct.empty() && symbols.back() != "<bos>" && !is_punct_sym(symbols.back())) {
            static const std::pair<const char*, const char*> map[] = {
                {"،", ","}, {",", ","}, {".", "."}, {"؟", "?"}, {"?", "?"},
                {"!", "!"}, {"؛", ";"}, {";", ";"}, {":", ":"}, {"…", "…"},
            };
            std::string mark = ",";
            for (const auto& m : map)
                if (part.punct == m.first)
                    mark = m.second;
            add(mark);
        }
    }
    add("<eos>");
    bool any_phone = false;
    for (const std::string& s : symbols)
        if (lex.phone(s))
            any_phone = true;
    if (!any_phone) {
        err = "the text has nothing to pronounce";
        out = Phonemized();
        return false;
    }
    out.symbols = std::move(symbols);
    out.stress = std::move(stress);
    out.optional = std::move(optional);
    for (const std::string& s : out.symbols)
        out.ids.push_back(sym_id(s));
    return true;
}

} // namespace tiny_voca_text
