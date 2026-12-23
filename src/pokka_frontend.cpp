// pokka_frontend.cpp -- see pokka_frontend.h. Port of bgub/pokka rust/pokka-core/src/{frontend,pos_tagger,
// chunking}.rs @ cc510aed (English path). The normalizer lives in pokka_normalize.cpp.

#include "pokka_frontend.h"
#include "pokka_frontend_util.h"

#include "../examples/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <unordered_set>

namespace pokka_fe {

using namespace util;
using pokka_re::Match;
using pokka_re::Regex;

// ============================================================================
// minimal GGUF reader (metadata string arrays + raw tensor bytes); the frontend needs no ggml
// ============================================================================

namespace {

struct GgufFile {
    std::unordered_map<std::string, std::vector<std::string>> str_arrays;
    std::unordered_map<std::string, std::string> strings;
    struct TensorInfo {
        uint64_t offset = 0, nbytes = 0;
        uint32_t type = 0;
    };
    std::unordered_map<std::string, TensorInfo> tensors;
    uint64_t data_start = 0;
    std::string path;
};

bool read_gguf(const std::string& path, GgufFile& g, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        *err = "cannot open " + path;
        return false;
    }
    g.path = path;
    auto rd = [&](void* p, size_t n) {
        f.read((char*)p, (std::streamsize)n);
        if (!f) {
            throw std::runtime_error("truncated GGUF");
        }
    };
    auto u32v = [&]() {
        uint32_t v;
        rd(&v, 4);
        return v;
    };
    auto u64v = [&]() {
        uint64_t v;
        rd(&v, 8);
        return v;
    };
    auto str = [&]() {
        uint64_t n = u64v();
        if (n > (1ull << 31)) {
            throw std::runtime_error("bad GGUF string length");
        }
        std::string s(n, '\0');
        if (n) {
            rd(&s[0], n);
        }
        return s;
    };
    static const size_t TSIZE[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    try {
        if (u32v() != 0x46554747u) {
            *err = "not a GGUF file: " + path;
            return false;
        }
        uint32_t version = u32v();
        if (version < 2) {
            *err = "unsupported GGUF version";
            return false;
        }
        uint64_t n_tensors = u64v(), n_kv = u64v();
        uint32_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; i++) {
            std::string key = str();
            uint32_t type = u32v();
            if (type == 8) {
                g.strings[key] = str();
            } else if (type == 9) {
                uint32_t et = u32v();
                uint64_t n = u64v();
                if (et == 8) {
                    auto& v = g.str_arrays[key];
                    v.reserve(n);
                    for (uint64_t j = 0; j < n; j++) {
                        v.push_back(str());
                    }
                } else if (et < 13 && TSIZE[et]) {
                    f.seekg((std::streamoff)(n * TSIZE[et]), std::ios::cur);
                } else {
                    throw std::runtime_error("unsupported GGUF array type");
                }
            } else if (type < 13 && TSIZE[type]) {
                uint64_t v = 0;
                rd(&v, TSIZE[type]);
                if (key == "general.alignment" && type == 4) {
                    alignment = (uint32_t)v;
                }
            } else {
                throw std::runtime_error("unsupported GGUF kv type");
            }
        }
        for (uint64_t i = 0; i < n_tensors; i++) {
            std::string name = str();
            uint32_t nd = u32v();
            uint64_t ne = 1;
            for (uint32_t d = 0; d < nd; d++) {
                ne *= u64v();
            }
            GgufFile::TensorInfo ti;
            ti.type = u32v();
            ti.offset = u64v();
            ti.nbytes = ne; // only I8 (type 24) blobs are read through this path
            g.tensors[name] = ti;
        }
        uint64_t pos = (uint64_t)f.tellg();
        g.data_start = (pos + alignment - 1) / alignment * alignment;
    } catch (const std::exception& e) {
        *err = std::string(e.what()) + ": " + path;
        return false;
    }
    return true;
}

bool read_blob(const GgufFile& g, const std::string& name, std::vector<uint8_t>& out, std::string* err) {
    auto it = g.tensors.find(name);
    if (it == g.tensors.end()) {
        *err = "GGUF lacks tensor " + name;
        return false;
    }
    if (it->second.type != 24) { // GGML_TYPE_I8
        *err = "tensor " + name + " is not I8";
        return false;
    }
    std::ifstream f(g.path, std::ios::binary);
    f.seekg((std::streamoff)(g.data_start + it->second.offset));
    out.resize(it->second.nbytes);
    f.read((char*)out.data(), (std::streamsize)out.size());
    if (!f) {
        *err = "truncated tensor " + name;
        return false;
    }
    return true;
}

// GPT-2 ByteLevel mapping (frontend.rs build_byte_to_unicode)
void build_byte_to_unicode(std::string table[256]) {
    std::vector<uint32_t> bs, cs;
    for (uint32_t b = '!'; b <= '~'; b++) {
        bs.push_back(b);
    }
    for (uint32_t b = 0xA1; b <= 0xAC; b++) {
        bs.push_back(b);
    }
    for (uint32_t b = 0xAE; b <= 0xFF; b++) {
        bs.push_back(b);
    }
    cs = bs;
    uint32_t n = 0;
    for (uint32_t b = 0; b < 256; b++) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n++;
        }
    }
    for (size_t i = 0; i < bs.size(); i++) {
        table[bs[i]] = pokka_uc::to_utf8(cs[i]);
    }
}

// GPT-2 ByteLevel pre-tokenization (frontend.rs gpt2_pretokenize) -> [start, end) spans
std::vector<std::pair<size_t, size_t>> gpt2_pretokenize(const u32& t) {
    std::vector<std::pair<size_t, size_t>> out;
    const size_t len = t.size();
    size_t i = 0;
    while (i < len) {
        if (t[i] == '\'') {
            size_t matched = 0;
            for (const char32_t* pat : {U"'re", U"'ve", U"'ll", U"'s", U"'t", U"'m", U"'d"}) {
                u32 p(pat);
                if (t.compare(i, p.size(), p) == 0) {
                    matched = p.size();
                    break;
                }
            }
            if (matched) {
                out.emplace_back(i, i + matched);
                i += matched;
                continue;
            }
        }
        uint32_t c0 = t[i];
        bool has_first = false;
        size_t lead_len = 0;
        uint32_t first_after = 0;
        if (c0 == ' ') {
            if (i + 1 < len && !ws(t[i + 1])) {
                has_first = true;
                lead_len = 1;
                first_after = t[i + 1];
            }
        } else {
            has_first = true;
            first_after = c0;
        }
        if (has_first) {
            size_t start = i, cur = i + lead_len;
            if (pokka_uc::is_letter(first_after)) {
                while (cur < len && pokka_uc::is_letter(t[cur])) {
                    cur++;
                }
                out.emplace_back(start, cur);
                i = cur;
                continue;
            } else if (pokka_uc::is_numeric(first_after)) {
                while (cur < len && pokka_uc::is_numeric(t[cur])) {
                    cur++;
                }
                out.emplace_back(start, cur);
                i = cur;
                continue;
            } else if (!ws(first_after)) {
                while (cur < len && !ws(t[cur]) && !pokka_uc::is_letter(t[cur]) && !pokka_uc::is_numeric(t[cur])) {
                    cur++;
                }
                out.emplace_back(start, cur);
                i = cur;
                continue;
            }
        }
        size_t start = i, ws_end = i, last_ws_start = i;
        while (ws_end < len && ws(t[ws_end])) {
            last_ws_start = ws_end;
            ws_end++;
        }
        if (ws_end < len && last_ws_start > start) {
            out.emplace_back(start, last_ws_start);
            i = last_ws_start;
        } else {
            out.emplace_back(start, ws_end);
            i = ws_end;
        }
    }
    return out;
}

// split a UTF-8 string into code points (as UTF-8 strings)
std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char b = (unsigned char)s[i];
        size_t n = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : 4;
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

} // namespace

// ============================================================================
// BPE
// ============================================================================

void BpeTokenizer::init(std::vector<std::string> tokens, const std::vector<std::string>& merges) {
    tokens_ = std::move(tokens);
    vocab_.clear();
    for (size_t i = 0; i < tokens_.size(); i++) {
        vocab_[tokens_[i]] = (int32_t)i;
    }
    merges_.clear();
    for (size_t r = 0; r < merges.size(); r++) {
        merges_[merges[r]] = (int)r; // HashMap::insert: a duplicate pair keeps its LAST rank
    }
    build_byte_to_unicode(byte_enc_);
}

int32_t BpeTokenizer::token_to_id(const std::string& tok) const {
    auto it = vocab_.find(tok);
    return it == vocab_.end() ? -1 : it->second;
}

std::vector<std::string> BpeTokenizer::bpe_word(const std::string& token) const {
    std::vector<std::string> word = utf8_chars(token);
    if (word.size() <= 1) {
        return word;
    }
    while (true) {
        int best_rank = INT32_MAX;
        size_t best_idx = SIZE_MAX;
        for (size_t i = 0; i + 1 < word.size(); i++) {
            auto it = merges_.find(word[i] + " " + word[i + 1]);
            if (it != merges_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == SIZE_MAX) {
            break;
        }
        const std::string a = word[best_idx], b = word[best_idx + 1];
        std::vector<std::string> next;
        next.reserve(word.size());
        size_t i = 0;
        while (i < word.size()) {
            if (i + 1 < word.size() && word[i] == a && word[i + 1] == b) {
                next.push_back(a + b);
                i += 2;
            } else {
                next.push_back(word[i]);
                i++;
            }
        }
        word = std::move(next);
        if (word.size() <= 1) {
            break;
        }
    }
    return word;
}

std::vector<int32_t> BpeTokenizer::encode_literal(const std::string& text) const {
    std::vector<int32_t> ids;
    if (text.empty()) {
        return ids;
    }
    u32 nfc = pokka_uc::nfc(U(text));
    for (const auto& sp : gpt2_pretokenize(nfc)) {
        std::string piece = S(nfc.substr(sp.first, sp.second - sp.first));
        std::string enc;
        for (unsigned char b : piece) {
            enc += byte_enc_[b];
        }
        for (const auto& sub : bpe_word(enc)) {
            auto it = vocab_.find(sub);
            if (it != vocab_.end()) {
                ids.push_back(it->second);
            }
        }
    }
    return ids;
}

// ============================================================================
// lexicon
// ============================================================================

bool EnDict::load_blob(const uint8_t* data, size_t n, std::string* err) {
    keys_.clear();
    het_.clear();
    multi_.clear();
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j < n && data[j] != 0x1F) {
            j++;
        }
        size_t k = j + 1;
        while (k < n && data[k] != 0x1E) {
            k++;
        }
        if (j >= n || k >= n) {
            *err = "malformed lexicon blob";
            return false;
        }
        std::string key((const char*)data + i, j - i), val((const char*)data + j + 1, k - j - 1);
        if (!val.empty() && val[0] == '{') {
            HeteronymEntry e;
            try {
                auto js = nlohmann::json::parse(val);
                for (auto it = js.begin(); it != js.end(); ++it) {
                    if (it.value().is_null()) {
                        e[it.key()] = std::nullopt;
                    } else {
                        e[it.key()] = it.value().get<std::string>();
                    }
                }
            } catch (const std::exception& ex) {
                *err = std::string("bad heteronym entry ") + key + ": " + ex.what();
                return false;
            }
            het_[key] = std::move(e);
        } else {
            if (key.find(' ') != std::string::npos) {
                multi_[S(pokka_uc::to_lower(U(key)))] = val;
            }
            if (!keys_.empty() && !(keys_.back().first < key)) {
                *err = "lexicon blob is not sorted by key bytes";
                return false;
            }
            keys_.emplace_back(std::move(key), std::move(val));
        }
        i = k + 1;
    }
    return true;
}

const std::string* EnDict::ipa(const std::string& w) const {
    auto it = std::lower_bound(
        keys_.begin(), keys_.end(), w,
        [](const std::pair<std::string, std::string>& e, const std::string& v) { return e.first < v; });
    return (it != keys_.end() && it->first == w) ? &it->second : nullptr;
}

const HeteronymEntry* EnDict::heteronym(const std::string& w) const {
    auto it = het_.find(w);
    return it == het_.end() ? nullptr : &it->second;
}

bool EnDict::contains_key(const std::string& w) const {
    return ipa(w) != nullptr || heteronym(w) != nullptr;
}

// ============================================================================
// POS tagger (pos_tagger.rs)
// ============================================================================

namespace {

const char* const NON_POS_KEYS[] = {"STRONG", "CONSONANT", "VOWEL", "ARGUE", "DRAIN", "SEW", "None"};

std::string norm_word(const std::string& w) {
    if (w.size() == 4 && std::all_of(w.begin(), w.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        return "!YEAR";
    }
    if (!w.empty() && w[0] >= '0' && w[0] <= '9') {
        return "!DIGITS";
    }
    return S(pokka_uc::to_lower(U(w)));
}

const char* word_shape(const std::string& raw, bool is_start) {
    u32 r = U(raw);
    bool has_upper = false, has_lower = false, first_upper = false;
    for (size_t i = 0; i < r.size(); i++) {
        if (pokka_uc::is_uppercase(r[i])) {
            has_upper = true;
            if (i == 0) {
                first_upper = true;
            }
        } else if (pokka_uc::is_lowercase(r[i])) {
            has_lower = true;
        }
    }
    if (r.size() > 1 && has_upper && !has_lower) {
        return "U";
    }
    if (first_upper) {
        return is_start ? "S" : "T";
    }
    return "l";
}

std::string suffix3(const std::string& s) {
    u32 u = U(s);
    return u.size() <= 3 ? s : S(u.substr(u.size() - 3));
}

std::string first_char_str(const std::string& s) {
    u32 u = U(s);
    return u.empty() ? std::string() : S(u.substr(0, 1));
}

} // namespace

bool is_resolvable_heteronym(const HeteronymEntry& e) {
    for (const auto& kv : e) {
        for (const char* k : NON_POS_KEYS) {
            if (kv.first == k) {
                return false;
            }
        }
    }
    return true;
}

std::optional<std::string> resolve_en_heteronym(const std::string& word, const HeteronymEntry& e,
                                                const std::string& tag, const std::string* next_word) {
    if (!is_resolvable_heteronym(e)) {
        return std::nullopt;
    }
    auto get = [&](const std::string& k) -> std::optional<std::string> {
        auto it = e.find(k);
        if (it == e.end()) {
            return std::nullopt;
        }
        return it->second;
    };
    std::string low = S(pokka_uc::to_lower(U(word)));
    if (low == "used") {
        bool to = next_word && eq_ignore_ascii_case(U(*next_word), U"to");
        return get(to ? "VBD" : "DEFAULT");
    }
    if (low == "polish") {
        bool adj = word == "Polish" && tag.rfind("VB", 0) != 0;
        return get(adj ? "ADJ" : "VERB");
    }
    if (tag == "VBD" || tag == "VBN" || tag == "DT") {
        auto it = e.find(tag);
        if (it != e.end()) {
            return it->second;
        }
    }
    const char* mapped = nullptr;
    if (tag.rfind("NN", 0) == 0) {
        mapped = "NOUN";
    } else if (tag.rfind("VB", 0) == 0) {
        mapped = "VERB";
    } else if (tag.rfind("JJ", 0) == 0) {
        mapped = "ADJ";
    } else if (tag.rfind("RB", 0) == 0) {
        mapped = "ADV";
    }
    if (mapped) {
        auto it = e.find(mapped);
        if (it != e.end()) {
            return it->second;
        }
    }
    return get("DEFAULT");
}

bool EnPosTagger::load(const uint8_t* data, size_t n, std::string* err) {
    if (n < 8 || std::memcmp(data, "PPOS", 4) != 0) {
        *err = "invalid en_pos binary header (expected PPOS magic)";
        return false;
    }
    if (data[4] != 1 || data[5] != 0) {
        *err = "unsupported PPOS version/flags";
        return false;
    }
    size_t n_classes = (size_t)data[6] | ((size_t)data[7] << 8);
    size_t pos = 8;
    auto need = [&](size_t k) {
        if (pos + k > n) {
            throw std::runtime_error("unexpected EOF in en_pos binary");
        }
    };
    try {
        classes_.clear();
        for (size_t i = 0; i < n_classes; i++) {
            need(1);
            size_t cl = data[pos++];
            need(cl);
            classes_.emplace_back((const char*)data + pos, cl);
            pos += cl;
        }
        arena_.clear();
        need(4);
        uint32_t n_tagdict;
        std::memcpy(&n_tagdict, data + pos, 4);
        pos += 4;
        tagdict_.clear();
        for (uint32_t i = 0; i < n_tagdict; i++) {
            need(2);
            uint8_t wlen = data[pos], tag = data[pos + 1];
            pos += 2;
            if (tag >= n_classes) {
                throw std::runtime_error("out-of-range tag_idx in tagdict");
            }
            need(wlen);
            tagdict_.push_back({(uint32_t)arena_.size(), wlen, tag});
            arena_.insert(arena_.end(), data + pos, data + pos + wlen);
            pos += wlen;
        }
        need(4);
        uint32_t n_feat;
        std::memcpy(&n_feat, data + pos, 4);
        pos += 4;
        feats_.clear();
        weights_.clear();
        for (uint32_t i = 0; i < n_feat; i++) {
            need(3);
            uint16_t flen = (uint16_t)(data[pos] | (data[pos + 1] << 8));
            uint8_t nw = data[pos + 2];
            pos += 3;
            need(flen);
            Feat ft{(uint32_t)arena_.size(), flen, (uint32_t)weights_.size(), nw};
            arena_.insert(arena_.end(), data + pos, data + pos + flen);
            pos += flen;
            need((size_t)nw * 2);
            for (uint8_t k = 0; k < nw; k++) {
                uint8_t ci = data[pos];
                int8_t w = (int8_t)data[pos + 1];
                pos += 2;
                if (ci >= n_classes) {
                    throw std::runtime_error("out-of-range class index in weights");
                }
                weights_.emplace_back(ci, w);
            }
            feats_.push_back(ft);
        }
    } catch (const std::exception& e) {
        *err = e.what();
        return false;
    }
    auto key = [&](uint32_t off, size_t len) { return std::string((const char*)arena_.data() + off, len); };
    std::sort(tagdict_.begin(), tagdict_.end(),
              [&](const TagDict& a, const TagDict& b) { return key(a.off, a.len) < key(b.off, b.len); });
    std::sort(feats_.begin(), feats_.end(),
              [&](const Feat& a, const Feat& b) { return key(a.off, a.len) < key(b.off, b.len); });
    return true;
}

int EnPosTagger::get_tagdict(const std::string& w) const {
    size_t lo = 0, hi = tagdict_.size();
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        const auto& t = tagdict_[mid];
        int c = std::string((const char*)arena_.data() + t.off, t.len).compare(w);
        if (c < 0) {
            lo = mid + 1;
        } else if (c > 0) {
            hi = mid;
        } else {
            return t.cls;
        }
    }
    return -1;
}

void EnPosTagger::add_feat(const std::string& f, std::vector<int32_t>& scores) const {
    size_t lo = 0, hi = feats_.size();
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        const auto& t = feats_[mid];
        int c = std::string((const char*)arena_.data() + t.off, t.len).compare(f);
        if (c < 0) {
            lo = mid + 1;
        } else if (c > 0) {
            hi = mid;
        } else {
            for (uint32_t k = 0; k < t.nw; k++) {
                const auto& cw = weights_[t.start + k];
                scores[cw.first] += cw.second;
            }
            return;
        }
    }
}

std::vector<std::string> EnPosTagger::tag(const std::vector<std::string>& tokens) const {
    std::vector<std::string> out;
    const size_t n = tokens.size();
    if (n == 0) {
        return out;
    }
    std::vector<std::string> ctx;
    ctx.reserve(n + 4);
    ctx.push_back("-START-");
    ctx.push_back("-START2-");
    for (const auto& t : tokens) {
        ctx.push_back(norm_word(t));
    }
    ctx.push_back("-END-");
    ctx.push_back("-END2-");
    std::string prev = "-START-", prev2 = "-START2-";
    std::vector<int32_t> scores(classes_.size());
    for (size_t j = 0; j < n; j++) {
        std::string tag_str;
        int ci = get_tagdict(tokens[j]);
        if (ci >= 0) {
            tag_str = classes_[(size_t)ci];
        } else {
            std::fill(scores.begin(), scores.end(), 0);
            size_t i = j + 2;
            const std::string &w = ctx[i], &wm1 = ctx[i - 1], &wm2 = ctx[i - 2], &wp1 = ctx[i + 1], &wp2 = ctx[i + 2];
            std::string s0 = suffix3(w);
            std::string sh = word_shape(tokens[j], j == 0);
            add_feat("b", scores);
            add_feat("s0:" + s0, scores);
            add_feat("p0:" + first_char_str(w), scores);
            add_feat("t1:" + prev, scores);
            add_feat("t2:" + prev2, scores);
            add_feat("t12:" + prev + " " + prev2, scores);
            add_feat("w0:" + w, scores);
            add_feat("tw:" + prev + " " + w, scores);
            add_feat("wm1:" + wm1, scores);
            add_feat("sm1:" + suffix3(wm1), scores);
            add_feat("wm2:" + wm2, scores);
            add_feat("wp1:" + wp1, scores);
            add_feat("sp1:" + suffix3(wp1), scores);
            add_feat("wp2:" + wp2, scores);
            add_feat("sh:" + sh, scores);
            add_feat("ts:" + prev + " " + s0, scores);
            add_feat("w-10:" + wm1 + " " + w, scores);
            add_feat("w0+1:" + w + " " + wp1, scores);
            size_t best = 0;
            int32_t best_s = scores[0];
            for (size_t k = 1; k < scores.size(); k++) {
                if (scores[k] > best_s) {
                    best_s = scores[k];
                    best = k;
                }
            }
            tag_str = classes_[best];
        }
        out.push_back(tag_str);
        prev2 = prev;
        prev = tag_str;
    }
    return out;
}

// ============================================================================
// frontend
// ============================================================================

namespace {

const u32 EN_IPA_SYMBOLS = U"AIOQWYabdfhijklmnpstuvwzæðŋɑɒɔəɛɜɡɪɹɾʃʊʌʒʔʤʧˈˌːθᵊᵻ";

bool first_is_alpha(const u32& t) {
    return !t.empty() && pokka_uc::is_alphabetic(t[0]);
}

const char* en_possessive_suffix(const std::string& stem_ipa) {
    u32 u = U(stem_ipa);
    if (u.empty()) {
        return "z";
    }
    switch (u.back()) {
    case U's':
    case U'z':
    case U'ʃ':
    case U'ʒ':
    case U'ʧ':
    case U'ʤ':
        return "ɪz";
    case U'p':
    case U't':
    case U'k':
    case U'f':
    case U'θ':
        return "s";
    default:
        return "z";
    }
}

std::vector<u32> tokenize_latin_items(const u32& s) {
    static const Regex re("\\[[^\\[\\]]+\\]\\(/[^/]+/"
                          "\\)|<[^>\\s]{1,32}>|[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['-][A-Za-zÀ-ÖØ-öø-ÿ]+)*|[^A-Za-zÀ-ÖØ-öø-ÿ\\[<]+|"
                          ".");
    std::vector<u32> out;
    for (const auto& m : re.find_all(s)) {
        out.push_back(m.str(s, 0));
    }
    return out;
}

std::vector<u32> split_on(const u32& s, uint32_t c) {
    std::vector<u32> out;
    size_t i = 0;
    while (true) {
        size_t j = s.find((char32_t)c, i);
        out.push_back(s.substr(i, j == u32::npos ? u32::npos : j - i));
        if (j == u32::npos) {
            break;
        }
        i = j + 1;
    }
    return out;
}

} // namespace

void Frontend::set_tokenizer(std::vector<std::string> tokens, const std::vector<std::string>& merges) {
    tok_.init(std::move(tokens), merges);
}

bool Frontend::set_lexicon(const std::string& which, const uint8_t* blob, size_t n, std::string* err) {
    auto d = std::make_unique<EnDict>();
    if (!d->load_blob(blob, n, err)) {
        return false;
    }
    if (which == "en_us") {
        en_us_ = std::move(d);
    } else if (which == "en_gb") {
        en_gb_ = std::move(d);
    } else {
        *err = "unknown lexicon " + which;
        return false;
    }
    return true;
}

bool Frontend::set_pos_tagger(const uint8_t* data, size_t n, std::string* err) {
    auto p = std::make_unique<EnPosTagger>();
    if (!p->load(data, n, err)) {
        return false;
    }
    pos_ = std::move(p);
    return true;
}

bool Frontend::load_gguf(const std::string& path, std::string* err) {
    GgufFile g;
    if (!read_gguf(path, g, err)) {
        return false;
    }
    auto tk = g.str_arrays.find("pokka.tokenizer.tokens");
    auto mg = g.str_arrays.find("pokka.tokenizer.merges");
    if (tk == g.str_arrays.end() || mg == g.str_arrays.end()) {
        *err = "GGUF lacks pokka.tokenizer.tokens / merges";
        return false;
    }
    set_tokenizer(tk->second, mg->second);
    std::vector<uint8_t> blob;
    for (const char* which : {"en_us", "en_gb"}) {
        if (!read_blob(g, std::string("frontend.lex.") + which, blob, err) ||
            !set_lexicon(which, blob.data(), blob.size(), err)) {
            return false;
        }
    }
    if (!read_blob(g, "frontend.en_pos", blob, err) || !set_pos_tagger(blob.data(), blob.size(), err)) {
        return false;
    }
    return true;
}

const EnDict* Frontend::en_dict(const std::string& variety) const {
    if (variety == "en-GB" || variety == "en-AU") {
        return en_gb_ ? en_gb_.get() : en_us_.get();
    }
    return en_us_.get();
}

bool Frontend::has_resolvable_en_heteronym(const u32& word, const EnDict& lex) const {
    std::string w = S(word);
    u32 low = pokka_uc::to_lower(word);
    const std::string* ipa = lex.ipa(w);
    const HeteronymEntry* het = ipa ? nullptr : lex.heteronym(w);
    if (!ipa && !het && low != word) {
        std::string l = S(low);
        ipa = lex.ipa(l);
        het = ipa ? nullptr : lex.heteronym(l);
    }
    if (ipa) {
        return false;
    }
    if (het) {
        return is_resolvable_heteronym(*het);
    }
    if (ends_with(low, U"'s") && word.size() > 2) {
        return has_resolvable_en_heteronym(word.substr(0, word.size() - 2), lex);
    }
    for (const char32_t* suf : {U"'ll", U"'d", U"'ve"}) {
        u32 sf(suf);
        if (ends_with(low, sf) && word.size() > sf.size()) {
            return has_resolvable_en_heteronym(word.substr(0, word.size() - sf.size()), lex);
        }
    }
    if (contains(word, U'-')) {
        auto parts = split_on(word, '-');
        if (std::all_of(parts.begin(), parts.end(), [](const u32& p) { return !p.empty(); })) {
            for (const auto& p : parts) {
                if (has_resolvable_en_heteronym(p, lex)) {
                    return true;
                }
            }
            return false;
        }
    }
    return false;
}

std::optional<std::string> Frontend::lookup_en_word(const u32& word, const EnDict& lex, const std::string* tag,
                                                    const u32* next_word) const {
    std::string w = S(word);
    u32 low = pokka_uc::to_lower(word);
    const std::string* ipa = lex.ipa(w);
    const HeteronymEntry* het = ipa ? nullptr : lex.heteronym(w);
    if (!ipa && !het && low != word) {
        std::string l = S(low);
        ipa = lex.ipa(l);
        het = ipa ? nullptr : lex.heteronym(l);
    }
    if (ipa) {
        return *ipa;
    }
    if (het) {
        if (!tag) {
            return std::nullopt;
        }
        std::string nw;
        if (next_word) {
            nw = S(*next_word);
        }
        return resolve_en_heteronym(w, *het, *tag, next_word ? &nw : nullptr);
    }
    if (ends_with(low, U"'s") && word.size() > 2) {
        auto stem = lookup_en_word(word.substr(0, word.size() - 2), lex, tag, nullptr);
        if (stem) {
            return *stem + en_possessive_suffix(*stem);
        }
        return std::nullopt;
    }
    const std::pair<const char32_t*, const char*> contr[] = {{U"'ll", "l"}, {U"'d", "d"}, {U"'ve", "v"}};
    for (const auto& sp : contr) {
        u32 sf(sp.first);
        if (ends_with(low, sf) && word.size() > sf.size()) {
            auto stem = lookup_en_word(word.substr(0, word.size() - sf.size()), lex, tag, nullptr);
            if (stem) {
                return *stem + sp.second;
            }
            return std::nullopt;
        }
    }
    if (contains(word, U'-')) {
        auto parts = split_on(word, '-');
        if (std::all_of(parts.begin(), parts.end(), [](const u32& p) { return !p.empty(); })) {
            std::string joined;
            for (size_t i = 0; i < parts.size(); i++) {
                auto ipa_p = lookup_en_word(parts[i], lex, tag, nullptr);
                if (!ipa_p) {
                    return std::nullopt;
                }
                if (i) {
                    joined += " ";
                }
                joined += *ipa_p;
            }
            return joined;
        }
    }
    return std::nullopt;
}

std::vector<int32_t> Frontend::en_ipa_to_ids(const std::string& ipa) const {
    std::vector<int32_t> ids;
    std::vector<int32_t> space;
    bool have_space = false;
    for (uint32_t ch : U(ipa)) {
        if (ch == ' ') {
            if (!have_space) {
                space = tok_.encode_literal(" ");
                have_space = true;
            }
            ids.insert(ids.end(), space.begin(), space.end());
        } else if (contains(EN_IPA_SYMBOLS, ch)) {
            int32_t id = tok_.token_to_id("<en:" + pokka_uc::to_utf8(ch) + ">");
            if (id >= 0) {
                ids.push_back(id);
            }
        }
    }
    return ids;
}

std::vector<int32_t> Frontend::encode_en(const u32& norm, const std::string& variety) const {
    const EnDict* lex = en_dict(variety);
    if (!lex) {
        return tok_.encode_literal(S(norm));
    }
    std::vector<u32> items = tokenize_latin_items(norm);
    const size_t n = items.size();

    bool needs_pos = false;
    for (const auto& tok : items) {
        if (first_is_alpha(tok) && has_resolvable_en_heteronym(tok, *lex)) {
            needs_pos = true;
            break;
        }
    }
    std::vector<std::string> pos_tags;
    std::vector<int64_t> item_to_pos;
    bool have_tags = false;
    if (needs_pos && pos_) {
        std::vector<std::string> pos_tokens;
        item_to_pos.assign(n, -1);
        for (size_t idx = 0; idx < n; idx++) {
            const u32& tok = items[idx];
            if (first_is_alpha(tok)) {
                item_to_pos[idx] = (int64_t)pos_tokens.size();
                pos_tokens.push_back(S(tok));
            } else {
                for (auto ch : tok) {
                    if (!ws(ch)) {
                        pos_tokens.push_back(pokka_uc::to_utf8(ch));
                    }
                }
            }
        }
        pos_tags = pos_->tag(pos_tokens);
        have_tags = true;
    }

    std::vector<int32_t> out;
    std::string lit;
    auto emit_phon = [&](const std::vector<int32_t>& p_ids) {
        if (lit == " ") {
            lit.clear();
            auto sp = tok_.encode_literal(" ");
            out.insert(out.end(), sp.begin(), sp.end());
        } else if (!lit.empty() && lit.back() == ' ') {
            lit.pop_back();
            if (!lit.empty()) {
                auto li = tok_.encode_literal(lit);
                out.insert(out.end(), li.begin(), li.end());
                lit.clear();
            }
            auto sp = tok_.encode_literal(" ");
            out.insert(out.end(), sp.begin(), sp.end());
        } else if (!lit.empty()) {
            auto li = tok_.encode_literal(lit);
            out.insert(out.end(), li.begin(), li.end());
            lit.clear();
        }
        out.insert(out.end(), p_ids.begin(), p_ids.end());
    };

    size_t i = 0;
    while (i < n) {
        const u32& tok = items[i];
        if (first_is_alpha(tok)) {
            bool matched_multi = false;
            for (size_t kw : {(size_t)3, (size_t)2}) {
                size_t end_idx = i + 2 * kw - 1;
                if (end_idx <= n) {
                    bool ok = true;
                    for (size_t j = 1; j < 2 * kw - 1; j += 2) {
                        ok &= items[i + j] == U" ";
                    }
                    for (size_t j = 0; j < 2 * kw - 1; j += 2) {
                        ok &= first_is_alpha(items[i + j]);
                    }
                    if (ok) {
                        u32 phrase;
                        for (size_t j = i; j < end_idx; j++) {
                            phrase += items[j];
                        }
                        auto it = lex->multi().find(S(pokka_uc::to_lower(phrase)));
                        if (it != lex->multi().end()) {
                            emit_phon(en_ipa_to_ids(it->second));
                            i = end_idx;
                            matched_multi = true;
                            break;
                        }
                    }
                }
            }
            if (matched_multi) {
                continue;
            }
            const std::string* tag = nullptr;
            if (have_tags && item_to_pos[i] >= 0) {
                tag = &pos_tags[(size_t)item_to_pos[i]];
            }
            const u32* next_word = nullptr;
            if (i + 2 < n && !items[i + 1].empty() &&
                std::all_of(items[i + 1].begin(), items[i + 1].end(), [](char32_t c) { return ws(c); }) &&
                first_is_alpha(items[i + 2])) {
                next_word = &items[i + 2];
            }
            auto ipa = lookup_en_word(tok, *lex, tag, next_word);
            if (ipa) {
                emit_phon(en_ipa_to_ids(*ipa));
            } else {
                lit += S(tok);
            }
        } else {
            lit += S(tok);
        }
        i++;
    }
    if (!lit.empty()) {
        auto li = tok_.encode_literal(lit);
        out.insert(out.end(), li.begin(), li.end());
    }
    return out;
}

std::string Frontend::normalize(const std::string& language, const std::string& text,
                                const std::string& variety) const {
    if (language == "auto") {
        throw std::runtime_error("pokka frontend: language auto-detection is not ported; pass the language");
    }
    const EnDict* lex = en_dict(variety);
    return normalize_text(
        text, language, [lex](const std::string& w) { return lex != nullptr && lex->contains_key(w); }, variety, false);
}

std::vector<int32_t> Frontend::encode(const std::string& language, const std::string& text,
                                      const std::string& variety) const {
    static const std::set<std::string> special = {"fr", "ru", "ko", "zh", "yue", "ja"};
    if (special.count(language)) {
        throw std::runtime_error("pokka frontend: the '" + language +
                                 "' encoder is not ported yet (stage 1 = English)");
    }
    std::vector<int32_t> ids;
    int32_t lid = tok_.token_to_id("<|lang:" + language + "|>");
    if (lid >= 0) {
        ids.push_back(lid);
    }
    if (!variety.empty()) {
        int32_t vid = tok_.token_to_id("<|var:" + variety + "|>");
        if (vid >= 0) {
            ids.push_back(vid);
        }
    }
    std::string norm = normalize(language, text, variety);
    if (norm.empty()) {
        return ids;
    }
    std::vector<int32_t> body = language == "en" ? encode_en(U(norm), variety) : tok_.encode_literal(norm);
    ids.insert(ids.end(), body.begin(), body.end());
    return ids;
}

std::vector<std::pair<std::string, bool>> Frontend::split_text_for_tts(const std::string& text,
                                                                       const std::string& language,
                                                                       const std::string& variety, size_t max_tokens,
                                                                       size_t min_tokens) const {
    return split_text(text, max_tokens, true, min_tokens,
                      [&](const std::string& s) { return encode(language, s, variety).size(); });
}

// ============================================================================
// chunking.rs
// ============================================================================

size_t default_max_tokens(const std::string& language) {
    return language == "yue" ? 110 : 280;
}

namespace {

std::vector<u32> sentences(const u32& text) {
    static const Regex abbrev("(?:^|[\\s(\\[\"“‘])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|Inc|Ltd|Co|No|Fig|Vol|Ch|Sec|"
                              "pp|p|e\\.g|i\\.e|U\\.S|"
                              "U\\.K|Jan|Feb|Mar|Apr|Aug|Sept|Sep|Oct|Nov|Dec|[A-Z])\\.$");
    static const u32 closers = U"”’」』\"')]";
    std::vector<u32> out;
    size_t start = 0;
    for (size_t i = 0; i < text.size(); i++) {
        if (i < start) {
            continue;
        }
        uint32_t c = text[i];
        size_t end = i + 1;
        u32 rest = text.substr(end);
        u32 after = trim_start_matches(rest, closers);
        bool term = c == U'。' || c == U'！' || c == U'？' || c == U'؟' || c == U'।' || c == U'۔';
        if (!term && (c == '.' || c == '!' || c == '?') && !after.empty() && ws(after[0]) &&
            !abbrev.is_match(text.substr(start, end - start))) {
            term = true;
        }
        if (term) {
            size_t next = text.size() - after.size();
            out.push_back(trim(text.substr(start, next - start)));
            start = next;
        }
    }
    if (!trim(text.substr(start)).empty()) {
        out.push_back(trim(text.substr(start)));
    }
    return out;
}

void fit(const u32& text, int level, size_t max, const std::function<size_t(const std::string&)>& count,
         std::vector<u32>& out) {
    if (count(S(text)) <= max || level == 3) {
        out.push_back(text);
        return;
    }
    size_t start = 0, prev = 0;
    for (size_t i = 0; i < text.size(); i++) {
        uint32_t c = text[i];
        size_t end = i + 1;
        bool space = end < text.size() && ws(text[end]);
        bool boundary;
        if (level == 0) {
            boundary = c == U'、' || c == U'，' || c == U'؛' ||
                       (space && (c == ';' || c == ':' || c == ',' || c == U'—' || c == U'–'));
        } else if (level == 1) {
            boundary = space && !ws(c);
        } else {
            boundary = true;
        }
        if (!boundary && end != text.size()) {
            continue;
        }
        if (prev > start && count(S(trim(text.substr(start, end - start)))) > max) {
            fit(trim(text.substr(start, prev - start)), level + 1, max, count, out);
            start = prev;
        }
        prev = end;
    }
    fit(trim(text.substr(start)), level + 1, max, count, out);
}

} // namespace

std::vector<std::pair<std::string, bool>> split_text(const std::string& text_utf8, size_t max, bool by_sentence,
                                                     size_t min,
                                                     const std::function<size_t(const std::string&)>& count) {
    std::vector<std::pair<std::string, bool>> chunks;
    u32 text = U(text_utf8);
    // str::lines(): split on '\n', strip one trailing '\r' per line
    std::vector<u32> lines = split_on(text, '\n');
    if (!lines.empty() && lines.back().empty()) {
        lines.pop_back();
    }
    for (auto& ln : lines) {
        if (!ln.empty() && ln.back() == '\r') {
            ln.pop_back();
        }
        u32 para = trim(ln);
        if (para.empty()) {
            continue;
        }
        if (!chunks.empty()) {
            chunks.back().second = true;
        }
        std::vector<u32> units;
        for (const auto& sent : sentences(para)) {
            fit(sent, 0, max, count, units);
        }
        u32 cur;
        for (const auto& unit : units) {
            if (cur.empty()) {
                cur = unit;
                continue;
            }
            if (!by_sentence || count(S(cur)) < min) {
                u32 combined = cur + U" " + unit;
                if (count(S(combined)) <= max) {
                    cur = combined;
                    continue;
                }
            }
            chunks.emplace_back(S(cur), false);
            cur = unit;
        }
        if (!chunks.empty() && !chunks.back().second) {
            if (by_sentence && count(S(cur)) < min) {
                std::string combined = chunks.back().first + " " + S(cur);
                if (count(combined) <= max) {
                    chunks.back().first = combined;
                    continue;
                }
            }
        }
        if (!cur.empty()) {
            chunks.emplace_back(S(cur), false);
        }
    }
    return chunks;
}

// ============================================================================
// post-processing (frontend.rs)
// ============================================================================

void apply_edge_fade(float* pcm, size_t n, size_t fade_samples) {
    size_t k = std::min(fade_samples, n / 4);
    if (k <= 1) {
        return;
    }
    for (size_t i = 0; i < k; i++) {
        float ramp = 0.5f - 0.5f * std::cos(3.14159265358979323846f * (float)i / (float)(k - 1));
        pcm[i] *= ramp;
        pcm[n - 1 - i] *= ramp;
    }
}

void apply_fade_in(float* pcm, size_t n, size_t fade_samples) {
    size_t k = std::min(fade_samples, n / 4);
    if (k <= 1) {
        return;
    }
    for (size_t i = 0; i < k; i++) {
        float ramp = 0.5f - 0.5f * std::cos(3.14159265358979323846f * (float)i / (float)(k - 1));
        pcm[i] *= ramp;
    }
}

std::vector<float> trim_chunk_silence(const float* pcm, size_t n) {
    const size_t HOP = 240, LEAD_PAD = 720, TRAIL_PAD = 1200;
    const float ABS_THR = 0.005f, REL_THR = 0.015f;
    size_t n_frames = n / HOP;
    if (n_frames == 0) {
        return std::vector<float>(pcm, pcm + n);
    }
    std::vector<float> rms(n_frames);
    float peak = 0.0f;
    for (size_t f = 0; f < n_frames; f++) {
        float s = 0.0f;
        for (size_t j = 0; j < HOP; j++) {
            float x = pcm[f * HOP + j];
            s += x * x;
        }
        float r = std::sqrt(s / (float)HOP);
        peak = std::max(peak, r);
        rms[f] = r;
    }
    float thr = std::max(ABS_THR, peak * REL_THR);
    size_t first = SIZE_MAX, last = 0;
    for (size_t f = 0; f < n_frames; f++) {
        if (rms[f] > thr) {
            if (first == SIZE_MAX) {
                first = f;
            }
            last = f;
        }
    }
    if (first == SIZE_MAX) {
        return std::vector<float>(pcm, pcm + n);
    }
    size_t start = first * HOP >= LEAD_PAD ? first * HOP - LEAD_PAD : 0;
    size_t end = std::min((last + 1) * HOP + TRAIL_PAD, n);
    if (start >= end) {
        return std::vector<float>(pcm, pcm + n);
    }
    return std::vector<float>(pcm + start, pcm + end);
}

} // namespace pokka_fe
