// src/core/bpe.h — shared GPT-2 byte-level BPE tokenizer.
//
// Replaces the per-model copies of the same byte_encoder + bytes_to_unicode
// + bpe_one + tokenize loop that qwen3_asr.cpp and granite_speech.cpp each
// have. Both models use the OpenAI GPT-2 byte-level BPE family
// (vocab.json + merges.txt loaded into the GGUF as
// `tokenizer.ggml.tokens` + `tokenizer.ggml.merges`), so the encode side
// is identical down to the byte-permutation table and the greedy
// lowest-rank merge loop.
//
// The decode side (id -> text) lives in each model already because the
// merging-space → utf-8 conversion can in principle differ between
// tokenizers; this header only covers encode for now.
//
// Header-only: each consumer compiles its own copy. The byte_encoder
// table and the per-call BPE merge work are tiny enough that the
// indirection cost of a function-pointer interface isn't worth it.

#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdio>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

#include "unicode_categ.h"

namespace core_bpe {

// GPT-2 byte → unicode codepoint table. Built lazily on first call.
// Maps each of the 256 raw bytes to a printable unicode codepoint that
// can survive a roundtrip through json/utf-8 layers. Standard
// definition from `bytes_to_unicode()` in OpenAI's GPT-2 tokenizer.
inline const std::vector<int>& byte_encoder() {
    static std::vector<int> bs(256, 0);
    static bool initialized = false;
    if (initialized)
        return bs;
    std::vector<int> printable;
    for (int b = 0x21; b <= 0x7e; b++)
        printable.push_back(b);
    for (int b = 0xa1; b <= 0xac; b++)
        printable.push_back(b);
    for (int b = 0xae; b <= 0xff; b++)
        printable.push_back(b);
    int next_extra = 256;
    for (int b = 0; b < 256; b++) {
        bool is_printable = false;
        for (int p : printable)
            if (p == b) {
                is_printable = true;
                break;
            }
        if (is_printable)
            bs[b] = b;
        else
            bs[b] = next_extra++;
    }
    initialized = true;
    return bs;
}

// Encode a single Unicode codepoint as a UTF-8 byte sequence.
inline void utf8_encode(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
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

// Apply the byte→unicode encoder to a raw byte buffer. Each input byte
// becomes one Unicode codepoint via the GPT-2 byte_encoder() map, then
// is encoded as UTF-8.
inline std::string bytes_to_unicode(const char* bytes, size_t n) {
    auto& enc = byte_encoder();
    std::string out;
    out.reserve(n);
    for (size_t i = 0; i < n; i++) {
        utf8_encode((uint32_t)enc[(unsigned char)bytes[i]], out);
    }
    return out;
}

// Greedy lowest-rank BPE merge for a single byte-encoded pre-token.
// Appends the resulting vocab IDs to `out`. When merge_rank is empty
// (older converter that didn't write tokenizer.ggml.merges), only
// complete-token vocab lookups work — sub-words fall back to per-byte.
//
// Symbol identity check uses string concatenation with a literal space
// separator ("left right") to match the textual representation in the
// merges table.
inline void bpe_one(const std::unordered_map<std::string, int32_t>& token_to_id,
                    const std::unordered_map<std::string, int32_t>& merge_rank, const std::string& word,
                    std::vector<int32_t>& out) {
    if (word.empty())
        return;

    // Split into UTF-8 codepoint substrings — each codepoint is one symbol.
    std::vector<std::string> symbols;
    {
        size_t i = 0;
        while (i < word.size()) {
            unsigned char c = (unsigned char)word[i];
            size_t len;
            if (c < 0x80)
                len = 1;
            else if ((c & 0xE0) == 0xC0)
                len = 2;
            else if ((c & 0xF0) == 0xE0)
                len = 3;
            else if ((c & 0xF8) == 0xF0)
                len = 4;
            else
                len = 1;
            if (i + len > word.size())
                len = 1;
            symbols.emplace_back(word, i, len);
            i += len;
        }
    }
    if (symbols.empty())
        return;

    if (!merge_rank.empty()) {
        const int max_iter = (int)symbols.size();
        for (int iter = 0; iter < max_iter && symbols.size() >= 2; iter++) {
            int best_i = -1;
            int best_rank = INT_MAX;
            for (size_t k = 0; k + 1 < symbols.size(); k++) {
                std::string pair = symbols[k] + " " + symbols[k + 1];
                auto it = merge_rank.find(pair);
                if (it != merge_rank.end() && (int)it->second < best_rank) {
                    best_rank = it->second;
                    best_i = (int)k;
                }
            }
            if (best_i < 0)
                break;
            symbols[best_i] += symbols[best_i + 1];
            symbols.erase(symbols.begin() + best_i + 1);
        }
    }

    for (const auto& s : symbols) {
        auto it = token_to_id.find(s);
        if (it != token_to_id.end()) {
            out.push_back(it->second);
        } else {
            // Per-byte fallback: split into individual codepoints.
            size_t i = 0;
            while (i < s.size()) {
                unsigned char c = (unsigned char)s[i];
                size_t len;
                if (c < 0x80)
                    len = 1;
                else if ((c & 0xE0) == 0xC0)
                    len = 2;
                else if ((c & 0xF0) == 0xE0)
                    len = 3;
                else if ((c & 0xF8) == 0xF0)
                    len = 4;
                else
                    len = 1;
                std::string single(s, i, len);
                auto jt = token_to_id.find(single);
                if (jt != token_to_id.end())
                    out.push_back(jt->second);
                i += len;
            }
        }
    }
}

// The merges of a vocabulary whose ids are in the order in which BPE training made the tokens, for files that lack
// tokenizer.ggml.merges: a token's merge is the pair that is left when its symbols are merged by all older tokens. Same
// text form as the merges table, in the order of their rank. Tokens listed in another order (LFM2 has its runs of line
// breaks and spaces the other way round) and special tokens end in no pair and are left out.
inline std::vector<std::string> merges_from_vocab(const std::vector<std::string>& vocab,
                                                  const std::unordered_map<std::string, int32_t>& token_to_id) {
    std::vector<std::string> merges;
    std::vector<std::string> symbols;
    for (int32_t id = 0; id < (int32_t)vocab.size(); id++) {
        const std::string& token = vocab[(size_t)id];
        symbols.clear();
        for (size_t i = 0; i < token.size();) {
            const unsigned char c = (unsigned char)token[i];
            size_t len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
            len = std::min(len, token.size() - i);
            symbols.emplace_back(token, i, len);
            i += len;
        }
        while (symbols.size() > 2) {
            int32_t best = id;
            size_t best_i = 0;
            for (size_t k = 0; k + 1 < symbols.size(); k++) {
                auto it = token_to_id.find(symbols[k] + symbols[k + 1]);
                if (it != token_to_id.end() && it->second < best) {
                    best = it->second;
                    best_i = k;
                }
            }
            if (best == id)
                break;
            symbols[best_i] += symbols[best_i + 1];
            symbols.erase(symbols.begin() + (std::ptrdiff_t)best_i + 1);
        }
        if (symbols.size() == 2)
            merges.push_back(symbols[0] + " " + symbols[1]);
    }
    return merges;
}

// Inverse of byte_encoder(): codepoint → original byte. Built lazily on
// first call. The forward map sends each of the 256 raw bytes to a
// printable Unicode codepoint; this reverses it. Codepoints not in the
// table (e.g. real Unicode in synthesised text) are skipped.
inline const std::unordered_map<uint32_t, uint8_t>& byte_decoder() {
    static std::unordered_map<uint32_t, uint8_t> table;
    static bool initialized = false;
    if (initialized)
        return table;
    auto& enc = byte_encoder();
    table.reserve(256);
    for (int b = 0; b < 256; b++) {
        table[(uint32_t)enc[b]] = (uint8_t)b;
    }
    initialized = true;
    return table;
}

// Decode one BPE token's textual form (a UTF-8 string of byte-encoded
// codepoints) back to the raw byte sequence it represents. Codepoints
// that don't appear in the byte_decoder() map are skipped silently —
// this matches HuggingFace's `errors="replace"` decode behaviour for
// the "didn't see this in training" tail.
inline std::string token_bytes_to_utf8(const std::string& token) {
    auto& dec = byte_decoder();
    std::string out;
    out.reserve(token.size());
    size_t i = 0;
    while (i < token.size()) {
        unsigned char c = (unsigned char)token[i];
        uint32_t cp;
        size_t len;
        if (c < 0x80) {
            cp = c;
            len = 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < token.size()) {
            cp = ((c & 0x1F) << 6) | ((unsigned char)token[i + 1] & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < token.size()) {
            cp =
                ((c & 0x0F) << 12) | (((unsigned char)token[i + 1] & 0x3F) << 6) | ((unsigned char)token[i + 2] & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < token.size()) {
            cp = ((c & 0x07) << 18) | (((unsigned char)token[i + 1] & 0x3F) << 12) |
                 (((unsigned char)token[i + 2] & 0x3F) << 6) | ((unsigned char)token[i + 3] & 0x3F);
            len = 4;
        } else {
            i++;
            continue;
        }
        i += len;
        auto it = dec.find(cp);
        if (it != dec.end())
            out.push_back((char)it->second);
    }
    return out;
}

// Decode a sequence of BPE token IDs to a UTF-8 string. Pass an
// id_to_token vector (the GGUF `tokenizer.ggml.tokens` table) and the
// id sequence; out-of-range / negative IDs are silently skipped (the
// caller is responsible for special-token filtering).
inline std::string detokenize(const std::vector<std::string>& id_to_token, const int32_t* ids, size_t n) {
    std::string out;
    out.reserve(n * 4);
    for (size_t i = 0; i < n; i++) {
        int32_t id = ids[i];
        if (id < 0 || (size_t)id >= id_to_token.size())
            continue;
        out += token_bytes_to_utf8(id_to_token[(size_t)id]);
    }
    return out;
}

// Whitespace-split pre-tokenizer + BPE merge pass for arbitrary text.
// Pre-tokenization: collect runs of non-whitespace, prepend a leading
// space to all but the first run (matches GPT-2's "treat space as part
// of the token" convention), byte-encode each run, then BPE-merge it.
//
// This is the simple pre-tokenizer good for prompt fragments. Models
// that need full GPT-2 regex pre-tokenization (with letter / number /
// punctuation runs split separately) should call bpe_one directly.
inline std::vector<int32_t> tokenize_simple(const std::unordered_map<std::string, int32_t>& token_to_id,
                                            const std::unordered_map<std::string, int32_t>& merge_rank,
                                            const std::string& text) {
    std::vector<int32_t> result;
    size_t i = 0;
    bool first = true;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n'))
            i++;
        if (i >= text.size())
            break;
        size_t j = i;
        while (j < text.size() && text[j] != ' ' && text[j] != '\t' && text[j] != '\n')
            j++;
        std::string word = text.substr(i, j - i);
        if (!first)
            word = std::string(" ") + word;
        first = false;
        std::string encoded = bytes_to_unicode(word.data(), word.size());
        bpe_one(token_to_id, merge_rank, encoded, result);
        i = j;
    }
    return result;
}

// SentencePiece-style BPE, as Gemma / T5Gemma2 use it. NOT the GPT-2
// byte-level scheme that tokenize_simple() implements.
//
// The two differ at the very first step and therefore everywhere after it:
//
//   GPT-2 (tokenize_simple): whitespace-split, prepend " " to later words,
//       then map every raw byte through bytes_to_unicode() before merging.
//   SentencePiece BPE (here): replace each space with U+2581 (▁), NO byte
//       encoding at all, then merge across the WHOLE string — word boundaries
//       are carried by the ▁ marker, not by splitting.
//
// tokenizer.json for Gemma states this directly:
//   normalizer    {"type":"Replace","pattern":{"String":" "},"content":"▁"}
//   model.type    "BPE", byte_fallback true, 514906 merges
//
// Verified against the Breeze TTS 2 reference fixture (#412): this algorithm
// reproduces the oracle's prompt segment 0 exactly, 27 ids for 27, where
// tokenize_simple() inflated the same text from 39 true tokens to about 69.
//
// One known deviation, benign for these vocabularies: Gemma's byte_fallback
// emits "<0xXX>" tokens for anything outside the vocab, while bpe_one() falls
// back to per-codepoint lookup. A 262k-entry vocab covers essentially every
// codepoint, so the paths coincide in practice; text that exercises the
// difference would be text the model has no embedding for either way.
inline std::vector<int32_t> tokenize_spm_bpe(const std::unordered_map<std::string, int32_t>& token_to_id,
                                             const std::unordered_map<std::string, int32_t>& merge_rank,
                                             const std::string& text) {
    std::vector<int32_t> result;
    if (text.empty())
        return result;
    std::string norm;
    norm.reserve(text.size() + text.size() / 4);
    for (char ch : text) {
        if (ch == ' ')
            norm += "\xe2\x96\x81"; // U+2581 LOWER ONE EIGHTH BLOCK
        else
            norm.push_back(ch);
    }
    bpe_one(token_to_id, merge_rank, norm, result);
    return result;
}

// The same tokenizer for a GGUF without a merge list. SentencePiece numbers its
// pieces in merge order, so the id of the joined piece is the rank of the merge.
// Unknown characters become their "<0xXX>" byte tokens, as in the original.
inline std::vector<int32_t> tokenize_spm_vocab(const std::unordered_map<std::string, int32_t>& token_to_id,
                                               const std::string& text) {
    std::string norm;
    norm.reserve(text.size() + text.size() / 4);
    for (char ch : text) {
        if (ch == ' ')
            norm += "\xe2\x96\x81"; // U+2581
        else
            norm.push_back(ch);
    }

    struct sym {
        size_t pos, len;
        int prev, next;
    };
    std::vector<sym> syms;
    for (size_t i = 0; i < norm.size();) {
        const size_t pos = i;
        core_unicode::utf8_next(norm.data(), norm.size(), i);
        syms.push_back({pos, i - pos, (int)syms.size() - 1, (int)syms.size() + 1});
    }
    if (syms.empty())
        return {};
    syms.back().next = -1;

    struct merge {
        int32_t id;
        int left, right;
        size_t len;
        bool operator<(const merge& o) const { return id != o.id ? id > o.id : left > o.left; }
    };
    std::priority_queue<merge> queue;
    auto offer = [&](int left, int right) {
        if (left < 0 || right < 0)
            return;
        const size_t len = syms[left].len + syms[right].len;
        auto it = token_to_id.find(norm.substr(syms[left].pos, len));
        if (it != token_to_id.end())
            queue.push({it->second, left, right, len});
    };
    for (int i = 0; i + 1 < (int)syms.size(); i++)
        offer(i, i + 1);
    while (!queue.empty()) {
        const merge m = queue.top();
        queue.pop();
        sym& l = syms[m.left];
        sym& r = syms[m.right];
        if (l.len == 0 || r.len == 0 || l.len + r.len != m.len)
            continue; // one side has been merged since
        l.len = m.len;
        r.len = 0;
        l.next = r.next;
        if (r.next >= 0)
            syms[r.next].prev = m.left;
        offer(l.prev, m.left);
        offer(m.left, l.next);
    }

    std::vector<int32_t> ids;
    for (int i = 0; i >= 0; i = syms[i].next) {
        auto it = token_to_id.find(norm.substr(syms[i].pos, syms[i].len));
        if (it != token_to_id.end()) {
            ids.push_back(it->second);
            continue;
        }
        for (size_t k = 0; k < syms[i].len; k++) {
            char name[8];
            std::snprintf(name, sizeof(name), "<0x%02X>", (unsigned char)norm[syms[i].pos + k]);
            auto byte = token_to_id.find(name);
            if (byte != token_to_id.end())
                ids.push_back(byte->second);
        }
    }
    return ids;
}

// Qwen2/3's pre-tokenizer regex over Unicode codepoints:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// max_digit_run: Qwen's \p{N} takes one digit (1); the Llama-3 regex, which
// granite-4 and LFM use too, is \p{N}{1,3} (3). Otherwise the two are the same.
// The tokenizer's NFC step is not applied here.
inline std::vector<std::string> qwen_pretokenize(const std::string& text, int max_digit_run = 1) {
    struct sym {
        size_t pos;
        uint32_t cp;
        uint8_t cat;
    };
    std::vector<sym> cps;
    cps.reserve(text.size() + 1);
    for (size_t i = 0; i < text.size();) {
        const size_t pos = i;
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
        cps.push_back({pos, cp, core_unicode::category(cp)});
    }
    const size_t n = cps.size();
    cps.push_back({text.size(), 0, core_unicode::CAT_C});

    auto letter = [&](size_t k) { return k < n && core_unicode::is_letter(cps[k].cat); };
    auto number = [&](size_t k) { return k < n && core_unicode::is_number(cps[k].cat); };
    auto space = [&](size_t k) { return k < n && core_unicode::is_space(cps[k].cat); };
    auto newline = [&](size_t k) { return k < n && (cps[k].cp == '\r' || cps[k].cp == '\n'); };
    auto lower = [&](size_t k) { return k < n && cps[k].cp < 0x80 ? std::tolower((int)cps[k].cp) : 0; };

    std::vector<std::string> out;
    size_t i = 0;
    auto take = [&](size_t end) {
        out.push_back(text.substr(cps[i].pos, cps[end].pos - cps[i].pos));
        i = end;
    };
    while (i < n) {
        if (cps[i].cp == '\'') {
            const int a = lower(i + 1), b = lower(i + 2);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') {
                take(i + 2);
                continue;
            }
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
                take(i + 3);
                continue;
            }
        }
        size_t j = i;
        if (!newline(j) && !letter(j) && !number(j))
            ++j;
        if (letter(j)) {
            while (letter(j))
                ++j;
            take(j);
            continue;
        }
        if (number(i)) {
            for (j = i + 1; number(j) && j - i < (size_t)max_digit_run;)
                ++j;
            take(j);
            continue;
        }
        j = cps[i].cp == ' ' ? i + 1 : i;
        const size_t punctuation = j;
        while (j < n && !space(j) && !letter(j) && !number(j))
            ++j;
        if (j > punctuation) {
            while (newline(j))
                ++j;
            take(j);
            continue;
        }
        // Only whitespace is left: up to its last newline, else all but the last
        // character when a word follows, else all of it.
        size_t last_newline = n;
        for (j = i; space(j); ++j)
            if (newline(j))
                last_newline = j;
        if (last_newline < n)
            take(last_newline + 1);
        else
            take(j < n && j - i >= 2 ? j - 1 : j);
    }
    return out;
}

inline std::vector<int32_t> tokenize_qwen(const std::unordered_map<std::string, int32_t>& token_to_id,
                                          const std::unordered_map<std::string, int32_t>& merge_rank,
                                          const std::string& text, int max_digit_run = 1) {
    std::vector<int32_t> result;
    for (const std::string& pretoken : qwen_pretokenize(text, max_digit_run)) {
        const std::string encoded = bytes_to_unicode(pretoken.data(), pretoken.size());
        bpe_one(token_to_id, merge_rank, encoded, result);
    }
    return result;
}

// GPT-2's pre-tokenizer regex (tokenizers' ByteLevel with use_regex), which the
// Granite 3.x models use:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
inline std::vector<std::string> gpt2_pretokenize(const std::string& text) {
    enum kind { space, letter, number, other };
    std::vector<size_t> pos;
    std::vector<kind> cat;
    for (size_t i = 0; i < text.size();) {
        pos.push_back(i);
        const auto c = core_unicode::category(core_unicode::utf8_next(text.data(), text.size(), i));
        cat.push_back(core_unicode::is_space(c)    ? space
                      : core_unicode::is_letter(c) ? letter
                      : core_unicode::is_number(c) ? number
                                                   : other);
    }
    const size_t n = cat.size();
    pos.push_back(text.size());

    std::vector<std::string> out;
    for (size_t i = 0; i < n;) {
        size_t j = i;
        if (text[pos[i]] == '\'') {
            for (const char* end : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
                const size_t len = std::char_traits<char>::length(end);
                if (text.compare(pos[i], len, end) == 0) {
                    j = i + len;
                    break;
                }
            }
        }
        if (j == i) {
            const size_t word = text[pos[i]] == ' ' ? i + 1 : i;
            if (word < n && cat[word] != space) {
                for (j = word; j < n && cat[j] == cat[word];)
                    j++;
            } else {
                while (j < n && cat[j] == space)
                    j++;
                if (j < n && j - i >= 2) // the last one goes with what follows
                    j--;
            }
        }
        out.push_back(text.substr(pos[i], pos[j] - pos[i]));
        i = j;
    }
    return out;
}

inline std::vector<int32_t> tokenize_gpt2(const std::unordered_map<std::string, int32_t>& token_to_id,
                                          const std::unordered_map<std::string, int32_t>& merge_rank,
                                          const std::string& text) {
    std::vector<int32_t> result;
    for (const std::string& pretoken : gpt2_pretokenize(text)) {
        const std::string encoded = bytes_to_unicode(pretoken.data(), pretoken.size());
        bpe_one(token_to_id, merge_rank, encoded, result);
    }
    return result;
}

// Trims the text and makes every run of spaces, tabs and newlines one space, as tokenize_simple() does.
inline std::string single_spaced(const std::string& text) {
    std::string clean;
    clean.reserve(text.size());
    bool gap = false;
    for (char ch : text) {
        if (ch == ' ' || ch == '\t' || ch == '\n') {
            gap = !clean.empty();
            continue;
        }
        if (gap)
            clean.push_back(' ');
        gap = false;
        clean.push_back(ch);
    }
    return clean;
}

// Text to be spoken, for the Qwen (1) and Llama-3 (3) tokenizers: single_spaced(), then split exactly.
// tokenize_simple() splits on whitespace only, so punctuation and digits merge into the word next to them: other ids
// than the published Llama-3 tokenizer for 1-11 % of news sentences.
inline std::vector<int32_t> tokenize_qwen_text(const std::unordered_map<std::string, int32_t>& token_to_id,
                                               const std::unordered_map<std::string, int32_t>& merge_rank,
                                               const std::string& text, int max_digit_run = 1) {
    return tokenize_qwen(token_to_id, merge_rank, single_spaced(text), max_digit_run);
}

} // namespace core_bpe
