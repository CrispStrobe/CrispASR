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

#include <climits>
#include <cctype>
#include <cstdint>
#include <cstring>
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

// Qwen2/3's GPT-2 regex pre-tokenizer, with non-ASCII UTF-8 bytes kept in
// letter runs. Unlike tokenize_simple(), this preserves terminal newlines and
// splits punctuation/digits exactly where Qwen's tokenizer does.
// max_digit_run: Qwen's \p{N} takes one digit (1); the Llama-3 regex that
// granite-4 uses is \p{N}{1,3} (3). Otherwise the two patterns are the same.
inline std::vector<std::string> qwen_pretokenize(const std::string& text, int max_digit_run = 1) {
    std::vector<std::string> out;
    const size_t n = text.size();
    auto is_letter = [](unsigned char c) { return std::isalpha(c) != 0 || c >= 0x80; };
    auto is_digit = [](unsigned char c) { return std::isdigit(c) != 0; };
    auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
    auto is_nl = [](unsigned char c) { return c == '\r' || c == '\n'; };
    size_t i = 0;
    while (i < n) {
        const unsigned char c = (unsigned char)text[i];
        if (c == '\'' && i + 1 < n) {
            static const char* contractions[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
            bool matched = false;
            for (const char* contraction : contractions) {
                const size_t len = std::strlen(contraction);
                if (i + len > n)
                    continue;
                bool equal = true;
                for (size_t k = 0; k < len; ++k) {
                    if (std::tolower((unsigned char)text[i + k]) != std::tolower((unsigned char)contraction[k])) {
                        equal = false;
                        break;
                    }
                }
                if (equal) {
                    out.push_back(text.substr(i, len));
                    i += len;
                    matched = true;
                    break;
                }
            }
            if (matched)
                continue;
        }
        {
            size_t j = i;
            if (j < n && !is_nl((unsigned char)text[j]) && !is_letter((unsigned char)text[j]) &&
                !is_digit((unsigned char)text[j]))
                ++j;
            if (j < n && is_letter((unsigned char)text[j])) {
                while (j < n && is_letter((unsigned char)text[j]))
                    ++j;
                out.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }
        if (is_digit(c)) {
            size_t j = i + 1;
            while (j < n && (int)(j - i) < max_digit_run && is_digit((unsigned char)text[j]))
                ++j;
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        {
            size_t j = i;
            if (text[j] == ' ')
                ++j;
            const size_t punctuation_start = j;
            while (j < n && !is_space((unsigned char)text[j]) && !is_letter((unsigned char)text[j]) &&
                   !is_digit((unsigned char)text[j]))
                ++j;
            if (j > punctuation_start) {
                while (j < n && is_nl((unsigned char)text[j]))
                    ++j;
                out.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }
        {
            size_t j = i;
            while (j < n && is_space((unsigned char)text[j]) && !is_nl((unsigned char)text[j]))
                ++j;
            if (j < n && is_nl((unsigned char)text[j])) {
                while (j < n && is_nl((unsigned char)text[j]))
                    ++j;
                out.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }
        if (is_space(c)) {
            size_t j = i;
            while (j < n && is_space((unsigned char)text[j]))
                ++j;
            // \s+(?!\S): a whitespace run followed by a non-space leaves its last
            // space to the next piece ("  these" -> " ", " these"), as the
            // Qwen2 / Llama-3 regex does. A lone space before a digit stays alone.
            if (j < n && j - i >= 2)
                --j;
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        out.push_back(text.substr(i, 1));
        ++i;
    }
    return out;
}

// Qwen2/3's pre-tokenizer regex over Unicode codepoints:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// qwen_pretokenize() above counts every non-ASCII byte as a letter, which joins
// CJK and typographic punctuation, full-width digits and combining marks to the
// word before them. The tokenizer's NFC step is not applied here.
inline std::vector<std::string> qwen_pretokenize_unicode(const std::string& text) {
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
            take(i + 1);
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

} // namespace core_bpe
