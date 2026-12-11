// SentencePiece tokenization and hotword setup for Cohere Transcribe 2 / Nano.
#pragma once

#include "core/asr_context_bias.h"
#include "core/spm_bpe.h"
#include "core/spm_piece.h"
#include "core/unicode_categ.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cohere_v2_hotwords {

inline constexpr char kSpmWord[] = "\xE2\x96\x81"; // ▁

inline std::string metaspace(const std::string& text) {
    std::string t = kSpmWord;
    for (char ch : text) {
        if (ch == ' ')
            t += kSpmWord;
        else
            t.push_back(ch);
    }
    return t;
}

// "▁G" in "GGUF" can also start ordinary words (#659). Count letters and
// numbers only. Byte fallback pieces spell one byte as several ASCII digits.
inline bool weak_start(const std::string& piece) {
    if (core_spm::byte_piece_value(piece) >= 0)
        return true;
    int n = 0;
    for (size_t i = 0; i < piece.size();) {
        const auto cat = core_unicode::category(core_unicode::utf8_next(piece.data(), piece.size(), i));
        if ((core_unicode::is_letter(cat) || core_unicode::is_number(cat)) && ++n == 2)
            return false;
    }
    return true;
}

inline core_context_bias::Trie build(const std::vector<std::string>& words, const std::vector<std::string>& vocab,
                                     const std::unordered_map<std::string, int32_t>& token_to_id,
                                     const std::unordered_map<std::string, int32_t>& merge_rank) {
    auto tokenize = [&](const std::string& word) {
        return core_spm_bpe::bpe_merge(metaspace(word), token_to_id, merge_rank);
    };
    // Only an explicit "word^weight" adds a completion bonus.
    auto trie = core_context_bias::build_trie(words, tokenize, 0.0f);
    for (const auto& [tid, child] : trie.nodes[0].children)
        trie.nodes[child].weak_start = tid >= 0 && tid < (int)vocab.size() && weak_start(vocab[tid]);
    return trie;
}

} // namespace cohere_v2_hotwords
