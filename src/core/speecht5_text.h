// core/speecht5_text.h: text to SpeechT5's character tokens.
//
// Whitespace is treated as by the original's SentencePiece model: any run of it, line breaks
// included, is one "▁", and there is none at the end. The vocabulary has 81 characters, without
// digits, umlauts or curly quotes. The original turns those into <unk>, which it cannot speak, so
// here they are spelled with characters it knows. What is left after that is not spoken.

#pragma once

#include "core/bert_norm.h"
#include "core/unicode_categ.h"
#include "core/written_text.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace core_speecht5_text {

// Replacement for a character the vocabulary does not have.
inline std::string respell(uint32_t cp) {
    switch (cp) {
    // Two letters rather than one: in German 48 instead of 62 of 102 words were misheard.
    case 0x00E4:
        return "ae";
    case 0x00F6:
        return "oe";
    case 0x00FC:
        return "ue";
    case 0x00C4:
        return "Ae";
    case 0x00D6:
        return "Oe";
    case 0x00DC:
        return "Ue";
    case 0x00DF:
        return "ss";
    default: {
        std::string base = core_written_text::ascii_punctuation(cp);
        if (!base.empty())
            return base;
        // Without its accent.
        core_bert::lower_strip_cp(cp, base);
        return base;
    }
    }
}

// lang: "de" reads numbers in German, anything else in English.
inline std::vector<int32_t> encode(const std::map<std::string, int>& vocab, const std::string& text,
                                   const std::string& lang) {
    const std::string words = core_written_text::read_out(text, lang, "\xe2\x80\x94"); // it knows the em dash

    std::vector<int32_t> ids;
    auto id = [&](const std::string& piece) {
        auto it = vocab.find(piece);
        return it == vocab.end() ? -1 : it->second;
    };
    const int space = id("\xe2\x96\x81"); // "▁"
    bool pending_space = true;
    auto add = [&](const std::string& piece) {
        if (piece == " " || (piece.size() == 1 && piece[0] >= '\t' && piece[0] <= '\r')) {
            pending_space = true;
            return true;
        }
        const int t = id(piece);
        if (t < 0)
            return false;
        if (pending_space && space >= 0)
            ids.push_back(space);
        pending_space = false;
        ids.push_back(t);
        return true;
    };
    for (size_t i = 0; i < words.size();) {
        const size_t start = i;
        const uint32_t cp = core_unicode::utf8_next(words.data(), words.size(), i);
        if (add(words.substr(start, i - start)))
            continue;
        const std::string other = respell(cp);
        for (size_t k = 0; k < other.size();) {
            const size_t from = k;
            core_unicode::utf8_next(other.data(), other.size(), k);
            add(other.substr(from, k - from));
        }
    }
    const int eos = id("</s>");
    if (eos >= 0)
        ids.push_back(eos);
    return ids;
}

} // namespace core_speecht5_text
