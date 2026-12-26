// core/speecht5_text.h: text to SpeechT5's character tokens.
//
// Whitespace is treated as by the original's SentencePiece model: any run of it, line breaks
// included, is one "▁", and there is none at the end. The vocabulary has 81 characters, without
// digits, umlauts or curly quotes. The original turns those into <unk>, which it cannot speak, so
// here they are spelled with characters it knows. What is left after that is not spoken.

#pragma once

#include "core/bert_norm.h"
#include "core/num2words_de.h"
#include "core/num2words_en.h"
#include "core/unicode_categ.h"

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
    case 0x2018: // single quotes, low and high
    case 0x2019:
    case 0x201A:
    case 0x201B:
        return "'";
    case 0x201C: // double quotes and guillemets
    case 0x201D:
    case 0x201E:
    case 0x201F:
    case 0x00AB:
    case 0x00BB:
        return "\"";
    case 0x2010: // hyphens and the en dash
    case 0x2011:
    case 0x2013:
        return "-";
    case 0x2026:
        return "...";
    case 0x00A0: // spaces
    case 0x202F:
    case 0x2009:
        return " ";
    default: {
        std::string base; // without its accent
        core_bert::lower_strip_cp(cp, base);
        return base;
    }
    }
}

// lang: "de" reads numbers in German, anything else in English.
inline std::vector<int32_t> encode(const std::map<std::string, int>& vocab, const std::string& text,
                                   const std::string& lang) {
    const std::string words =
        lang.compare(0, 2, "de") == 0 ? core_num2words_de::expand(text) : core_num2words_en::expand(text);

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
