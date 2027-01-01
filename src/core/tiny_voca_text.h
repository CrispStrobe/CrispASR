// src/core/tiny_voca_text.h — Arabic (MSA) + English code-switching front end
// for the Tiny-Voca TTS runtime: text -> phoneme tokens + stress.
//
// A C++ port of tiny_voca/text.py + tiny_voca/arabic_frontend.py +
// tiny_voca/numbers.py (Apache-2.0, oddadmix/tiny-voca-arabic-code-switching),
// with two differences that are documented in docs/tts.md:
//   * Arabic vowelization: the reference pipeline runs the neural CATT
//     diacritizer (catt-tashkeel ONNX). The C++ runtime has no neural
//     diacritizer; words are looked up in a CATT-derived glossary baked into
//     the GGUF (`tiny_voca.ar_glossary`), with a prefix/suffix split and a
//     vowel-default rule for words the glossary lacks. Text that already
//     carries diacritics is passed through and runs the same MSA rules as the
//     reference, so pre-vowelled input reproduces the reference tokens.
//   * English: the bundled dizione lexicon (CMUdict-derived, already converted
//     to the 86-symbol inventory) is looked up directly. OOV words fall back
//     to letter names and a small suffix rule instead of dizione's neural G2P
//     model and sentence-level rules.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tiny_voca_text {

struct Lexicon {
    std::vector<std::string> symbols;
    std::unordered_map<std::string, int> symbol_to_id;
    // Lower-case English word -> (phone symbol, stress 0/1/2).
    std::unordered_map<std::string, std::vector<std::pair<std::string, int>>> en;
    // Bare (marks stripped) Arabic word -> vowelled word from CATT.
    std::unordered_map<std::string, std::string> ar;
    std::vector<uint8_t> is_phone; // by symbol id
    std::vector<uint8_t> is_vowel; // by symbol id
    std::vector<uint8_t> is_long;  // Arabic long vowels aː iː uː ɑː

    void finalize();
    int id(const std::string& symbol) const;
    bool phone(const std::string& s) const;
};

// Parse the GGUF string blobs. Each line "key<TAB>value"; malformed lines and
// symbols outside the inventory are skipped (returns the kept count).
size_t parse_english_lexicon(const std::string& blob, Lexicon& lex);
size_t parse_arabic_glossary(const std::string& blob, Lexicon& lex);

struct Phonemized {
    std::vector<std::string> symbols;
    std::vector<int32_t> ids;
    std::vector<int32_t> stress;
    std::vector<int32_t> optional;
    std::vector<std::string> unknown;
    std::vector<std::string> diacritized;
};

// text -> tokens. Returns false with `err` set when the text has nothing to
// pronounce (or is empty).
bool phonemize(const Lexicon& lex, const std::string& text, Phonemized& out, std::string& err);

// Exposed for tests: heuristic CATT-style vowelization of an Arabic phrase
// using the glossary (already-vowelled words pass through unchanged).
std::string diacritize_phrase(const Lexicon& lex, const std::string& phrase);

} // namespace tiny_voca_text
