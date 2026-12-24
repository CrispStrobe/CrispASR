// pokka_ja_sudachi.h -- the part of Sudachi that pyopenjtalk-plus uses: SudachiPy 0.7.0 (sudachi.rs) split mode C
// tokenization with sudachidict_core, returning each morpheme's surface and reading_form.
//
// pyopenjtalk-plus calls Sudachi in two places (utils.py sudachi_analyze -> modify_kanji_yomi: readings of the
// multi-reading kanji; _unknown_kanji.py: word readings for kanji Open JTalk cannot read), always through
// SudachiPy's default configuration (sudachipy/resources/sudachi.json):
//   input text plugins  DefaultInputTextPlugin (rewrite.def + per-character NFKC / lowercase),
//                       ProlongedSoundMarkPlugin, IgnoreYomiganaPlugin
//   OOV providers       MeCabOovPlugin (char.def / unk.def), SimpleOovPlugin
//   path rewrite        JoinNumericPlugin (enableNormalize), JoinKatakanaOovPlugin (minLength 3)
// Ported line by line from sudachi.rs (sudachipy-0.7.0 sdist, Apache-2.0): dic/description.rs (block format),
// dic/lexicon/trie.rs (double array), dic/word_info/*, input_text/buffer*.rs, analysis/{lattice,stateful_tokenizer,
// node}.rs, plugin/**. Only what surface() / reading_form() of mode C depends on.
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace pokka_ja {

struct SudachiMorpheme {
    std::string surface; // slice of the original text (Morpheme.surface())
    std::string reading; // Morpheme.reading_form()
};

class Sudachi {
public:
    Sudachi();
    ~Sudachi();
    Sudachi(const Sudachi&) = delete;
    Sudachi& operator=(const Sudachi&) = delete;

    // dir holds system.dic (sudachidict_core) and SudachiPy's char.def, unk.def and rewrite.def.
    bool load(const std::string& dir, std::string* err);
    bool loaded() const;

    // Tokenizer.tokenize(text, SplitMode.C). Throws std::runtime_error where SudachiPy raises.
    std::vector<SudachiMorpheme> tokenize(const std::string& text) const;

    // The normalized input the lattice is built on (TextNormalizer(dictionary).normalize), for tests.
    std::string normalize(const std::string& text) const;

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

} // namespace pokka_ja
