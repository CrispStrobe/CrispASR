// pokka_ja.h -- Japanese text frontend for Pokka TTS: the contextual readings upstream obtains from
// pyopenjtalk-plus 0.4.1.post11 (pokka/frontend/cjk.py openjtalk_tokens), ported to C++ on top of the vendored
// Open JTalk 1.11 text analysis (third_party/open_jtalk, the same snapshot pyopenjtalk-plus ships).
//
// Pipeline (pyopenjtalk/__init__.py extract_fullcontext -> run_frontend -> make_label, openjtalk.pyx):
//   text -> text2mecab -> MeCab (bundled NAIST-JDIC based dictionary) -> symbol / numeral-space handling
//        -> mecab2njd -> njd_set_pronunciation -> [unknown katakana restore] -> pre-chaining rules
//        -> njd_set_digit -> accent phrase / accent type / unvoiced vowel / long vowel -> post-processing
//        -> njd2jpcommon -> full-context labels -> Pokka <ja:カナ> / <ja:↓> / <ja:/> tokens (cjk.py)
// Parity target: pyopenjtalk.extract_fullcontext(span) with its defaults -- Sudachi (SudachiPy 0.7.0 +
// sudachidict_core, ported in pokka_ja_sudachi.*) when load_sudachi() was given the dictionary, else
// use_sudachi_kanji_yomi=False. Checked span by span against oracle dumps (tools/pokka_ja_parity.py).
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace pokka_ja {

// pyopenjtalk NJDFeature (UTF-8 strings; "*" where Open JTalk has no data).
struct Feature {
    std::string string, pos, pos_group1, pos_group2, pos_group3, ctype, cform, orig, read, pron;
    int acc = 0, mora_size = 0;
    std::string chain_rule;
    int chain_flag = -1;
    bool is_reading_protected = false, is_reading_rewritten = false;
    long uid = -1; // identity across passes (Python compares dict objects with id())
};

// Post-processing passes, in pyopenjtalk-plus order. A pass in Options::skip behaves as identity (used to verify
// the port pass by pass against an oracle with the same passes disabled; production uses an empty set).
struct Options {
    std::vector<std::string> skip;
};

class Analyzer {
public:
    Analyzer();
    ~Analyzer();
    Analyzer(const Analyzer&) = delete;
    Analyzer& operator=(const Analyzer&) = delete;

    // dict_dir: the compiled Open JTalk / MeCab dictionary (sys.dic, matrix.bin, char.bin, unk.dic, ...).
    bool load(const std::string& dict_dir, std::string* err);
    bool loaded() const;
    // Optional Sudachi (pokka_ja_sudachi.h: system.dic + char.def / unk.def / rewrite.def). With it the frontend is
    // pyopenjtalk-plus's default (use_sudachi_kanji_yomi=True, Sudachi word readings for unknown kanji);
    // without it, use_sudachi_kanji_yomi=False and Unihan-only unknown kanji.
    bool load_sudachi(const std::string& dir, std::string* err);
    bool has_sudachi() const;

    // openjtalk.pyx OpenJTalk._run_mecab: MeCab feature strings ("記号,空白" removed, numeral-space boundaries).
    std::vector<std::string> run_mecab(const std::string& text);
    // openjtalk.pyx OpenJTalk._run_njd_from_mecab.
    std::vector<Feature> run_njd_from_mecab(const std::vector<std::string>& mecab_features,
                                            bool restore_unknown_katakana, bool modify_numeral_reading);
    // pyopenjtalk.run_frontend(text, use_vanilla=...) without Sudachi / marine / tsqyomi / user dictionaries.
    std::vector<Feature> run_frontend(const std::string& text, bool use_vanilla, const Options& opt = {});
    // openjtalk.pyx OpenJTalk.make_label.
    std::vector<std::string> make_label(const std::vector<Feature>& features);
    // openjtalk.pyx OpenJTalk.set_unvoiced_vowel.
    std::vector<Feature> set_unvoiced_vowel(const std::vector<Feature>& features);

    // pokka/frontend/cjk.py openjtalk_tokens: "<ja:..>" token strings for one Japanese span.
    std::vector<std::string> tokens(const std::string& span, bool use_vanilla = false, const Options& opt = {});

private:
    void process_odori_features(std::vector<Feature>& features); // utils.py, needs re-analysis
    struct Impl;
    std::unique_ptr<Impl> d_;
};

// Post-processing passes of pyopenjtalk-plus not ported yet (identity); empty once the port is complete.
std::vector<std::string> unported_passes();

// pokka/frontend/cjk.py fullcontext_tokens (throws std::out_of_range on an unmapped mora, like the KeyError).
std::vector<std::string> fullcontext_tokens(const std::vector<std::string>& labels);
// pokka/frontend/cjk.py _kana_tokens.
std::vector<std::string> kana_tokens(const std::string& reading);

} // namespace pokka_ja
