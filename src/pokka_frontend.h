// pokka_frontend.h -- Pokka TTS text frontend (C++ port of bgub/pokka rust/pokka-core, normalizer 5.0.2).
//
// Stage 1 scope: English (en-US / en-GB / en-AU). Ported line by line from
//   rust/pokka-core/src/normalizer/{mod,common,en}.rs  -> clean_text / normalize_text
//   rust/pokka-core/src/frontend.rs                     -> BPE tokenizer, EN lexicon routing, encode()
//   rust/pokka-core/src/pos_tagger.rs                   -> averaged-perceptron POS tagger + heteronyms
//   rust/pokka-core/src/chunking.rs                     -> split_text_for_tts
//   frontend.rs trim_chunk_silence / apply_edge_fade    -> long-text post-processing
// The oracle is pokka._native (pokka-tts 1.0.5), which runs that same Rust code: token-id parity is
// checked by tools/pokka_frontend_parity.py over tests/data/pokka_en_corpus.txt.
//
// Assets come from a "pokka" GGUF (models/convert-pokka-to-gguf.py, or its --frontend-only output):
// pokka.tokenizer.{tokens,merges}, tensors frontend.lex.en_us / frontend.lex.en_gb / frontend.en_pos.
// Text processing only -- no ggml graph code.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pokka_fe {

constexpr const char* NORMALIZER_VERSION = "5.0.2";

// ---- normalizer (pure functions; mirrors pokka._native.clean_text / normalize_text) -------------------
std::string clean_text(const std::string& text, const std::string& language);
// en_is_known(word): the lexicon membership test used for ALL-CAPS words (EnDict::contains_key).
// variety: "en-US" | "en-GB" | "en-AU" | "" (none). Languages other than "en" throw (not in stage 1)
// except those whose upstream normalizer is the identity after clean_text.
std::string normalize_text(const std::string& text, const std::string& language,
                           const std::function<bool(const std::string&)>& en_is_known, const std::string& variety,
                           bool preserve_overrides = false);

// English number words (pokka._native.en_*). n is a decimal integer string, optionally signed; like Rust's
// i128 parse, an out-of-range / malformed value reads as 0.
std::string en_int_to_words(const std::string& n, const std::string& neg_word = "negative");
std::string en_ordinal_to_words(const std::string& n);
std::string en_decimal_to_words(const std::string& num, const std::string& neg_word = "negative");
std::string en_year_to_words(long long year);
std::string en_digits_to_words(const std::string& s);

// ---- chunking (rust/pokka-core/src/chunking.rs split) ------------------------------------------------
// count(text) -> token count. Returns (chunk text, paragraph_end).
std::vector<std::pair<std::string, bool>> split_text(const std::string& text, size_t max_tokens, bool by_sentence,
                                                     size_t min_tokens,
                                                     const std::function<size_t(const std::string&)>& count);
size_t default_max_tokens(const std::string& language); // 110 for yue, else 280

// ---- audio post-processing (frontend.rs) -------------------------------------------------------------
std::vector<float> trim_chunk_silence(const float* pcm, size_t n);
void apply_edge_fade(float* pcm, size_t n, size_t fade_samples);
void apply_fade_in(float* pcm, size_t n, size_t fade_samples);

// ---- POS tagger (pos_tagger.rs) ----------------------------------------------------------------------
using HeteronymEntry = std::map<std::string, std::optional<std::string>>;
bool is_resolvable_heteronym(const HeteronymEntry& e);
std::optional<std::string> resolve_en_heteronym(const std::string& word, const HeteronymEntry& e,
                                                const std::string& tag, const std::string* next_word);

class EnPosTagger {
public:
    bool load(const uint8_t* data, size_t n, std::string* err); // PPOS v1 (decompressed)
    std::vector<std::string> tag(const std::vector<std::string>& tokens) const;
    size_t n_classes() const { return classes_.size(); }

private:
    std::vector<std::string> classes_;
    std::vector<uint8_t> arena_;
    struct TagDict {
        uint32_t off;
        uint8_t len, cls;
    };
    struct Feat {
        uint32_t off;
        uint16_t len;
        uint32_t start;
        uint8_t nw;
    };
    std::vector<TagDict> tagdict_;
    std::vector<Feat> feats_;
    std::vector<std::pair<uint8_t, int8_t>> weights_;
    int get_tagdict(const std::string& w) const;
    void add_feat(const std::string& f, std::vector<int32_t>& scores) const;
};

// ---- English lexicon (frontend.rs EnDict) ------------------------------------------------------------
class EnDict {
public:
    bool load_blob(const uint8_t* data, size_t n, std::string* err); // GGUF frontend.lex.* blob
    bool contains_key(const std::string& w) const;
    // IPA, or the heteronym entry, or neither
    const std::string* ipa(const std::string& w) const;
    const HeteronymEntry* heteronym(const std::string& w) const;
    const std::unordered_map<std::string, std::string>& multi() const { return multi_; }
    size_t size() const { return keys_.size() + het_.size(); }

private:
    std::vector<std::pair<std::string, std::string>> keys_; // IPA entries, sorted by key bytes
    std::unordered_map<std::string, HeteronymEntry> het_;
    std::unordered_map<std::string, std::string> multi_; // lowercased multi-word key -> IPA
};

// ---- byte-level BPE (frontend.rs BpeTokenizer) -------------------------------------------------------
class BpeTokenizer {
public:
    void init(std::vector<std::string> tokens, const std::vector<std::string>& merges);
    std::vector<int32_t> encode_literal(const std::string& text) const;
    int32_t token_to_id(const std::string& tok) const; // -1 if absent
    size_t vocab_size() const { return tokens_.size(); }
    const std::string& id_to_token(int32_t id) const { return tokens_[(size_t)id]; }

private:
    std::vector<std::string> tokens_;
    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<std::string, int> merges_; // "a b" -> rank
    std::string byte_enc_[256];
    std::vector<std::string> bpe_word(const std::string& word_utf8) const;
};

// ---- frontend ----------------------------------------------------------------------------------------
class Frontend {
public:
    // Load tokenizer + English assets from a pokka GGUF. Returns false (and sets *err) on failure.
    bool load_gguf(const std::string& path, std::string* err);
    // Assemble from parts (tests).
    void set_tokenizer(std::vector<std::string> tokens, const std::vector<std::string>& merges);
    bool set_lexicon(const std::string& which /* "en_us" | "en_gb" */, const uint8_t* blob, size_t n, std::string* err);
    bool set_pos_tagger(const uint8_t* data, size_t n, std::string* err);

    // [<|lang:xx|>, <|var:yy|>?, body...]; variety "" = none. Throws std::runtime_error for languages
    // outside stage 1. language "auto" is not supported (pass the language explicitly).
    std::vector<int32_t> encode(const std::string& language, const std::string& text, const std::string& variety) const;
    std::string normalize(const std::string& language, const std::string& text, const std::string& variety) const;
    std::vector<std::pair<std::string, bool>> split_text_for_tts(const std::string& text, const std::string& language,
                                                                 const std::string& variety, size_t max_tokens,
                                                                 size_t min_tokens = 25) const;
    const BpeTokenizer& tokenizer() const { return tok_; }
    bool has_english() const { return en_us_ != nullptr; }

private:
    BpeTokenizer tok_;
    std::unique_ptr<EnDict> en_us_, en_gb_;
    std::unique_ptr<EnPosTagger> pos_;
    const EnDict* en_dict(const std::string& variety) const;
    std::vector<int32_t> encode_en(const std::u32string& norm, const std::string& variety) const;
    std::optional<std::string> lookup_en_word(const std::u32string& word, const EnDict& lex, const std::string* tag,
                                              const std::u32string* next_word) const;
    bool has_resolvable_en_heteronym(const std::u32string& word, const EnDict& lex) const;
    std::vector<int32_t> en_ipa_to_ids(const std::string& ipa) const;
};

} // namespace pokka_fe
