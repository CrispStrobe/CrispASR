// test-tiny-voca-tts.cpp — unit tests for the Tiny-Voca TTS runtime and its
// Arabic + English text front end. No GGUF required for the front-end tests;
// the model tests run only when CRISPASR_TINY_VOCA_GGUF points at a GGUF.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/tiny_voca_text.h"
#include "tiny_voca_tts.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

const char* const kSymbols[] = {
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>", ",",  ".",  "?",   "!",   ";",  ":",  "…",  "b",  "d",  "dʒ",
    "dˤ",    "f",     "h",     "j",    "k",     "l",  "lˤ", "m",   "n",   "q",  "r",  "s",  "sˤ", "t",  "tˤ",
    "w",     "x",     "z",     "ð",    "ðˤ",    "ħ",  "ɣ",  "ʃ",   "ʔ",   "ʕ",  "θ",  "p",  "ɡ",  "v",  "ʒ",
    "ŋ",     "ɹ",     "tʃ",    "ɾ",    "a",     "i",  "u",  "aː",  "iː",  "uː", "ɑ",  "ɑː", "ə",  "ɐ",  "ɚ",
    "ᵻ",     "ɪ",     "ɛ",     "æ",    "ʌ",     "ɔ",  "ɔː", "ʊ",   "ɜː",  "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə",
    "oː",    "ɑːɹ",   "ɔːɹ",   "oːɹ",  "ɪɹ",    "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩",
};
constexpr int kNVocab = 86;

tiny_voca_text::Lexicon make_lexicon() {
    tiny_voca_text::Lexicon lex;
    for (int i = 0; i < kNVocab; i++)
        lex.symbols.push_back(kSymbols[i]);
    lex.finalize();
    // A slice of the bundled dizione lexicon (tiny_voca.en_lexicon format).
    const std::string en = "team\tt ˈiː m\n"
                           "five\tf ˈaɪ v\n"
                           "meeting\tm ˈiː ɾ ɪ ŋ\n"
                           "the\tð ə\n";
    REQUIRE(tiny_voca_text::parse_english_lexicon(en, lex) == 4);
    // A slice of the CATT-derived Arabic glossary ("bare<TAB>vowelled").
    const std::string ar = "كتاب\tكِتَابٌ\n"
                           "اجتماع\tاجْتِمَاعٌ\n"
                           "فريق\tالْفَرِيقُ\n";
    REQUIRE(tiny_voca_text::parse_arabic_glossary(ar, lex) == 3);
    return lex;
}

std::string join_symbols(const tiny_voca_text::Phonemized& ph) {
    std::string out;
    for (size_t i = 0; i < ph.symbols.size(); i++) {
        if (i)
            out += " ";
        out += ph.symbols[i];
    }
    return out;
}

std::string join_ints(const std::vector<int32_t>& v) {
    std::string out;
    for (size_t i = 0; i < v.size(); i++) {
        if (i)
            out += " ";
        out += std::to_string(v[i]);
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Params / null-guard coverage (no GGUF)
// ---------------------------------------------------------------------------

TEST_CASE("tiny_voca: default params are neutral", "[unit][tiny-voca]") {
    tiny_voca_params p = tiny_voca_default_params();
    REQUIRE(p.n_threads >= 1);
    REQUIRE(p.verbosity >= 0);
    REQUIRE(p.speed == Catch::Approx(1.0f));
    REQUIRE(p.pitch_shift == Catch::Approx(0.0f));
    REQUIRE(p.pitch_range == Catch::Approx(1.0f));
    REQUIRE(p.seed == 0u);
    REQUIRE(p.speaker_id == 0);
    REQUIRE(p.max_tokens == 0);
    REQUIRE(p.use_gpu == false);
}

TEST_CASE("tiny_voca: null/empty guards", "[unit][tiny-voca]") {
    tiny_voca_params p = tiny_voca_default_params();
    REQUIRE(tiny_voca_init_from_file(nullptr, p) == nullptr);
    REQUIRE(tiny_voca_init_from_file("", p) == nullptr);
    REQUIRE(tiny_voca_init_from_file("/nonexistent/tiny-voca.gguf", p) == nullptr);
    tiny_voca_free(nullptr);
    REQUIRE(tiny_voca_sample_rate(nullptr) == 24000);
    REQUIRE(tiny_voca_n_speakers(nullptr) == 0);
    REQUIRE(tiny_voca_n_vocab(nullptr) == 0);
    REQUIRE(tiny_voca_speaker_name(nullptr, 0) == nullptr);
    REQUIRE(tiny_voca_set_speaker_id(nullptr, 0) < 0);
    REQUIRE(tiny_voca_set_speaker_by_name(nullptr, "arcs_male") < 0);
    float* pcm = nullptr;
    int sr = 0;
    int32_t ids[2] = {1, 2};
    REQUIRE(tiny_voca_synthesize(nullptr, "hello", &pcm, &sr) < 0);
    REQUIRE(tiny_voca_phonemize(nullptr, "hello", nullptr, nullptr, nullptr, 0, nullptr) < 0);
    tiny_voca_set_speed(nullptr, 2.0f);
    tiny_voca_set_seed(nullptr, 3);
    SUCCEED("null guards tolerated");
}

TEST_CASE("tiny_voca: lexicon parsing rejects unknown phones", "[unit][tiny-voca]") {
    tiny_voca_text::Lexicon lex;
    for (int i = 0; i < kNVocab; i++)
        lex.symbols.push_back(kSymbols[i]);
    lex.finalize();
    REQUIRE(tiny_voca_text::parse_english_lexicon("ok\tt ˈiː m\nbad\tq q̌\n", lex) == 1);
    REQUIRE(lex.en.count("ok") == 1);
    REQUIRE(lex.en.count("bad") == 0);
    REQUIRE(tiny_voca_text::parse_arabic_glossary("كتاب\tكِتَابٌ\nnottab\tx\n", lex) == 2);
}

// ---------------------------------------------------------------------------
// Text front end (expected tokens from the reference tiny_voca.text.phonemize)
// ---------------------------------------------------------------------------

TEST_CASE("tiny_voca frontend: MSA article assimilation and moon letter", "[unit][tiny-voca]") {
    tiny_voca_text::Lexicon lex = make_lexicon();
    tiny_voca_text::Phonemized ph;
    std::string err;
    REQUIRE(tiny_voca_text::phonemize(lex, "الشَّمْسُ", ph, err));
    REQUIRE(join_symbols(ph) == "<bos> ʔ a ʃ ʃ a m s <eos>");
    REQUIRE(join_ints(ph.stress) == "0 0 0 0 0 1 0 0 0");
    REQUIRE(tiny_voca_text::phonemize(lex, "الْقَمَرُ", ph, err));
    REQUIRE(join_symbols(ph) == "<bos> ʔ a l q ɑ m a r <eos>");
    REQUIRE(join_ints(ph.stress) == "0 0 1 0 0 0 0 0 0 0");
}

TEST_CASE("tiny_voca frontend: pausal ending and tanween", "[unit][tiny-voca]") {
    tiny_voca_text::Lexicon lex = make_lexicon();
    tiny_voca_text::Phonemized ph;
    std::string err;
    REQUIRE(tiny_voca_text::phonemize(lex, "كِتَابٌ", ph, err));
    REQUIRE(join_symbols(ph) == "<bos> k i t aː b <eos>"); // pausal -un dropped
    REQUIRE(tiny_voca_text::phonemize(lex, "سَلَامٌ عَلَيْكُمْ", ph, err));
    REQUIRE(join_symbols(ph) == "<bos> s a l aː m u n <sp> ʕ a l a j k u m <eos>");
    REQUIRE(join_ints(ph.stress) == "0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0");
}

TEST_CASE("tiny_voca frontend: Arabic punctuation and question mark", "[unit][tiny-voca]") {
    tiny_voca_text::Lexicon lex = make_lexicon();
    tiny_voca_text::Phonemized ph;
    std::string err;
    REQUIRE(tiny_voca_text::phonemize(lex, "مَرْحَبًا، كَيْفَ حَالُكَ؟", ph, err));
    REQUIRE(join_symbols(ph) == "<bos> m a r ħ a b aː , k a j f a <sp> ħ aː l u k ? <eos>");
    REQUIRE(join_ints(ph.stress) == "0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0");
}

TEST_CASE("tiny_voca frontend: article before an English word assimilates", "[unit][tiny-voca]") {
    tiny_voca_text::Lexicon lex = make_lexicon();
    tiny_voca_text::Phonemized ph;
    std::string err;
    REQUIRE(tiny_voca_text::phonemize(lex, "الـ team", ph, err));
    REQUIRE(join_symbols(ph) == "<bos> ʔ a t t iː m <eos>"); // al + team -> at-team
    REQUIRE(join_ints(ph.stress) == "0 0 0 0 0 1 0 0");
}

TEST_CASE("tiny_voca frontend: English digits are read as English words", "[unit][tiny-voca]") {
    tiny_voca_text::Lexicon lex = make_lexicon();
    tiny_voca_text::Phonemized ph;
    std::string err;
    REQUIRE(tiny_voca_text::phonemize(lex, "5G", ph, err));
    REQUIRE(join_symbols(ph) == "<bos> f aɪ v <sp> dʒ iː <eos>");
}

TEST_CASE("tiny_voca frontend: nothing to pronounce", "[unit][tiny-voca]") {
    tiny_voca_text::Lexicon lex = make_lexicon();
    tiny_voca_text::Phonemized ph;
    std::string err;
    REQUIRE_FALSE(tiny_voca_text::phonemize(lex, "   ", ph, err));
    REQUIRE_FALSE(tiny_voca_text::phonemize(lex, "!!!", ph, err));
}

TEST_CASE("tiny_voca frontend: glossary vowelization and prefix split", "[unit][tiny-voca]") {
    tiny_voca_text::Lexicon lex = make_lexicon();
    // Already vowelled words pass through untouched.
    REQUIRE(tiny_voca_text::diacritize_phrase(lex, "كِتَابٌ") == "كِتَابٌ");
    // Bare words come from the CATT glossary.
    REQUIRE(tiny_voca_text::diacritize_phrase(lex, "كتاب") == "كِتَابٌ");
    // A prefixed form is split: بِ + كتاب (the glomerate is not in the glossary).
    REQUIRE(tiny_voca_text::diacritize_phrase(lex, "بكتاب") == "بِكِتَابٌ");
    // A word the glossary lacks gets the default vowel rule (consonants fatha,
    // final consonant sukun) rather than failing.
    std::string d = tiny_voca_text::diacritize_phrase(lex, "مدرج");
    REQUIRE_FALSE(d.empty());
    REQUIRE(d != "مدرج");
}

// ---------------------------------------------------------------------------
// Model tests (need CRISPASR_TINY_VOCA_GGUF)
// ---------------------------------------------------------------------------

TEST_CASE("tiny_voca: model synthesis is deterministic and voice-selectable", "[unit][tiny-voca]") {
    const char* gguf = std::getenv("CRISPASR_TINY_VOCA_GGUF");
    if (!gguf || !*gguf) {
        WARN("CRISPASR_TINY_VOCA_GGUF not set; skipping model test");
        return;
    }
    tiny_voca_params p = tiny_voca_default_params();
    p.verbosity = 0;
    tiny_voca_context* ctx = tiny_voca_init_from_file(gguf, p);
    REQUIRE(ctx != nullptr);
    REQUIRE(tiny_voca_sample_rate(ctx) == 24000);
    REQUIRE(tiny_voca_n_speakers(ctx) == 2);
    REQUIRE(std::string(tiny_voca_speaker_name(ctx, 0)) == "arcs_male");
    REQUIRE(std::string(tiny_voca_speaker_name(ctx, 1)) == "arcs_female");
    REQUIRE(tiny_voca_set_speaker_by_name(ctx, "arcs_female") == 0);
    REQUIRE(tiny_voca_set_speaker_id(ctx, 5) < 0);

    const char* text = "مرحبا، الـ team جاهز.";
    float* pcm1 = nullptr;
    float* pcm2 = nullptr;
    int sr = 0;
    int n1 = tiny_voca_synthesize(ctx, text, &pcm1, &sr);
    int n2 = tiny_voca_synthesize(ctx, text, &pcm2, &sr);
    REQUIRE(n1 > 2400); // at least 0.1 s
    REQUIRE(n1 == n2);
    REQUIRE(sr == 24000);
    float peak = 0.0f;
    for (int i = 0; i < n1; i++) {
        peak = std::max(peak, std::fabs(pcm1[i]));
        REQUIRE(pcm1[i] == Catch::Approx(pcm2[i]).margin(0.0f)); // same seed = bit-identical
    }
    REQUIRE(peak <= 0.99f + 1e-5f);

    // a different seed changes the noise stream (and the audio)
    tiny_voca_set_seed(ctx, 7);
    float* pcm3 = nullptr;
    int n3 = tiny_voca_synthesize(ctx, text, &pcm3, &sr);
    REQUIRE(n3 == n1);
    double diff = 0.0;
    for (int i = 0; i < n1; i++)
        diff += std::fabs(pcm3[i] - pcm1[i]);
    REQUIRE(diff > 0.0);

    // the other voice has a different length (its own durations)
    tiny_voca_set_seed(ctx, 0);
    tiny_voca_set_speaker_id(ctx, 0);
    float* pcm4 = nullptr;
    int n4 = tiny_voca_synthesize(ctx, text, &pcm4, &sr);
    REQUIRE(n4 > 0);
    REQUIRE(n4 != n1);

    std::free(pcm1);
    std::free(pcm2);
    std::free(pcm3);
    std::free(pcm4);
    tiny_voca_free(ctx);
}
