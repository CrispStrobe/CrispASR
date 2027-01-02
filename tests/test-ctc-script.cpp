// core/ctc_script.h: greedy CTC decoding that settles for one script. core/omniasr_langs.h: rows of the languages.
#include "core/ctc_script.h"
#include "core/omniasr_langs.h"

#include <catch2/catch_test_macros.hpp>

using namespace core_ctc_script;

namespace {

const std::vector<std::string> vocab = {"<s>", "m", "a", "\u0645", "\u0627", "\u0434", " ", "7"};
const std::vector<int> scripts = {-1,
                                  LATIN,
                                  LATIN,
                                  script_of(vocab[3]),
                                  script_of(vocab[4]),
                                  script_of(vocab[5]),
                                  script_of(vocab[6]),
                                  script_of(vocab[7])};

std::vector<int> decode(const std::vector<std::vector<float>>& p, int language = -1) {
    std::vector<float> logits;
    for (const auto& row : p)
        for (float x : row)
            logits.push_back(std::log(x + 1e-12f) + 3.0f); // any offset: these are logits
    return best_path(logits.data(), (int)vocab.size(), (int)p.size(), scripts, 0, language);
}

} // namespace

TEST_CASE("script_of tells scripts apart", "[unit][ctc-script]") {
    REQUIRE(script_of("a") == LATIN);
    REQUIRE(script_of("\u00e9") == LATIN);
    REQUIRE(script_of("\u2581the") == LATIN); // word marker of SentencePiece
    REQUIRE(script_of("\u0434") != LATIN);
    REQUIRE(script_of("\u0434") != script_of("\u03b4"));
    REQUIRE(script_of("\u0915") == script_of("\u0939"));     // Devanagari
    REQUIRE(script_of("\u0915") != script_of("\u0995"));     // Bengali
    REQUIRE(script_of("\u304b") == script_of("\u30ab"));     // Hiragana, Katakana
    REQUIRE(script_of("\u304b") == script_of("\u6f22"));     // and Chinese characters
    REQUIRE(script_of("\u3042") != script_of("\uac00"));     // Hangul
    REQUIRE(script_of("\U00020000") == script_of("\u6f22")); // four bytes
    for (const char* s : {"", " ", "7", "'", "\u2581", "\u0964", "\u3002", "\xe2\x96", "\xff"})
        REQUIRE(script_of(std::string(s)) == COMMON);
}

TEST_CASE("best_path: a letter split between scripts beats the blank", "[unit][ctc-script]") {
    // blank, m, a, arabic m, arabic a, cyrillic d, space, digit
    const std::vector<std::vector<float>> p = {
        {0.05f, 0.90f, 0.00f, 0.05f, 0.00f, 0.00f, 0.00f, 0.00f}, // m
        {0.40f, 0.00f, 0.28f, 0.00f, 0.32f, 0.00f, 0.00f, 0.00f}, // a in two scripts, each less likely than the blank
        {0.60f, 0.00f, 0.20f, 0.00f, 0.20f, 0.00f, 0.00f, 0.00f}, // more likely nothing
        {0.10f, 0.10f, 0.00f, 0.80f, 0.00f, 0.00f, 0.00f, 0.00f}, // m, for once with more in Arabic
        {0.10f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.90f, 0.00f}, // space
        {0.20f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.80f}, // digit
        {0.05f, 0.95f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f}, // m
    };
    REQUIRE(decode(p) == std::vector<int>{1, 2, 0, 1, 6, 7, 1});
}

TEST_CASE("best_path: Latin letters stay allowed in another script", "[unit][ctc-script]") {
    const std::vector<std::vector<float>> p = {
        {0.1f, 0.0f, 0.0f, 0.9f, 0.0f, 0.0f, 0.0f, 0.0f}, {0.1f, 0.0f, 0.0f, 0.0f, 0.9f, 0.0f, 0.0f, 0.0f},
        {0.1f, 0.9f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, // Latin
        {0.1f, 0.0f, 0.0f, 0.2f, 0.0f, 0.7f, 0.0f, 0.0f}, // Cyrillic: the Arabic letter instead
        {0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.9f, 0.0f, 0.0f}, // Cyrillic only: nothing
    };
    REQUIRE(decode(p) == std::vector<int>{3, 4, 1, 3, 0});
}

TEST_CASE("best_path: the language decides unless the audio contradicts", "[unit][ctc-script]") {
    std::vector<std::vector<float>> p = {
        {0.1f, 0.7f, 0.0f, 0.2f, 0.0f, 0.0f, 0.0f, 0.0f}, // Latin m
        {0.1f, 0.0f, 0.1f, 0.0f, 0.8f, 0.0f, 0.0f, 0.0f}, // Arabic a
        {0.1f, 0.0f, 0.1f, 0.0f, 0.8f, 0.0f, 0.0f, 0.0f},
    };
    REQUIRE(decode(p) == std::vector<int>{1, 4, 4});
    REQUIRE(decode(p, script_of_language("en")) == std::vector<int>{1, 2, 2});
    REQUIRE(decode(p, script_of_language("ru")) == std::vector<int>{1, 4, 4});
    p.erase(p.begin()); // no Latin letter left that is sure
    REQUIRE(decode(p, script_of_language("en")) == std::vector<int>{4, 4});
}

TEST_CASE("script_of_language", "[unit][ctc-script]") {
    REQUIRE(script_of_language("grc") == script_of(u8"Ἐν"));
    REQUIRE(script_of_language("grc") == script_of_language("grc_Grek"));
    REQUIRE(script_of_language("en") == LATIN);
    REQUIRE(script_of_language("en-US") == LATIN);
    REQUIRE(script_of_language("eng_Latn") == LATIN);
    REQUIRE(script_of_language("ru") == script_of("\u0434"));
    REQUIRE(script_of_language("srp_Cyrl") == script_of("\u0434"));
    REQUIRE(script_of_language("srp_Latn") == LATIN);
    REQUIRE(script_of_language("ja") == script_of_language("zh"));
    REQUIRE(script_of_language("hi") != script_of_language("ur"));
    for (const char* unknown : {"", "auto", "sr", "xx", "a", " "})
        REQUIRE(script_of_language(unknown) == -1);
}

TEST_CASE("best_path: silence and bad arguments", "[unit][ctc-script]") {
    REQUIRE(decode({{1, 0, 0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0}}) == std::vector<int>{0, 0});
    REQUIRE(best_path(nullptr, 8, 0, scripts, 0).empty());
    REQUIRE(best_path(nullptr, 9, 2, scripts, 0) == std::vector<int>{0, 0}); // fewer scripts than tokens
}

TEST_CASE("OmniASR LLM finds the row of a language", "[unit][omniasr]") {
    const auto& codes = core_omniasr::languages();
    REQUIRE(codes.size() == 1693); // the embeddings have one row more, for no language
    REQUIRE(codes.front() == "aae_Latn");
    REQUIRE(codes.back() == "zza_Latn");
    auto row = [&](const char* language) { return core_omniasr::language_row(codes, language); };
    // Rows of languges_lookup_table.parquet plus one.
    for (const char* english : {"en", "eng", "eng_Latn", "ENG_latn", "en-US", "en_GB"})
        CHECK(row(english) == 417);
    CHECK(row("de") == 367);
    CHECK(row("fra") == 448);
    CHECK(row("hi") == 549);
    CHECK(row("ja") == 632);
    CHECK(row("zh") == 306);
    CHECK(row("zh-Hans") == 306);
    CHECK(row("zho_Hans") == 306);
    CHECK(codes[row("zh-Hant") - 1] == "cmn_Hant");
    CHECK(codes[row("ku_Cyrl") - 1] == "kmr_Cyrl");
    CHECK(codes[row("uz") - 1] == "uzn_Latn");
    CHECK(codes[row("tk") - 1] == "tuk_Latn");
    REQUIRE(row("grc") > 0);
    CHECK(codes[row("grc") - 1] == "grc_Grek");
    CHECK(codes[row("el") - 1] == "ell_Grek");
    CHECK(codes[row("ell_Grek_cypr1249") - 1] == "ell_Grek_cypr1249");
    for (const char* none : {"", "auto", "xx", "e", "English", "lang_0", "_"})
        CHECK(row(none) == 0);
}
