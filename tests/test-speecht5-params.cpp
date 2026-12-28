// test-speecht5-params.cpp — unit tests for speecht5_tts_params defaults
// and null-guard coverage. No GGUF required.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include "core/speecht5_text.h"
#include "core/speecht5_text_follow.h"
#include "speecht5_tts.h"

#include <map>
#include <string>
#include <vector>

TEST_CASE("speecht5_params: default values are sensible", "[unit][speecht5]") {
    struct speecht5_tts_params p = speecht5_tts_default_params();

    REQUIRE(p.n_threads >= 1);
    REQUIRE(p.verbosity >= 0);
}

// Defaults-audit / config-parity guard (motivated by #192/#197). SpeechT5's
// spectrogram stop-threshold (0.5 upstream) controls when generation ends —
// drifting it truncates or over-runs every utterance. Pin it plus the sentinels.
TEST_CASE("speecht5_params: value knobs match upstream defaults", "[unit][speecht5]") {
    struct speecht5_tts_params p = speecht5_tts_default_params();

    REQUIRE(p.threshold == Catch::Approx(0.5f)); // stop-token probability threshold
    REQUIRE(p.max_len == 0);                     // 0 = model default
    REQUIRE(p.seed == 0);
}

TEST_CASE("speecht5_init: null path returns nullptr", "[unit][speecht5]") {
    struct speecht5_tts_params p = speecht5_tts_default_params();
    struct speecht5_tts_context* ctx = speecht5_tts_init(nullptr, p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("speecht5_init: empty path returns nullptr", "[unit][speecht5]") {
    struct speecht5_tts_params p = speecht5_tts_default_params();
    struct speecht5_tts_context* ctx = speecht5_tts_init("", p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("speecht5_free: NULL context is a no-op", "[unit][speecht5]") {
    speecht5_tts_free(nullptr);
    speecht5_tts_set_seed(nullptr, 1);
    speecht5_tts_set_language(nullptr, "de");
    REQUIRE_FALSE(speecht5_tts_use_default_speaker(nullptr));
    SUCCEED("speecht5_tts_free tolerated a NULL ctx.");
}

namespace {
// The vocabulary of microsoft/speecht5_tts.
std::map<std::string, int> speecht5_vocab() {
    const char* pieces[] = {"<s>",
                            "<pad>",
                            "</s>",
                            "<unk>",
                            "\xe2\x96\x81",
                            "e",
                            "t",
                            "a",
                            "o",
                            "n",
                            "i",
                            "h",
                            "s",
                            "r",
                            "d",
                            "l",
                            "u",
                            "c",
                            "m",
                            "f",
                            "w",
                            "g",
                            "y",
                            ",",
                            "p",
                            "b",
                            ".",
                            "v",
                            "k",
                            "\"",
                            "I",
                            "'",
                            "T",
                            "A",
                            "S",
                            "H",
                            ";",
                            "x",
                            "W",
                            "-",
                            "B",
                            "?",
                            "C",
                            "M",
                            "!",
                            "q",
                            "j",
                            "E",
                            "N",
                            "P",
                            "O",
                            "D",
                            "L",
                            "G",
                            "R",
                            "F",
                            "Y",
                            "z",
                            "J",
                            ":",
                            "K",
                            "U",
                            "V",
                            ")",
                            "(",
                            "Q",
                            "Z",
                            "]",
                            "[",
                            "X",
                            "\xe2\x80\x94",
                            "/",
                            "\xc3\xa6",
                            "\xc3\xa9"};
    std::map<std::string, int> v;
    for (const char* p : pieces)
        v.emplace(p, (int)v.size());
    return v;
}
std::string speecht5_read(const std::string& text, const std::string& lang = "en") {
    const auto vocab = speecht5_vocab();
    std::string out;
    for (int id : core_speecht5_text::encode(vocab, text, lang))
        for (const auto& kv : vocab)
            if (kv.second == id)
                out += id == 4 ? "_" : kv.first;
    return out;
}
} // namespace

TEST_CASE("speecht5_text: whitespace as in the original", "[unit][speecht5]") {
    // Token ids of transformers' SpeechT5Tokenizer.
    REQUIRE(core_speecht5_text::encode(speecht5_vocab(), "  two  spaces ", "en") ==
            std::vector<int32_t>{4, 6, 20, 8, 4, 12, 24, 7, 17, 5, 12, 2});
    REQUIRE(core_speecht5_text::encode(speecht5_vocab(), "a\nb", "en") == std::vector<int32_t>{4, 7, 4, 25, 2});
    REQUIRE(speecht5_read("Tab\tx\r\ny") == "_Tab_x_y</s>");
}

TEST_CASE("speecht5_text: characters outside the vocabulary", "[unit][speecht5]") {
    REQUIRE(speecht5_read("caf\xc3\xa9 fa\xc3\xa7\x61\x64\x65") == "_caf\xc3\xa9_facade</s>");
    REQUIRE(speecht5_read("It\xe2\x80\x99s \xe2\x80\x9cok\xe2\x80\x9d\xe2\x80\xa6") == "_It's_\"ok\"...</s>");
    REQUIRE(speecht5_read("Gr\xc3\xb6\xc3\x9f\x65 \xc3\x9c\x62\x65r") == "_Groesse_Ueber</s>");
    REQUIRE(speecht5_read("a \xf0\x9f\x98\x80 b") == "_a_b</s>"); // emoji
}

TEST_CASE("speecht5_text: numbers", "[unit][speecht5]") {
    REQUIRE(speecht5_read("In 1984, 82 men") == "_In_nineteen_eighty_four,_eighty_two_men</s>");
    REQUIRE(speecht5_read("um 12 Uhr", "de") == "_um_zwoelf_Uhr</s>");
    REQUIRE(speecht5_read("um 12 Uhr", "de-DE") == "_um_zwoelf_Uhr</s>");
}

TEST_CASE("speecht5: characters far ahead of the place in the text score lower", "[unit][speecht5]") {
    namespace f = speecht5_text_follow;
    const auto v = f::limit(3, 12);
    REQUIRE(v.size() == 12);
    for (int j = 0; j <= 3 + f::k_free_chars; j++)
        CHECK(v[j] == 0.0f);
    CHECK(v[8] == -1.0f);
    CHECK(v[11] == -4.0f);
    for (float x : f::limit(9, 12)) // nothing left to limit at the end
        CHECK(x == 0.0f);

    CHECK(f::advance(2, {0.0f, 0.1f, 0.2f, 0.9f}) == 3);
    CHECK(f::advance(2, {0.9f, 0.1f, 0.2f, 0.1f}) == 2); // never back

    CHECK(f::supported(6, 12));
    CHECK_FALSE(f::supported(4, 12));
    for (const auto& head : f::k_heads) {
        CHECK(head[0] < 6);
        CHECK(head[1] < 12);
    }
}
