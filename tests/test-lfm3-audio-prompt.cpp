// test-lfm3-audio-prompt.cpp — weight-free guard for the LFM3-Audio ASR system
// prompt (#743, src/lfm3_audio_prompt.cpp).
//
// The diff harness compares the runtime against a reference dumped with ONE
// fixed prompt, so it cannot see a wrong language->prompt mapping (HARD RULE
// 3b): "de" mapped to "Perform ASR in Danish." produces perfect parity and a
// wrongly conditioned transcript. These are exact-string assertions against the
// model card's spelling ("Perform ASR in <English name>." / "Perform ASR.").

#include <catch2/catch_test_macros.hpp>

#include "lfm3_audio.h"

#include <cstdlib>
#include <set>
#include <string>

static std::string prompt(const char* lang) {
    char* p = lfm3_audio_asr_prompt(lang);
    REQUIRE(p != nullptr);
    std::string s(p);
    std::free(p);
    return s;
}

TEST_CASE("lfm3-audio prompt: auto / empty / NULL let the model infer the language", "[unit][lfm3-audio]") {
    CHECK(prompt(nullptr) == "Perform ASR.");
    CHECK(prompt("") == "Perform ASR.");
    CHECK(prompt("auto") == "Perform ASR.");
    CHECK(prompt("AUTO") == "Perform ASR.");
    CHECK(prompt("  auto ") == "Perform ASR.");
}

TEST_CASE("lfm3-audio prompt: ISO-639-1 codes", "[unit][lfm3-audio]") {
    CHECK(prompt("en") == "Perform ASR in English.");
    CHECK(prompt("de") == "Perform ASR in German.");
    CHECK(prompt("da") == "Perform ASR in Danish.");
    CHECK(prompt("el") == "Perform ASR in Greek.");
    CHECK(prompt("he") == "Perform ASR in Hebrew.");
    CHECK(prompt("iw") == "Perform ASR in Hebrew."); // legacy code
    CHECK(prompt("sv") == "Perform ASR in Swedish.");
    CHECK(prompt("fi") == "Perform ASR in Finnish.");
    CHECK(prompt("zh") == "Perform ASR in Chinese.");
    CHECK(prompt("ja") == "Perform ASR in Japanese.");
    CHECK(prompt("ar") == "Perform ASR in Arabic.");
}

TEST_CASE("lfm3-audio prompt: case variants and region subtags", "[unit][lfm3-audio]") {
    CHECK(prompt("DE") == "Perform ASR in German.");
    CHECK(prompt("De") == "Perform ASR in German.");
    CHECK(prompt("en-US") == "Perform ASR in English.");
    CHECK(prompt("en_GB") == "Perform ASR in English.");
    CHECK(prompt("pt-BR") == "Perform ASR in Portuguese.");
    CHECK(prompt("zh-CN") == "Perform ASR in Chinese.");
}

TEST_CASE("lfm3-audio prompt: English language names, any case", "[unit][lfm3-audio]") {
    CHECK(prompt("German") == "Perform ASR in German.");
    CHECK(prompt("german") == "Perform ASR in German.");
    CHECK(prompt("GERMAN") == "Perform ASR in German.");
    CHECK(prompt("dutch") == "Perform ASR in Dutch.");
    CHECK(prompt("Portuguese") == "Perform ASR in Portuguese.");
    CHECK(prompt("korean") == "Perform ASR in Korean.");
}

TEST_CASE("lfm3-audio prompt: every model-card language is reachable and distinct", "[unit][lfm3-audio]") {
    // Property a typo breaks: two codes collapsing onto one name, or a code
    // silently falling back to the language-agnostic prompt.
    const char* codes[] = {"ar", "da", "de", "el", "en", "fi", "fr", "he", "it",
                           "ja", "ko", "nl", "pl", "pt", "es", "sv", "tr", "zh"};
    std::set<std::string> seen;
    for (const char* c : codes) {
        INFO("code " << c);
        const std::string p = prompt(c);
        CHECK(p != "Perform ASR.");
        CHECK(p.rfind("Perform ASR in ", 0) == 0);
        CHECK(p.back() == '.');
        seen.insert(p);
    }
    CHECK(seen.size() == sizeof(codes) / sizeof(codes[0]));
}

TEST_CASE("lfm3-audio prompt: outside the model card", "[unit][lfm3-audio]") {
    // Known to the shared ISO table (src/core/lang_names.h) -> spelled out.
    CHECK(prompt("ru") == "Perform ASR in Russian.");
    CHECK(prompt("uk") == "Perform ASR in Ukrainian.");
    // Unknown -> language-agnostic prompt, never a raw code in the prompt.
    CHECK(prompt("xx") == "Perform ASR.");
    CHECK(prompt("klingon") == "Perform ASR.");
    CHECK(prompt("-") == "Perform ASR.");
}
