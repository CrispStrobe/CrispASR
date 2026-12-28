// test-spell-out.cpp: core/spell_out.h, numbers and amounts as words for TTS models that take plain text.

#include "core/spell_out.h"

#include <catch2/catch_test_macros.hpp>

using core_spell_out::apply;

TEST_CASE("spell out: four languages, found from the words", "[unit][spell-out]") {
    REQUIRE(apply("The ticket costs $3.50 and the train leaves at 14:30.", "") ==
            "The ticket costs three dollars and fifty cents and the train leaves at fourteen thirty.");
    REQUIRE(
        apply("Der Zug f\xc3\xa4hrt um 14:30 und ist 120 km/h schnell.", "auto") ==
        "Der Zug f\xc3\xa4hrt um vierzehn Uhr drei\xc3\x9fig und ist einhundertzwanzig Kilometer pro Stunde schnell.");
    REQUIRE(apply("Il y a 12 chats dans la maison et ils sont 3.", "") ==
            "Il y a douze chats dans la maison et ils sont trois.");
    REQUIRE(apply("Hay 12 gatos en la casa y son muy grandes.", "") == "Hay doce gatos en la casa y son muy grandes.");
    // the words outrank the setting, the setting decides where they do not tell
    REQUIRE(apply("Wir haben 3 Hunde und eine Katze.", "en") == "Wir haben drei Hunde und eine Katze.");
    REQUIRE(apply("Raum 12", "german") == "Raum zw\xc3\xb6lf");
    REQUIRE(apply("Raum 12", "de-DE") == "Raum zw\xc3\xb6lf");
}

TEST_CASE("spell out: what stays as written", "[unit][spell-out]") {
    for (const char* t :
         {"", "In 1984, 82 men on 7,000 islands won the 7th game.", "Hello & goodbye, *you* there.", "Room 12",
          "\xe4\xbb\x8a\xe5\xa4\xa9\xe6\x98\xaf 2024 \xe5\xb9\xb4", "Ho 3 gatti e una casa che sono molto belli."})
        REQUIRE(apply(t, "") == t);
    REQUIRE(apply("Ho 3 gatti.", "it") == "Ho 3 gatti.");
}

TEST_CASE("spell out: English amounts, units, dates and times", "[unit][spell-out]") {
    for (const char* t :
         {"It is $5.", "It is 5 kg.", "It is 5 km\xc2\xb2.", "It is 50%.", "It is 7:30.", "It is \xc2\xa3\x35."})
        REQUIRE(apply(t, "en") != t);
    REQUIRE(apply("On 12/24/2025 about 50% of the 83 shops were open.", "") ==
            "On December twenty fourth, twenty twenty five about fifty percent of the eighty three shops were open.");
}

TEST_CASE("spell out: short texts", "[unit][spell-out]") {
    using core_spell_out::language;
    REQUIRE(language("Open until 17:45, except on 2026-01-06.", "") == "en");
    REQUIRE(language("Meeting at 5:30 pm", "auto") == "en");
    REQUIRE(language("Um 14:30 Uhr", "") == "de");
    REQUIRE(language("Das kostet 3,50 \xe2\x82\xac.", "") == "de");
    REQUIRE(language("Ouvert jusqu'\xc3\xa0 17:45", "") == "fr");
    REQUIRE(language("Abierto hasta las 17:45", "") == "es");
    // not one of the four, or not clear
    for (const char* t : {"Open tot 17:45", "Aperto alle ore 17:45", "Das 14:30 \xc3\xa0s 17:45",
                          "Klokken 17:45 til 18:30", "Room 12", "17:45", "Meeting at 14:30 Uhr"})
        REQUIRE(language(t, "").empty());
    REQUIRE(language("Meeting at 5:30 pm", "it") == "it"); // the setting counts before single words
}

TEST_CASE("spell out: who speaks is not read", "[unit][spell-out]") {
    REQUIRE(
        apply("Speaker 1: Das Zimmer hat 25 m².\nSpeaker 2: Und es kostet 850 €.", "") ==
        "Speaker 1: Das Zimmer hat fünfundzwanzig Quadratmeter.\nSpeaker 2: Und es kostet achthundertfünfzig Euro.");
    REQUIRE(apply("Speaker 0: It is $5. Speaker 12: And open until 17:45.", "") ==
            "Speaker 0: It is five dollars. Speaker 12: And open until seventeen forty five.");
    REQUIRE(apply("Speaker 2 pays $5.", "en") == "Speaker two pays five dollars.");
}

TEST_CASE("spell out: tags are not read", "[unit][spell-out]") {
    REQUIRE(apply("[S1] There are 2 of them for $5. [laughs 2] <break time=\"1s\"> And 3 of the others.", "") ==
            "[S1] There are two of them for five dollars. [laughs 2] <break time=\"1s\"> And three of the others.");
    REQUIRE(apply("Speak slowly.<|endofprompt|>Wir haben 3 Hunde und eine Katze.", "") ==
            "Speak slowly.<|endofprompt|>Wir haben drei Hunde und eine Katze.");
}
