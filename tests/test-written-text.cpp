// test-written-text.cpp: core/written_text.h, the text step of TTS models with a small vocabulary.

#include "core/written_text.h"

#include <catch2/catch_test_macros.hpp>

using core_written_text::plain_punctuation;
using core_written_text::read_out;

TEST_CASE("written text: numbers become words", "[unit][written-text]") {
    REQUIRE(read_out("In 1984, 82 men paid $20 each.", "en") ==
            "In nineteen eighty four, eighty two men paid twenty dollars each.");
    REQUIRE(read_out("an MP3 player", "en") == "an MP three player");
    REQUIRE(read_out("um 12 Uhr", "de") == "um zw\xc3\xb6lf Uhr");
    REQUIRE(read_out("um 12 Uhr", "de-de") == "um zw\xc3\xb6lf Uhr");
}

TEST_CASE("written text: white space separates words", "[unit][written-text]") {
    REQUIRE(read_out("82 men\ncame  here\r\n", "en") == "eighty two men came here");
    REQUIRE(read_out("a\xc2\xa0\x62", "en") == "a b"); // no-break space
    REQUIRE(read_out("", "en").empty());
}

TEST_CASE("written text: typographic punctuation", "[unit][written-text]") {
    REQUIRE(read_out("It\xe2\x80\x99s \xe2\x80\x9cok\xe2\x80\x9d\xe2\x80\xa6", "en") == "It's \"ok\"...");
    REQUIRE(read_out("now \xe2\x80\x93 or never", "en") == "now - or never");
    REQUIRE(read_out("now\xe2\x80\x94or never", "en") == "now-or never");
    REQUIRE(read_out("now\xe2\x80\x94or never", "en", "\xe2\x80\x94") == "now\xe2\x80\x94or never");
    REQUIRE(read_out("M\xc3\xbcller & Sohn", "de") == "M\xc3\xbcller und Sohn");
    REQUIRE(read_out("R&D", "en") == "R and D");
}

TEST_CASE("written text: punctuation alone", "[unit][written-text]") {
    REQUIRE(plain_punctuation("en 1984 \xe2\x80\x93 R&D\n") == "en 1984 - R&D");
    REQUIRE(core_written_text::commas_only("a: \"b\" - c-d... e...") == "a, b, c-d, e...");
}

TEST_CASE("written text: clock times", "[unit][written-text]") {
    REQUIRE(read_out("at 7:30.", "en") == "at seven thirty.");
    REQUIRE(read_out("at 7:05", "en") == "at seven oh five");
    REQUIRE(read_out("at 7:00, or 11:00 pm", "en") == "at seven o'clock, or eleven pm");
    REQUIRE(read_out("um 7:30 Uhr", "de") == "um sieben Uhr drei\xc3\x9fig");
    REQUIRE(read_out("um 12:00.", "de") == "um zw\xc3\xb6lf Uhr.");
    REQUIRE(core_written_text::read_times("1:02:03 and 30:15 and 7:75 and 1.7:30", false) ==
            "1:02:03 and 30:15 and 7:75 and 1.7:30");
}

TEST_CASE("written text: markup, slashes, brackets", "[unit][written-text]") {
    using namespace core_written_text;
    REQUIRE(read_out("not *at all* `today`", "en") == "not at all today");
    REQUIRE(read_out("R&D & tea", "en") == "R and D and tea");
    REQUIRE(split_slashes("bread/cakes and/or 1/2 km/h") == "bread, cakes and or 1/2 km/h");
    REQUIRE(commas_only("sugar (brown sugar) and tea") == "sugar, brown sugar, and tea");
    REQUIRE(commas_only("He left (at last).") == "He left, at last.");
    REQUIRE(commas_only("(Yes) the word(s), [he] said") == "Yes, the words, he, said");
    REQUIRE(commas_only("tea, (black) or bread/cakes") == "tea, black, or bread, cakes");
}
