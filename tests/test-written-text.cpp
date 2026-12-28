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
    REQUIRE(core_quantities::read("1:02:03 and 30:75 and 7:75", "en") == "1:02:03 and 30 to 75 and 7 to 75");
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

TEST_CASE("written text: symbols as words", "[unit][written-text]") {
    using core_symbols::read;
    REQUIRE(read("coffee & tea, R&D", "en-us") == "coffee and tea, R and D");
    REQUIRE(read("Kaffee & Tee, F&E", "de") == "Kaffee und Tee, F und E");
    REQUIRE(read("caf\xc3\xa9 & th\xc3\xa9", "fr") == "caf\xc3\xa9 et th\xc3\xa9");
    REQUIRE(read("pan & hielo & iglesia & hijo", "es") == "pan y hielo e iglesia e hijo");

    REQUIRE(read("30\xc2\xb0" "C, 1 \xc2\xb0" "C, 21\xc2\xb0, 90 \xc2\xb0" "F.", "en") ==
            "30 degrees Celsius, 1 degree Celsius, 21 degrees, 90 degrees Fahrenheit.");
    REQUIRE(read("-5 \xe2\x84\x83 in", "de") == "-5 Grad Celsius in");
    REQUIRE(read("48\xc2\xb0 Cold", "en") == "48 degrees Cold");
    REQUIRE(read("n\xc2\xb0 5", "fr") == "n\xc2\xb0 5"); // "num\xc3\xa9ro"

    REQUIRE(read("Mail info@example.com. Bye", "en") == "Mail info at example dot com. Bye");
    REQUIRE(read("See www.example.com, e.g. 3.5", "en") == "See www dot example dot com, e.g. 3.5");
    REQUIRE(read("@home", "en") == "at home");

    REQUIRE(read("*very* `good` 2 * 3", "en") == "very good 2 * 3");
    REQUIRE(read("\xd0\xb0 & \xd0\xb1", "ru") == "\xd0\xb0 & \xd0\xb1"); // no table
    REQUIRE(read("", "en").empty());
}

TEST_CASE("written text: short forms", "[unit][written-text]") {
    using core_symbols::read;
    REQUIRE(read("Dr. Meier, z. B. Nr. 5 usw.", "de") == "Doktor Meier, zum Beispiel Nummer 5 und so weiter.");
    REQUIRE(read("Tee usw. Danach 5 Mio. Euro bzw. mehr", "de") ==
            "Tee und so weiter. Danach 5 Millionen Euro beziehungsweise mehr");
    REQUIRE(read("Anr. 5, HDr. X", "de") == "Anr. 5, HDr. X");
    REQUIRE(read("Mme Curie et Dr Roux, etc.", "fr") == "Madame Curie et Docteur Roux, et cetera.");
    REQUIRE(read("En EE. UU. vive el Sr. Paz", "es") == "En Estados Unidos vive el se\xc3\xb1or Paz");
}

TEST_CASE("written text: units, amounts, dates, ratios", "[unit][written-text]") {
    using core_quantities::read;
    REQUIRE(read("120 km/h, 5 kg, 1 kg, 80 m² and 1.5 l.", "en") ==
            "120 kilometers per hour, 5 kilograms, one kilogram, 80 square meters and 1.5 liters.");
    REQUIRE(read("1 h und 2 h, 1 km, 250 g", "de") == "eine Stunde und 2 Stunden, ein Kilometer, 250 Gramm");
    REQUIRE(read("1 h, 5 km/h, 3 m²", "fr") == "une heure, 5 kilomètres par heure, 3 mètres carrés");
    REQUIRE(read("1 h, 5 km/h, 5 ha", "es") == "una hora, 5 kilómetros por hora, 5 ha");
    REQUIRE(read("5 minutes, 3 mice, 5 l'eau, 2 m/x", "en") == "5 minutes, 3 mice, 5 l'eau, 2 m/x"); // no units

    REQUIRE(read("$3.50, $1, £0.01, $3.5 million", "en") ==
            "3 dollars and 50 cents, 1 dollar, 1 penny, 3.5 million dollars");
    REQUIRE(read("3,50\u00a0€, 1 €, 50\u202f%", "fr") == "3 euros 50, un euro, 50 pour cent");
    REQUIRE(read("3,50 € y $20", "es") == "3 euros con 50 y 20 dólares");
    REQUIRE(read("3,5 Mio. € in $", "de") == "3,5 Millionen Euro in Dollar");

    REQUIRE(read("24/12/2025, 2025-12-01", "fr") == "24 décembre 2025, premier décembre 2025");
    REQUIRE(read("24/12/2025", "es") == "24 de diciembre de 2025");
    REQUIRE(read("12/24/2025, 03/04/2025, 24/7", "en") == "December 24th, 2025, 03/04/2025, 24/7");
    REQUIRE(read("log-2025-12-24, tiny-82m-q8", "en") == "log-2025-12-24, tiny-82m-q8");
    REQUIRE(read("2025-13-01, 1990-1995", "de") == "2025-13-01, 1990-1995");

    REQUIRE(read("14h30, 21 h, 1h05", "fr") == "14 heures 30, vingt et une heures, une heure 5");
    REQUIRE(read("a la 1:15 y a las 9:00 h.", "es") == "a la una y 15 y a las 9.");
    REQUIRE(read("16:9, 1/2, 3.5.2, 5G", "en") == "16 to 9, one half, 3 point 5 point 2, 5 G");
    REQUIRE(read("1.250.000 und 24.12.2025", "de") == "1.250.000 und 24.12.2025"); // read by num2words
    REQUIRE(read("§ 5, §§ 3", "de") == "Paragraf 5, Paragrafen 3");
}

TEST_CASE("written text: Roman numerals", "[unit][written-text]") {
    using core_quantities::read;
    REQUIRE(read("Henry VIII, World War II, World War I.", "en") == "Henry the 8th, World War 2, World War 1.");
    REQUIRE(read("Did I? Mix VI, the War I fought", "en") == "Did I? Mix VI, the War I fought");
    REQUIRE(read("Ludwig XIV. war", "de") == "Ludwig der 14. war");
    REQUIRE(read("au XIXe siècle, François Ier", "fr") == "au 19e siècle, François premier");
    REQUIRE(read("siglo XX, Felipe VI, Alfonso XII", "es") == "siglo 20, Felipe 6º, Alfonso 12");
}
