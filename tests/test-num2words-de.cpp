// test-num2words-de.cpp — German number expansion for the built-in G2P (#316).
//
// Hermetic: no model, no network, no GPU. This is the harness-blind zone —
// a wrong entry in these tables produces perfectly well-formed phonemes for the
// WRONG WORD, so every numeric check we have passes while the audio is wrong.
// Only a table test catches it.
//
// The regression at the bottom is the reason the file exists: before this,
// `g2p_de` had no number path at all, so "Ich habe 82 Euro" phonemized to
// "ɪç hɑːbə  ɔʏ̯roː" — the 82 silently gone, no error, no warning.

#include "core/g2p_de.h"
#include "core/num2words_de.h"

#include <catch2/catch_test_macros.hpp>

#include <string>

using core_num2words_de::cardinal;
using core_num2words_de::expand;
using core_num2words_de::ordinal;
using core_num2words_de::year;

TEST_CASE("num2words-de: units come FIRST and the compound is one word", "[unit][num2words-de]") {
    // The rule that makes German not-English. Reversing it is audible and wrong,
    // not merely accented.
    REQUIRE(cardinal(21) == "einundzwanzig");
    REQUIRE(cardinal(82) == "zweiundachtzig");
    REQUIRE(cardinal(32) == "zweiunddreißig");
    REQUIRE(cardinal(99) == "neunundneunzig");

    // "ein" inside a compound, "eins" standing alone — never "einsundzwanzig".
    REQUIRE(cardinal(1) == "eins");
    REQUIRE(cardinal(21).substr(0, 3) == "ein");
    REQUIRE(cardinal(21).find("eins") == std::string::npos);
}

TEST_CASE("num2words-de: the stems that are not plain concatenation", "[unit][num2words-de]") {
    // Each of these is a word a naive builder gets wrong in the obvious way.
    REQUIRE(cardinal(16) == "sechzehn"); // not sechszehn
    REQUIRE(cardinal(17) == "siebzehn"); // not siebenzehn
    REQUIRE(cardinal(60) == "sechzig");  // not sechszig
    REQUIRE(cardinal(70) == "siebzig");  // not siebenzig
    REQUIRE(cardinal(30) == "dreißig");  // ß, not dreissig or dreizig

    // …and the neighbours that ARE regular, so the special-casing is not too eager.
    REQUIRE(cardinal(6) == "sechs");
    REQUIRE(cardinal(7) == "sieben");
    REQUIRE(cardinal(13) == "dreizehn");
    REQUIRE(cardinal(40) == "vierzig");
}

TEST_CASE("num2words-de: hundreds and thousands glue, scale words do not", "[unit][num2words-de]") {
    REQUIRE(cardinal(100) == "einhundert");
    REQUIRE(cardinal(101) == "einhunderteins");
    REQUIRE(cardinal(111) == "einhundertelf");
    REQUIRE(cardinal(200) == "zweihundert");
    REQUIRE(cardinal(999) == "neunhundertneunundneunzig");

    REQUIRE(cardinal(1000) == "eintausend");
    REQUIRE(cardinal(1005) == "eintausendfünf");
    REQUIRE(cardinal(12345) == "zwölftausenddreihundertfünfundvierzig");

    // Million/Milliarde are separate words and inflect for number.
    REQUIRE(cardinal(1000000) == "eine Million");
    REQUIRE(cardinal(2000000) == "zwei Millionen");
    REQUIRE(cardinal(1000000000) == "eine Milliarde");

    REQUIRE(cardinal(0) == "null");
}

TEST_CASE("num2words-de: years switch to the cardinal reading at 2000", "[unit][num2words-de]") {
    // German says "neunzehnhundert…" for 1900s but "zweitausend…" for 2000s —
    // there is no German equivalent of English's "twenty twenty six".
    REQUIRE(year(1984) == "neunzehnhundertvierundachtzig");
    REQUIRE(year(1900) == "neunzehnhundert");
    REQUIRE(year(1100) == "elfhundert");
    REQUIRE(year(2000) == "zweitausend");
    REQUIRE(year(2026) == "zweitausendsechsundzwanzig");
}

TEST_CASE("num2words-de: ordinal stems", "[unit][num2words-de]") {
    REQUIRE(ordinal(1) == "erste");
    REQUIRE(ordinal(3) == "dritte");
    REQUIRE(ordinal(7) == "siebte"); // not siebente
    REQUIRE(ordinal(8) == "achte");  // not achtte
    REQUIRE(ordinal(2) == "zweite");
    REQUIRE(ordinal(20) == "zwanzigste"); // -ste from 20 up
}

TEST_CASE("num2words-de: German separators are INVERTED vs English", "[unit][num2words-de]") {
    // The trap most likely to produce plausible-but-wrong audio: in German text
    // the comma is the decimal mark and the period groups thousands.
    REQUIRE(expand("3,14") == "drei Komma eins vier");
    REQUIRE(expand("1.000 Stück") == "eintausend Stück");

    // A period NOT followed by exactly three digits is not a separator, so a
    // sentence-final full stop survives as punctuation.
    REQUIRE(expand("Es kostet 5.") == "Es kostet fünf.");
}

TEST_CASE("num2words-de: signs, percent and non-numeric tokens", "[unit][num2words-de]") {
    REQUIRE(expand("-5 Grad") == "minus fünf Grad");
    REQUIRE(expand("+15%") == "plus fünfzehn Prozent");
    REQUIRE(expand("50%") == "fünfzig Prozent");
    REQUIRE(expand("1. Mai") == "erste Mai");
    REQUIRE(expand("Am 1. Mai") == "Am ersten Mai");
    REQUIRE(expand("am 3. Oktober") == "am dritten Oktober");
    REQUIRE(expand("zum 20. Mal") == "zum zwanzigsten Mal");

    // Alphanumerics are left for the word rules — "mp3" must not become "mp drei".
    REQUIRE(expand("mp3 und x64") == "mp3 und x64");

    // Nothing numeric: byte-identical passthrough.
    REQUIRE(expand("Guten Morgen") == "Guten Morgen");
    REQUIRE(expand("") == "");
}

TEST_CASE("num2words-de: numbers past the largest scale word are read digit by digit", "[unit][num2words-de]") {
    // 13 to 15 digits (ISBN, EAN) used to read past the end of the word table.
    CHECK(expand("ISBN 9783161484100.") == "ISBN neun sieben acht drei eins sechs eins vier acht vier eins null null.");
    CHECK(expand("1000000000000") == "eins null null null null null null null null null null null null");
    CHECK(expand("999999999999999") == "neun neun neun neun neun neun neun neun neun neun neun neun neun neun neun");
    CHECK(expand("200000000000") == "zweihundert Milliarden");
}

TEST_CASE("num2words-de: clock times, numeric dates, ranges, fractions and currency decimals", "[unit][num2words-de]") {
    // Clock times (with and without redundant trailing "Uhr", plus ranges).
    REQUIRE(expand("14:30") == "vierzehn Uhr dreißig");
    REQUIRE(expand("14:30 Uhr") == "vierzehn Uhr dreißig");
    REQUIRE(expand("14:00 Uhr") == "vierzehn Uhr");
    REQUIRE(expand("08:05") == "acht Uhr fünf");
    REQUIRE(expand("01:15") == "ein Uhr fünfzehn");
    REQUIRE(expand("15:00-17:30 Uhr") == "fünfzehn Uhr bis siebzehn Uhr dreißig");
    REQUIRE(expand("08:05\xe2\x80\x93"
                   "09:00") == "acht Uhr fünf bis neun Uhr");

    // Numeric dates (DD.MM.YYYY and ISO YYYY-MM-DD, with dative inflection).
    REQUIRE(expand("22.12.2026") == "zweiundzwanzigste Dezember zweitausendsechsundzwanzig");
    REQUIRE(expand("am 03.10.1990") == "am dritten Oktober neunzehnhundertneunzig");
    REQUIRE(expand("2026-12-22") == "zweiundzwanzigste Dezember zweitausendsechsundzwanzig");
    REQUIRE(expand("am 2026-12-22") == "am zweiundzwanzigsten Dezember zweitausendsechsundzwanzig");

    // Numeric and currency ranges (ASCII hyphen and UTF-8 en-dash).
    REQUIRE(expand("15-20 Minuten") == "fünfzehn bis zwanzig Minuten");
    REQUIRE(expand("15\xe2\x80\x93"
                   "20%") == "fünfzehn bis zwanzig Prozent");
    REQUIRE(expand("10-20 \u20ac") == "zehn bis zwanzig Euro");
    REQUIRE(expand("\u20ac10-\u20ac20") == "zehn Euro bis zwanzig Euro");
    REQUIRE(expand("3-teilig") == "drei-teilig");

    // Common fractions.
    REQUIRE(expand("1/2 Liter") == "ein halb Liter");
    REQUIRE(expand("1/3") == "ein Drittel");
    REQUIRE(expand("3/4 Stunde") == "drei Viertel Stunde");
    REQUIRE(expand("5/8") == "fünf Achtel");

    // Idiomatic two-decimal currency amounts.
    REQUIRE(expand("19,99 \u20ac") == "neunzehn Euro neunundneunzig");
    REQUIRE(expand("\u20ac19,99") == "neunzehn Euro neunundneunzig");
    REQUIRE(expand("1,05 \u20ac") == "ein Euro fünf");
    REQUIRE(expand("0,99 \u20ac") == "neunundneunzig Cent");
    REQUIRE(expand("0,01 \u20ac") == "ein Cent");
    REQUIRE(expand("19,00 \u20ac") == "neunzehn Euro");
    REQUIRE(expand("-2,50 \u20ac") == "minus zwei Euro fünfzig");
    REQUIRE(expand("-\u20ac2,50") == "minus zwei Euro fünfzig");
    REQUIRE(expand("4,50 \u00a3") == "vier Pfund fünfzig");
    REQUIRE(expand("0,50 \u00a3") == "fünfzig Pence");

    // Not ranges, times or fractions: phone numbers, dash chains, scores, verses.
    for (const char* s : {"Tel. 030-123456", "0171-2345678", "555-1234", "978-3-16", "gewann 3-2"})
        REQUIRE(expand(s).find(" bis ") == std::string::npos);
    REQUIRE(expand("800-1200 Leute") == "achthundert bis zwölfhundert Leute");
    REQUIRE(expand("1,5-2,5 Liter") == "eins Komma fünf bis zwei Komma fünf Liter");
    REQUIRE(expand("Johannes 3:16").find("Uhr") == std::string::npos);
    REQUIRE(expand("um 8:30") == "um acht Uhr dreißig");
    REQUIRE(expand("8:30 Uhr") == "acht Uhr dreißig");
    REQUIRE(expand("8:30-9:15") == "acht Uhr dreißig bis neun Uhr fünfzehn");
    REQUIRE(expand("24/7").find("Siebtel") == std::string::npos);

    // Non-date version string must not be misread as a date.
    REQUIRE(expand("1.2.3").find("Februar") == std::string::npos);
}

TEST_CASE("num2words-de: written-out currency reads like the symbol", "[unit][num2words-de]") {
    CHECK(expand("12,50 Euro") == "zwölf Euro fünfzig");
    CHECK(expand("12,50 EUR.") == "zwölf Euro fünfzig.");
    CHECK(expand("0,99 Euro") == "neunundneunzig Cent");
    CHECK(expand("3,20 Dollar") == "drei Dollar zwanzig");
    CHECK(expand("1 Euro") == "ein Euro");
    CHECK(expand("10-20 Euro") == "zehn bis zwanzig Euro");
    CHECK(expand("3,5 Euro") == "drei Komma fünf Euro");
    CHECK(expand("1,50-2,50 Euro") == "ein Euro fünfzig bis zwei Euro fünfzig");
    CHECK(expand("1,50-2,50 \u20ac") == "ein Euro fünfzig bis zwei Euro fünfzig");
    CHECK(expand("1,50-2,50 Meter") == "eins Komma fünf null bis zwei Komma fünf null Meter");
    // Part of a longer word, or a unit of weight: not a currency amount.
    CHECK(expand("12,50 Eurocent") == "zwölf Komma fünf null Eurocent");
    CHECK(expand("2,50 Pfund Mehl") == "zwei Komma fünf null Pfund Mehl");
}

TEST_CASE("num2words-de: ordinals after den and des take -n", "[unit][num2words-de]") {
    CHECK(expand("den 3. Mai") == "den dritten Mai");
    CHECK(expand("Montag, den 03.05.2027") == "Montag, den dritten Mai zweitausendsiebenundzwanzig");
    CHECK(expand("des 20. Jahrhunderts") == "des zwanzigsten Jahrhunderts");
    CHECK(expand("der 3. Mai") == "der dritte Mai");
    // The second ordinal of a pair follows the first.
    CHECK(expand("vom 3. bis 5. Mai") == "vom dritten bis fünften Mai");
    CHECK(expand("1. bis 3. Klasse") == "erste bis dritte Klasse");
}

TEST_CASE("num2words-de: dates without a year", "[unit][num2words-de]") {
    CHECK(expand("am 24.12. feiern wir") == "am vierundzwanzigsten Dezember feiern wir");
    CHECK(expand("Der 24.12. ist frei") == "Der vierundzwanzigste Dezember ist frei");
    // The period of a sentence-final date is also the full stop.
    CHECK(expand("Er kommt am 24.12.") == "Er kommt am vierundzwanzigsten Dezember.");
    CHECK(expand("vom 24.12. bis 26.12. zu") == "vom vierundzwanzigsten Dezember bis sechsundzwanzigsten Dezember zu");
    CHECK(expand("vom 24.12.-26.12. zu") == "vom vierundzwanzigsten Dezember bis sechsundzwanzigsten Dezember zu");
    CHECK(expand("am 24.12. und 31.12. zu") == "am vierundzwanzigsten Dezember und einunddreißigsten Dezember zu");
    // No date cue, or not a calendar date: versions and section numbers.
    for (const char* s : {"Python 3.12.", "Kapitel 3.4. lesen", "am 24.13. da", "ab 1.2.3"})
        CHECK(expand(s).find("Dezember") == std::string::npos);
    CHECK(expand("Kapitel 3.4. lesen").find("April") == std::string::npos);
    CHECK(expand("ab 1.2.3").find("Februar") == std::string::npos);
    CHECK(expand("in der 2.4. Version").find("April") == std::string::npos);
    CHECK(expand("der 3.4. Übung").find("April") == std::string::npos);
}

TEST_CASE("num2words-de: dates and fractions before punctuation", "[unit][num2words-de]") {
    CHECK(expand("am 24.12.2026.") == "am vierundzwanzigsten Dezember zweitausendsechsundzwanzig.");
    CHECK(expand("vom 24.12.2026 bis 02.01.2027") ==
          "vom vierundzwanzigsten Dezember zweitausendsechsundzwanzig bis zweiten Januar "
          "zweitausendsiebenundzwanzig");
    CHECK(expand("nur 3/4.") == "nur drei Viertel.");
    CHECK(expand("nur 3/4, bitte") == "nur drei Viertel, bitte");
}

TEST_CASE("num2words-de: ratios are not clock times", "[unit][num2words-de]") {
    CHECK(expand("im Verhältnis 16:10") == "im Verhältnis sechzehn zu zehn");
    CHECK(expand("Seitenverhältnis 16:9") == "Seitenverhältnis sechzehn zu neun");
    CHECK(expand("16:10-Format") == "sechzehn zu zehn-Format");
    CHECK(expand("um 16:10") == "um sechzehn Uhr zehn");
}

TEST_CASE("num2words-de: the currency unit is spoken, and is invariable", "[unit][num2words-de]") {
    // The unit vanished exactly like the digits did — it is in no dictionary
    // and no letter-to-sound rule. Both written forms occur.
    REQUIRE(expand("\u20ac50") == "f\u00fcnfzig Euro");
    REQUIRE(expand("50\u20ac") == "f\u00fcnfzig Euro");
    REQUIRE(expand("50 \u20ac") == "f\u00fcnfzig Euro");
    REQUIRE(expand("$50") == "f\u00fcnfzig Dollar");
    REQUIRE(expand("\u00a350") == "f\u00fcnfzig Pfund");

    // German units do NOT pluralise: 50 Euro, never 50 Euros.
    REQUIRE(expand("2\u20ac") == "zwei Euro");

    // …but the NUMBER takes its attributive form before the noun: ein Euro,
    // not eins Euro. Only a trailing standalone "eins" changes.
    REQUIRE(expand("1\u20ac") == "ein Euro");
    REQUIRE(expand("101\u20ac") == "einhundertein Euro");
    REQUIRE(expand("21\u20ac") == "einundzwanzig Euro"); // untouched
}

TEST_CASE("num2words-de: #316 regression — German G2P must not DROP numbers", "[unit][num2words-de]") {
    // The bug: g2p_de had no number path, digits are in no dictionary and no
    // letter-to-sound rule, so a numeric token phonemized to "" and vanished.
    // Reproduced on main as:
    //     "Ich habe 82 Euro" -> "ɪç hɑːbə  ɔʏ̯roː"      (note the double space)
    //     "82"               -> ""
    // These assertions fail against an unwired g2p_de — that is the point.
    g2p_de::context ctx;

    const std::string bare = g2p_de::text_to_ipa(ctx, "82");
    INFO("phonemes for '82': '" << bare << "'");
    REQUIRE_FALSE(bare.empty());

    const std::string sentence = g2p_de::text_to_ipa(ctx, "Ich habe 82 Euro");
    INFO("phonemes for 'Ich habe 82 Euro': '" << sentence << "'");
    // Longer than the same sentence without the number, i.e. the number
    // contributed phonemes rather than disappearing.
    const std::string without = g2p_de::text_to_ipa(ctx, "Ich habe Euro");
    REQUIRE(sentence.size() > without.size());

    // And every digit-bearing sentence must produce SOME phonemes for the digits.
    for (const char* t : {"3 Euro", "Im Jahr 1984", "50%", "Am 1. Mai", "3,14"}) {
        const std::string ipa = g2p_de::text_to_ipa(ctx, t);
        INFO("input '" << t << "' -> '" << ipa << "'");
        REQUIRE_FALSE(ipa.empty());
    }
}

TEST_CASE("num2words-de: scores are not clock times", "[unit][num2words-de]") {
    CHECK(expand("Sie gewannen 21:19") == "Sie gewannen einundzwanzig zu neunzehn");
    CHECK(expand("Sie gewannen den ersten Satz 21:19.") == "Sie gewannen den ersten Satz einundzwanzig zu neunzehn.");
    CHECK(expand("mit 21:19 verloren") == "mit einundzwanzig zu neunzehn verloren");
    CHECK(expand("Endstand 3:2") == "Endstand drei zu zwei");
    CHECK(expand("Das Spiel wurde 15:21 verloren") == "Das Spiel wurde fünfzehn zu einundzwanzig verloren");
    // Times stay times, also near such a verb.
    CHECK(expand("Sie siegten um 14:30") == "Sie siegten um vierzehn Uhr dreißig");
    CHECK(expand("Sie gewannen, 14:30 war Schluss") == "Sie gewannen, vierzehn Uhr dreißig war Schluss");
    CHECK(expand("mit 14:30 Uhr") == "mit vierzehn Uhr dreißig");
    CHECK(expand("mit 08:05") == "mit acht Uhr fünf");
    CHECK(expand("Abfahrt 21:19") == "Abfahrt einundzwanzig Uhr neunzehn");
}

TEST_CASE("num2words-de: ordinal ranges, designations and spaced units", "[unit][num2words-de]") {
    CHECK(expand("vom 3.-5. Mai") == "vom dritten bis fünften Mai");
    CHECK(expand("3.\xe2\x80\x93"
                 "5. Mai") == "dritte bis fünfte Mai");
    CHECK(expand("1.-3. Klasse") == "erste bis dritte Klasse");
    CHECK(expand("Boeing 747-800").find(" bis ") == std::string::npos);
    CHECK(expand("Boeing 747-800").find("minus") == std::string::npos);
    CHECK(expand("3,5 %") == "drei Komma fünf Prozent");
    CHECK(expand("3,5\xc2\xa0%") == "drei Komma fünf Prozent");
    CHECK(expand("3,5\xe2\x80\xaf% mehr") == "drei Komma fünf Prozent mehr");
    CHECK(expand("15-20 %") == "fünfzehn bis zwanzig Prozent");
    CHECK(expand("12,50\xc2\xa0\u20ac") == "zwölf Euro fünfzig");
    CHECK(expand("12,50\xc2\xa0"
                 "Euro") == "zwölf Euro fünfzig");
    CHECK(expand("5 Meter") == "fünf Meter");
    CHECK(expand("Seite 5\xc2\xa0") == "Seite fünf\xc2\xa0");
}

TEST_CASE("num2words-de: one of something", "[unit][num2words-de]") {
    CHECK(expand("1 Person, 1 Hund und 1 Katze") == "eine Person, ein Hund und eine Katze");
    CHECK(expand("um 1 Uhr") == "um ein Uhr");
    CHECK(expand("Das kostet 1 Millionen Euro") == "Das kostet eine Million Euro");
    // a name, not a count
    CHECK(expand("Kapitel 1 Der Anfang") == "Kapitel eins Der Anfang");
    CHECK(expand("Formel 1 Rennen") == "Formel eins Rennen");
    CHECK(expand("1 von 3") == "eins von drei");
    CHECK(expand("Version 2.0 ist da") == "Version zwei Punkt null ist da");
    CHECK(expand("am 24.12. um acht").find("Punkt") == std::string::npos);
}
