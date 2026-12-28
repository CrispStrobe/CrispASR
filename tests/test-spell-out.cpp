// test-spell-out.cpp: core/spell_out.h, numbers and amounts as words for TTS models that take plain text.

#include "core/spell_out.h"

#include <catch2/catch_test_macros.hpp>

using core_spell_out::apply;

TEST_CASE("spell out: the languages, found from the words", "[unit][spell-out]") {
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
          "\xe4\xbb\x8a\xe5\xa4\xa9\xe6\x98\xaf 2024 \xe5\xb9\xb4", "Mam 3 koty i dom, które są bardzo duże."})
        REQUIRE(apply(t, "") == t);
    REQUIRE(apply("Mam 3 koty.", "pl") == "Mam 3 koty.");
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
    REQUIRE(language("Aperto alle ore 17:45", "") == "it");
    REQUIRE(language("Aberto até 17:45", "") == "pt");
    // not one of them, or not clear
    for (const char* t : {"Open tot 17:45", "Klokken 17:45 til 18:30", "Room 12", "17:45", "Meeting at 14:30 Uhr"})
        REQUIRE(language(t, "").empty());
    REQUIRE(language("Meeting at 5:30 pm", "it") == "it"); // the setting counts before single words
}

TEST_CASE("spell out: Italian", "[unit][spell-out]") {
    const auto it = [](const char* t) { return apply(t, "it"); };
    REQUIRE(apply("La stanza misura 25 m² e costa 850 € al mese.", "") ==
            "La stanza misura venticinque metri quadrati e costa ottocentocinquanta euro al mese.");
    REQUIRE(it("dalle 9:15 alle 17.45, ma non il 06/01/2026") ==
            "dalle nove e quindici alle diciassette e quarantacinque, ma non il sei gennaio duemilaventisei");
    REQUIRE(it("L'auto pesa 1.250 kg e va a 120 km/h.") ==
            "L'auto pesa milleduecentocinquanta chilogrammi e va a centoventi chilometri all'ora.");
    REQUIRE(it("del 7,5 % a 12,99 €") == "del sette virgola cinque per cento a dodici euro e novantanove");
    REQUIRE(it("1 euro, 1 persona, 1 studente, 1 ora, 1 kg e 1.") ==
            "un euro, una persona, uno studente, un'ora, un chilogrammo e uno.");
    REQUIRE(it("21, 23, 28, 81, 103, 108, 180, 1003, 2000") ==
            "ventuno, ventitré, ventotto, ottantuno, centotré, centotto, centottanta, milletré, duemila");
    REQUIRE(it("Il 1° gennaio, 30° all'ombra, il 3º posto, la 23ª volta") ==
            "Il primo gennaio, trenta gradi all'ombra, il terzo posto, la ventitreesima volta");
    REQUIRE(it("Luigi XIV, il XX secolo, la II guerra mondiale: 1945") ==
            "Luigi quattordicesimo, il ventesimo secolo, la seconda guerra mondiale: millenovecentoquarantacinque");
    REQUIRE(it("Nel 1987 200 persone, 12 500 persone") ==
            "Nel millenovecentottantasette duecento persone, dodicimilacinquecento persone");
    REQUIRE(it("2.4Ghz, 1.200.000") == "due punto quattro Ghz, un milione duecentomila");
}

TEST_CASE("spell out: Portuguese", "[unit][spell-out]") {
    const auto pt = [](const char* t) { return apply(t, "pt-BR"); };
    REQUIRE(apply("O quarto tem 25 m² e custa 850 € por mês.", "") ==
            "O quarto tem vinte e cinco metros quadrados e custa oitocentos e cinquenta euros por mês.");
    REQUIRE(pt("das 9:15 às 14h30, mas não em 06/01/2026") ==
            "das nove e quinze às catorze e trinta, mas não em seis de janeiro de dois mil e vinte e seis");
    REQUIRE(pt("1.250 kg e 120 km/h") == "mil duzentos e cinquenta quilogramas e cento e vinte quilômetros por hora");
    REQUIRE(pt("R$ 12,99, R$ 0,50, 1 real, 12,99 €, 7,5 %") ==
            "doze reais e noventa e nove centavos, cinquenta centavos, um real, doze euros e noventa e nove, "
            "sete vírgula cinco por cento");
    REQUIRE(pt("2 horas, 2 dias, 200 pessoas, 1 pessoa, 22.000 cidades") ==
            "duas horas, dois dias, duzentas pessoas, uma pessoa, vinte e duas mil cidades");
    REQUIRE(pt("100, 101, 1100, 1987, 2000001") ==
            "cem, cento e um, mil e cem, mil novecentos e oitenta e sete, dois milhões e um");
    REQUIRE(pt("Dom João VI, século XX, o 3º lugar, a 2ª vez") ==
            "Dom João sexto, século vinte, o terceiro lugar, a segunda vez");
}

TEST_CASE("spell out: Russian", "[unit][spell-out]") {
    const auto ru = [](const std::string& t) { return core_spell_out::apply(t, "ru"); };
    REQUIRE(ru("Комната 25 м² стоит 850 € в месяц.") ==
            "Комната двадцать пять квадратных метров стоит восемьсот пятьдесят евро в месяц.");
    REQUIRE(ru("1 руб., 2 рубля, 5 ₽, 101,50 руб., $3,5 млн") ==
            "один рубль, 2 рубля, пять рублей, сто один рубль пятьдесят копеек, три с половиной миллиона долларов");
    REQUIRE(ru("Открыто с 9:15 до 17:45, но не 06.01.2026.") ==
            "Открыто с девяти пятнадцати до семнадцати сорока пяти, но не шестого января две тысячи двадцать шестого "
            "года.");
    REQUIRE(
        ru("в 1987 году, к 1976 году, 6 января 2026 г., в XIX веке, 1990-х") ==
        "в тысяча девятьсот восемьдесят седьмом году, к тысяча девятьсот семьдесят шестому году, шестого января две "
        "тысячи двадцать шестого года, в девятнадцатом веке, тысяча девятьсот девяностых");
    REQUIRE(ru("1 книга, 1 книгу, 2 минуты, 1,5 т, 2,3 т, около 800 человек, из 117 лыжниц") ==
            "одна книга, одну книгу, две минуты, полторы тонны, две целых три десятых тонны, около восьмисот человек, "
            "из ста семнадцати лыжниц");
    REQUIRE(ru("5-й этаж, 3-я глава, счёт 3:2, № 5, 007") ==
            "пятый этаж, третья глава, счёт три два, номер пять, ноль ноль семь");
    // Without a language: Russian is recognised, its neighbours are left alone.
    REQUIRE(apply("Комната стоит 850 €.", "") == "Комната стоит восемьсот пятьдесят евро.");
    REQUIRE(apply("Поезд № 5 приходит в 14:30 на 3-й путь.", "") ==
            "Поезд номер пять приходит в четырнадцать тридцать на третий путь.");
    REQUIRE(apply("Това струва 25 € и е 5 км.", "") == "Това струва 25 € и е 5 км.");
    REQUIRE(apply("Комната стоит 850 €.", "bg") == "Комната стоит 850 €.");
    REQUIRE(apply("Це коштує 5 км.", "") == "Це коштує 5 км.");
}

TEST_CASE("spell out: languages without words here keep their figures", "[unit][spell-out]") {
    for (const char* t : {"Camera are 25 m² și costă 850 € pe lună.", "Værelset er 25 m² og koster 850 €.",
                          "Rummet är 25 m² och kostar 850 €.", "L'habitació té 25 m² i costa 850 €, més 5 % després.",
                          "Oda 25 m² ve fiyatı 850 €."})
        for (const char* lang : {"", "en"})
            REQUIRE(apply(t, lang) == t);
    REQUIRE(apply("Camera are 25 m² la 850 €.", "ro") == "Camera are 25 m² la 850 €.");
    REQUIRE(apply("Der Präsident Erdoğan zahlt mit der Bahn nur 5 €.", "") ==
            "Der Präsident Erdoğan zahlt mit der Bahn nur fünf Euro.");
    REQUIRE(apply("L'auto pesa 5 kg e va a 120 km/h.", "") ==
            "L'auto pesa cinque chilogrammi e va a centoventi chilometri all'ora.");
}

TEST_CASE("spell out: for espeak-ng", "[unit][spell-out]") {
    using core_spell_out::for_espeak;
    REQUIRE(for_espeak("It is 25 m² for $3.50.", "en-us") ==
            "It is twenty five square meters for three dollars and fifty cents.");
    REQUIRE(for_espeak("Das *Zimmer* hat 25 m².", "de") == "Das Zimmer hat fünfundzwanzig Quadratmeter.");
    REQUIRE(for_espeak("Комната 25 м², 5 книг.", "ru") == "Комната двадцать пять квадратных метров, 5 книг.");
    REQUIRE(for_espeak("25 m²", "pt-br") == "vinte e cinco metros quadrados");
    REQUIRE(for_espeak("Pokój ma 25 m².", "pl") == "Pokój ma 25 m².");
    REQUIRE(for_espeak("25 m²", "") == "25 m²");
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
