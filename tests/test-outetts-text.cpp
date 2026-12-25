// What OuteTTS is given to read (core/outetts_text.h). The expected values are
// the output of the outetts 0.3.3 package, except where a comment says so.
#include <catch2/catch_test_macros.hpp>

#include "core/outetts_text.h"

#include <string>

static std::string read(const std::string& text) {
    std::string out;
    for (const auto& w : core_outetts::process_text(text)) {
        if (!out.empty())
            out += ' ';
        for (char c : w.before)
            out += core_outetts::mark_token(c);
        out += w.text;
        for (char c : w.after)
            out += core_outetts::mark_token(c);
    }
    return out;
}

TEST_CASE("outetts: punctuation becomes tokens of its own", "[unit][outetts]") {
    CHECK(read("Hello, world. How are you?") == "hello<|comma|> world<|period|> how are you<|question_mark|>");
    CHECK(read("Well... yes!") == "well<|period|><|period|><|period|> yes<|exclamation_mark|>");
    CHECK(read("e.g. this") == "e<|period|> g<|period|> this");
    CHECK(read("the state-of-the-art (new) one") == "the state of the art new one");
    CHECK(read("It's 'quoted' `code`") == "its quoted code");
    CHECK(read(". hi") == "hi");
    CHECK(read("").empty());
    CHECK(read(" ... ").empty());
}

TEST_CASE("outetts: marks that the package sees as one symbol are dropped", "[unit][outetts]") {
    CHECK(read("a \"b\" c") == "a<|double_quote|> b<|double_quote|> c");
    CHECK(read("\"Yes,\" he said.") == "yes he said<|period|>");
    CHECK(read("(Yes.) No?!") == "yes<|period|> no<|question_mark|><|exclamation_mark|>");
}

TEST_CASE("outetts: numbers are read out in English", "[unit][outetts]") {
    CHECK(read("In 2023 we paid $1,500.50!") ==
          "in two thousand and twentythree we paid one<|comma|> five hundred<|period|> fifty<|exclamation_mark|>");
    CHECK(read("21st iPhone15 10:30") == "twentyone st iphone fifteen ten thirty");
    CHECK(core_outetts::number_words("0") == "zero");
    CHECK(core_outetts::number_words("007") == "seven");
    CHECK(core_outetts::number_words("110") == "one hundred and ten");
    CHECK(core_outetts::number_words("1000001") == "one million and one");
    CHECK(core_outetts::number_words("1234567") ==
          "one million, two hundred and thirty-four thousand, five hundred and sixty-seven");
    // The package fails above 36 digits; here they are read one by one.
    CHECK(core_outetts::number_words(std::string(37, '1')).substr(0, 7) == "one one");
}

TEST_CASE("outetts: other scripts are transliterated", "[unit][outetts]") {
    CHECK(read("Über die Straße – schön…") == "uber die strasse schon<|period|><|period|><|period|>");
    CHECK(read("L'été où j'ai vu l'homme; oui?") == "lete ou jai vu lhomme oui<|question_mark|>");
    CHECK(read("내일 오전에 회의 자료를 보내주세요.") == "naeil ojeone hoeui jalyoleul bonaejuseyo<|period|>");
    // Cut by rule, not by the package's dictionary, which has desu, nihao and
    // shijie as words.
    CHECK(read("明日は会議です。") == "mingri ha huiyi de su<|period|>");
    CHECK(read("你好，世界！") == "ni hao<|comma|> shi jie<|exclamation_mark|>");
}
