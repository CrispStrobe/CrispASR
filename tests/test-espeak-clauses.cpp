// The marks that espeak-ng leaves out of its phonemes (core/espeak_clauses.h). The ranges are those that espeak-ng 1.51
// reported for these texts.

#include <catch2/catch_test_macros.hpp>

#include "core/espeak_clauses.h"

#include <string>

namespace {
char mark(const std::string& s, bool last = false) {
    return core_espeak::clause_mark(s.data(), s.data() + s.size(), last);
}
std::string marks(const std::string& s) {
    const std::vector<char> m = core_espeak::clause_marks(s);
    return std::string(m.begin(), m.end());
}
} // namespace

TEST_CASE("espeak clauses: the mark before the character that espeak read ahead", "[unit][espeak-clauses]") {
    REQUIRE(mark("Guten Morgen, i") == ',');
    REQUIRE(mark("ch komme. W") == '.');
    REQUIRE(mark("ie geht es? J") == '?');
    REQUIRE(mark("a! N") == '!');
    REQUIRE(mark("ein; d") == ';');
    REQUIRE(mark("och: s") == ':');
    REQUIRE(mark("o – o") == ';');
    REQUIRE(mark(". h. \"") == '.');
    REQUIRE(mark("a va ? «") == '?');
    REQUIRE(mark(" dog... y") == '.');
    REQUIRE(mark("mith's (really?)") == '?');
    REQUIRE(mark("schön, ü") == ',');
    REQUIRE(mark("Wirklich?! D") == '?');
}

TEST_CASE("espeak clauses: the end of the text", "[unit][espeak-clauses]") {
    REQUIRE(mark("es", true) == 0);
    REQUIRE(mark("ien !", true) == '!');
    REQUIRE(mark("He said \"no.\" ", true) == '.');
    REQUIRE(mark("It costs 3.14", true) == 0);
    REQUIRE(mark("3.1", true) == 0);
    REQUIRE(mark("", true) == 0);
    REQUIRE(mark("", false) == 0);
}

TEST_CASE("espeak clauses: marks of a whole text", "[unit][espeak-clauses]") {
    REQUIRE(marks("Hello, world. It costs 3.14 or so: really?! Yes...") == ",.:?.");
    REQUIRE(marks("« Oui » : bien !") == ":!");
    REQUIRE(marks("no marks") == "");
    REQUIRE(marks("你好。") == ".");
}

TEST_CASE("espeak clauses: joined", "[unit][espeak-clauses]") {
    std::string out;
    core_espeak::add_clause(out, " həlˈoʊ ", ',');
    core_espeak::add_clause(out, "  ", '.');
    core_espeak::add_clause(out, "wˈɜːld", '.');
    core_espeak::add_clause(out, "jˈɛs", 0);
    REQUIRE(out == "həlˈoʊ, wˈɜːld. jˈɛs");
}
