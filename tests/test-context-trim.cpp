// crispasr_context_trim.h: the pieces of a long recording without the context they were transcribed with.

#include <catch2/catch_test_macros.hpp>

#include "crispasr_context_trim.h"

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

using namespace crispasr_context_trim;

namespace {

crispasr_segment with_words(std::string text, std::initializer_list<std::pair<const char*, int>> words) {
    crispasr_segment s;
    s.text = std::move(text);
    for (const auto& [word, t] : words)
        s.words.push_back({word, t, t + 10});
    s.t0 = s.words.front().t0;
    s.t1 = s.words.back().t1;
    return s;
}

crispasr_segment with_tokens(std::string text, std::initializer_list<std::pair<const char*, int>> tokens) {
    crispasr_segment s;
    s.text = std::move(text);
    s.t1 = 1000;
    for (const auto& [piece, t] : tokens) {
        crispasr_token token;
        token.text = piece;
        token.t0 = t;
        token.t1 = t < 0 ? -1 : t + 5;
        s.tokens.push_back(token);
    }
    return s;
}

} // namespace

TEST_CASE("context: words outside the piece go", "[unit][context-trim]") {
    std::vector<crispasr_segment> segs = {with_words("one two three", {{"one", 10}, {" two", 100}, {"three", 190}})};
    trim(segs, 50, 250);
    REQUIRE(segs.size() == 1);
    CHECK(segs[0].text == "two three"); // with a space, whether the words have one or not
    CHECK(segs[0].t0 == 100);
    CHECK(segs[0].t1 == 200);
    trim(segs, 500, 900);
    CHECK(segs.empty());
}

TEST_CASE("context: no space between Chinese words, one next to Latin letters", "[unit][context-trim]") {
    std::vector<crispasr_segment> segs = {
        with_words("", {{"\xe4\xbb\x8a", 10}, {"\xe5\xa4\xa9", 20}, {"\xe5\xa4\xa9", 30}})};
    trim(segs, 15, 100);
    REQUIRE(segs.size() == 1);
    CHECK(segs[0].text == "\xe5\xa4\xa9\xe5\xa4\xa9");
    segs = {with_words("", {{"caf\xc3\xa9", 10}, {"noir", 20}})};
    trim(segs, 0, 100);
    CHECK(segs[0].text == "caf\xc3\xa9 noir");
}

TEST_CASE("context: timed letters count as words", "[unit][context-trim]") {
    // as wav2vec2 returns them; "had" starts before the seam and is not cut in two
    const auto had_one = [] {
        return with_tokens("HAD ONE", {{"H", 10}, {"A", 40}, {"D", 60}, {" ", 70}, {"O", 80}, {"N", 90}, {"E", 95}});
    };
    std::vector<crispasr_segment> segs = {had_one()};
    trim(segs, 50, 500);
    REQUIRE(segs.size() == 1);
    CHECK(segs[0].text == "ONE");
    CHECK(segs[0].tokens.size() == 3);
    CHECK(segs[0].t0 == 80);
    segs = {had_one()};
    trim(segs, 0, 50);
    CHECK(segs[0].text == "HAD");
    CHECK(segs[0].t1 == 65);
}

TEST_CASE("context: timed pieces of words, spaces only in the text", "[unit][context-trim]") {
    std::vector<crispasr_segment> segs = {
        with_tokens("The mill, closed.", {{"The", 10}, {"mi", 40}, {"ll", 60}, {",", 65}, {"clos", 90}, {"ed.", 99}})};
    trim(segs, 30, 80);
    REQUIRE(segs.size() == 1);
    CHECK(segs[0].text == "mill,");
}

TEST_CASE("context: without times only a whole segment can go", "[unit][context-trim]") {
    std::vector<crispasr_segment> segs = {with_tokens("a b", {{"a", -1}, {" b", -1}})};
    trim(segs, 300, 600);
    REQUIRE(segs.size() == 1);
    CHECK(segs[0].text == "a b");
    CHECK(segs[0].tokens.size() == 2);
    trim(segs, 600, 900);
    CHECK(segs.empty());
}

TEST_CASE("context: a word from both sides of a seam stays once", "[unit][context-trim]") {
    const std::vector<crispasr_segment> earlier = {with_words("at the mill", {{"at", 10}, {"the", 50}, {"mill.", 90}})};
    std::vector<crispasr_segment> later = {with_words("Mill the roof", {{"Mill", 110}, {"the", 150}, {"roof", 190}})};
    CHECK(drop_repeats(earlier, later, 40));
    REQUIRE(later.size() == 1);
    CHECK(later[0].text == "the roof"); // the other "the" is a second one

    later = {with_words("mill", {{"mill", 100}})};
    CHECK(drop_repeats(earlier, later, 40));
    CHECK(later.empty());

    later = {with_tokens("x", {{"x", -1}})};
    CHECK_FALSE(drop_repeats(earlier, later, 40)); // no times, not settled
    CHECK(later.size() == 1);
}
