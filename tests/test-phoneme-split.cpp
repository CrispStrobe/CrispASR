// test-phoneme-split.cpp: core/phoneme_split.h, how Kokoro divides texts it cannot take at once.
#include "core/phoneme_split.h"

#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

static std::vector<std::string> pieces(const std::string& s, size_t limit, size_t wanted = 0) {
    std::vector<int> strength;
    for (char ch : s)
        strength.push_back(core_phoneme_split::break_after(std::string(1, ch)));
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t end : core_phoneme_split::piece_ends(strength, limit, wanted ? wanted : limit)) {
        out.push_back(s.substr(start, end - start));
        start = end;
    }
    return out;
}

using V = std::vector<std::string>;

TEST_CASE("phoneme split: a text that fits stays whole", "[unit][kokoro]") {
    CHECK(pieces("one. two.", 9) == V{"one. two."});
    CHECK(pieces("a", 1) == V{"a"});
}

TEST_CASE("phoneme split: the strongest break wins, then the most even one", "[unit][kokoro]") {
    CHECK(pieces("aaaa bb, cc. dddd eeee", 16) == V{"aaaa bb, cc.", " dddd eeee"});
    CHECK(pieces("aaaa bbbb, cccc dddd", 16) == V{"aaaa bbbb,", " cccc dddd"});
    CHECK(pieces("aaaa bbbb cccc dddd", 16) == V{"aaaa bbbb ", "cccc dddd"});
}

TEST_CASE("phoneme split: a mark inside a number is no break", "[unit][kokoro]") {
    CHECK(pieces("aaaa 3.5 bbbbbb cccc", 16) == V{"aaaa 3.5 ", "bbbbbb cccc"});
}

TEST_CASE("phoneme split: wanted length only at punctuation", "[unit][kokoro]") {
    CHECK(pieces("aaaa bb. cccc dd. eeee ff.", 100, 10) == V{"aaaa bb.", " cccc dd.", " eeee ff."});
    CHECK(pieces("aaaa bbbb cccc dddd, eeee", 100, 8) == V{"aaaa bbbb cccc dddd,", " eeee"});
    CHECK(pieces("aaaa bbbb cccc dddd", 100, 8) == V{"aaaa bbbb cccc dddd"});
    CHECK(pieces("aaaa bbbb cccc dddd", 16, 8) == V{"aaaa bbbb ", "cccc dddd"});
}

TEST_CASE("phoneme split: every piece fits, nothing is lost, no break needed", "[unit][kokoro]") {
    const std::string sentence = "the captain asked his crew, and then; they left. ";
    std::string text;
    for (int i = 0; i < 40; i++)
        text += sentence;
    for (const std::string& s : {text, std::string(2000, 'a'), std::string(511, ' '), std::string(511, '.')}) {
        for (const size_t limit : {(size_t)1, (size_t)2, (size_t)7, (size_t)100, (size_t)510}) {
            for (const size_t wanted : {limit, (limit + 2) / 3}) {
                std::string joined;
                for (const std::string& p : pieces(s, limit, wanted)) {
                    CHECK(!p.empty());
                    CHECK(p.size() <= limit);
                    joined += p;
                }
                CHECK(joined == s);
            }
        }
    }
    CHECK(pieces("", 5).size() == 1);
}
