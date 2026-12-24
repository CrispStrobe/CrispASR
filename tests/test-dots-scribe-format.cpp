// test-dots-scribe-format.cpp — prompt layout, JSON grammar, loop suppression
// and output parsing of the dots-scribe backend (src/core/dots_scribe_format.h).
// Hermetic: no model files. Expected layouts were produced with upstream's
// Decimal-based audio_span().

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "core/dots_scribe_format.h"

using namespace core_dots_scribe;

namespace {

const std::string kEmpty = R"({"speaker_count":0,"segments":[]})";
const std::string kOne = R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0.42,"end_s":2.18,)"
                         R"("text":"hello"}]})";

// Fed one byte at a time and whole, the grammar must give the same verdict.
bool legal(const std::string& s) {
    Grammar whole, bytes;
    const bool a = whole.feed(s) && whole.done();
    bool b = true;
    for (char c : s)
        b = b && bytes.accepts(std::string(1, c)) && bytes.feed(std::string(1, c));
    b = b && bytes.done();
    REQUIRE(a == b);
    return a;
}

std::string with_text(const std::string& body) {
    return R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":1,"text":")" + body + R"("}]})";
}

std::string with_number(const std::string& n) {
    return R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":)" + n + R"(,"end_s":1,"text":"a"}]})";
}

std::string with_speaker(const std::string& n) {
    return R"({"speaker_count":1,"segments":[{"speaker":")" + n + R"(","start_s":0,"end_s":1,"text":"a"}]})";
}

} // namespace

TEST_CASE("audio slots per mel length", "[unit][dots-scribe]") {
    CHECK(audio_slots(0) == 0);
    CHECK(audio_slots(1) == 1);
    CHECK(audio_slots(8) == 1);
    CHECK(audio_slots(9) == 2);
    CHECK(audio_slots(99) == 13);
    CHECK(audio_slots(100) == 13);
    CHECK(audio_slots(101) == 14);
    CHECK(audio_slots(240000) == 31200);
}

TEST_CASE("second markers sit at ceil(s / (duration / slots))", "[unit][dots-scribe]") {
    CHECK(marker_layout(0).empty());

    // Exactly 2 s: the "2" would fall on slot 26 of 26, so it is not written.
    auto two = marker_layout(200);
    REQUIRE(two.size() == 1);
    CHECK(two[0].slot == 0);

    auto m = marker_layout(1000);
    REQUIRE(m.size() == 5);
    for (int i = 0; i < 5; i++) {
        CHECK(m[(size_t)i].second == 2 * i);
        CHECK(m[(size_t)i].slot == 26 * i);
    }
    // 4.50 s has 59 slots, so the step is not a whole number of slots.
    auto r = marker_layout(450);
    REQUIRE(r.size() == 3);
    CHECK(r[1].slot == 27); // ceil(26.22)
    CHECK(r[2].slot == 53); // ceil(52.44)
}

TEST_CASE("prompt spells marker numbers digit by digit", "[unit][dots-scribe]") {
    std::vector<int32_t> digits;
    for (int d = 0; d < 10; d++)
        digits.push_back(100 + d);
    const auto ids = build_prompt({1, 2}, {3}, digits, 7, 1300);
    CHECK((int)std::count(ids.begin(), ids.end(), 7) == audio_slots(1300));
    CHECK(ids[0] == 1);
    CHECK(ids[2] == 100); // "0" precedes the first slot
    CHECK(ids[3] == 7);
    CHECK(ids.back() == 3);
    const int32_t twelve[] = {7, 101, 102, 7};
    CHECK(std::search(ids.begin(), ids.end(), twelve, twelve + 4) != ids.end());
}

TEST_CASE("grammar takes the compact object and nothing else", "[unit][dots-scribe]") {
    CHECK(legal(kEmpty));
    CHECK(legal(kOne));
    CHECK_FALSE(legal("{ \"speaker_count\":0,\"segments\":[]}"));
    CHECK_FALSE(legal(R"({"segments":[],"speaker_count":0})"));
    CHECK_FALSE(legal(R"({"speaker_count":0,"segments":[],})"));
    CHECK_FALSE(legal(R"({"speaker_count":1.5,"segments":[]})"));
    CHECK_FALSE(legal(R"({"speaker_count":-0,"segments":[]})"));
    CHECK_FALSE(legal(kEmpty + "\n"));
    CHECK_FALSE(legal(kEmpty.substr(0, kEmpty.size() - 1)));

    std::string two = kOne;
    const std::string seg = two.substr(two.find("{\"speaker\""), two.size() - 2 - two.find("{\"speaker\""));
    two.insert(two.size() - 2, "," + seg);
    CHECK(legal(two));
    two.insert(two.size() - 2, ",");
    CHECK_FALSE(legal(two)); // trailing comma

    for (const char* ok : {"speaker_0", "speaker_9", "speaker_10", "speaker_99"})
        CHECK(legal(with_speaker(ok)));
    for (const char* bad : {"speaker_", "speaker_01", "speaker_100", "speaker_a", "Speaker_1"})
        CHECK_FALSE(legal(with_speaker(bad)));
}

TEST_CASE("grammar numbers follow JSON", "[unit][dots-scribe]") {
    for (const char* ok : {"0", "7", "10", "0.5", "123.45", "-1", "-0.5", "1e3", "1.5E-2", "2e+1"})
        CHECK(legal(with_number(ok)));
    for (const char* bad : {"", "-", ".5", "1.", "01", "+1", "1e", "1e+", "1.2.3", "NaN", "\"1\"", " 1"})
        CHECK_FALSE(legal(with_number(bad)));
}

TEST_CASE("grammar strings follow JSON and UTF-8", "[unit][dots-scribe]") {
    for (const char* ok :
         {"", "hi", "\xE4\xBD\xA0\xE5\xA5\xBD", "\\\"q\\\" \\\\ \\n \\u4f60", "\xF0\x9F\x98\x80", "a, {b}: [c]"})
        CHECK(legal(with_text(ok)));
    for (const char* bad :
         {"a\nb", "\\x", "\\u12g4", "\xE4\xBD", "\x80", "\xC0\xAF", "\xED\xA0\x80", "\xF5\x80\x80\x80"})
        CHECK_FALSE(legal(with_text(bad)));

    // A token may stop inside a character; the string may not end there.
    Grammar g;
    REQUIRE(g.feed(R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":1,"text":")"));
    CHECK(g.accepts("\xE4\xBD"));
    REQUIRE(g.feed("\xE4\xBD"));
    CHECK_FALSE(g.accepts("\""));
    CHECK(g.accepts("\xA0\"}"));
}

TEST_CASE("loop penalties", "[unit][dots-scribe]") {
    auto of = [](const std::vector<int32_t>& t) { return loop_penalties(t.data(), (int)t.size()); };
    CHECK(of({}).empty());
    CHECK(of({5, 5, 5}).empty());
    CHECK(of({5, 5, 5, 5}).at(5) == 50.0f);
    CHECK(of({1, 2, 1, 2}).empty());
    const auto p2 = of({1, 2, 1, 2, 1, 2});
    REQUIRE(p2.size() == 1);
    CHECK(p2.at(1) == 50.0f); // the token that would start a fourth copy

    // 12 of the last 32, without an exact period.
    std::vector<int32_t> dense;
    int32_t filler = 1000;
    for (int i = 0; i < 12; i++) {
        dense.push_back(9);
        dense.push_back(filler++);
    }
    const auto d = of(dense);
    REQUIRE(d.size() == 1);
    CHECK(d.at(9) == 25.0f);
}

TEST_CASE("loop guard only acts inside text and on whole repeated segments", "[unit][dots-scribe]") {
    const int32_t TEXT = 1, SPEAKER = 2, SEP = 3;
    {
        LoopGuard g(TEXT, SPEAKER, SEP);
        for (int i = 0; i < 6; i++)
            g.advance(40, "0"); // digits outside a text value
        CHECK(g.penalties().empty());
        g.advance(TEXT, "text");
        g.advance(SEP, "\":\"");
        for (int i = 0; i < 4; i++)
            g.advance(41, "ha");
        CHECK(g.penalties().count(41) == 1);
        g.advance(42, "\\\""); // an escaped quote does not close the value
        for (int i = 0; i < 4; i++)
            g.advance(41, "ha");
        CHECK(g.penalties().count(41) == 1);
        g.advance(43, "\"},{\"");
        CHECK(g.penalties().empty());
    }
    {
        // Three identical 14-token segments: the third is discouraged from its
        // 10th token on.
        LoopGuard g(TEXT, SPEAKER, SEP);
        auto segment = [&](int upto) {
            g.advance(SPEAKER, "speaker");
            g.advance(SEP, "\":\"");
            for (int i = 2; i < upto; i++)
                g.advance(100 + i, "x");
        };
        segment(14);
        segment(14);
        segment(9);
        CHECK(g.penalties().empty());
        g.advance(109, "x");
        const auto p = g.penalties();
        REQUIRE(p.size() == 1);
        CHECK(p.at(110) == 50.0f);
    }
}

TEST_CASE("drafter guesses the JSON scaffolding", "[unit][dots-scribe]") {
    std::vector<std::string> pieces = {"speaker", "\":\"", "_", "\",\"", "start", "_s", "\":", ",\"",
                                       "end",     "text",  ".", "},{\"", "{\"",   "hi", ".\"", "\"},{\""};
    const int32_t FIRST_DIGIT = (int32_t)pieces.size();
    for (char d = '0'; d <= '9'; d++)
        pieces.push_back(std::string(1, d));
    auto id = [&](const std::string& p) {
        return (int32_t)(std::find(pieces.begin(), pieces.end(), p) - pieces.begin());
    };
    REQUIRE(id("0") == FIRST_DIGIT);
    auto feed = [&](Drafter& d, const std::vector<std::string>& tokens) {
        for (const std::string& t : tokens)
            d.advance(id(t), t);
    };
    auto drafted = [&](Drafter& d, bool text_closed = false) {
        std::string out;
        for (int32_t t : d.draft(text_closed))
            out += pieces[(size_t)t];
        return out;
    };

    Drafter d(pieces);
    CHECK(drafted(d).empty());
    feed(d, {"{\""});
    CHECK(drafted(d) == "speaker\":\"speaker_");
    feed(d, {"speaker", "\":\"", "speaker", "_"});
    CHECK(drafted(d).empty()); // who speaks is not guessed
    feed(d, {"1"});
    CHECK(drafted(d) == "\",\"start_s\":0.");
    feed(d, {"\",\"", "start", "_s", "\":", "1", "2"});
    CHECK(drafted(d) == ".");
    feed(d, {".", "3"});
    CHECK(drafted(d).empty()); // there may be a second decimal
    feed(d, {"4"});
    CHECK(drafted(d) == ",\"end_s\":12."); // the second it started in
    feed(d, {",\"", "end", "_s", "\":", "1"});
    CHECK(drafted(d) == "2."); // the rest of a guess that is right so far
    feed(d, {"5", ".", "0", "6"});
    CHECK(drafted(d) == ",\"text\":\"");
    feed(d, {",\"", "text", "\":\"", "hi"});
    CHECK(drafted(d).empty()); // words are not guessed
    feed(d, {".\""});
    CHECK(drafted(d, /*text_closed=*/true) == "},{\"speaker\":\"speaker_");
    feed(d, {"},{\"", "speaker", "\":\"", "speaker", "_", "0"});
    CHECK(drafted(d) == "\",\"start_s\":15."); // where the last turn ended

    // A whole number of seconds, and a segment opened by a longer token.
    feed(d, {"\",\"", "start", "_s", "\":", "7", ",\""});
    CHECK(drafted(d) == "end_s\":7.");
    feed(d, {"\"},{\""});
    CHECK(drafted(d) == "speaker\":\"speaker_");
    // An unexpected spelling silences it until the next segment.
    feed(d, {"hi"});
    CHECK(drafted(d).empty());
    feed(d, {"\":\""});
    CHECK(drafted(d).empty());
    feed(d, {"{\""});
    CHECK(drafted(d) == "speaker\":\"speaker_");

    pieces[(size_t)id("_s")] = "other";
    Drafter off(pieces);
    off.advance(id("{\""), "{\"");
    CHECK(off.draft(false).empty());
}

TEST_CASE("pick_token takes the best legal token", "[unit][dots-scribe]") {
    std::vector<std::string> pieces(40, "zz");
    pieces[20] = "{\"";
    pieces[21] = "{\"speaker";
    pieces[22] = "";                     // special
    std::vector<float> logits(48, 5.0f); // wider than the vocabulary, as padded heads are
    logits[20] = 1.0f;
    logits[21] = 2.0f;
    logits[22] = 9.0f;
    logits[45] = 99.0f;
    Grammar g;
    CHECK(pick_token(logits.data(), (int)logits.size(), g, pieces) == 21); // past the first eight candidates
    std::vector<float> none(40, 0.0f);
    pieces[20] = pieces[21] = "zz";
    CHECK(pick_token(none.data(), (int)none.size(), g, pieces) == -1);
}

TEST_CASE("parse reads turns and orders them", "[unit][dots-scribe]") {
    CHECK(parse(kEmpty, 5).complete);
    CHECK(parse(kEmpty, 5).turns.empty());

    const auto one = parse(kOne, 5);
    REQUIRE(one.complete);
    REQUIRE(one.turns.size() == 1);
    CHECK(one.turns[0].speaker == 0);
    CHECK(one.turns[0].t0_cs == 42);
    CHECK(one.turns[0].t1_cs == 218);
    CHECK(one.turns[0].text == "hello");

    const auto esc = parse(with_text("a\\\"b\\\\c \\u4f60 \\ud83d\\ude00 \\ud83d"), 5);
    REQUIRE(esc.turns.size() == 1);
    CHECK(esc.turns[0].text == "a\"b\\c \xE4\xBD\xA0 \xF0\x9F\x98\x80 \xEF\xBF\xBD");
    const auto nul = parse(with_text("a\\u0000b"), 5);
    REQUIRE(nul.turns.size() == 1);
    CHECK(nul.turns[0].text == "a\xEF\xBF\xBD\x62"); // text is handed out as a C string

    const auto many = parse(R"({"speaker_count":2,"segments":[)"
                            R"({"speaker":"speaker_1","start_s":3,"end_s":2,"text":"reversed"},)"
                            R"({"speaker":"speaker_12","start_s":1.5e0,"end_s":99,"text":" overlong "},)"
                            R"({"speaker":"speaker_0","start_s":1,"end_s":2,"text":"  "},)"
                            R"({"speaker":"speaker_0","start_s":1e300,"end_s":1e300,"text":"late"}]})",
                            10);
    CHECK(many.complete);
    CHECK(many.out_of_range == 1);
    REQUIRE(many.turns.size() == 2);
    CHECK(many.turns[0].speaker == 12);
    CHECK(many.turns[0].t0_cs == 150);
    CHECK(many.turns[0].t1_cs == 1000);
    CHECK(many.turns[0].text == "overlong");
    CHECK(many.turns[1].t0_cs == 300);
    CHECK(many.turns[1].t1_cs == 301);
    CHECK(many.turns[0].late_end);
    CHECK_FALSE(many.turns[1].late_end);

    // Up to a second past the end is shortened without a flag.
    auto ending = [](const char* end_s) {
        return parse(std::string(R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":6.0,"end_s":)") +
                         end_s + R"(,"text":"x"}]})",
                     7.17);
    };
    for (const char* end_s : {"7.0", "7.17", "8.17"}) {
        REQUIRE(ending(end_s).turns.size() == 1);
        CHECK_FALSE(ending(end_s).turns[0].late_end);
    }
    for (const char* end_s : {"8.18", "49.0", "1e300"}) {
        REQUIRE(ending(end_s).turns.size() == 1);
        CHECK(ending(end_s).turns[0].late_end);
        CHECK(ending(end_s).turns[0].t1_cs == 717);
    }
}

TEST_CASE("parse keeps the finished turns of a truncated answer", "[unit][dots-scribe]") {
    const std::string cut = kOne.substr(0, kOne.size() - 2) + R"(,{"speaker":"speaker_1","start_s":3.1,"end_s":4,"te)";
    const auto t = parse(cut, 5);
    CHECK_FALSE(t.complete);
    REQUIRE(t.turns.size() == 1);
    CHECK(t.turns[0].text == "hello");
    // Every prefix parses without reading past the end.
    for (size_t n = 0; n <= kOne.size(); n++)
        CHECK(parse(kOne.substr(0, n), 5).complete == (n == kOne.size()));
}
