// core/vibevoice_draft.h — guesses for the JSON around VibeVoice-ASR's text.
// Decoding verifies every guess, so these tests pin how often it is right.
#include <catch2/catch_test_macros.hpp>

#include "core/vibevoice_draft.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace {

using Pieces = std::vector<std::string>;

struct Vocab {
    std::unordered_map<std::string, int32_t> ids;
    Pieces pieces;
    int32_t id(const std::string& piece) {
        const auto it = ids.emplace(piece, (int32_t)pieces.size());
        if (it.second)
            pieces.push_back(piece);
        return it.first->second;
    }
};

const Pieces kStructure = {"Start", "End", "Speaker", "Content", "\":", "\":\"", ",\"", "{\"", "\"},{\"", "0",
                           "1",     "2",   "3",       "4",       "5",   "6",     "7",   "8",   "9",       "."};

Vocab structure_vocab() {
    Vocab v;
    for (const std::string& p : kStructure)
        v.id(p);
    return v;
}

// Feeds `pieces` and returns the guess that follows, as pieces.
Pieces guess_after(Vocab v, const Pieces& pieces) {
    for (const std::string& p : pieces)
        v.id(p);
    core_vibevoice::AnswerDrafter d(v.ids);
    for (const std::string& p : pieces)
        d.accept(v.id(p), p);
    Pieces out;
    for (int32_t t : d.draft())
        out.push_back(v.pieces[(size_t)t]);
    return out;
}

const Pieces kToEnd = {"{\"", "Start", "\":", "1", "3", ".", "6", "9", ",\"", "End", "\":", "1", "9", ".", "0", "2"};

Pieces plus(Pieces a, const Pieces& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

} // namespace

TEST_CASE("vibevoice draft: guesses the JSON between the values", "[unit][vibevoice]") {
    const Vocab v = structure_vocab();
    CHECK(guess_after(v, {}).empty());
    CHECK(guess_after(v, {"["}).empty());
    CHECK(guess_after(v, {"[", "{\""}) == Pieces{"Start", "\":"});
    CHECK(guess_after(v, {"{\"", "Start", "\":", "0"}) == Pieces{",\"", "End", "\":"});
    // A number is finished after its second decimal, not before.
    CHECK(guess_after(v, {"{\"", "Start", "\":", "1", "3"}).empty());
    CHECK(guess_after(v, {"{\"", "Start", "\":", "1", "3", ".", "6"}).empty());
    // The end is guessed to share all but the last whole digit of the start.
    CHECK(guess_after(v, Pieces(kToEnd.begin(), kToEnd.begin() + 8)) == Pieces{",\"", "End", "\":", "1"});
    CHECK(guess_after(v, kToEnd) == Pieces{",\"", "Speaker", "\":"});
    // A shorter number ends with the comma the model chose.
    CHECK(guess_after(v, {"{\"", "Start", "\":", "2", ".", "5", ",\""}) == Pieces{"End", "\":"});
    CHECK(guess_after(v, plus(kToEnd, {",\"", "Speaker", "\":", "1"})) == Pieces{",\"", "Content", "\":\""});
}

TEST_CASE("vibevoice draft: leaves ordinary text alone and follows a repetition", "[unit][vibevoice]") {
    const Vocab v = structure_vocab();
    const Pieces text = plus(kToEnd, {",\"", "Speaker", "\":", "0", ",\"", "Content", "\":\""});
    CHECK(guess_after(v, text).empty());
    CHECK(guess_after(v, plus(text, {"we", "could", "put", "a", "video"})).empty());
    // JSON-like pieces inside the text are text.
    CHECK(guess_after(v, plus(text, {"the", "End", ",\""})).empty());
    // Four repeated tokens are followed for four more, a longer loop for longer.
    CHECK(guess_after(v, plus(text, {"a", "b", "c", "d", "e", "f", "a", "b", "c", "d"})) == Pieces{"e", "f", "a", "b"});
    Pieces loop = text;
    for (int i = 0; i < 20; i++)
        loop = plus(loop, {"yeah", ","});
    const Pieces next = guess_after(v, loop);
    REQUIRE(next.size() == 16);
    for (size_t i = 0; i < next.size(); i++)
        CHECK(next[i] == (i % 2 ? "," : "yeah"));
    // The text closes with any piece that ends the object.
    CHECK(guess_after(v, plus(text, {"ok", "\"},{\""})) == Pieces{"Start", "\":"});
    CHECK(guess_after(v, plus(text, {"ok", "\"}"})).empty());
}

TEST_CASE("vibevoice draft: a vocabulary without the pieces guesses less, not wrongly", "[unit][vibevoice]") {
    CHECK(guess_after(Vocab{}, {"{\""}).empty());
    Vocab v;
    v.id("Start");
    CHECK(guess_after(v, {"{\""}) == Pieces{"Start"});
}
