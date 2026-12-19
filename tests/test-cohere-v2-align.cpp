// test-cohere-v2-align.cpp — ctc_forced_align_labels(), the label-id entry point
// Cohere Transcribe 2's word timestamps use (src/align.cpp). Synthetic logits:
// each frame strongly prefers one class, so the expected path is unambiguous.

#include <catch2/catch_test_macros.hpp>

#include "align.h"

#include <vector>

namespace {

constexpr int V = 6, BLANK = 5;

// One row per frame, `hot` gets a large logit, everything else 0.
std::vector<float> frames(const std::vector<int>& hot) {
    std::vector<float> l(hot.size() * V, 0.0f);
    for (size_t t = 0; t < hot.size(); t++)
        l[t * V + hot[t]] = 10.0f;
    return l;
}

} // namespace

TEST_CASE("alignment follows label peaks with half-open frame spans", "[unit][cohere_v2-align]") {
    //                 t: 0      1  2  3      4  5
    auto l = frames({BLANK, 1, 1, BLANK, 2, BLANK});
    auto s = ctc_forced_align_labels(l.data(), 6, V, {1, 2}, BLANK);
    REQUIRE(s.size() == 2);
    CHECK(s[0].start == 1);
    CHECK(s[0].end == 3);
    CHECK(s[1].start == 4);
    CHECK(s[1].end == 5);
}

TEST_CASE("adjacent repeats need a blank between them", "[unit][cohere_v2-align]") {
    auto l = frames({3, BLANK, 3});
    auto s = ctc_forced_align_labels(l.data(), 3, V, {3, 3}, BLANK);
    REQUIRE(s.size() == 2);
    CHECK(s[0].start == 0);
    CHECK(s[0].end == 1);
    CHECK(s[1].start == 2);
    CHECK(s[1].end == 3);
    // two frames cannot hold "3 3" (no room for the separating blank)
    auto l2 = frames({3, 3});
    CHECK(ctc_forced_align_labels(l2.data(), 2, V, {3, 3}, BLANK).empty());
}

TEST_CASE("split frames give the same spans as repeated logits", "[unit][cohere_v2-align]") {
    const auto logits = frames({1, BLANK, 3});
    const auto doubled = frames({1, 1, BLANK, BLANK, 3, 3});
    const std::vector<int> labels{1, 2, 2, 3};
    const auto expected = ctc_forced_align_labels(doubled.data(), 6, V, labels, BLANK);
    const auto actual = ctc_forced_align_labels(logits.data(), 3, V, labels, BLANK, true);
    REQUIRE(expected.size() == labels.size());
    REQUIRE(actual.size() == labels.size());
    for (size_t i = 0; i < labels.size(); ++i) {
        CHECK(actual[i].start == expected[i].start);
        CHECK(actual[i].end == expected[i].end);
    }
}

TEST_CASE("invalid input yields no spans", "[unit][cohere_v2-align]") {
    auto l = frames({1, 2, 3});
    CHECK(ctc_forced_align_labels(l.data(), 3, V, {}, BLANK).empty());
    CHECK(ctc_forced_align_labels(l.data(), 3, V, {1, BLANK}, BLANK).empty());   // the blank is not a label
    CHECK(ctc_forced_align_labels(l.data(), 3, V, {1, 2, 3, 4}, BLANK).empty()); // more labels than frames
    CHECK(ctc_forced_align_labels(nullptr, 3, V, {1}, BLANK).empty());
}
