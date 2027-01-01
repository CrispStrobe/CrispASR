// test-sortformer-cache.cpp — model-free unit tests for Sidon PR #27's speaker-cache ranking.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/sortformer_cache.h"

#include <cmath>
#include <limits>
#include <vector>

using Catch::Approx;

TEST_CASE("sortformer cache: saturated history gives clear recent speech a chance", "[unit][mtsidon]") {
    constexpr int n_spk = 2, n_frames = 16, length = 10, history = 2;
    const float ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> probs((size_t)n_frames * n_spk, 0.0f);
    for (int f = 0; f < 4; ++f)
        probs[(size_t)f * n_spk] = 0.999f;
    for (int f = 5; f < 9; ++f)
        probs[(size_t)f * n_spk + 1] = 0.999f;
    for (int f = 10; f < n_frames; ++f)
        probs[(size_t)f * n_spk] = 0.76f;

    std::vector<float> scores((size_t)n_frames * n_spk, ninf);
    scores[0] = 100.0f;
    scores[(size_t)1 * n_spk] = 90.0f;
    scores[(size_t)2 * n_spk] = 80.0f;
    scores[(size_t)5 * n_spk + 1] = 100.0f;
    scores[(size_t)10 * n_spk] = 1.0f;
    scores[(size_t)11 * n_spk] = 2.0f;
    scores[(size_t)12 * n_spk] = -1.0f;
    const std::vector<float> original_probs = probs;

    REQUIRE(sortformer_cache::refresh_scores(scores, probs, n_frames, n_spk, length, history));
    const float ln2 = std::log(2.0f);
    REQUIRE(scores[0] == Approx(100.0f + ln2));
    REQUIRE(scores[(size_t)1 * n_spk] == Approx(90.0f + ln2));
    REQUIRE(scores[(size_t)2 * n_spk] == Approx(80.0f));
    REQUIRE(scores[(size_t)5 * n_spk + 1] == Approx(100.0f)); // no recent clear speech for speaker 1
    REQUIRE(scores[(size_t)10 * n_spk] == Approx(1.0f + ln2 / 2.0f));
    REQUIRE(scores[(size_t)11 * n_spk] == Approx(2.0f + ln2 / 2.0f));
    REQUIRE(scores[(size_t)12 * n_spk] == Approx(-1.0f));
    REQUIRE(probs == original_probs);
}

TEST_CASE("sortformer cache: refresh waits until all channels are represented", "[unit][mtsidon]") {
    constexpr int n_spk = 2, n_frames = 16, length = 10, history = 2;
    std::vector<float> probs((size_t)n_frames * n_spk, 0.0f);
    for (int f = 0; f < 4; ++f)
        probs[(size_t)f * n_spk] = 0.999f; // speaker 1 is absent from the old cache
    std::vector<float> scores((size_t)n_frames * n_spk, 0.0f);
    scores[0] = 10.0f;
    scores[(size_t)length * n_spk] = 3.0f;
    const std::vector<float> before = scores;

    REQUIRE_FALSE(sortformer_cache::refresh_scores(scores, probs, n_frames, n_spk, length, history));
    REQUIRE(scores == before);
}
