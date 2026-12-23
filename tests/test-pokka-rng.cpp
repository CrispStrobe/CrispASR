// test-pokka-rng.cpp -- Pokka per-frame noise RNG (src/pokka_rng.h) == upstream rust/pokka-core/src/sampling.rs.
//
// Hermetic. The expected values are the upstream known-answer test `matches_mlx_seed_470` (first six of the
// 32 values of frames 0 and 1, tolerance 2e-6 as there). A seeded CrispASR synthesis only reproduces the
// upstream engine's noise if this table holds; the diff harness cannot see the RNG (it replays recorded noise).

#include "pokka_rng.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

TEST_CASE("pokka rng: seed 470 matches the MLX/Rust known answer", "[unit][pokka][rng]") {
    const float expected[2][6] = {
        {-0.09437954f, -0.65780336f, -1.5944144f, 1.3573525f, -1.7449994f, 0.5507706f},
        {0.01748154f, 1.5440935f, 0.6433053f, -1.4951944f, 0.5288848f, -0.70646244f},
    };
    pokka_rng::SimpleRng rng(470);
    float frame[32];
    for (int f = 0; f < 2; f++) {
        rng.fill_normal(frame, 32, 1.0f);
        for (int i = 0; i < 6; i++) {
            INFO("frame " << f << " value " << i << " got " << frame[i] << " want " << expected[f][i]);
            REQUIRE(std::fabs(frame[i] - expected[f][i]) < 2e-6f);
        }
    }
}

TEST_CASE("pokka rng: extreme bit patterns stay finite and std scales linearly", "[unit][pokka][rng]") {
    REQUIRE(std::isfinite(pokka_rng::normal_from_bits(0u)));
    REQUIRE(std::isfinite(pokka_rng::normal_from_bits(0xFFFFFFFFu)));
    pokka_rng::SimpleRng a(7), b(7);
    float x[32], y[32];
    a.fill_normal(x, 32, 1.0f);
    b.fill_normal(y, 32, 0.5f);
    for (int i = 0; i < 32; i++) {
        REQUIRE(y[i] == x[i] * 0.5f);
    }
    // a different key gives different draws; the key advances once per frame
    a.fill_normal(x, 32, 1.0f);
    b.fill_normal(y, 32, 1.0f);
    REQUIRE(x[0] == y[0]);
    pokka_rng::SimpleRng c(8);
    c.fill_normal(y, 32, 1.0f);
    REQUIRE(x[0] != y[0]);
}

TEST_CASE("pokka rng: odd lengths fill every slot", "[unit][pokka][rng]") {
    pokka_rng::SimpleRng r(470);
    std::vector<float> v(33, NAN);
    r.fill_normal(v.data(), v.size(), 1.0f);
    for (float f : v) {
        REQUIRE(std::isfinite(f));
    }
}
