// test-core-dither.cpp — deterministic Gaussian dither (core/dither.h), the
// front-end step whose absence made Cohere Transcribe 2 transcribe digital
// silence as a repeated sentence (issue #643).

#include <catch2/catch_test_macros.hpp>

#include "core/dither.h"

#include <cmath>
#include <vector>

TEST_CASE("dither is deterministic for a given seed", "[dither]") {
    std::vector<float> a(16000, 0.0f), b(16000, 0.0f), c(16000, 0.0f);
    core_dither::add_gaussian(a.data(), (int)a.size(), 1e-5f, 16000);
    core_dither::add_gaussian(b.data(), (int)b.size(), 1e-5f, 16000);
    core_dither::add_gaussian(c.data(), (int)c.size(), 1e-5f, 16001);
    REQUIRE(a == b);
    REQUIRE(a != c);
}

TEST_CASE("dither has zero mean and the requested deviation", "[dither]") {
    const int n = 200000;
    const float sigma = 1e-5f;
    std::vector<float> x(n, 0.0f);
    core_dither::add_gaussian(x.data(), n, sigma, (uint32_t)n);
    double s = 0, s2 = 0;
    for (float v : x) {
        REQUIRE(std::isfinite(v));
        s += v;
        s2 += (double)v * v;
    }
    const double mean = s / n, sd = std::sqrt(s2 / n - mean * mean);
    REQUIRE(std::fabs(mean) < 0.02 * sigma);
    REQUIRE(std::fabs(sd / sigma - 1.0) < 0.02);
}

TEST_CASE("dither turns digital silence into a non-constant signal", "[dither]") {
    std::vector<float> x(480, 0.0f);
    core_dither::add_gaussian(x.data(), (int)x.size(), 1e-5f, 480);
    bool varies = false;
    for (size_t i = 1; i < x.size(); i++)
        varies |= x[i] != x[0];
    REQUIRE(varies);
}

TEST_CASE("dither adds to the signal and handles odd lengths", "[dither]") {
    std::vector<float> x(7, 0.5f);
    core_dither::add_gaussian(x.data(), (int)x.size(), 1e-5f, 7);
    for (float v : x)
        REQUIRE(std::fabs(v - 0.5f) < 1e-3f);
    REQUIRE(x[6] != 0.5f); // the last (odd) sample is dithered too
}

TEST_CASE("zero sigma, empty input and null are no-ops", "[dither]") {
    std::vector<float> x(8, 0.25f);
    core_dither::add_gaussian(x.data(), (int)x.size(), 0.0f, 8);
    for (float v : x)
        REQUIRE(v == 0.25f);
    core_dither::add_gaussian(x.data(), 0, 1e-5f, 0);
    core_dither::add_gaussian(nullptr, 8, 1e-5f, 8);
}
