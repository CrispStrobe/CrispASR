// core/q5_to_q8.h against ggml's own conversions.

#include "core/q5_to_q8.h"
#include "ggml.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace {

std::vector<float> as_f32(ggml_type type, const std::vector<uint8_t>& data, int64_t n) {
    std::vector<float> values((size_t)n);
    ggml_get_type_traits(type)->to_float(data.data(), values.data(), n);
    return values;
}

} // namespace

TEST_CASE("Q5 weights as Q8_0", "[unit][q5-to-q8]") {
    constexpr int64_t width = 96, rows = 37, n = width * rows;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.01f, 0.3f);
    std::vector<float> weights((size_t)n);
    for (float& w : weights)
        w = normal(rng);
    std::fill_n(weights.begin(), 32, 0.0f); // a block of zeros

    for (const ggml_type type : {GGML_TYPE_Q5_0, GGML_TYPE_Q5_1}) {
        CAPTURE(ggml_type_name(type));
        REQUIRE(core_q5::is_q5(type));
        std::vector<uint8_t> q5(ggml_row_size(type, n));
        ggml_quantize_chunk(type, weights.data(), q5.data(), 0, rows, width, nullptr);
        const std::vector<float> expected = as_f32(type, q5, n);

        std::vector<uint8_t> q8(ggml_row_size(GGML_TYPE_Q8_0, n)), q8_threads(q8.size());
        core_q5::to_q8_0(type, q5.data(), q8.data(), width, rows, 1);
        core_q5::to_q8_0(type, q5.data(), q8_threads.data(), width, rows, 3);
        CHECK(q8 == q8_threads);
        const std::vector<float> got = as_f32(GGML_TYPE_Q8_0, q8, n);

        for (int64_t b = 0; b < n; b += 32) {
            float largest = 0.0f, worst = 0.0f;
            for (int64_t i = b; i < b + 32; i++) {
                largest = std::max(largest, std::fabs(expected[(size_t)i]));
                worst = std::max(worst, std::fabs(expected[(size_t)i] - got[(size_t)i]));
            }
            CAPTURE(b, largest, worst);
            // Q5_0 is exact. Q5_1: half a step of Q8_0, and its scale is a half-precision number.
            if (type == GGML_TYPE_Q5_0)
                CHECK(worst == 0.0f);
            else
                CHECK(worst <= largest * (0.5f / 127.0f + 0.001f));
        }
    }
    CHECK_FALSE(core_q5::is_q5(GGML_TYPE_Q5_K));
    CHECK_FALSE(core_q5::is_q5(GGML_TYPE_Q8_0));
}
