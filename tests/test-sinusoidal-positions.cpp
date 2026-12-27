// core/sinusoidal_positions.h: the rows past the end of a table are those the formula gives.

#include "core/sinusoidal_positions.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

namespace {

float position(int t, int column, int dim, bool turns) {
    const bool cosine = turns ? column % 2 == 1 : column >= dim / 2;
    const int i = turns ? column / 2 : column % (dim / 2);
    const double angle = t / std::pow(10000.0, 2.0 * i / dim);
    return (float)(cosine ? std::cos(angle) : std::sin(angle));
}

} // namespace

TEST_CASE("positions go on past the end of the table", "[unit]") {
    constexpr int dim = 12, rows = 50, n = 333;
    for (const bool turns : {false, true}) {
        std::vector<float> table((size_t)rows * dim), x((size_t)n * dim, 1.0f);
        for (int t = 0; t < rows; t++)
            for (int c = 0; c < dim; c++)
                table[(size_t)t * dim + c] = position(t, c, dim, turns);
        REQUIRE(core_sinusoidal::add_positions(table.data(), rows, dim, x.data(), n));
        float worst = 0;
        for (int t = 0; t < n; t++)
            for (int c = 0; c < dim; c++)
                worst = std::fmax(worst, std::fabs(x[(size_t)t * dim + c] - 1.0f - position(t, c, dim, turns)));
        REQUIRE(worst < 2e-6f);
    }
}

TEST_CASE("a table that is not sinusoidal is refused", "[unit]") {
    const std::vector<float> table(6 * 4, 0.25f);
    std::vector<float> x(20 * 4, 1.0f);
    REQUIRE_FALSE(core_sinusoidal::add_positions(table.data(), 6, 4, x.data(), 20));
    REQUIRE(x == std::vector<float>(20 * 4, 1.0f));
}
