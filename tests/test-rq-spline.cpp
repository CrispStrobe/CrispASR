// core/rq_spline.h: the inverse undoes the spline as VITS defines it, with its minima of 0.001 for the bins and slopes.
#include <catch2/catch_test_macros.hpp>

#include "core/rq_spline.h"

#include <cmath>
#include <random>
#include <vector>

// Neural Spline Flows, equation 4, in double precision
static double spline(double x, const std::vector<float>& w, const std::vector<float>& h, const std::vector<float>& d) {
    const int n = (int)w.size();
    const auto knots = [&](const std::vector<float>& v) {
        double sum = 0;
        for (float e : v)
            sum += std::exp((double)e);
        std::vector<double> k = {-5.0};
        for (float e : v)
            k.push_back(k.back() + 10 * (0.001 + (1 - 0.001 * n) * std::exp((double)e) / sum));
        k.back() = 5.0;
        return k;
    };
    const std::vector<double> xs = knots(w), ys = knots(h);
    int k = 0;
    while (k < n - 1 && x >= xs[k + 1])
        k++;
    const auto slope = [&](int i) { return i == 0 || i == n ? 1.0 : 0.001 + std::log1p(std::exp((double)d[i - 1])); };
    const double s = (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k]), t = (x - xs[k]) / (xs[k + 1] - xs[k]);
    return ys[k] + (ys[k + 1] - ys[k]) * (s * t * t + slope(k) * t * (1 - t)) /
                       (s + (slope(k + 1) + slope(k) - 2 * s) * t * (1 - t));
}

TEST_CASE("the inverse of the rational-quadratic spline", "[unit]") {
    std::mt19937 rng(1);
    std::normal_distribution<float> normal(0.0f, 1.5f);
    for (int round = 0; round < 200; round++) {
        std::vector<float> w(10), h(10), d(9);
        for (auto* v : {&w, &h, &d})
            for (float& e : *v)
                e = normal(rng);
        for (double x = -4.99; x < 5.0; x += 0.37) {
            const double y = spline(x, w, h, d);
            const double back = core_rq_spline::inverse((float)y, w.data(), h.data(), d.data(), 10, -5.0f, 5.0f);
            CAPTURE(round, x, y, back);
            // where the spline is flat, a rounded y is far from x
            REQUIRE(std::abs(spline(back, w, h, d) - y) < 2e-4);
        }
    }
}
