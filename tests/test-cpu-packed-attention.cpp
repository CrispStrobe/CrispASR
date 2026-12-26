// core/cpu_packed_attention.h against the formula in double precision.
#include <catch2/catch_test_macros.hpp>

#include "core/cpu_gelu.h"
#include "core/cpu_packed_attention.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

TEST_CASE("attention over packed keys and values", "[unit][core][cpu_packed_attention]") {
    if (!core_cpu_attn::packed_available())
        SKIP("no SIMD tiles for this CPU");
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    for (const auto [frames, queries, heads, D, extra, threads] :
         {std::array{1, 1, 1, 4, 0, 1}, {5, 3, 2, 7, 3, 2}, {33, 40, 4, 16, 0, 4}, {130, 97, 3, 20, 5, 3}, {700, 3, 20, 64, 0, 4}}) {
        CAPTURE(frames, queries, heads, D, extra, threads);
        const size_t stride = (size_t)heads * D + extra;
        const auto random = [&](int rows) {
            std::vector<float> x(rows * stride);
            for (float& f : x)
                f = normal(rng);
            return x;
        };
        const std::vector<float> Q = random(queries), K = random(frames), V = random(frames);
        const float scale = 1.0f / std::sqrt((float)D);
        core_cpu_attn::PackedAttention attention;
        REQUIRE(attention.set(K.data(), V.data(), frames, heads, D, (int)stride, threads));
        std::vector<float> got(queries * stride, 42.0f);
        attention.run(Q.data(), got.data(), queries, (int)stride, scale, threads);

        std::vector<float> scores((size_t)frames), single((size_t)D);
        double worst = 0.0;
        for (int q = 0; q < queries; q++)
            for (int h = 0; h < heads; h++) {
                std::vector<double> p((size_t)frames), want((size_t)D);
                double top = -1e300, sum = 0.0;
                for (int t = 0; t < frames; t++) {
                    for (int j = 0; j < D; j++)
                        p[t] += (double)scale * Q[q * stride + h * D + j] * K[t * stride + h * D + j];
                    top = std::max(top, p[t]);
                }
                for (double& s : p)
                    sum += s = std::exp(s - top);
                for (int t = 0; t < frames; t++)
                    for (int j = 0; j < D; j++)
                        want[j] += p[t] / sum * V[t * stride + h * D + j];
                const size_t at = (size_t)h * D;
                core_cpu_attn::attend_rows(Q.data() + q * stride + at, K.data() + at, V.data() + at, frames, D,
                                           (int64_t)stride, scale, scores.data(), single.data());
                for (int j = 0; j < D; j++)
                    worst = std::max({worst, std::abs(want[j] - got[q * stride + at + j]), std::abs(want[j] - single[j])});
            }
        CHECK(worst < 3e-6);
        for (int q = 0; q < queries; q++) // what lies between the rows stays
            for (int j = 0; j < extra; j++)
                CHECK(got[q * stride + heads * D + j] == 42.0f);
    }
    core_cpu_attn::PackedAttention none;
    CHECK_FALSE(none.set(nullptr, nullptr, 0, 1, 1, 1, 1));
    CHECK_FALSE(none.ready());
}

TEST_CASE("GELU in its tanh form", "[unit][core][cpu_packed_attention]") {
    std::vector<float> x;
    for (float v = -12.0f; v <= 12.0f; v += 0.0007f)
        x.push_back(v);
    x.insert(x.end(), {-1e4f, -90.0f, 0.0f, -0.0f, 1e-30f, 90.0f, 1e4f});
    std::vector<float> y(x.size()), z(x.size());
    core_cpu_gelu::gelu_tanh(x.data(), y.data(), (int64_t)x.size());
    core_cpu_gelu::detail::gelu_tanh_portable(x.data(), z.data(), (int64_t)x.size());
    double worst = 0.0;
    for (size_t i = 0; i < x.size(); i++) {
        const double v = x[i];
        const double want = 0.5 * v * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979323846) * (v + 0.044715 * v * v * v)));
        worst = std::max({worst, std::abs(want - y[i]) / std::max(1.0, std::abs(v)),
                          std::abs(want - z[i]) / std::max(1.0, std::abs(v))});
    }
    CHECK(worst < 1e-6);
}
