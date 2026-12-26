// core/cpu_softmax.h against the definition in double precision.

#include "core/cpu_softmax.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

TEST_CASE("exp of non-positive numbers", "[unit][core][cpu_softmax]") {
    double worst = 0.0;
    for (double x = 0.0; x > -86.9; x -= 0.0137) {
        const double want = std::exp((double)(float)x);
        worst = std::max(worst, std::fabs(core_cpu_softmax::exp_nonpositive((float)x) - want) / want);
    }
    CHECK(worst < 1e-6);
    CHECK(core_cpu_softmax::exp_nonpositive(0.0f) == 1.0f);
    CHECK(core_cpu_softmax::exp_nonpositive(-1000.0f) == 0.0f);
}

TEST_CASE("softmax of rows of any length", "[unit][core][cpu_softmax]") {
    namespace detail = core_cpu_softmax::detail;
    std::vector<void (*)(float*, int64_t)> forms = {core_cpu_softmax::softmax, detail::softmax_portable};
#if CRISPASR_CPU_SOFTMAX_X86
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        forms.push_back(detail::softmax_avx2);
    if (__builtin_cpu_supports("avx512f"))
        forms.push_back(detail::softmax_avx512);
#endif
    std::mt19937 rng(2);
    for (const int n : {1, 2, 15, 16, 17, 60, 801})
        for (const float spread : {0.1f, 5.0f, 60.0f}) {
            INFO("n " << n << " spread " << spread);
            std::normal_distribution<float> d(-3.0f, spread);
            std::vector<float> s((size_t)n);
            for (float& v : s)
                v = d(rng);
            std::vector<double> want(s.begin(), s.end());
            const double top = *std::max_element(want.begin(), want.end());
            double total = 0.0;
            for (double& v : want)
                total += v = std::exp(v - top);
            for (size_t form = 0; form < forms.size(); form++) {
                CAPTURE(form);
                std::vector<float> got = s;
                got.push_back(7.0f); // stays as it is
                forms[form](got.data(), n);
                double worst = 0.0;
                for (int i = 0; i < n; i++)
                    worst = std::max(worst, std::fabs(got[(size_t)i] - want[(size_t)i] / total));
                CHECK(worst < 1e-6);
                CHECK(got.back() == 7.0f);
            }
        }
}
