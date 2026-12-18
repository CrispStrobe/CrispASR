// MT-Sidon speaker selection, window plan and latent join (#675), against
// sidon/model/mtsidon/speaker_kernel.py and sidon/mtsidon/infer.py. Model-free.
#include <catch2/catch_test_macros.hpp>

#include "core/mt_sidon_plan.h"

namespace plan = mt_sidon_plan;

namespace {
// [t10][n] probabilities, 0.9 inside [from, to) seconds and 0.1 elsewhere.
struct Span {
    float from, to;
};
std::vector<float> probs(const std::vector<Span>& spans, float seconds) {
    const int t = (int)(seconds * 100.0f + 0.5f), n = (int)spans.size();
    std::vector<float> p((size_t)t * n, 0.1f);
    for (int s = 0; s < n; s++)
        for (int i = (int)(spans[s].from * 100.0f + 0.5f); i < (int)(spans[s].to * 100.0f + 0.5f); i++)
            p[(size_t)i * n + s] = 0.9f;
    return p;
}
plan::Activity activity(const std::vector<Span>& spans, float seconds) {
    const auto p = probs(spans, seconds);
    return plan::at_frames(p.data(), (int)(p.size() / spans.size()), (int)spans.size());
}
} // namespace

TEST_CASE("mtsidon: probabilities are averaged in pairs and fitted to the frames", "[unit][mtsidon]") {
    const float p[] = {0.0f, 1.0f, 1.0f, 1.0f, 0.4f, 0.2f, 0.6f, 0.4f, 9.0f, 9.0f}; // 5 x 2, odd row dropped
    const auto a = plan::at_frames(p, 5, 2);
    REQUIRE(a.size() == 2);
    REQUIRE(a[0] == std::vector<float>{0.5f, 0.5f});
    REQUIRE(a[1][0] == 1.0f);
    REQUIRE(plan::fit_frames({1.0f, 2.0f}, 4) == std::vector<float>{1.0f, 2.0f, 2.0f, 2.0f});
    REQUIRE(plan::fit_frames({1.0f, 2.0f}, 1) == std::vector<float>{1.0f});
}

TEST_CASE("mtsidon: detected speakers come in order of arrival with everybody else as background", "[unit][mtsidon]") {
    // channel 0 starts last, 1 has exactly one second, 2 starts first, 3 is silent
    const auto act = activity({{5, 9}, {0, 1}, {1, 4}, {0, 0}}, 10);
    const auto s = plan::detected(act, 500);
    REQUIRE(s.size() == 2); // more than one second, not one second
    REQUIRE(s[0].channel == 2);
    REQUIRE(s[1].channel == 0);
    REQUIRE(s[0].target[100] == 0.9f);
    REQUIRE(s[0].background[10] == 0.9f); // channel 1 counts although it is not restored
    REQUIRE(s[0].background[100] == 0.1f);
    REQUIRE(s[1].background[100] == 0.9f);
}

TEST_CASE("mtsidon: at most four speakers, the most active ones", "[unit][mtsidon]") {
    const auto act = activity({{0, 2}, {2, 8}, {3, 9}, {4, 9}, {5, 9}}, 10);
    const auto s = plan::detected(act, 500);
    REQUIRE(s.size() == 4);
    for (size_t k = 0; k < 4; k++)
        REQUIRE(s[k].channel == (int)k + 1);
}

TEST_CASE("mtsidon: a known count ignores the amount of speech", "[unit][mtsidon]") {
    const auto act = activity({{6, 6.5f}, {0, 0}, {0, 5}}, 10);
    const auto s = plan::most_active(act, 500, 2);
    REQUIRE(s.size() == 2);
    REQUIRE(s[0].channel == 2);
    REQUIRE(s[1].channel == 0);
    REQUIRE(plan::detected(activity({{0, 0.5f}}, 10), 500).empty());
}

TEST_CASE("mtsidon: windows cover the recording and the last one is moved back", "[unit][mtsidon]") {
    REQUIRE(plan::plan_windows(1200, 1500, 1500) == std::vector<int>{0});
    REQUIRE(plan::plan_windows(1500, 1500, 1500) == std::vector<int>{0});
    REQUIRE(plan::plan_windows(3000, 1500, 1500) == std::vector<int>{0, 1500});
    REQUIRE(plan::plan_windows(3700, 1500, 1500) == std::vector<int>{0, 1500, 2200});
}

TEST_CASE("mtsidon: match_mixture_level scales summed tracks to the raw mixture RMS", "[unit][mtsidon]") {
    std::vector<float> reference(480, 0.04f);
    std::vector<std::vector<float>> tracks = {
        std::vector<float>(480, 0.01f),
        std::vector<float>(480, 0.02f),
    };
    auto matched = tracks;
    plan::match_mixture_level(matched, reference);
    double sum_sq = 0.0;
    for (size_t i = 0; i < 480; i++) {
        const double s = (double)matched[0][i] + (double)matched[1][i];
        sum_sq += s * s;
    }
    const double sum_rms = std::sqrt(sum_sq / 480.0);
    REQUIRE(std::fabs(sum_rms - 0.04) < 1e-6);
    REQUIRE(std::fabs(matched[0][0] - 0.01f * (4.0f / 3.0f)) < 1e-6f);
    REQUIRE(std::fabs(matched[0][0] / tracks[0][0] - matched[1][0] / tracks[1][0]) < 1e-5f);

    auto zeros = std::vector<std::vector<float>>{
        std::vector<float>(480, 0.0f),
        std::vector<float>(480, 0.0f),
    };
    const auto zeros_before = zeros;
    plan::match_mixture_level(zeros, reference);
    REQUIRE(zeros == zeros_before);
    auto unchanged = tracks;
    plan::match_mixture_level(unchanged, std::vector<float>{});
    REQUIRE(unchanged == tracks);
    auto silent_ref = tracks;
    plan::match_mixture_level(silent_ref, std::vector<float>(480, 0.0f));
    REQUIRE(silent_ref == tracks);
}

TEST_CASE("mtsidon: joined latents split overlaps and fill gaps with silence", "[unit][mtsidon]") {
    const auto window = [](int start, int channel, float value) {
        plan::Window w;
        w.start = start;
        w.frames = 4;
        w.channels = {channel};
        w.latents = {std::vector<float>(4, value)};
        return w;
    };
    // windows at 0, 4 and 6 over 10 frames; 4..8 and 6..10 overlap, split at 7
    const std::vector<float> silence{-1.0f};
    const auto both = plan::join({window(0, 0, 1), window(4, 0, 2), window(6, 0, 3)}, 0, 10, 1, silence);
    REQUIRE(both == std::vector<float>{1, 1, 1, 1, 2, 2, 2, 3, 3, 3});
    // speaker 1 only in the last window: the overlap is taken from there, the rest is silence
    const auto one = plan::join({window(0, 0, 1), window(4, 0, 2), window(6, 1, 3)}, 1, 10, 1, silence);
    REQUIRE(one == std::vector<float>{-1, -1, -1, -1, -1, -1, 3, 3, 3, 3});
}
