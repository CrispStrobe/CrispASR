// test-vt05-speaker-cache.cpp — Catch2 unit tests for VT05 speaker consistency,
// reference conditioning cache, and native DSP click-free joins.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/crispasr_vt05_speaker_cache.h"

#include <cmath>
#include <vector>

using Catch::Approx;

TEST_CASE("VT05: speaker consistency same/different speaker controls and consent guard", "[unit][vt05]") {
    const std::vector<float> spk_a1 = {1.0f, 0.0f, 0.5f, 0.2f};
    const std::vector<float> spk_a2 = {0.98f, 0.05f, 0.49f, 0.21f};
    const std::vector<float> spk_b = {-0.8f, 0.7f, -0.3f, 0.1f};

    core_vt05::SpeakerConsistencyPolicy pol;
    REQUIRE_FALSE(pol.enabled);
    REQUIRE(core_vt05::check_speaker_consistency(spk_a1, spk_b, pol, true).status ==
            core_vt05::SpeakerCheckStatus::Skipped);

    pol.enabled = true;
    pol.min_cosine = 0.75;

    auto ok = core_vt05::check_speaker_consistency(spk_a1, spk_a2, pol, true);
    REQUIRE(ok.accepted());
    REQUIRE(ok.status == core_vt05::SpeakerCheckStatus::Match);
    REQUIRE(ok.cosine > 0.99);

    auto diff = core_vt05::check_speaker_consistency(spk_a1, spk_b, pol, true);
    REQUIRE_FALSE(diff.accepted());
    REQUIRE(diff.status == core_vt05::SpeakerCheckStatus::DriftRejected);

    auto no_rights = core_vt05::check_speaker_consistency(spk_a1, spk_a2, pol, false);
    REQUIRE_FALSE(no_rights.accepted());
    REQUIRE(no_rights.status == core_vt05::SpeakerCheckStatus::MissingRights);
}

TEST_CASE("VT05: reference conditioning cache hit/miss, isolation, invalidation, and eviction", "[unit][vt05]") {
    core_vt05::RefConditioningCache cache(2);
    core_vt05::RefCacheKey k1{"moss-local", "mimi", "refA", "cfg1"};
    core_vt05::RefCacheKey k2{"moss-local", "mimi", "refA", "cfg2"}; // settings changed
    core_vt05::RefCacheKey k3{"kokoro", "istft", "refB", "cfg1"};

    core_vt05::RefConditioningBlob b1{{0.1f, 0.2f}, {10, 20}, 24000};
    core_vt05::RefConditioningBlob out;

    REQUIRE_FALSE(cache.get(k1, out));
    REQUIRE(cache.misses() == 1);

    cache.put(k1, b1);
    REQUIRE(cache.get(k1, out));
    REQUIRE(cache.hits() == 1);
    REQUIRE(out.prompt_tokens == std::vector<int32_t>({10, 20}));

    // Request isolation: mutating returned copy does NOT mutate cached entry.
    out.prompt_tokens[0] = 999;
    core_vt05::RefConditioningBlob out2;
    REQUIRE(cache.get(k1, out2));
    REQUIRE(out2.prompt_tokens[0] == 10);

    // Settings change misses cache.
    REQUIRE_FALSE(cache.get(k2, out));

    // LRU eviction at capacity 2.
    cache.put(k2, b1);
    cache.put(k3, b1); // evicts k1
    REQUIRE(cache.size() == 2);
    REQUIRE_FALSE(cache.get(k1, out));
    REQUIRE(cache.get(k2, out));
    REQUIRE(cache.get(k3, out));

    // Model invalidation removes only matching model entries.
    cache.invalidate_model("moss-local");
    REQUIRE(cache.size() == 1);
    REQUIRE_FALSE(cache.get(k2, out));
    REQUIRE(cache.get(k3, out));
}

TEST_CASE("VT05: native DSP silence trim, bounded loudness norm, and click-free joins", "[unit][vt05]") {
    constexpr int kSr = 24000;

    SECTION("Silence trim removes excess leading/trailing silence while keeping pad") {
        std::vector<float> clip(kSr, 0.0f);
        for (int i = 8000; i < 16000; ++i)
            clip[(size_t)i] = 0.2f * std::sin(2.0f * 3.14159265f * 440.0f * (float)i / (float)kSr);
        auto trimmed = core_vt05::trim_leading_trailing_silence(clip, kSr, -45.0, 10);
        REQUIRE(trimmed.size() < clip.size());
        REQUIRE(trimmed.size() >= 8000);
    }

    SECTION("Bounded loudness norm enforces peak ceiling and never boosts silence") {
        std::vector<float> quiet(4000, 0.0f);
        auto q_norm = core_vt05::normalize_loudness_bounded(quiet);
        REQUIRE(q_norm == quiet);

        std::vector<float> loud(4000, 0.0f);
        for (size_t i = 0; i < loud.size(); ++i)
            loud[i] = 0.5f * std::sin(2.0f * 3.14159265f * 300.0f * (float)i / (float)kSr);
        auto norm = core_vt05::normalize_loudness_bounded(loud, -14.0, 12.0, 0.95);
        double peak = 0.0;
        for (float v : norm)
            peak = std::max(peak, std::fabs((double)v));
        REQUIRE(peak <= 0.9501);
    }

    SECTION("Click-free crossfade eliminates DC step discontinuity between segments") {
        std::vector<float> seg1(2400, 0.5f);
        std::vector<float> seg2(2400, -0.5f);
        auto joined = core_vt05::join_segments_crossfade({seg1, seg2}, kSr, 10, 0);
        REQUIRE(joined.size() == 2400 + 2400 - 240);
        double max_jump = 0.0;
        for (size_t i = 1; i < joined.size(); ++i)
            max_jump = std::max(max_jump, std::fabs((double)joined[i] - (double)joined[i - 1]));
        // Raw splice would jump by 1.0; 10 ms equal-power crossfade keeps max step < 0.02.
        REQUIRE(max_jump < 0.02);
    }
}
