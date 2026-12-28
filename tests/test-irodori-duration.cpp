// The length of an Irodori-TTS clip: softplus of the predictor's logits, the start token limited.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "core/irodori_duration.h"

using Catch::Matchers::WithinAbs;

TEST_CASE("irodori duration: the start token gets 12 frames at most", "[unit][irodori]") {
    const float long_start[] = {48.5f, 13.7f, 15.0f};
    REQUIRE_THAT(core_irodori::total_frames(long_start, 3, true, 12.0f), WithinAbs(12.0 + 13.7 + 15.0, 1e-3));
    REQUIRE_THAT(core_irodori::total_frames(long_start, 3, true, 0.0f), WithinAbs(48.5 + 13.7 + 15.0, 1e-3)); // no limit
    REQUIRE_THAT(core_irodori::total_frames(long_start, 3, false, 12.0f), WithinAbs(48.5 + 13.7 + 15.0, 1e-3));

    const float short_start[] = {10.0f, 48.0f};
    REQUIRE_THAT(core_irodori::total_frames(short_start, 2, true, 12.0f), WithinAbs(58.0, 1e-3)); // words keep theirs
    REQUIRE_THAT(core_irodori::total_frames(long_start, 1, true, 12.0f), WithinAbs(48.5, 1e-3));  // nothing else
}

TEST_CASE("irodori duration: softplus", "[unit][irodori]") {
    REQUIRE_THAT(core_irodori::token_frames(0.0f), WithinAbs(0.693147, 1e-5));
    REQUIRE_THAT(core_irodori::token_frames(-50.0f), WithinAbs(0.0, 1e-9));
    REQUIRE_THAT(core_irodori::token_frames(500.0f), WithinAbs(500.0, 1e-9));
}
