// The streams of Mini-Omni2 lag behind each other (core/mini_omni2_codes.h). Decoded as they are, the speech is garbled.
#include <catch2/catch_test_macros.hpp>

#include "core/mini_omni2_codes.h"

TEST_CASE("mini-omni2: codes of one moment are decoded together", "[unit][core][mini_omni2]") {
    // The code of moment t in stream i is 100 * t + i, said at step t + i + 1; everything else is a special id.
    const int moments = 5, steps = moments + core_mini_omni2::kAudioStreams;
    std::vector<std::vector<int32_t>> streams(core_mini_omni2::kAudioStreams, std::vector<int32_t>(steps, 4097));
    for (int i = 0; i < core_mini_omni2::kAudioStreams; i++)
        for (int t = 0; t < moments; t++)
            streams[i][t + i + 1] = 100 * t + i;

    std::vector<int32_t> books[3];
    REQUIRE(core_mini_omni2::align_streams(streams, books) == moments);
    REQUIRE(books[0].size() == 5);
    REQUIRE(books[1].size() == 10);
    REQUIRE(books[2].size() == 20);
    for (int t = 0; t < moments; t++) {
        CHECK(books[0][t] == 100 * t);
        CHECK(books[1][2 * t] == 100 * t + 1);
        CHECK(books[1][2 * t + 1] == 100 * t + 4);
        CHECK(books[2][4 * t] == 100 * t + 2);
        CHECK(books[2][4 * t + 1] == 100 * t + 3);
        CHECK(books[2][4 * t + 2] == 100 * t + 5);
        CHECK(books[2][4 * t + 3] == 100 * t + 6);
    }

    streams[3][5] = core_mini_omni2::kAudioEnd; // moment 1: not an entry of the codec
    REQUIRE(core_mini_omni2::align_streams(streams, books) == moments);
    CHECK(books[2][4 + 1] == 0);

    for (auto& s : streams)
        s.resize(core_mini_omni2::kAudioStreams);
    CHECK(core_mini_omni2::align_streams(streams, books) == 0);
    CHECK(core_mini_omni2::align_streams({}, books) == 0);
    CHECK(core_mini_omni2::kAudioEnd < core_mini_omni2::kAudioLogits);
}
