// #617: --no-speaker-labels keeps diarization but drops "(speaker N) " from the
// plain-text writers. Hermetic: writes to a file next to the test binary.
#include "crispasr_output.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string slurp(const std::string& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

TEST_CASE("speaker labels are written by default and dropped when disabled", "[issue-617]") {
    const std::vector<crispasr_disp_segment> segs = {{0, 150, "Hello there.", "(speaker 0) "},
                                                     {150, 300, "Hi.", "(speaker 1) "}};
    const std::string txt = "issue617.txt", srt = "issue617.srt";

    crispasr_output_set_speaker_labels(true);
    REQUIRE(crispasr_write_txt(txt, segs));
    REQUIRE(crispasr_write_srt(srt, segs));
    CHECK(slurp(txt) == "(speaker 0) Hello there.\n(speaker 1) Hi.\n");
    CHECK(slurp(srt).find("(speaker 1) Hi.") != std::string::npos);

    crispasr_output_set_speaker_labels(false);
    REQUIRE(crispasr_write_txt(txt, segs));
    REQUIRE(crispasr_write_srt(srt, segs));
    CHECK(slurp(txt) == "Hello there.\nHi.\n");
    CHECK(slurp(srt).find("speaker") == std::string::npos);
    CHECK(slurp(srt).find("\nHi.\n") != std::string::npos);

    crispasr_output_set_speaker_labels(true);
    std::remove(txt.c_str());
    std::remove(srt.c_str());
}
