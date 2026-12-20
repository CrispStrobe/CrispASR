// CRVS03: Golden controls for honest timing and dictation result contracts
// (`crispasr.timing.v1`).
#include "core/crispasr_timing_contract.h"

#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

using namespace core_timing;

TEST_CASE("CRVS03: native vs no-timestamps vs inferred whole-clip timing origins", "[unit][crvs03]") {
    std::vector<TimedSegment> segs = {
        {"Hello world.", 0, 150, {{"Hello", 0, 60}, {"world.", 70, 150}}},
        {"Good morning.", 160, 310, {{"Good", 160, 220}, {"morning.", 230, 310}}},
    };
    TimingValidationOptions opts;
    opts.source_duration_cs = 320;

    SECTION("native validated alignment allows timed export") {
        const auto rep = validate_timing_contract(segs, TimingOrigin::Native, TimingOrigin::Native, opts);
        CHECK(rep.state == TimingValidationState::Valid);
        CHECK(rep.timed_export_allowed);
        CHECK(rep.plain_text_available);
        CHECK(rep.issues.empty());
    }

    SECTION("external forced aligner allows timed export") {
        const auto rep =
            validate_timing_contract(segs, TimingOrigin::ExternalAligner, TimingOrigin::ExternalAligner, opts);
        CHECK(rep.state == TimingValidationState::Valid);
        CHECK(rep.timed_export_allowed);
    }

    SECTION("no-timestamps mode (Absent) blocks timed export while keeping plain text available") {
        std::vector<TimedSegment> untimed = {{"Hello world.", -1, -1, {}}};
        const auto rep = validate_timing_contract(untimed, TimingOrigin::Absent, TimingOrigin::Absent, opts);
        CHECK(rep.state == TimingValidationState::Absent);
        CHECK_FALSE(rep.timed_export_allowed);
        CHECK(rep.plain_text_available);
    }

    SECTION("inferred whole-clip span is NEVER promoted into validated timed export") {
        std::vector<TimedSegment> whole_clip = {{"Hello world. Good morning.", 0, 320, {}}};
        const auto rep =
            validate_timing_contract(whole_clip, TimingOrigin::InferredWholeClip, TimingOrigin::Absent, opts);
        CHECK(rep.state == TimingValidationState::Unsupported);
        CHECK_FALSE(rep.timed_export_allowed);
        CHECK(rep.plain_text_available);
        REQUIRE(rep.issues.size() == 1);
        CHECK(rep.issues[0].code == "fictitious_origin");
    }
}

TEST_CASE("CRVS03: golden controls for missing, inverted, out-of-range, overlapping, and duplicate timings",
          "[unit][crvs03]") {
    TimingValidationOptions opts;
    opts.source_duration_cs = 500;
    opts.range_tolerance_cs = 5;

    SECTION("missing timestamp") {
        std::vector<TimedSegment> segs = {{"hello", -1, 100, {}}};
        const auto rep = validate_timing_contract(segs, TimingOrigin::Native, TimingOrigin::Absent, opts);
        CHECK(rep.state == TimingValidationState::Invalid);
        CHECK_FALSE(rep.timed_export_allowed);
        CHECK(rep.missing_count == 1);
    }

    SECTION("inverted interval t1 < t0") {
        std::vector<TimedSegment> segs = {{"hello", 200, 150, {}}};
        const auto rep = validate_timing_contract(segs, TimingOrigin::Native, TimingOrigin::Absent, opts);
        CHECK(rep.state == TimingValidationState::Invalid);
        CHECK_FALSE(rep.timed_export_allowed);
        CHECK(rep.inverted_count == 1);
    }

    SECTION("out-of-range past clip duration") {
        std::vector<TimedSegment> segs = {{"hello", 400, 600, {}}};
        const auto rep = validate_timing_contract(segs, TimingOrigin::Native, TimingOrigin::Absent, opts);
        CHECK(rep.state == TimingValidationState::Invalid);
        CHECK_FALSE(rep.timed_export_allowed);
        CHECK(rep.out_of_range_count == 1);
    }

    SECTION("overlapping segments flagged Partial and block strict timed export") {
        std::vector<TimedSegment> segs = {
            {"first", 0, 200, {}},
            {"second", 150, 300, {}},
        };
        const auto rep = validate_timing_contract(segs, TimingOrigin::Native, TimingOrigin::Absent, opts);
        CHECK(rep.state == TimingValidationState::Partial);
        CHECK_FALSE(rep.timed_export_allowed);
        CHECK(rep.overlap_count == 1);
    }

    SECTION(
        "duplicate identical interval and text flagged Invalid, while repeated words at distinct times stay Valid") {
        std::vector<TimedSegment> dup = {
            {"ja ja", 100, 200, {}},
            {"ja ja", 100, 200, {}},
        };
        const auto rep_dup = validate_timing_contract(dup, TimingOrigin::Native, TimingOrigin::Absent, opts);
        CHECK(rep_dup.state == TimingValidationState::Invalid);
        CHECK(rep_dup.duplicate_count == 1);

        // Repeated utterances at distinct monotonic times (EN/DE control) are valid.
        std::vector<TimedSegment> repeated_ok = {
            {"ja", 50, 100, {{"ja", 50, 100}}},
            {"ja", 150, 200, {{"ja", 150, 200}}},
        };
        const auto rep_ok = validate_timing_contract(repeated_ok, TimingOrigin::Native, TimingOrigin::Native, opts);
        CHECK(rep_ok.state == TimingValidationState::Valid);
        CHECK(rep_ok.timed_export_allowed);
    }
}

TEST_CASE("CRVS03: SourceCoordinateMapper preserves monotonic offsets across resampling, VAD, and resumed chunks",
          "[unit][crvs03]") {
    SourceCoordinateMapper mapper;
    mapper.source_duration_cs = 1000;
    mapper.local_sample_rate = 24000; // resampled / 24 kHz backend

    // Chunk 1 starts at VAD offset 2.50s (250 cs); 24000 samples = 1.00s -> 350 cs.
    mapper.source_offset_cs = 250;
    CHECK(mapper.samples_to_source_cs(24000) == 350);

    int64_t t0 = 0, t1 = 0;
    REQUIRE(mapper.map_interval_monotonic(0, 120, t0, t1));
    CHECK(t0 == 250);
    CHECK(t1 == 370);

    // Chunk 2 resumes with slightly overlapping VAD boundary (offset 350 cs, local t0=0 -> clamped to high_water 370).
    mapper.source_offset_cs = 350;
    REQUIRE(mapper.map_interval_monotonic(0, 100, t0, t1));
    CHECK(t0 == 370);
    CHECK(t1 == 450);

    // Clip boundary clamping: segment past 1000 cs is clamped cleanly to 1000 cs.
    mapper.source_offset_cs = 950;
    REQUIRE(mapper.map_interval_monotonic(0, 100, t0, t1));
    CHECK(t0 == 950);
    CHECK(t1 == 1000);
}

TEST_CASE("CRVS03: DictationResult keeps raw ASR immutable and separates postprocessing/translation/bias",
          "[unit][crvs03]") {
    DictationResult res;
    res.raw_text = "guten tag das ist ein test";
    res.raw_segments = {{"guten tag das ist ein test", 0, 240, {}}};
    res.timing = validate_timing_contract(res.raw_segments, TimingOrigin::Native, TimingOrigin::Absent, {250});

    res.set_deterministic_postprocessed("Guten Tag, das ist ein Test.");
    res.set_translated("Good day, this is a test.");

    // Raw ASR text is never mutated by deterministic punctuation/correction or translation.
    CHECK(res.raw_text == "guten tag das ist ein test");
    CHECK(res.normalized_text == "Guten Tag, das ist ein Test.");
    CHECK(res.translated_text == "Good day, this is a test.");
    CHECK(res.bias_origin == BiasOrigin::DeterministicPostprocess);
    CHECK(res.display_text() == "Guten Tag, das ist ein Test.");

    const std::string json = build_timing_contract_json(res);
    CHECK(json.find("\"schema_version\": \"crispasr.timing.v1\"") != std::string::npos);
    CHECK(json.find("\"segment_origin\": \"native\"") != std::string::npos);
    CHECK(json.find("\"timed_export_allowed\": true") != std::string::npos);
    CHECK(json.find("\"bias_origin\": \"deterministic_postprocess\"") != std::string::npos);
    CHECK(json.find("\"raw_text\": \"guten tag das ist ein test\"") != std::string::npos);
}

TEST_CASE("CRVS03: StreamDedupTracker guards repeated finals, late messages, and session mismatches",
          "[unit][crvs03]") {
    StreamDedupTracker tracker("sess-1", "stream-a");

    CHECK(tracker.accept({"sess-1", "stream-a", 1, StreamEventKind::Draft, 50, "hel"}) ==
          StreamEventAcceptStatus::Accepted);
    CHECK(tracker.accept({"sess-1", "stream-a", 1, StreamEventKind::CommittedFinal, 100, "hello"}) ==
          StreamEventAcceptStatus::Accepted);
    CHECK(tracker.last_committed_ordinal() == 1);
    CHECK(tracker.last_checkpoint_cs() == 100);

    // Repeated final event for ordinal 1 -> rejected as duplicate.
    CHECK(tracker.accept({"sess-1", "stream-a", 1, StreamEventKind::CommittedFinal, 100, "hello"}) ==
          StreamEventAcceptStatus::RejectedDuplicateFinal);

    // Late draft for already-committed ordinal 1 -> rejected as late message.
    CHECK(tracker.accept({"sess-1", "stream-a", 1, StreamEventKind::Draft, 80, "hell"}) ==
          StreamEventAcceptStatus::RejectedLateMessage);

    // Wrong session/stream ID -> rejected.
    CHECK(tracker.accept({"sess-2", "stream-a", 2, StreamEventKind::CommittedFinal, 200, "world"}) ==
          StreamEventAcceptStatus::RejectedSessionMismatch);

    // Stream summary accepted once, duplicate rejected.
    CHECK(tracker.accept({"sess-1", "stream-a", 2, StreamEventKind::StreamSummary, 250, "hello"}) ==
          StreamEventAcceptStatus::Accepted);
    CHECK(tracker.accept({"sess-1", "stream-a", 2, StreamEventKind::StreamSummary, 250, "hello"}) ==
          StreamEventAcceptStatus::RejectedDuplicateFinal);
}
