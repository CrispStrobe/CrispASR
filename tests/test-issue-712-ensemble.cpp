// #712: multi-model ASR ensemble (ROVER word alignment/voting, deterministic
// comparison JSON) and speaker-turn timing transfer (MOSS-Transcribe-Diarize
// turns projected onto another ASR model's segments).
#include "core/asr_ensemble.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <string>
#include <vector>

using namespace core_ensemble;

TEST_CASE("3-model ROVER recovers substitutions and handles insertions/deletions", "[unit][issue-712]") {
    SECTION("substitution recovery by majority") {
        std::vector<EnsembleHypothesis> hyps = {
            {"whisper", "the quick brown box jumps", {}},
            {"parakeet", "the quick brown fox jumps", {}},
            {"canary", "the quick brown fox jumps", {}},
        };
        const auto res = rover_combine(hyps);
        CHECK(res.consensus_text == "the quick brown fox jumps");
        REQUIRE(res.slots.size() == 5);
        CHECK(res.slots[3].winner == "fox");
        CHECK_FALSE(res.slots[3].agreed);
        CHECK(res.slots[0].agreed);
        REQUIRE(res.pairwise.size() == 3);
        // whisper vs parakeet: 4/5 = 0.8
        CHECK(std::fabs(res.pairwise[0].agreement_rate - 0.8) < 1e-6);
        // parakeet vs canary: 5/5 = 1.0
        CHECK(std::fabs(res.pairwise[2].agreement_rate - 1.0) < 1e-6);
    }

    SECTION("insertion kept only when majority agrees") {
        // 2 of 3 models include "very" -> kept.
        std::vector<EnsembleHypothesis> hyps_majority = {
            {"m0", "it is good", {}},
            {"m1", "it is very good", {}},
            {"m2", "it is very good", {}},
        };
        const auto res_maj = rover_combine(hyps_majority);
        CHECK(res_maj.consensus_text == "it is very good");

        // Only 1 of 3 models inserts "um" -> skipped.
        std::vector<EnsembleHypothesis> hyps_minority = {
            {"m0", "it is good", {}},
            {"m1", "it is um good", {}},
            {"m2", "it is good", {}},
        };
        const auto res_min = rover_combine(hyps_minority);
        CHECK(res_min.consensus_text == "it is good");
    }

    SECTION("spurious primary word deleted when majority omits it") {
        std::vector<EnsembleHypothesis> hyps = {
            {"m0", "hello uh world", {}},
            {"m1", "hello world", {}},
            {"m2", "hello world", {}},
        };
        const auto res = rover_combine(hyps);
        CHECK(res.consensus_text == "hello world");
    }
}

TEST_CASE("2-model ROVER confidence tie-breaking, primary preference, and monotonic timestamps", "[unit][issue-712]") {
    SECTION("higher confidence wins 1-vs-1 substitution") {
        EnsembleHypothesis h0;
        h0.model = "primary";
        h0.text = "hello world";
        h0.words = {{"hello", 10, 50, 0.9f}, {"word", 45, 90, 0.35f}};

        EnsembleHypothesis h1;
        h1.model = "secondary";
        h1.text = "hello world";
        h1.words = {{"hello", 12, 48, 0.9f}, {"world", 52, 96, 0.92f}};

        const auto res = rover_combine({h0, h1});
        CHECK(res.consensus_text == "hello world");
        REQUIRE(res.consensus_words.size() == 2);
        CHECK(res.consensus_words[0].t0 >= 0);
        CHECK(res.consensus_words[0].t0 <= res.consensus_words[0].t1);
        CHECK(res.consensus_words[0].t1 <= res.consensus_words[1].t0);
        CHECK(res.consensus_words[1].t0 <= res.consensus_words[1].t1);
    }

    SECTION("equal or missing confidence breaks ties in favor of primary") {
        EnsembleHypothesis h0{"primary", "cat sat", {{"cat", 0, 30, 0.7f}, {"sat", 30, 60, -1.0f}}};
        EnsembleHypothesis h1{"secondary", "bat mat", {{"bat", 0, 30, 0.7f}, {"mat", 30, 60, -1.0f}}};
        const auto res = rover_combine({h0, h1});
        CHECK(res.consensus_text == "cat sat");
    }

    SECTION("secondary-only insertion in 2-model ensemble is skipped") {
        std::vector<EnsembleHypothesis> hyps = {
            {"primary", "good morning", {}},
            {"secondary", "good uh morning", {}},
        };
        const auto res = rover_combine(hyps);
        CHECK(res.consensus_text == "good morning");
    }

    SECTION("punctuation and casing normalize for agreement while preserving primary surface") {
        std::vector<EnsembleHypothesis> hyps = {
            {"primary", "Hello, world!", {}},
            {"secondary", "hello world", {}},
        };
        const auto res = rover_combine(hyps);
        CHECK(res.consensus_text == "Hello, world!");
        REQUIRE(res.slots.size() == 2);
        CHECK(res.slots[0].agreed);
        CHECK(res.slots[1].agreed);
        CHECK(std::fabs(res.mean_agreement_rate - 1.0) < 1e-6);
    }

    SECTION("out-of-order model timestamps are clamped monotonically") {
        EnsembleHypothesis h0{
            "m0", "one two three", {{"one", 10, 60, 0.9f}, {"two", 40, 50, 0.9f}, {"three", 45, 100, 0.9f}}};
        EnsembleHypothesis h1{
            "m1", "one two three", {{"one", 10, 60, 0.9f}, {"two", 40, 50, 0.9f}, {"three", 45, 100, 0.9f}}};
        const auto res = rover_combine({h0, h1});
        REQUIRE(res.consensus_words.size() == 3);
        for (size_t i = 0; i < res.consensus_words.size(); ++i) {
            CHECK(res.consensus_words[i].t0 <= res.consensus_words[i].t1);
            if (i > 0)
                CHECK(res.consensus_words[i - 1].t1 <= res.consensus_words[i].t0);
        }
    }
}

TEST_CASE("ROVER handles CJK/Unicode tokens and emits deterministic comparison JSON", "[unit][issue-712]") {
    std::vector<EnsembleHypothesis> hyps = {
        {"whisper", "今天天气很好", {}},
        {"qwen3", "今天天起很好", {}},
        {"paraformer", "今天天气很好", {}},
    };
    const auto res = rover_combine(hyps);
    CHECK(res.consensus_text == "今天天气很好");
    REQUIRE(res.slots.size() == 6);
    CHECK(res.slots[3].winner == "气");
    CHECK_FALSE(res.slots[3].agreed);

    const std::string json_a = build_comparison_json(hyps, res);
    const std::string json_b = build_comparison_json(hyps, res);
    CHECK(json_a == json_b);
    CHECK(json_a.find("\"models\": [") != std::string::npos);
    CHECK(json_a.find("\"pairwise_agreement\": [") != std::string::npos);
    CHECK(json_a.find("\"consensus\": {") != std::string::npos);
    CHECK(json_a.find("\"text\": \"今天天气很好\"") != std::string::npos);
    CHECK(json_a.find("\"slots\": [") != std::string::npos);
    CHECK(json_a.find("\"winner\": \"气\"") != std::string::npos);
}

TEST_CASE("transfer_speaker_turns projects MOSS-Transcribe-Diarize turns onto target ASR segments",
          "[unit][issue-712]") {
    const std::string moss_raw = "[00:00.00-00:03.50] S1: Hello everyone welcome to the meeting\n"
                                 "[00:03.50-00:07.00] S2: Thanks for having me today\n";
    const auto turns = parse_moss_diarize_turns(moss_raw);
    REQUIRE(turns.size() == 2);
    CHECK(turns[0].t0 == 0);
    CHECK(turns[0].t1 == 350);
    CHECK(turns[0].speaker == "S1");
    CHECK(turns[1].t0 == 350);
    CHECK(turns[1].t1 == 700);
    CHECK(turns[1].speaker == "S2");

    SECTION("timed target segments use maximum overlap and leave unmatched silence empty") {
        std::vector<TargetSegment> target = {
            {20, 330, "Hello everyone, welcome to the meeting.", ""},
            {300, 680, "Thanks for having me today!", ""}, // overlaps S1 by 50 cs, S2 by 330 cs -> S2
            {800, 950, "[background noise]", ""},          // outside all turns -> unmatched silence
        };
        const auto out = transfer_speaker_turns(turns, target);
        REQUIRE(out.size() == 3);
        CHECK(out[0].speaker == "S1");
        CHECK(out[0].text == "Hello everyone, welcome to the meeting.");
        CHECK(out[1].speaker == "S2");
        CHECK(out[1].text == "Thanks for having me today!");
        CHECK(out[2].speaker.empty());
        CHECK(out[2].text == "[background noise]");
        // Monotonic timestamps preserved.
        CHECK(out[0].t0 <= out[0].t1);
        CHECK(out[0].t0 <= out[1].t0);
        CHECK(out[1].t0 <= out[2].t0);
    }

    SECTION("untimed target segments receive monotonic text-anchor turn projection without altering text") {
        std::vector<TargetSegment> target = {
            {-1, -1, "Hello everyone — welcome!", ""},
            {-1, -1, "Thanks for having me today.", ""},
        };
        const auto out = transfer_speaker_turns(turns, target);
        REQUIRE(out.size() == 2);
        CHECK(out[0].speaker == "S1");
        CHECK(out[0].t0 == 0);
        CHECK(out[0].t1 == 350);
        CHECK(out[0].text == "Hello everyone — welcome!");
        CHECK(out[1].speaker == "S2");
        CHECK(out[1].t0 == 350);
        CHECK(out[1].t1 == 700);
        CHECK(out[1].text == "Thanks for having me today.");
    }
}

TEST_CASE("parse_ensemble_model_specs handles bare paths, backend prefixes, and Windows drives", "[unit][issue-712]") {
    const auto specs = parse_ensemble_model_specs("whisper:/tmp/w.bin, parakeet:auto, C:\\models\\m.gguf");
    REQUIRE(specs.size() == 3);
    CHECK(specs[0].backend == "whisper");
    CHECK(specs[0].model == "/tmp/w.bin");
    CHECK(specs[1].backend == "parakeet");
    CHECK(specs[1].model == "auto");
    CHECK(specs[2].backend.empty());
    CHECK(specs[2].model == "C:\\models\\m.gguf");
}
