// #712: multi-model ASR ensemble (ROVER word alignment/voting, deterministic
// comparison JSON) and speaker-turn timing transfer (MOSS-Transcribe-Diarize
// turns projected onto another ASR model's segments).
#include "core/asr_ensemble.h"
#include "core/audio_snr.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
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

TEST_CASE("ENS01: medoid-pivot WCN is resilient to outlier model 0 and invariant across permutations",
          "[unit][issue-712]") {
    std::vector<EnsembleHypothesis> base = {
        {"outlier", "um uh completely hallucinated garbage transcript", {}},
        {"parakeet", "the quick brown fox jumps", {}},
        {"cohere", "the quick brown fox jumps", {}},
    };

    RoverOptions opts;
    opts.use_medoid_pivot = true;
    const auto r = rover_combine(base, opts);
    CHECK(r.pivot_index == 1);
    CHECK(r.consensus_text == "the quick brown fox jumps");

    // All 6 permutations of the 3 hypotheses must yield the identical consensus.
    std::vector<size_t> perm = {0, 1, 2};
    do {
        std::vector<EnsembleHypothesis> shuffled = {base[perm[0]], base[perm[1]], base[perm[2]]};
        const auto sr = rover_combine(shuffled, opts);
        CHECK(sr.consensus_text == "the quick brown fox jumps");
    } while (std::next_permutation(perm.begin(), perm.end()));
}

TEST_CASE("ENS01: CJK, mixed-script, and explicit tokenizer modes align cleanly", "[unit][issue-712]") {
    std::vector<EnsembleHypothesis> cjk = {
        {"m1", "今天天气很好", {}},
        {"m2", "今天天気很好", {}},
        {"m3", "今天天气很好", {}},
    };
    const auto r = rover_combine(cjk);
    CHECK(r.consensus_text == "今天天气很好");
    CHECK(r.slots.size() == 6);

    // Explicit Char tokenizer splits Latin text per character.
    const auto char_toks = tokenize_text("hi ok", TokenizerMode::Char);
    REQUIRE(char_toks.size() == 4);
    CHECK(char_toks[0].text == "h");
    CHECK(char_toks[1].text == "i");
    CHECK(char_toks[2].text == "o");
    CHECK(char_toks[3].text == "k");

    // Explicit Whitespace tokenizer keeps unspaced CJK as a single token.
    const auto ws_toks = tokenize_text("今天天气很好", TokenizerMode::Whitespace);
    REQUIRE(ws_toks.size() == 1);
    CHECK(ws_toks[0].text == "今天天气很好");
}

TEST_CASE("ENS01: 2-model agreement-gated cascade and comparison JSON telemetry", "[unit][issue-712]") {
    EnsembleHypothesis h1{"parakeet", "Hello, world!", {}};
    EnsembleHypothesis h2{"whisper", "hello world", {}};
    EnsembleHypothesis h3{"cohere", "hello earth", {}};

    double agree = 0.0;
    CHECK(should_cascade_early_exit(h1, h2, 1.0, &agree));
    CHECK(agree == 1.0);

    double agree_partial = 0.0;
    CHECK_FALSE(should_cascade_early_exit(h1, h3, 1.0, &agree_partial));
    CHECK(agree_partial == 0.5);
    CHECK(should_cascade_early_exit(h1, h3, 0.5, &agree_partial));

    CascadeInfo ci;
    ci.enabled = true;
    ci.early_exit = true;
    ci.agree_threshold = 1.0;
    ci.stage1_agreement = agree;
    ci.models_configured = 3;
    ci.models_executed = 2;

    const std::vector<EnsembleHypothesis> hyps = {h1, h2};
    const auto rover = rover_combine(hyps);
    const std::string json = build_comparison_json(hyps, rover, &ci);
    CHECK(json.find("\"pivot_index\": 0") != std::string::npos);
    CHECK(json.find("\"cascade\": {") != std::string::npos);
    CHECK(json.find("\"early_exit\": true") != std::string::npos);
    CHECK(json.find("\"models_configured\": 3") != std::string::npos);
    CHECK(json.find("\"models_executed\": 2") != std::string::npos);
}

TEST_CASE("ENS02: SNR estimator monotonicity, clean-speech gate bypass, and observation adding", "[unit][issue-712]") {
    constexpr int kRate = 16000;
    constexpr size_t kSamples = kRate * 2; // 2 seconds

    // Synthesize bursty speech-like signal (active 0.4s..1.4s, quiet elsewhere)
    // with two different stationary noise floors.
    auto make_signal = [&](float noise_amp) {
        std::vector<float> buf(kSamples, 0.0f);
        uint32_t rng = 0x12345678u;
        for (size_t i = 0; i < kSamples; ++i) {
            rng = rng * 1664525u + 1013904223u;
            const float u = ((float)(rng >> 8) / 8388608.0f) - 1.0f; // [-1, 1]
            float s = noise_amp * u;
            if (i >= (size_t)(0.4 * kRate) && i < (size_t)(1.4 * kRate)) {
                const float t = (float)i / (float)kRate;
                s += 0.35f * std::sin(2.0f * 3.14159265f * 440.0f * t);
            }
            buf[i] = s;
        }
        return buf;
    };

    const auto clean = make_signal(0.002f); // very low noise floor
    const auto noisy = make_signal(0.15f);  // heavy noise floor

    const auto est_clean = core_audio_snr::estimate_speech_snr_db(clean.data(), clean.size(), kRate);
    const auto est_noisy = core_audio_snr::estimate_speech_snr_db(noisy.data(), noisy.size(), kRate);
    REQUIRE(est_clean.valid);
    REQUIRE(est_noisy.valid);
    CHECK(est_clean.snr_db > est_noisy.snr_db + 10.0f);

    // Gate at 10 dB: clean speech bypasses, noisy speech triggers denoise.
    const auto dec_clean = core_audio_snr::evaluate_denoise_gate(clean.data(), clean.size(), kRate, 10.0f, 0.5f);
    const auto dec_noisy = core_audio_snr::evaluate_denoise_gate(noisy.data(), noisy.size(), kRate, 10.0f, 0.5f);
    CHECK_FALSE(dec_clean.should_denoise);
    CHECK(dec_noisy.should_denoise);

    // Disabled gate (<= -100 dB) always denoises; mix == 0 always bypasses.
    const auto dec_always = core_audio_snr::evaluate_denoise_gate(clean.data(), clean.size(), kRate, -1000.0f, 0.5f);
    const auto dec_zero_mix = core_audio_snr::evaluate_denoise_gate(noisy.data(), noisy.size(), kRate, 10.0f, 0.0f);
    CHECK(dec_always.should_denoise);
    CHECK_FALSE(dec_zero_mix.should_denoise);

    // Digital silence -> invalid SNR.
    std::vector<float> silence(kSamples, 0.0f);
    const auto est_sil = core_audio_snr::estimate_speech_snr_db(silence.data(), silence.size(), kRate);
    CHECK_FALSE(est_sil.valid);

    // Observation-adding dry/wet blend math (including in-place & clamping).
    std::vector<float> orig = {1.0f, -1.0f, 0.4f, 0.0f};
    std::vector<float> enh = {0.0f, 1.0f, 0.8f, 0.2f};
    std::vector<float> out(4, 0.0f);
    core_audio_snr::mix_observation_adding(orig.data(), enh.data(), out.data(), out.size(), 0.5f);
    CHECK(std::fabs(out[0] - 0.5f) < 1e-6f);
    CHECK(std::fabs(out[1] - 0.0f) < 1e-6f);
    CHECK(std::fabs(out[2] - 0.6f) < 1e-6f);
    CHECK(std::fabs(out[3] - 0.1f) < 1e-6f);

    // In-place with out-of-range mix > 1.0 clamps to 1.0 (full enhanced).
    std::vector<float> inplace = orig;
    core_audio_snr::mix_observation_adding(inplace.data(), enh.data(), inplace.data(), inplace.size(), 2.5f);
    for (size_t i = 0; i < inplace.size(); ++i)
        CHECK(std::fabs(inplace[i] - enh[i]) < 1e-6f);
}

TEST_CASE("ENS03: Bayes-MBR NLL posterior calibration and posterior-weighted ROVER", "[unit][issue-712]") {
    // Two heterogeneous scorers with different absolute NLL offsets (e.g. different vocab sizes),
    // both agreeing that hypothesis 1 has lower NLL than hypothesis 0.
    HypothesisScoreMatrix mat;
    mat.nll = {
        {1.80, 0.80}, // scorer 0: hyp 1 is 1.0 nat better
        {4.50, 3.50}, // scorer 1: hyp 1 is 1.0 nat better (different baseline scale)
        {-1.0, -1.0}, // scorer 2: unavailable -> ignored cleanly
    };
    const auto post = compute_bayes_posteriors(mat, 1.0);
    REQUIRE(post.size() == 2);
    CHECK(std::fabs((post[0] + post[1]) - 1.0) < 1e-9);
    CHECK(select_best_by_posterior(post) == 1);
    // Difference is 1.0 nat -> exp(-1) / (1 + exp(-1)) ~= 0.2689 vs 0.7311
    CHECK(std::fabs(post[1] - 0.7310585786) < 1e-5);

    // Lower temperature sharpens the posterior.
    const auto sharp = compute_bayes_posteriors(mat, 0.25);
    CHECK(sharp[1] > post[1]);

    // Empty / all-invalid score matrix falls back to uniform posteriors.
    HypothesisScoreMatrix empty_mat;
    empty_mat.nll = {{-1.0, -1.0}};
    const auto unif = compute_bayes_posteriors(empty_mat, 1.0);
    REQUIRE(unif.size() == 2);
    CHECK(std::fabs(unif[0] - 0.5) < 1e-9);
    CHECK(std::fabs(unif[1] - 0.5) < 1e-9);

    // Posterior-weighted ROVER breaks a 1-vs-1 tie in favor of the higher-posterior model (model 1).
    std::vector<EnsembleHypothesis> hyps = {
        {"m0", "wreck a nice beach", {}},
        {"m1", "recognize speech", {}},
    };
    RoverOptions ropts;
    ropts.model_weights = {(float)post[0], (float)post[1]};
    const auto r = rover_combine(hyps, ropts);
    CHECK(r.consensus_text == "recognize speech");
    REQUIRE(r.model_posteriors.size() == 2);
    const std::string json = build_comparison_json(hyps, r);
    CHECK(json.find("\"model_posteriors\": [") != std::string::npos);
}

TEST_CASE("ENS04: constrained span-level GER extracts spans, constrains choices, and rejects hallucinations",
          "[unit][issue-712]") {
    std::vector<EnsembleHypothesis> hyps = {
        {"m0", "we use crisp a s r for local speech", {}},
        {"m1", "we use crispasr for local speech", {}},
    };
    const auto rover = rover_combine(hyps);
    const auto spans = extract_disagreement_spans(rover, 2);
    REQUIRE(spans.size() == 1);
    CHECK(spans[0].left_context == "we use");
    CHECK(spans[0].right_context == "for local");
    REQUIRE(spans[0].candidates.size() >= 2);

    const auto glossary = parse_glossary_csv("CrispASR, ggml");
    REQUIRE(glossary.size() == 2);
    const std::string prompt = build_span_ger_prompt(spans[0], glossary);
    CHECK(prompt.find("we use [???] for local") != std::string::npos);
    CHECK(prompt.find("Glossary: CrispASR, ggml") != std::string::npos);

    // Valid index choice selects candidate 1.
    CHECK(parse_span_ger_choice("[1]", spans[0], glossary) == spans[0].candidates[1]);
    // Exact glossary term is accepted when supplied.
    CHECK(parse_span_ger_choice("CrispASR", spans[0], glossary) == "CrispASR");
    // Hallucinated out-of-set text is strictly rejected -> falls back to rover_default.
    CHECK(parse_span_ger_choice("totally invented hallucination xyz", spans[0], glossary) == spans[0].rover_default);

    // Apply override preserves agreed words verbatim and updates only the disagreeing span.
    const auto updated = apply_span_ger_overrides(rover, spans, {"CrispASR"});
    CHECK(updated.consensus_text == "we use CrispASR for local speech");
}

TEST_CASE("ENS05: bidirectional Bayes-READ fusion and duration-discrepancy guard", "[unit][issue-712]") {
    // Forward ASR is tied between homophones, while multi-manifold reverse
    // acoustic discrepancy (e.g. orig + enhanced) clearly favors hypothesis 1.
    BidirectionalScoreInputs bi;
    bi.forward_nll.nll = {{1.20, 1.20}};
    bi.reverse_nll.nll = {
        {3.10, 2.10}, // orig audio manifold
        {2.90, 1.90}, // enhanced audio manifold
    };
    bi.reverse_nll.scorer_weights = {0.35, 0.65};
    bi.forward_weight = 1.0;
    bi.reverse_weight = 1.0;

    const auto post = compute_bidirectional_posteriors(bi, 1.0);
    REQUIRE(post.size() == 2);
    CHECK(std::fabs((post[0] + post[1]) - 1.0) < 1e-9);
    CHECK(select_best_by_posterior(post) == 1);
    CHECK(post[1] > 0.60);

    // Reverse-only fallback works when forward_nll is empty.
    BidirectionalScoreInputs rev_only;
    rev_only.reverse_nll = bi.reverse_nll;
    const auto post_rev = compute_bidirectional_posteriors(rev_only, 1.0);
    REQUIRE(post_rev.size() == 2);
    CHECK(select_best_by_posterior(post_rev) == 1);

    // Reference-free speaking-rate discrepancy catches hallucination loops.
    std::vector<EnsembleHypothesis> hyps = {
        {"good", "hello world today", {}},                                                       // ~15 chars (~1.1s)
        {"loop", "hello world hello world hello world hello world hello world hello world", {}}, // ~65 chars (~4.6s)
    };
    const auto disc = compute_acoustic_duration_discrepancy(hyps, 1.2);
    REQUIRE(disc.size() == 2);
    CHECK(disc[0] < disc[1]);
}
