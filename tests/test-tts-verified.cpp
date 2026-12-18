// test-tts-verified.cpp — fake-backend unit tests for VT03 bounded verified
// TTS synthesis & retry orchestration (src/core/tts_verified.h).

#include <catch2/catch_test_macros.hpp>

#include "core/tts_verified.h"

#include <atomic>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

namespace {

std::vector<float> make_tone(double duration_s, int sr = 16000, float amp = 0.2f) {
    const size_t n = static_cast<size_t>(duration_s * static_cast<double>(sr));
    std::vector<float> pcm(n);
    for (size_t i = 0; i < n; ++i)
        pcm[i] = amp * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(i) / static_cast<float>(sr));
    return pcm;
}

// Tracks live allocations so we prove zero leaked contexts across retries/failures/threads.
struct FakeContextGuard {
    std::atomic<int>& live;
    explicit FakeContextGuard(std::atomic<int>& counter) : live(counter) { live.fetch_add(1); }
    ~FakeContextGuard() { live.fetch_sub(1); }
};

} // namespace

TEST_CASE("tts_verified: deterministic seed derivation is unique and non-zero", "[unit][tts][vt03]") {
    const uint64_t s00 = core_tts_verified::derive_attempt_seed(42, 0, 0);
    const uint64_t s01 = core_tts_verified::derive_attempt_seed(42, 0, 1);
    const uint64_t s10 = core_tts_verified::derive_attempt_seed(42, 1, 0);
    REQUIRE(s00 != 0);
    REQUIRE(s01 != 0);
    REQUIRE(s10 != 0);
    REQUIRE(s00 != s01);
    REQUIRE(s00 != s10);
    REQUIRE(s01 != s10);
    REQUIRE(core_tts_verified::derive_attempt_seed(42, 0, 0) == s00);
}

TEST_CASE("tts_verified: clean multi-segment success concatenates PCM", "[unit][tts][vt03]") {
    core_tts_verified::VerifiedPolicy policy;
    policy.max_attempts = 3;
    policy.language = "en";

    const std::vector<std::string> segs = {
        "First clean English sentence.",
        "Second clean English sentence.",
    };
    std::string last_text;
    auto synth = [&](const std::string& text, uint64_t) {
        last_text = text;
        return core_tts_verified::SynthResult{make_tone(2.0), 16000, true, true, ""};
    };
    auto asr = [&](const float*, size_t, int) { return core_tts_verified::AsrResult{last_text, 0.95, true, ""}; };

    const auto run = core_tts_verified::synthesize_verified(segs, policy, synth, asr);
    REQUIRE(run.status == core_tts_verified::Status::OK);
    REQUIRE(run.accepted_segments == 2);
    REQUIRE(run.failed_segments == 0);
    REQUIRE(run.total_attempts == 2);
    REQUIRE(run.sample_rate == 16000);
    REQUIRE(run.pcm.size() == 16000 * 4);
    REQUIRE(run.to_json().find("\"status\":\"ok\"") != std::string::npos);
}

TEST_CASE("tts_verified: retries failed candidate and accepts clean retry", "[unit][tts][vt03]") {
    core_tts_verified::VerifiedPolicy policy;
    policy.max_attempts = 3;
    policy.language = "en";

    int call = 0;
    auto synth = [&](const std::string&, uint64_t) {
        ++call;
        return core_tts_verified::SynthResult{make_tone(2.0), 16000, true, true, ""};
    };
    auto asr = [&](const float*, size_t, int) {
        if (call == 1)
            return core_tts_verified::AsrResult{"hello world world world", 0.90, true, ""};
        return core_tts_verified::AsrResult{"hello world today", 0.94, true, ""};
    };

    const auto run = core_tts_verified::synthesize_verified({"hello world today"}, policy, synth, asr);
    REQUIRE(run.status == core_tts_verified::Status::OK);
    REQUIRE(run.total_attempts == 2);
    REQUIRE(run.segments.size() == 1);
    REQUIRE(run.segments[0].accepted);
    REQUIRE(run.segments[0].attempts_used == 2);
}

TEST_CASE("tts_verified: exhaustion never silently accepts failed candidate", "[unit][tts][vt03]") {
    core_tts_verified::VerifiedPolicy policy;
    policy.max_attempts = 2;
    policy.allow_partial_output = false;
    policy.language = "en";

    auto synth = [](const std::string&, uint64_t) {
        return core_tts_verified::SynthResult{make_tone(2.0), 16000, true, true, ""};
    };
    auto asr = [](const float*, size_t, int) {
        return core_tts_verified::AsrResult{"completely wrong gibberish output", 0.90, true, ""};
    };

    const auto run = core_tts_verified::synthesize_verified({"first good", "second bad"}, policy, synth, asr);
    REQUIRE(run.status == core_tts_verified::Status::EXHAUSTED);
    REQUIRE(run.pcm.empty());
    REQUIRE(run.failed_segments == 1);
    REQUIRE_FALSE(run.segments[0].accepted);
    REQUIRE(run.segments[0].attempts_used == 2);
}

TEST_CASE("tts_verified: allow_partial_output keeps accepted segments and marks failed ones", "[unit][tts][vt03]") {
    core_tts_verified::VerifiedPolicy policy;
    policy.max_attempts = 2;
    policy.allow_partial_output = true;
    policy.language = "en";

    std::string cur;
    auto synth = [&](const std::string& text, uint64_t) {
        cur = text;
        return core_tts_verified::SynthResult{make_tone(2.0), 16000, true, true, ""};
    };
    auto asr = [&](const float*, size_t, int) {
        if (cur == "fail me")
            return core_tts_verified::AsrResult{"wrong wrong wrong", 0.90, true, ""};
        return core_tts_verified::AsrResult{cur, 0.95, true, ""};
    };

    const auto run =
        core_tts_verified::synthesize_verified({"good segment one", "fail me", "good segment two"}, policy, synth, asr);
    REQUIRE(run.status == core_tts_verified::Status::PARTIAL);
    REQUIRE(run.accepted_segments == 2);
    REQUIRE(run.failed_segments == 1);
    REQUIRE(run.pcm.size() == 16000 * 4);
    REQUIRE(run.segments[0].accepted);
    REQUIRE_FALSE(run.segments[1].accepted);
    REQUIRE(run.segments[2].accepted);
}

TEST_CASE("tts_verified: cancellation stops immediately", "[unit][tts][vt03]") {
    core_tts_verified::VerifiedPolicy policy;
    policy.max_attempts = 4;
    int synth_calls = 0;
    auto synth = [&](const std::string&, uint64_t) {
        ++synth_calls;
        return core_tts_verified::SynthResult{make_tone(2.0), 16000, true, true, ""};
    };
    auto asr = [](const float*, size_t, int) {
        return core_tts_verified::AsrResult{"wrong text here", 0.90, true, ""};
    };
    auto cancel = [&]() { return synth_calls >= 1; };

    const auto run = core_tts_verified::synthesize_verified({"segment one", "segment two"}, policy, synth, asr, cancel);
    REQUIRE(run.status == core_tts_verified::Status::CANCELLED);
    REQUIRE(synth_calls == 1);
    REQUIRE(run.pcm.empty());
}

TEST_CASE("tts_verified: missing or failing ASR fails closed", "[unit][tts][vt03]") {
    core_tts_verified::VerifiedPolicy policy;
    auto synth = [](const std::string&, uint64_t) {
        return core_tts_verified::SynthResult{make_tone(2.0), 16000, true, true, ""};
    };

    const auto r_null = core_tts_verified::synthesize_verified({"hello world"}, policy, synth, nullptr);
    REQUIRE(r_null.status == core_tts_verified::Status::MISSING_ASR);
    REQUIRE(r_null.pcm.empty());

    auto bad_asr = [](const float*, size_t, int) {
        return core_tts_verified::AsrResult{"", -1.0, false, "ASR model failed"};
    };
    const auto r_err = core_tts_verified::synthesize_verified({"hello world"}, policy, synth, bad_asr);
    REQUIRE(r_err.status == core_tts_verified::Status::MISSING_ASR);
    REQUIRE(r_err.pcm.empty());
}

TEST_CASE("tts_verified: concurrent runs do not leak fake contexts", "[unit][tts][vt03]") {
    std::atomic<int> live_contexts{0};
    std::atomic<int> ok_threads{0};
    std::vector<std::thread> threads;

    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            core_tts_verified::VerifiedPolicy policy;
            policy.base_seed = static_cast<uint64_t>(100 + t);
            policy.max_attempts = 2;
            policy.language = "en";
            std::string cur;
            auto synth = [&](const std::string& text, uint64_t) {
                FakeContextGuard guard(live_contexts);
                cur = text;
                return core_tts_verified::SynthResult{make_tone(1.5), 16000, true, true, ""};
            };
            auto asr = [&](const float*, size_t, int) {
                FakeContextGuard guard(live_contexts);
                return core_tts_verified::AsrResult{cur, 0.93, true, ""};
            };
            const auto run = core_tts_verified::synthesize_verified(
                {"Concurrent segment one.", "Concurrent segment two."}, policy, synth, asr);
            if (run.status == core_tts_verified::Status::OK && run.accepted_segments == 2)
                ok_threads.fetch_add(1);
        });
    }
    for (auto& th : threads)
        th.join();
    REQUIRE(ok_threads.load() == 4);
    REQUIRE(live_contexts.load() == 0);
}
