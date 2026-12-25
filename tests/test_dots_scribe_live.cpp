// Live test of the dots-scribe backend through the session C ABI.
// Needs CRISPASR_MODEL_DOTS_SCRIBE (models/convert-dots-scribe-to-gguf.py).

#include <catch2/catch_test_macros.hpp>

#include "core/wav_reader.h"
#include "crispasr_session.h"
#include "qwen3_asr.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {
const char* model_path() {
    const char* m = std::getenv("CRISPASR_MODEL_DOTS_SCRIBE");
    return m && *m ? m : nullptr;
}
} // namespace

TEST_CASE("dots-scribe labels speakers and times over a clip longer than 30 s", "[integration][dots-scribe-live]") {
    if (!model_path())
        SKIP("CRISPASR_MODEL_DOTS_SCRIBE not set");
    std::vector<float> pcm;
    int rate = 0;
    REQUIRE(crispasr::core::read_wav_mono_pcm16("samples/multispeaker.wav", pcm, rate));
    REQUIRE(rate == 16000);
    REQUIRE(pcm.size() > 30u * 16000); // past the session's default auto-chunk window

    // No backend name: the GGUF's architecture must be enough.
    std::unique_ptr<crispasr_session, decltype(&crispasr_session_close)> s(crispasr_session_open(model_path(), 4),
                                                                           crispasr_session_close);
    REQUIRE(s != nullptr);
    CHECK(std::string(crispasr_session_backend(s.get())) == "dots-scribe");
    std::unique_ptr<crispasr_session_result, decltype(&crispasr_session_result_free)> r(
        crispasr_session_transcribe(s.get(), pcm.data(), (int)pcm.size()), crispasr_session_result_free);
    REQUIRE(r != nullptr);
    const int n = crispasr_session_result_n_segments(r.get());
    REQUIRE(n > 1);
    std::set<std::string> speakers;
    int64_t previous = 0;
    for (int i = 0; i < n; i++) {
        const int64_t t0 = crispasr_session_result_segment_t0(r.get(), i);
        const int64_t t1 = crispasr_session_result_segment_t1(r.get(), i);
        const std::string text = crispasr_session_result_segment_text(r.get(), i);
        CHECK(t0 >= previous);
        CHECK(t1 > t0);
        CHECK(t1 <= (int64_t)(pcm.size() / 160) + 1);
        CHECK_FALSE(text.empty());
        CHECK(text.find("start_s") == std::string::npos);
        speakers.insert(crispasr_session_result_segment_speaker(r.get(), i));
        previous = t0;
    }
    CHECK(speakers.count("(Speaker 1) ") == 1);
    CHECK(speakers.size() > 1);
}

TEST_CASE("growing the Qwen3-ASR KV cache keeps its contents", "[integration][dots-scribe-live]") {
    if (!model_path())
        SKIP("CRISPASR_MODEL_DOTS_SCRIBE not set");
    auto params = qwen3_asr_context_default_params();
    params.n_threads = 4;
    params.verbosity = 0;
    std::vector<int32_t> prompt;
    for (int i = 0; i < 40; i++)
        prompt.push_back(1000 + 37 * i);

    // The same steps in a cache that starts full and in one that is big enough.
    auto run = [&](int capacity) {
        std::vector<float> all;
        std::unique_ptr<qwen3_asr_context, decltype(&qwen3_asr_free)> ctx(
            qwen3_asr_init_from_file(model_path(), params), qwen3_asr_free);
        REQUIRE(ctx != nullptr);
        REQUIRE(qwen3_asr_kv_init(ctx.get(), capacity));
        auto step = [&](const int32_t* ids, int n, int n_past) {
            int vocab = 0;
            float* e = qwen3_asr_embed_tokens(ctx.get(), ids, n);
            float* l = qwen3_asr_run_llm_kv(ctx.get(), e, n, n_past, nullptr, &vocab);
            REQUIRE(l != nullptr);
            all.insert(all.end(), l, l + vocab);
            free(e);
            free(l);
        };
        const int n = (int)prompt.size();
        step(prompt.data(), n, 0);
        for (int i = 0; i < 6; i++) {
            if (n + i + 1 > capacity)
                REQUIRE(qwen3_asr_kv_grow(ctx.get(), capacity += 3));
            const int32_t id = 500 + i;
            step(&id, 1, n + i);
        }
        return all;
    };
    const auto grown = run((int)prompt.size()), roomy = run(128);
    REQUIRE(grown.size() == roomy.size());
    float worst = 0;
    for (size_t i = 0; i < grown.size(); i++)
        worst = std::max(worst, std::fabs(grown[i] - roomy[i]));
    CHECK(worst < 1e-3f);
}
