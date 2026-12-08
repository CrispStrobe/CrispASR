// test-firered-asr-params.cpp — unit tests for firered_asr_context_params defaults
// and null-guard coverage. No GGUF required.

#include "core/firered_decoder.h"
#include "firered_asr.h"
#include "ggml-cpu.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstring>
#include <memory>

TEST_CASE("firered_asr_context_params: default values are sensible", "[unit][firered-asr]") {
    struct firered_asr_context_params p = firered_asr_context_default_params();
    REQUIRE(p.n_threads >= 1);
    REQUIRE(p.verbosity >= 0);
}

// Defaults-audit / config-parity guard (motivated by #192/#197). FireRedASR
// decodes with beam search; beam_size is the load-bearing decode-policy knob, so
// pin the shipped default (3) to catch a silent drift.
TEST_CASE("firered_asr_context_params: decode knobs match the shipped defaults", "[unit][firered-asr]") {
    struct firered_asr_context_params p = firered_asr_context_default_params();
    REQUIRE(p.beam_size == 3);
    REQUIRE(p.use_gpu == true);
}

TEST_CASE("firered_asr_init_from_file: null path returns nullptr", "[unit][firered-asr]") {
    struct firered_asr_context_params p = firered_asr_context_default_params();
    struct firered_asr_context* ctx = firered_asr_init_from_file(nullptr, p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("firered_asr_init_from_file: empty path returns nullptr", "[unit][firered-asr]") {
    struct firered_asr_context_params p = firered_asr_context_default_params();
    struct firered_asr_context* ctx = firered_asr_init_from_file("", p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("firered_asr_free: NULL context is a no-op", "[unit][firered-asr]") {
    firered_asr_free(nullptr);
    SUCCEED("firered_asr_free tolerated a NULL ctx.");
}

TEST_CASE("FireRed auxiliary CTC capture clears stale output on rejected input", "[unit][firered-asr]") {
    std::vector<float> logits{1.0f, 2.0f};
    int vocab = 2;
    CHECK(firered_asr_transcribe_with_ctc_logits(nullptr, nullptr, 0, logits, vocab) == nullptr);
    CHECK(logits.empty());
    CHECK(vocab == 0);
}

TEST_CASE("FireRed greedy attention keeps head and frame axes separate", "[unit][firered-asr]") {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({512 * 1024, nullptr, false}), ggml_free);
    REQUIRE(ctx);
    auto* q = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    auto* k = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto* v = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    const float query[] = {1, 0, 0, 1};
    const float s = std::sqrt(2.0f);
    const float keys[] = {s, 0, 0, 0, 0, 0, 0, s};
    const float values[] = {1, 2, 10, 20, 3, 4, 30, 40};
    std::memcpy(q->data, query, sizeof(query));
    std::memcpy(k->data, keys, sizeof(keys));
    std::memcpy(v->data, values, sizeof(values));
    auto* result = core_firered::decoder_attention(ctx.get(), q, k, v, 2);
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    REQUIRE(ggml_graph_compute_with_ctx(ctx.get(), graph, 1) == GGML_STATUS_SUCCESS);
    const float* got = ggml_get_data_f32(result);
    const float w = 1.0f / (1.0f + std::exp(1.0f));
    CHECK(got[0] == Catch::Approx(1 + 2 * w));
    CHECK(got[1] == Catch::Approx(2 + 2 * w));
    CHECK(got[2] == Catch::Approx(30 - 20 * w));
    CHECK(got[3] == Catch::Approx(40 - 20 * w));
}
