// test-orpheus-params.cpp — unit tests for orpheus_context_params defaults
// and null-guard coverage on public setters. No GGUF required.

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "orpheus.h"
#include "orpheus_sampler.h"
#include "ggml-cpu.h"
#include "llama3_rope.h"

TEST_CASE("orpheus_params: default values are sensible", "[unit][orpheus]") {
    struct orpheus_context_params p = orpheus_context_default_params();

    REQUIRE(p.n_threads >= 1);
    REQUIRE(p.verbosity >= 0);
    REQUIRE(p.temperature >= 0.0f);
    REQUIRE(p.max_audio_tokens >= 0);
    REQUIRE(p.flash_attn == true);
    // engine_class.py of the original; its README needs a penalty of at least 1.1
    CHECK(p.temperature == 0.6f);
    CHECK(p.top_p == 0.8f);
    CHECK(p.repetition_penalty == 1.3f);
}

TEST_CASE("orpheus_init_from_file: null path returns nullptr", "[unit][orpheus]") {
    struct orpheus_context_params p = orpheus_context_default_params();
    struct orpheus_context* ctx = orpheus_init_from_file(nullptr, p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("orpheus_init_from_file: empty path returns nullptr", "[unit][orpheus]") {
    struct orpheus_context_params p = orpheus_context_default_params();
    struct orpheus_context* ctx = orpheus_init_from_file("", p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("orpheus setters: NULL context is a no-op", "[unit][orpheus]") {
    orpheus_set_n_threads(nullptr, 4);
    orpheus_set_temperature(nullptr, 0.8f);
    orpheus_set_seed(nullptr, 42);
    orpheus_set_top_p(nullptr, 0.9f);
    orpheus_set_repetition_penalty(nullptr, 1.1f);
    orpheus_set_speaker_by_name(nullptr, "tara");
    orpheus_set_codec_path(nullptr, "/dev/null");
    orpheus_free(nullptr);
    SUCCEED("All orpheus setters tolerated a NULL ctx.");
}

TEST_CASE("orpheus sampler: penalty, nucleus and offset", "[unit][orpheus]") {
    const int first = 128000;
    const std::vector<float> l = {1.0f, 5.0f, 4.5f, -2.0f};
    uint64_t rng = 7;
    auto pick = [&](std::vector<int32_t> history, float t, float top_p, float penalty) {
        std::vector<float> row = l;
        return orpheus_sampler::sample(row, first, history, t, top_p, penalty, &rng);
    };
    // Greedy; text tokens in the history lie before the first row
    CHECK(pick({}, 0.0f, 0.8f, 1.3f) == first + 1);
    CHECK(pick({5, 127999}, 0.0f, 0.8f, 1.3f) == first + 1);
    // 5.0 / 1.3 < 4.5, and saying it twice penalises once
    CHECK(pick({first + 1}, 0.0f, 0.8f, 1.3f) == first + 2);
    CHECK(pick({first + 1, first + 1, first + 2}, 0.0f, 0.8f, 1.3f) == first + 1);
    CHECK(pick({first + 1}, 0.0f, 0.8f, 1.0f) == first + 1);
    // A broken backend's logits do not crash
    std::vector<float> nan(4, std::nanf(""));
    CHECK(orpheus_sampler::sample(nan, first, {}, 0.6f, 0.8f, 1.3f, &rng) >= first);
    // At temperature 1 the two best hold 62 and 37 %: a nucleus of 0.5 is the best alone, 0.8 both, 1 all of them
    int seen[3][4] = {};
    const float top_p[3] = {0.5f, 0.8f, 1.0f};
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < 4000; i++)
            seen[k][pick({}, 1.0f, top_p[k], 1.0f) - first]++;
    CHECK(seen[0][1] == 4000);
    CHECK(seen[1][1] + seen[1][2] == 4000);
    CHECK(std::abs(seen[1][1] / 4000.0 - 0.6225) < 0.03);
    CHECK(seen[2][0] > 20);
    CHECK(seen[2][0] < 90);
}

// The rope_freqs.weight that llama.cpp stores in its conversion of an Orpheus fine-tune (Llama 3.2 3B).
TEST_CASE("llama3_rope: the defaults give the factors llama.cpp stores for Llama 3.2", "[unit][orpheus][rope]") {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    llama3_rope::factors f;
    REQUIRE(f.init(llama3_rope::config(), 128, 500000.0f, cpu, "test"));
    REQUIRE(f.tensor != nullptr);
    REQUIRE(ggml_nelements(f.tensor) == 64);
    const float* v = (const float*)f.tensor->data;
    const float middle[] = {1.235f, 1.651f, 2.277f, 3.292f, 5.172f, 9.667f};
    for (int i = 0; i < 64; i++)
        REQUIRE(v[i] == Catch::Approx(i < 29 ? 1.0f : i < 35 ? middle[i - 29] : 32.0f).margin(1e-3));

    llama3_rope::config c;
    c.type = "none";
    REQUIRE(f.init(c, 128, 500000.0f, cpu, "test"));
    REQUIRE(f.tensor == nullptr);
    c.type = "yarn";
    REQUIRE_FALSE(f.init(c, 128, 500000.0f, cpu, "test"));
    f.free();
    ggml_backend_free(cpu);
}
