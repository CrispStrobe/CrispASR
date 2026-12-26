// test-orpheus-params.cpp — unit tests for orpheus_context_params defaults
// and null-guard coverage on public setters. No GGUF required.

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "orpheus.h"
#include "ggml-cpu.h"
#include "llama3_rope.h"

TEST_CASE("orpheus_params: default values are sensible", "[unit][orpheus]") {
    struct orpheus_context_params p = orpheus_context_default_params();

    REQUIRE(p.n_threads >= 1);
    REQUIRE(p.verbosity >= 0);
    REQUIRE(p.temperature >= 0.0f);
    REQUIRE(p.max_audio_tokens >= 0);
    REQUIRE(p.flash_attn == true);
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
    orpheus_set_speaker_by_name(nullptr, "tara");
    orpheus_set_codec_path(nullptr, "/dev/null");
    orpheus_free(nullptr);
    SUCCEED("All orpheus setters tolerated a NULL ctx.");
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
