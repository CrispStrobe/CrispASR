// test-jais-asr-params.cpp — jais_asr_context_params defaults and null guards
// (#614). No GGUF required; the model path is exercised by the heavy-cpu run
// tools/ci-heavy/jais_asr_port.py.
#include "jais_asr.h"

#include <catch2/catch_test_macros.hpp>

#include <string>

TEST_CASE("jais_asr default params", "[unit][jais-asr]") {
    const auto p = jais_asr_context_default_params();
    REQUIRE(p.n_threads > 0);
    REQUIRE_FALSE(p.use_gpu);
}

TEST_CASE("jais_asr API tolerates a NULL context", "[unit][jais-asr]") {
    REQUIRE(jais_asr_transcribe(nullptr, nullptr, 0) == nullptr);
    REQUIRE_FALSE(jais_asr_set_language(nullptr, "EG"));
    REQUIRE(std::string(jais_asr_last_raw(nullptr)).empty());
    int32_t ids[8];
    REQUIRE(jais_asr_build_prompt(nullptr, 4, ids, 8) == -1);
    REQUIRE(jais_asr_token_text(nullptr, 0) == nullptr);
    jais_asr_set_beam_size(nullptr, 4);
    jais_asr_set_max_new_tokens(nullptr, 16);
    jais_asr_free(nullptr);
}

TEST_CASE("jais_asr loading a missing file fails cleanly", "[unit][jais-asr]") {
    auto p = jais_asr_context_default_params();
    p.verbosity = 0;
    REQUIRE(jais_asr_init_from_file("/nonexistent/jais-asr.gguf", p) == nullptr);
}
