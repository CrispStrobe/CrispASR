// test-m2m100-params.cpp — unit tests for m2m100_context_params defaults
// and null-guard coverage. No GGUF required.

#include <catch2/catch_test_macros.hpp>
#include "m2m100.h"

TEST_CASE("m2m100_params: default values are sensible", "[unit][m2m100]") {
    struct m2m100_context_params p = m2m100_context_default_params();

    REQUIRE(p.n_threads >= 1);
    REQUIRE(p.verbosity >= 0);
}

TEST_CASE("issue #439: M2M100 library default follows checkpoint beam width", "[unit][m2m100][issue439]") {
    // All supported M2M100/WMT21 checkpoints declare num_beams=5. The original
    // fix changed only the CLI adapter, leaving direct and session API callers
    // on greedy decoding -- the surface where the reporter first saw the loop.
    REQUIRE(m2m100_default_beam_size() == 5);
}

TEST_CASE("m2m100_init_from_file: null path returns nullptr", "[unit][m2m100]") {
    struct m2m100_context_params p = m2m100_context_default_params();
    struct m2m100_context* ctx = m2m100_init_from_file(nullptr, p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("m2m100_init_from_file: empty path returns nullptr", "[unit][m2m100]") {
    struct m2m100_context_params p = m2m100_context_default_params();
    struct m2m100_context* ctx = m2m100_init_from_file("", p);
    REQUIRE(ctx == nullptr);
}

TEST_CASE("m2m100_free: NULL context is a no-op", "[unit][m2m100]") {
    m2m100_free(nullptr);
    SUCCEED("m2m100_free tolerated a NULL ctx.");
}

// ── packed CPU layouts ──────────────────────────────────────────────────────

#include "core/seq2seq_weight_policy.h"

TEST_CASE("m2m100: only the matrices of the layers are packed", "[unit][m2m100]") {
    using core_seq2seq::is_layer_matrix;
    for (const char* n : {"enc.blk.0.attn_q.weight", "dec.blk.11.attn_o.weight", "dec.blk.3.cross_k.weight",
                          "enc.blk.5.ffn_up.weight", "dec.blk.0.ffn_down.weight", "dec.blk.0.ffn_gate.weight"}) {
        CAPTURE(n);
        CHECK(is_layer_matrix(n, nullptr));
    }
    // read by row, added, or multiplied element by element
    for (const char* n : {"enc.blk.0.attn_rel_b.weight", "dec.blk.0.attn_q.bias", "dec.blk.0.attn_rms.weight",
                          "enc.blk.0.attn_ln.weight", "enc.blk.0.ffn_norm.weight", "shared.embed.weight",
                          "lm_head.weight", "dec.output_norm.weight"}) {
        CAPTURE(n);
        CHECK_FALSE(is_layer_matrix(n, nullptr));
    }
}
