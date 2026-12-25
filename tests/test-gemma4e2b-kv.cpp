// The K/V cache of Gemma 4 across the requests of one context. Includes the
// runtime to reach the cache; no model is needed.
#include "core/ggml_cpu_backend.h"
#include "../src/gemma4_e2b.cpp"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("gemma4_e2b: the K/V cache grows for a longer request", "[unit][gemma4_e2b]") {
    gemma4_e2b_context ctx;
    ctx.verbosity = 0;
    ctx.backend = core_cpu_backend::init();
    REQUIRE(ctx.backend != nullptr);
    auto& hp = ctx.model.llm_hp;
    hp.head_dim = 4;
    hp.global_head_dim = 8;
    hp.num_kv_heads = 1;
    hp.num_layers = 2;
    hp.layer_full_mask = {0, 1};

    REQUIRE(g4e_kv_init(&ctx, 16));
    CHECK(ctx.kv_max_ctx == 16);
    ggml_tensor* const first = ctx.kv_k;

    // A request that fits keeps the cache.
    REQUIRE(g4e_kv_init(&ctx, 8));
    CHECK(ctx.kv_k == first);
    CHECK(ctx.kv_max_ctx == 16);

    // One that does not gets a larger one, in all four parts.
    REQUIRE(g4e_kv_init(&ctx, 64));
    CHECK(ctx.kv_max_ctx == 64);
    for (ggml_tensor* t : {ctx.kv_k, ctx.kv_v, ctx.kv_k_full, ctx.kv_v_full}) {
        REQUIRE(t != nullptr);
        CHECK(t->ne[1] == 64);
        CHECK(t->buffer == ctx.kv_buf);
    }

    g4e_kv_free(&ctx);
    CHECK(ctx.kv_k == nullptr);
    CHECK(ctx.kv_max_ctx == 0);
    g4e_kv_free(&ctx);
    ggml_backend_free(ctx.backend);
}
