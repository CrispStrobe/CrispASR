// test-core-lstm-nodes.cpp: core_lstm::bidir_max_nodes() covers what lstm_bidir() makes.
// Kokoro sizes its graphs with it; ggml aborts the process when a graph is too small.
#include "core/lstm.h"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("bidirectional LSTM: the node bound holds and is close", "[unit][lstm]") {
    const int D = 8, H = 4;
    for (const int T : {1, 2, 7, 512, 2000}) {
        const int room = core_lstm::bidir_max_nodes(T);
        ggml_init_params ip = {ggml_tensor_overhead() * 2 * (size_t)room +
                                   ggml_graph_overhead_custom((size_t)room, false),
                               nullptr, /*no_alloc=*/true};
        ggml_context* ctx = ggml_init(ip);
        REQUIRE(ctx);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, (size_t)room, false);
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
        ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 4 * H);
        ggml_tensor* u = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 4 * H);
        ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
        ggml_build_forward_expand(gf, core_lstm::lstm_bidir(ctx, gf, x, w, u, b, b, w, u, b, b, H));
        INFO("T=" << T << " nodes=" << ggml_graph_n_nodes(gf) << " room=" << room);
        CHECK(ggml_graph_n_nodes(gf) <= room);
        CHECK(ggml_graph_n_nodes(gf) > room - 2 * T - 40);
        ggml_free(ctx);
    }
}
