// Windowed attention in blocks (core/window_attention.h) against dense attention with a full mask.

#include "core/ggml_cpu_backend.h"
#include "core/window_attention.h"
#include "ggml-alloc.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <random>
#include <vector>

namespace {

constexpr int HEAD_DIM = 8, N_HEADS = 3;

std::vector<float> attention(int T, int context, const core_attn::WindowBlocks* blocks) {
    ggml_context* g = ggml_init({4 * 1024 * 1024, nullptr, true});
    ggml_tensor* q = ggml_new_tensor_3d(g, GGML_TYPE_F32, HEAD_DIM, T, N_HEADS);
    ggml_tensor* k = ggml_new_tensor_3d(g, GGML_TYPE_F32, HEAD_DIM, T, N_HEADS);
    ggml_tensor* v = ggml_new_tensor_3d(g, GGML_TYPE_F32, T, HEAD_DIM, N_HEADS);
    ggml_tensor* mask =
        blocks ? core_attn::new_window_mask(g, T, context, *blocks) : ggml_new_tensor_2d(g, GGML_TYPE_F32, T, T);
    for (ggml_tensor* t : {q, k, v, mask})
        ggml_set_input(t);
    const float scale = 1.0f / std::sqrt((float)HEAD_DIM);
    ggml_tensor* out;
    if (blocks) {
        const auto masks = core_attn::window_block_masks(g, mask, T, context, *blocks);
        REQUIRE((int)masks.size() <= core_attn::WindowBlocks::MAX_BLOCKS);
        out = core_attn::window_attention(g, q, k, v, masks, context, scale, *blocks);
    } else {
        out = ggml_mul_mat(g, v, ggml_soft_max_ext(g, ggml_mul_mat(g, k, q), mask, scale, 0.0f));
    }
    REQUIRE(out->ne[0] == HEAD_DIM);
    REQUIRE(out->ne[1] == T);
    REQUIRE(out->ne[2] == N_HEADS);
    ggml_cgraph* gf = ggml_new_graph_custom(g, 4096, false);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t backend = core_cpu_backend::init();
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    REQUIRE(ggml_gallocr_alloc_graph(alloc, gf));
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    for (ggml_tensor* t : {q, k, v}) {
        std::vector<float> x((size_t)ggml_nelements(t));
        for (float& f : x)
            f = normal(rng);
        ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
    }
    if (blocks) {
        core_attn::fill_window_mask(mask, context);
    } else {
        std::vector<float> m((size_t)T * T, -INFINITY);
        for (int i = 0; i < T; i++)
            for (int j = std::max(0, i - context + 1); j <= i; j++)
                m[(size_t)i * T + j] = 0.0f;
        ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    }
    REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> result((size_t)ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    ggml_gallocr_free(alloc);
    ggml_backend_free(backend);
    ggml_free(g);
    return result;
}

} // namespace

TEST_CASE("windowed attention in blocks equals dense attention", "[unit][window-attention]") {
    for (const int T : {1, 7, 16, 17, 100, 700}) {
        for (const int context : {1, 5, 16, 40, 1000}) {
            const std::vector<float> dense = attention(T, context, nullptr);
            for (const int chunk : {1, 4, 16, 33, 2048}) {
                for (const bool copy : {false, true}) {
                    core_attn::WindowBlocks blocks;
                    blocks.chunk = chunk;
                    blocks.copy = copy;
                    const std::vector<float> got = attention(T, context, &blocks);
                    REQUIRE(got.size() == dense.size());
                    float worst = 0.0f;
                    for (size_t i = 0; i < got.size(); i++)
                        worst = std::max(worst, std::fabs(got[i] - dense[i]));
                    INFO("T " << T << ", context " << context << ", chunk " << chunk << ", copy " << copy);
                    CHECK(worst < 2e-6f);
                }
            }
        }
    }
}
