// The parts of core/conformer_ibm.h and core/qformer.h that both Granite Speech runtimes share: Shaw's positions, block
// attention, the depthwise convolution, and a Q-Former over many windows at once. No model required.
#include <catch2/catch_test_macros.hpp>

#include "core/conformer_ibm.h"
#include "core/qformer.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace {

struct Graph {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;
    std::mt19937 rng{5};

    explicit Graph(int threads) { ggml_backend_cpu_set_n_threads(backend, threads); }
    ~Graph() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
    ggml_tensor* tensor(int64_t a, int64_t b = 1, int64_t c = 1) {
        return ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c);
    }
    // everything in ctx; call once, after the graph is built
    void allocate() {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        REQUIRE(buffer != nullptr);
    }
    std::vector<float> fill(ggml_tensor* t, float size = 1.0f) {
        std::normal_distribution<float> normal(0.0f, size);
        std::vector<float> values((size_t)ggml_nelements(t));
        for (float& f : values)
            f = normal(rng);
        ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
        return values;
    }
};

std::vector<float> read(ggml_tensor* t) {
    std::vector<float> values((size_t)ggml_nelements(t));
    ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
    return values;
}

float worst(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float w = 0.0f;
    for (size_t i = 0; i < a.size(); i++)
        w = std::max(w, std::isfinite(a[i]) ? std::fabs(a[i] - b[i]) : INFINITY);
    return w;
}

} // namespace

TEST_CASE("Shaw's positions: one row per distance", "[unit][core][granite_encoder]") {
    const int block = 7, hd = 4, max_pos = 9;
    Graph g(1);
    ggml_tensor* w = g.tensor(hd, 2 * max_pos + 1);
    g.allocate();
    const std::vector<float> emb = g.fill(w);
    std::vector<float> positions, pairs;
    REQUIRE(core_conformer_ibm::shaw_positions(w, block, hd, max_pos, positions));
    REQUIRE(positions.size() == (size_t)(2 * block - 1) * hd);
    core_conformer_ibm::expand_shaw_positions(positions, block, hd, pairs);
    REQUIRE(pairs.size() == (size_t)block * block * hd);
    int wrong = 0;
    for (int c = 0; c < block; c++)
        for (int r = 0; r < block; r++)
            for (int e = 0; e < hd; e++)
                wrong += pairs[(size_t)(c * block + r) * hd + e] != emb[(size_t)(c - r + max_pos) * hd + e];
    CHECK(wrong == 0);
    CHECK_FALSE(core_conformer_ibm::shaw_positions(nullptr, block, hd, max_pos, positions));
}

TEST_CASE("Shaw's attention in blocks", "[unit][core][granite_encoder]") {
    if (!core_cpu_relpos::available())
        SKIP("no SIMD tiles for this CPU");
    const int block = 50, heads = 4, hd = 24, d = heads * hd, max_pos = 60;
    for (const int T : {1, 13, 50, 51, 100, 187}) {
        for (const int threads : {1, 3}) {
            CAPTURE(T, threads);
            Graph g(threads);
            ggml_tensor *emb = g.tensor(hd, 2 * max_pos + 1), *rows = g.tensor(hd, 2 * block - 1);
            ggml_tensor *q = g.tensor(d, T), *kv = g.tensor(2 * d, T);
            ggml_tensor* out = core_conformer_ibm::shaw_attention(g.ctx, q, kv, rows, hd, block);
            REQUIRE(out->ne[0] == d);
            REQUIRE(out->ne[1] == T);
            ggml_cgraph* gf = ggml_new_graph(g.ctx);
            ggml_build_forward_expand(gf, out);
            g.allocate();
            g.fill(emb, 0.3f);
            std::vector<float> positions, pairs;
            REQUIRE(core_conformer_ibm::shaw_positions(emb, block, hd, max_pos, positions));
            ggml_backend_tensor_set(rows, positions.data(), 0, ggml_nbytes(rows));
            const std::vector<float> Q = g.fill(q), KV = g.fill(kv);
            REQUIRE(ggml_backend_graph_compute(g.backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> K((size_t)d * T), V(K.size()), expected(K.size());
            for (int t = 0; t < T; t++) {
                std::copy_n(KV.data() + (size_t)t * 2 * d, d, K.data() + (size_t)t * d);
                std::copy_n(KV.data() + (size_t)t * 2 * d + d, d, V.data() + (size_t)t * d);
            }
            core_conformer_ibm::expand_shaw_positions(positions, block, hd, pairs);
            core_conformer_ibm::shaw_block_attention_cpu_baseline(expected.data(), Q.data(), K.data(), V.data(),
                                                                  pairs.data(), T, heads, hd, block,
                                                                  1.0f / std::sqrt((float)hd), T % block, 1);
            CHECK(worst(read(out), expected) < 1e-5f);
        }
    }
}

TEST_CASE("Depthwise convolution of the conv module", "[unit][core][granite_encoder]") {
    for (const int T : {1, 8, 70}) {
        CAPTURE(T);
        Graph g(3);
        ggml_tensor *w = g.tensor(15, 1, 96), *x = g.tensor(96, T);
        ggml_tensor* fast = core_conformer_ibm::depthwise(g.ctx, w, x, true);
        ggml_tensor* graph = core_conformer_ibm::depthwise(g.ctx, w, x, false);
        ggml_cgraph* gf = ggml_new_graph(g.ctx);
        ggml_build_forward_expand(gf, fast);
        ggml_build_forward_expand(gf, graph);
        g.allocate();
        g.fill(w);
        g.fill(x);
        REQUIRE(ggml_backend_graph_compute(g.backend, gf) == GGML_STATUS_SUCCESS);
        CHECK(worst(read(fast), read(graph)) < 1e-5f);
    }
}

TEST_CASE("Q-Former: many windows in one graph", "[unit][core][granite_encoder]") {
    const int windows = 5, frames = 15, down = 5, queries = frames / down, hidden = 32, llm = 24;
    Graph g(3);
    core_qformer::Hparams hp = {hidden, llm, /*n_heads=*/4, /*n_layers=*/2, frames, down, 1e-6f};
    std::vector<core_qformer::BlockWeights> blocks(2);
    std::vector<ggml_tensor*> all;
    const auto weight = [&](int64_t a, int64_t b = 1, int64_t c = 1) {
        all.push_back(g.tensor(a, b, c));
        return all.back();
    };
    for (auto& b : blocks) {
        b.attn_norm_w = weight(hidden), b.attn_norm_b = weight(hidden);
        b.attn_q_w = weight(hidden, hidden), b.attn_q_b = weight(hidden);
        b.attn_k_w = weight(hidden, hidden), b.attn_k_b = weight(hidden);
        b.attn_v_w = weight(hidden, hidden), b.attn_v_b = weight(hidden);
        b.attn_o_w = weight(hidden, hidden), b.attn_o_b = weight(hidden);
        b.mlp_norm_w = weight(hidden), b.mlp_norm_b = weight(hidden);
        b.mlp_fc1_w = weight(hidden, 2 * hidden), b.mlp_fc1_b = weight(2 * hidden);
        b.mlp_fc2_w = weight(2 * hidden, hidden), b.mlp_fc2_b = weight(hidden);
    }
    core_qformer::OuterWeights outer = {weight(hidden, queries), weight(hidden, frames), weight(hidden),
                                        weight(hidden),          weight(hidden, llm),    weight(llm)};
    g.allocate();
    for (ggml_tensor* t : all)
        g.fill(t, 0.3f);

    std::vector<uint8_t> meta(ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(4096, false));
    ggml_backend_sched_t sched = ggml_backend_sched_new(&g.backend, nullptr, 1, 4096, false, false);
    const auto run = [&](const float* x, int n) {
        ggml_cgraph* gf = core_qformer::build_block(meta, blocks, outer, hp, n);
        ggml_backend_sched_reset(sched);
        REQUIRE(ggml_backend_sched_alloc_graph(sched, gf));
        ggml_tensor* in = ggml_graph_get_tensor(gf, "qformer_blk_in");
        ggml_backend_tensor_set(in, x, 0, ggml_nbytes(in));
        REQUIRE(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        return read(ggml_graph_get_tensor(gf, "qformer_blk_out"));
    };
    std::vector<float> x((size_t)windows * frames * hidden), single;
    std::normal_distribution<float> normal;
    for (float& f : x)
        f = normal(g.rng);
    for (int w = 0; w < windows; w++) {
        const std::vector<float> y = run(x.data() + (size_t)w * frames * hidden, 1);
        single.insert(single.end(), y.begin(), y.end());
    }
    REQUIRE(single.size() == (size_t)windows * queries * llm);
    CHECK(worst(run(x.data(), windows), single) < 2e-5f);
    ggml_backend_sched_free(sched);
}
