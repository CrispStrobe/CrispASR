// core/q5_to_q8.h against ggml's own conversions.

#include "core/fastconformer.h"
#include "core/gguf_loader.h"
#include "core/ggml_cpu_backend.h"
#include "core/parallel_for.h"
#include "core/q5_to_q8.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

std::vector<float> as_f32(ggml_type type, const std::vector<uint8_t>& data, int64_t n) {
    std::vector<float> values((size_t)n);
    ggml_get_type_traits(type)->to_float(data.data(), values.data(), n);
    return values;
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

} // namespace

TEST_CASE("Q5 weights as Q8_0", "[unit][q5-to-q8]") {
    constexpr int64_t width = 96, rows = 37, n = width * rows;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.01f, 0.3f);
    std::vector<float> weights((size_t)n);
    for (float& w : weights)
        w = normal(rng);
    std::fill_n(weights.begin(), 32, 0.0f); // a block of zeros

    for (const ggml_type type : {GGML_TYPE_Q5_0, GGML_TYPE_Q5_1}) {
        CAPTURE(ggml_type_name(type));
        REQUIRE(core_q5::is_q5(type));
        std::vector<uint8_t> q5(ggml_row_size(type, n));
        ggml_quantize_chunk(type, weights.data(), q5.data(), 0, rows, width, nullptr);
        const std::vector<float> expected = as_f32(type, q5, n);

        std::vector<uint8_t> q8(ggml_row_size(GGML_TYPE_Q8_0, n)), q8_threads(q8.size());
        core_q5::to_q8_0(type, q5.data(), q8.data(), width, rows, 1);
        core_q5::to_q8_0(type, q5.data(), q8_threads.data(), width, rows, 3);
        CHECK(q8 == q8_threads);
        const std::vector<float> got = as_f32(GGML_TYPE_Q8_0, q8, n);

        for (int64_t b = 0; b < n; b += 32) {
            float largest = 0.0f, worst = 0.0f;
            for (int64_t i = b; i < b + 32; i++) {
                largest = std::max(largest, std::fabs(expected[(size_t)i]));
                worst = std::max(worst, std::fabs(expected[(size_t)i] - got[(size_t)i]));
            }
            CAPTURE(b, largest, worst);
            // Q5_0 is exact. Q5_1: half a step of Q8_0, and its scale is a half-precision number.
            if (type == GGML_TYPE_Q5_0)
                CHECK(worst == 0.0f);
            else
                CHECK(worst <= largest * (0.5f / 127.0f + 0.001f));
        }
    }
    CHECK_FALSE(core_q5::is_q5(GGML_TYPE_Q5_K));
    CHECK_FALSE(core_q5::is_q5(GGML_TYPE_Q8_0));
}

TEST_CASE("The loader packs Q5 matrices as Q8_0 and leaves the others alone", "[unit][q5-to-q8]") {
    constexpr int64_t width = 256, rows = 64, n_vectors = 5;
    const char* path = "q5-to-q8-test.gguf";
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 0.2f);
    std::vector<float> weights((size_t)(width * rows)), x((size_t)(width * n_vectors));
    for (float& v : weights)
        v = normal(rng);
    for (float& v : x)
        v = normal(rng);
    {
        ggml_context* ctx = ggml_init({1 << 20, nullptr, false});
        REQUIRE(ctx);
        gguf_context* g = gguf_init_empty();
        const struct {
            const char* name;
            ggml_type type;
        } tensors[] = {{"a.matrix", GGML_TYPE_Q5_0},
                       {"b.embedding", GGML_TYPE_Q5_0},
                       {"c.matrix", GGML_TYPE_Q5_1},
                       {"d.matrix", GGML_TYPE_Q8_0}};
        for (const auto& t : tensors) {
            ggml_tensor* m = ggml_new_tensor_2d(ctx, t.type, width, rows);
            ggml_set_name(m, t.name);
            ggml_quantize_chunk(t.type, weights.data(), m->data, 0, rows, width, nullptr);
            gguf_add_tensor(g, m);
        }
        REQUIRE(gguf_write_to_file(g, path, false));
        gguf_free(g);
        ggml_free(ctx);
    }
    ggml_backend_t backend = core_cpu_backend::init();
    REQUIRE(backend);
    const bool packs = core_gguf::repack_buft_accepts(GGML_TYPE_Q8_0, width, rows, true) && sizeof(void*) > 4;
    const char* const names[] = {"a.matrix", "b.embedding", "c.matrix", "d.matrix"};
    const auto is_matrix = [](const char* name, void*) { return std::strstr(name, ".matrix") != nullptr; };
    std::vector<float> products[2][2][4]; // [mapped file or not][converted or not][matrix]
    for (int run = 0; run < 8; run++) {
        const int mapped = run & 1, converted = (run >> 1) & 1;
        const bool if_faster = run >= 4; // the loader that asks which CPU it is
        CAPTURE(mapped, converted, packs, if_faster);
        set_env("CRISPASR_GGUF_MMAP", mapped ? "1" : "0");
        set_env("CRISPASR_Q5_AS_Q8", converted ? "1" : "0");
        core_gguf::WeightLoad wl;
        int n_packed = -1;
        REQUIRE((if_faster ? core_gguf::load_weights_repack_if_faster(path, backend, is_matrix, nullptr, "q5-test", wl,
                                                                      &n_packed)
                           : core_gguf::load_weights_repack(path, backend, is_matrix, nullptr, "q5-test", wl, &n_packed,
                                                            /*prefer_amx=*/true)));
        // It may leave d.matrix plain, nothing else
        const int n_expected = !packs ? 0 : converted ? 3 : 1;
        CHECK(n_packed <= n_expected);
        CHECK(n_packed >= (if_faster && packs ? n_expected - 1 : n_expected));
        const bool q8 = packs && converted;
        CHECK(wl.tensors["a.matrix"]->type == (q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q5_0));
        CHECK(wl.tensors["b.embedding"]->type == GGML_TYPE_Q5_0);
        CHECK(wl.tensors["c.matrix"]->type == (q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q5_1));
        CHECK(wl.tensors["d.matrix"]->type == GGML_TYPE_Q8_0);
        for (int i = 0; i < 4; i++) {
            ggml_context* ctx = ggml_init({1 << 20, nullptr, true});
            ggml_tensor* in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, n_vectors);
            ggml_tensor* out = ggml_mul_mat(ctx, wl.tensors[names[i]], in);
            ggml_cgraph* graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            REQUIRE(buf);
            ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
            REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            std::vector<float> product((size_t)(rows * n_vectors));
            ggml_backend_tensor_get(out, product.data(), 0, ggml_nbytes(out));
            if (if_faster) {
                float difference = 0.0f;
                for (size_t k = 0; k < product.size(); k++)
                    difference = std::max(difference, std::fabs(product[k] - products[mapped][converted][i][k]));
                CHECK(difference < 1e-4f);
            } else {
                products[mapped][converted][i] = product;
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        core_gguf::free_weights(wl);
    }
    for (int i = 0; i < 4; i++) {
        CAPTURE(names[i]);
        CHECK(products[0][0][i] == products[1][0][i]); // plain weights copied or mapped
        CHECK(products[0][1][i] == products[1][1][i]);
        float largest = 0.0f, worst = 0.0f;
        for (size_t k = 0; k < products[0][0][i].size(); k++) {
            largest = std::max(largest, std::fabs(products[0][0][i][k]));
            worst = std::max(worst, std::fabs(products[0][0][i][k] - products[0][1][i][k]));
        }
        CAPTURE(largest, worst);
        CHECK(largest > 0.1f);
        CHECK(worst <= (i == 2 ? 0.02f : 1e-3f) * largest); // Q5_1 is rounded again
    }
    ggml_backend_free(backend);
    std::remove(path);
}

TEST_CASE("OneOpenMPThread restores the number of threads", "[unit][q5-to-q8]") {
#if defined(_OPENMP)
    const int before = omp_get_max_threads();
    {
        const core_parallel::OneOpenMPThread one;
        CHECK(omp_get_max_threads() == 1);
    }
    CHECK(omp_get_max_threads() == before);
#else
    SUCCEED("built without OpenMP");
#endif
}

TEST_CASE("Merged q, k and v give the products of the single matrices, packed or not", "[unit][q5-to-q8]") {
    constexpr int64_t d = 128, n_vectors = 7, n_layers = 2;
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0.0f, 0.2f);
    std::vector<float> weights((size_t)(d * d)), x((size_t)(d * n_vectors));
    for (float& v : x)
        v = normal(rng);
    ggml_backend_t backend = core_cpu_backend::init();
    REQUIRE(backend);
    for (const ggml_type type : {GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0})
        for (const bool converted : {false, true})
            for (const bool biases : {false, true}) {
                // The rows of Q4_K hold 256 values
                const int64_t width = type == GGML_TYPE_Q4_K ? 2 * d : d;
                CAPTURE(ggml_type_name(type), converted, biases);
                set_env("CRISPASR_Q5_AS_Q8", converted ? "1" : "0");
                weights.resize((size_t)(width * d));
                x.resize((size_t)(width * n_vectors), 0.1f);
                ggml_context* ctx = ggml_init({1 << 20, nullptr, true});
                std::vector<core_conformer::BlockWeights> blocks((size_t)n_layers);
                std::vector<core_conformer::BlockWeights*> layers;
                for (auto& e : blocks) {
                    for (ggml_tensor** w : {&e.attn_q_w, &e.attn_k_w, &e.attn_v_w})
                        *w = ggml_new_tensor_2d(ctx, type, width, d);
                    if (biases)
                        for (ggml_tensor** b : {&e.attn_q_b, &e.attn_k_b, &e.attn_v_b})
                            *b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
                    layers.push_back(&e);
                }
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                REQUIRE(buf);
                for (ggml_tensor* t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                    for (float& v : weights)
                        v = normal(rng);
                    std::vector<uint8_t> data(ggml_nbytes(t));
                    if (t->type == GGML_TYPE_F32)
                        std::memcpy(data.data(), weights.data(), data.size());
                    else
                        ggml_quantize_chunk(type, weights.data(), data.data(), 0, d, width, nullptr);
                    ggml_backend_tensor_set(t, data.data(), 0, data.size());
                }
                core_conformer::PwRepackBuf merged;
                REQUIRE(core_conformer::fuse_qkv(layers, backend, merged, "test") == n_layers);
                if (!converted)
                    CHECK(blocks[0].attn_qkv_w->type == type);

                for (const auto& e : blocks) {
                    ggml_context* gctx = ggml_init({1 << 20, nullptr, true});
                    ggml_tensor* in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, width, n_vectors);
                    ggml_tensor* single =
                        ggml_concat(gctx, ggml_mul_mat(gctx, e.attn_q_w, in), ggml_mul_mat(gctx, e.attn_k_w, in), 0);
                    single = ggml_concat(gctx, single, ggml_mul_mat(gctx, e.attn_v_w, in), 0);
                    ggml_tensor* all = ggml_mul_mat(gctx, e.attn_qkv_w, in);
                    ggml_cgraph* graph = ggml_new_graph(gctx);
                    ggml_build_forward_expand(graph, single);
                    ggml_build_forward_expand(graph, all);
                    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
                    REQUIRE(gbuf);
                    ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
                    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
                    std::vector<float> a((size_t)ggml_nelements(single)), b(a.size());
                    REQUIRE(ggml_nelements(all) == ggml_nelements(single));
                    ggml_backend_tensor_get(single, a.data(), 0, ggml_nbytes(single));
                    ggml_backend_tensor_get(all, b.data(), 0, ggml_nbytes(all));
                    float largest = 0.0f, worst = 0.0f;
                    for (size_t i = 0; i < a.size(); i++) {
                        largest = std::max(largest, std::fabs(a[i]));
                        worst = std::max(worst, std::fabs(a[i] - b[i]));
                    }
                    CAPTURE(largest, worst);
                    CHECK(largest > 0.1f);
                    CHECK(worst <= 1e-3f * largest);
                    if (biases) {
                        std::vector<float> q((size_t)d), k(q), v(q), qkv((size_t)(3 * d));
                        ggml_backend_tensor_get(e.attn_q_b, q.data(), 0, ggml_nbytes(e.attn_q_b));
                        ggml_backend_tensor_get(e.attn_k_b, k.data(), 0, ggml_nbytes(e.attn_k_b));
                        ggml_backend_tensor_get(e.attn_v_b, v.data(), 0, ggml_nbytes(e.attn_v_b));
                        ggml_backend_tensor_get(e.attn_qkv_b, qkv.data(), 0, ggml_nbytes(e.attn_qkv_b));
                        q.insert(q.end(), k.begin(), k.end());
                        q.insert(q.end(), v.begin(), v.end());
                        CHECK(q == qkv);
                    }
                    ggml_backend_buffer_free(gbuf);
                    ggml_free(gctx);
                }
                merged.free();
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
    ggml_backend_free(backend);
}

TEST_CASE("Matrices of a FastConformer that may be packed", "[unit][q5-to-q8]") {
    for (const char* name : {"encoder.layers.0.ff1.linear1.weight", "enc.blocks.31.ff2.linear2.weight",
                             "encoder.layers.3.attn.out.weight", "enc.blocks.3.attn.linear_pos.weight",
                             "encoder.layers.3.conv.pw1.weight", "enc.blocks.3.conv.pointwise2.weight"}) {
        INFO(name);
        CHECK(core_conformer::is_matrix_to_pack(name, nullptr));
    }
    // fuse_qkv() reads q, k and v; the others are no matrix products
    for (const char* name :
         {"encoder.layers.0.attn.q.weight", "enc.blocks.0.attn.linear_v.weight", "encoder.layers.0.norm_ff1.weight",
          "encoder.layers.0.conv.dw.weight", "encoder.layers.0.ff1.linear1.bias", "decoder.layers.0.ff_in.weight",
          "encoder.pre.out.weight", "decoder.embed.weight"}) {
        INFO(name);
        CHECK_FALSE(core_conformer::is_matrix_to_pack(name, nullptr));
    }
}
