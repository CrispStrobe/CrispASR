// Whisper stores token-major K/V in padded cache layers. Only real positions
// belong in the unmasked attention view, even when unused cache rows are zero.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <vector>

TEST_CASE("Whisper attention excludes physical cache padding", "[unit][whisper][attention]") {
    constexpr int64_t hd = 32;
    constexpr int64_t heads = 2;
    constexpr int64_t capacity = 32;
    constexpr int64_t layers = 3;
    constexpr int64_t layer = 1;
    constexpr int64_t state = hd * heads;

    // Both partial and aligned contexts, with a nonzero layer offset. A
    // constant value and zero Q/K give an independent exact mean oracle.
    for (const int64_t valid : {int64_t{17}, capacity}) {
        ggml_backend_t backend = ggml_backend_cpu_init();
        REQUIRE(backend != nullptr);
        ggml_init_params cache_params{4 * ggml_tensor_overhead() + 1024, nullptr, true};
        ggml_context* cache_ctx = ggml_init(cache_params);
        REQUIRE(cache_ctx != nullptr);
        ggml_tensor* cache_k = ggml_new_tensor_1d(cache_ctx, GGML_TYPE_F16, state * capacity * layers);
        ggml_tensor* cache_v = ggml_new_tensor_1d(cache_ctx, GGML_TYPE_F16, state * capacity * layers);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(cache_ctx, backend);
        REQUIRE(buffer != nullptr);
        std::vector<ggml_fp16_t> keys(state * capacity * layers, ggml_fp32_to_fp16(0.0f));
        std::vector<ggml_fp16_t> values(keys.size(), ggml_fp32_to_fp16(-3.0f));
        for (int64_t token = 0; token < capacity; ++token) {
            for (int64_t h = 0; h < heads; ++h) {
                for (int64_t d = 0; d < hd; ++d) {
                    const float value = token < valid ? 1.0f + 0.5f * h + 0.25f * (d % 2) : 0.0f;
                    values[(layer * capacity + token) * state + h * hd + d] = ggml_fp32_to_fp16(value);
                }
            }
        }
        ggml_backend_tensor_set(cache_k, keys.data(), 0, keys.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(cache_v, values.data(), 0, values.size() * sizeof(ggml_fp16_t));

        std::vector<unsigned char> meta(256 * 1024);
        ggml_init_params graph_params{meta.size(), meta.data(), true};
        ggml_context* ctx = ggml_init(graph_params);
        REQUIRE(ctx != nullptr);
        ggml_cgraph* graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_tensor* q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, 1, heads);
        ggml_set_input(q);
        const size_t element = sizeof(ggml_fp16_t);
        const size_t offset = element * state * capacity * layer;
        auto attention = [&](int64_t length) {
            ggml_tensor* k = ggml_view_3d(ctx, cache_k, hd, length, heads, element * state, element * hd, offset);
            ggml_tensor* v = ggml_view_3d(ctx, cache_v, hd, length, heads, element * state, element * hd, offset);
            ggml_tensor* result = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f, 0.0f, 0.0f);
            ggml_set_output(result);
            ggml_build_forward_expand(graph, result);
            return result;
        };
        ggml_tensor* logical = attention(valid);
        ggml_tensor* padded = attention(capacity);
        ggml_gallocr_t allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        REQUIRE(allocator != nullptr);
        REQUIRE(ggml_gallocr_alloc_graph(allocator, graph));
        std::vector<float> query(state, 0.0f);
        ggml_backend_tensor_set(q, query.data(), 0, query.size() * sizeof(float));
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        std::vector<float> actual(state), contaminated(state);
        ggml_backend_tensor_get(logical, actual.data(), 0, actual.size() * sizeof(float));
        ggml_backend_tensor_get(padded, contaminated.data(), 0, contaminated.size() * sizeof(float));
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t d = 0; d < hd; ++d) {
                const float expected = 1.0f + 0.5f * h + 0.25f * (d % 2);
                REQUIRE(actual[h * hd + d] == Catch::Approx(expected).margin(1e-5f));
                REQUIRE(contaminated[h * hd + d] == Catch::Approx(expected * valid / capacity).margin(1e-5f));
            }
        }
        ggml_gallocr_free(allocator);
        ggml_free(ctx);
        ggml_backend_buffer_free(buffer);
        ggml_free(cache_ctx);
        ggml_backend_free(backend);
    }
}
