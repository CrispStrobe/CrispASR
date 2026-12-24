// The in-place decoder caches (src/core/decoder_kv_views.h) against the arithmetic of the host paths they replace:
// concatenate, repeat the key/value heads, permute, transpose. Both must give the same bits at every step.
#include <catch2/catch_test_macros.hpp>

#include "core/decoder_kv_views.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstring>
#include <functional>
#include <vector>

namespace {

constexpr int kHd = 32, kHeads = 8, kKvHeads = 2, kB = 2, kEnc = 37, kSteps = 70, kLayers = 2;

std::vector<float> wave(size_t n, float seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++)
        v[i] = std::sin((float)i * 0.731f + seed) * std::cos((float)i * 0.0173f - seed);
    return v;
}

// Runs one graph; `build` returns its output and may add nodes to the graph first.
std::vector<float> run(ggml_backend_t backend,
                       const std::function<ggml_tensor*(ggml_context*, ggml_cgraph*,
                                                        std::vector<std::pair<ggml_tensor*, const void*>>&)>& build) {
    ggml_context* g = ggml_init({ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph* gf = ggml_new_graph(g);
    std::vector<std::pair<ggml_tensor*, const void*>> inputs;
    ggml_tensor* out = build(g, gf, inputs);
    for (auto& in : inputs)
        ggml_set_input(in.first);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    REQUIRE(ggml_gallocr_alloc_graph(alloc, gf));
    for (auto& in : inputs)
        ggml_backend_tensor_set(in.first, in.second, 0, ggml_nbytes(in.first));
    REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> data(ggml_nelements(out));
    ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
    ggml_gallocr_free(alloc);
    ggml_free(g);
    return data;
}

// The host path: k, v are (head_dim, heads, T, B).
ggml_tensor* host_attend(ggml_context* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, float scale) {
    const int64_t heads = k->ne[1], T = k->ne[2];
    auto repeat = [&](ggml_tensor* t) {
        t = ggml_repeat_4d(g, ggml_reshape_4d(g, t, kHd, 1, heads, T * kB), kHd, kHeads / heads, heads, T * kB);
        return ggml_cont(g, ggml_reshape_4d(g, t, kHd, kHeads, T, kB));
    };
    if (heads != kHeads) {
        k = repeat(k);
        v = repeat(v);
    }
    ggml_tensor* kq =
        ggml_mul_mat(g, ggml_cont(g, ggml_permute(g, k, 0, 2, 1, 3)), ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3)));
    if (scale != 1.0f)
        kq = ggml_scale(g, kq, scale);
    kq = ggml_soft_max(g, kq);
    ggml_tensor* v_t = ggml_cont(g, ggml_transpose(g, ggml_cont(g, ggml_permute(g, v, 0, 2, 1, 3))));
    return ggml_cont(g, ggml_permute(g, ggml_mul_mat(g, v_t, kq), 0, 2, 1, 3));
}

} // namespace

TEST_CASE("decoder self-attention over the cache in place equals the host path bit for bit",
          "[unit][decoder_kv_views]") {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 2);
    for (int prefill : {0, 9}) { // positions loaded from host memory before the first step
        const float scale = prefill ? 1.0f / std::sqrt((float)kHd) : 1.0f;
        core_attn::DecoderKvViews kv;
        REQUIRE(kv.init(backend, kLayers, kHd, kHeads, kKvHeads, kSteps, kEnc, GGML_TYPE_F16, kB, scale));
        ggml_backend_buffer_clear(kv.buf, 0xff); // NaN: reading a position too early or too far shows
        const size_t row = (size_t)kHd * kKvHeads;
        std::vector<float> past_k[kB], past_v[kB]; // per batch, one row per step
        int differing = 0, bad = 0;
        for (int pos = 0; pos < kSteps; pos++) {
            const std::vector<float> q = wave((size_t)kHd * kHeads * kB, pos + 0.1f), k = wave(row * kB, pos + 0.2f),
                                     v = wave(row * kB, pos + 0.3f);
            std::vector<float> all_k, all_v;
            for (int b = 0; b < kB; b++) {
                past_k[b].insert(past_k[b].end(), k.begin() + b * row, k.begin() + (b + 1) * row);
                past_v[b].insert(past_v[b].end(), v.begin() + b * row, v.begin() + (b + 1) * row);
                all_k.insert(all_k.end(), past_k[b].begin(), past_k[b].end());
                all_v.insert(all_v.end(), past_v[b].begin(), past_v[b].end());
            }
            if (pos < prefill) {
                if (pos + 1 == prefill)
                    kv.set_self(1, all_k.data(), all_v.data(), prefill);
                continue;
            }
            const auto host = run(backend, [&](ggml_context* g, ggml_cgraph*, auto& in) {
                ggml_tensor* tq = ggml_new_tensor_4d(g, GGML_TYPE_F32, kHd, kHeads, 1, kB);
                ggml_tensor* tk = ggml_new_tensor_4d(g, GGML_TYPE_F32, kHd, kKvHeads, pos + 1, kB);
                ggml_tensor* tv = ggml_new_tensor_4d(g, GGML_TYPE_F32, kHd, kKvHeads, pos + 1, kB);
                in = {{tq, q.data()}, {tk, all_k.data()}, {tv, all_v.data()}};
                return host_attend(g, tq, tk, tv, scale);
            });
            const auto views = run(backend, [&](ggml_context* g, ggml_cgraph* gf, auto& in) {
                ggml_tensor* tq = ggml_new_tensor_4d(g, GGML_TYPE_F32, kHd, kHeads, 1, kB);
                ggml_tensor* tk = ggml_new_tensor_4d(g, GGML_TYPE_F32, kHd, kKvHeads, 1, kB);
                ggml_tensor* tv = ggml_new_tensor_3d(g, GGML_TYPE_F32, kHd * kKvHeads, 1, kB);
                in = {{tq, q.data()}, {tk, k.data()}, {tv, v.data()}};
                ggml_tensor* out = kv.self_attend(g, 1, pos, tq, tk, tv);
                kv.expand_writes(gf);
                return out;
            });
            REQUIRE(host.size() == views.size());
            differing += std::memcmp(host.data(), views.data(), host.size() * sizeof(float)) != 0;
            for (float x : views)
                bad += !std::isfinite(x);
        }
        CHECK(differing == 0);
        CHECK(bad == 0);
    }
    ggml_backend_free(backend);
}

TEST_CASE("decoder cross-attention over the cache in place equals the host path bit for bit",
          "[unit][decoder_kv_views]") {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 2);
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        const float scale = 0.5f;
        core_attn::DecoderKvViews kv;
        REQUIRE(kv.init(backend, kLayers, kHd, kHeads, kKvHeads, kSteps, kEnc, type, kB, scale));
        const size_t n = (size_t)kHd * kHeads * kEnc * kB;
        const std::vector<float> q = wave((size_t)kHd * kHeads * kB, 1.0f), k = wave(n, 2.0f), v = wave(n, 3.0f);
        std::vector<ggml_fp16_t> k16(n), v16(n);
        ggml_fp32_to_fp16_row(k.data(), k16.data(), (int64_t)n);
        ggml_fp32_to_fp16_row(v.data(), v16.data(), (int64_t)n);
        const bool half = type == GGML_TYPE_F16;
        if (half)
            kv.set_cross(1, k16.data(), v16.data());
        else
            kv.set_cross(1, k.data(), v.data());
        const auto host = run(backend, [&](ggml_context* g, ggml_cgraph*, auto& in) {
            ggml_tensor* tq = ggml_new_tensor_4d(g, GGML_TYPE_F32, kHd, kHeads, 1, kB);
            ggml_tensor* tk = ggml_new_tensor_4d(g, type, kHd, kHeads, kEnc, kB);
            ggml_tensor* tv = ggml_new_tensor_4d(g, type, kHd, kHeads, kEnc, kB);
            in = {{tq, q.data()},
                  {tk, half ? (const void*)k16.data() : k.data()},
                  {tv, half ? (const void*)v16.data() : v.data()}};
            return host_attend(g, tq, tk, tv, scale);
        });
        const auto views = run(backend, [&](ggml_context* g, ggml_cgraph*, auto& in) {
            ggml_tensor* tq = ggml_new_tensor_4d(g, GGML_TYPE_F32, kHd, kHeads, 1, kB);
            in = {{tq, q.data()}};
            return kv.cross_attend(g, 1, tq);
        });
        REQUIRE(host.size() == views.size());
        CHECK(std::memcmp(host.data(), views.data(), host.size() * sizeof(float)) == 0);
    }
    ggml_backend_free(backend);
}
