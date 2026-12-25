// The decoder view-KV path (core/attention.h): on by default on every CPU, and
// the same output, bit for bit, as repeating and copying the K/V history.
#include <catch2/catch_test_macros.hpp>

#include "core/attention.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

// Puts the caller's value back, so the test also runs with the variable set.
struct EnvGuard {
    std::string name, old;
    bool had;
    explicit EnvGuard(const char* n) : name(n), had(std::getenv(n) != nullptr) {
        if (had)
            old = std::getenv(n);
        set_env(n, nullptr);
    }
    ~EnvGuard() { set_env(name.c_str(), had ? old.c_str() : nullptr); }
};

constexpr int kHeadDim = 16, kHeads = 6, kKvHeads = 2, kDim = kHeadDim * kHeads, kLayers = 2, kMaxCtx = 640;

struct Decoder {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *kv_k = nullptr, *kv_v = nullptr;

    Decoder() {
        ggml_backend_cpu_set_n_threads(backend, 2);
        ctx = ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
        q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kDim, kDim);
        k = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kDim, kHeadDim * kKvHeads);
        v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kDim, kHeadDim * kKvHeads);
        o = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kDim, kDim);
        kv_k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kHeadDim, kMaxCtx, kKvHeads, kLayers);
        kv_v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kHeadDim, kMaxCtx, kKvHeads, kLayers);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_buffer_clear(buffer, 0);
        float phase = 0.0f;
        for (ggml_tensor* w : {q, k, v, o}) {
            std::vector<float> data(ggml_nelements(w));
            for (size_t i = 0; i < data.size(); i++)
                data[i] = 0.2f * std::sin((float)i * 0.7f + (phase += 0.001f));
            ggml_backend_tensor_set(w, data.data(), 0, ggml_nbytes(w));
        }
    }
    ~Decoder() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }

    std::vector<float> run(int n_tokens, int n_past, bool views) {
        ggml_context* g = ggml_init({ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true});
        ggml_cgraph* gf = ggml_new_graph(g);
        ggml_tensor* in = ggml_new_tensor_2d(g, GGML_TYPE_F32, kDim, n_tokens);
        ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, n_tokens);
        ggml_tensor* mask = n_tokens > 1 ? ggml_new_tensor_2d(g, GGML_TYPE_F16, n_past + n_tokens, n_tokens) : nullptr;
        for (ggml_tensor* t : {in, pos, mask})
            if (t)
                ggml_set_input(t);

        core_attn::KvSelfAttnParams p{};
        p.n_heads = kHeads;
        p.n_kv_heads = kKvHeads;
        p.head_dim = kHeadDim;
        p.n_kv_grp = kHeads / kKvHeads;
        p.rope_theta = 10000.0f;
        p.attn_scale = 1.0f / std::sqrt((float)kHeadDim);
        p.gqa_mode = core_attn::GQA_MANUAL_CONT;
        core_attn::use_view_kv(p, views);
        ggml_tensor* x = in;
        for (int il = 0; il < kLayers; il++)
            x = ggml_add(
                g, x,
                core_attn::kv_self_attn(g, gf, x, q, k, v, o, nullptr, nullptr, pos, mask, kv_k, kv_v, il, n_past, p));
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        REQUIRE(ggml_gallocr_alloc_graph(alloc, gf));
        std::vector<float> embeds((size_t)kDim * n_tokens);
        std::vector<int32_t> positions(n_tokens);
        for (int t = 0; t < n_tokens; t++) {
            positions[t] = n_past + t;
            for (int i = 0; i < kDim; i++)
                embeds[(size_t)t * kDim + i] = std::sin((float)((n_past + t) * 31 + i) * 0.37f);
        }
        ggml_backend_tensor_set(in, embeds.data(), 0, ggml_nbytes(in));
        ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
        if (mask) {
            const int width = n_past + n_tokens;
            std::vector<ggml_fp16_t> m((size_t)width * n_tokens, ggml_fp32_to_fp16(0.0f));
            for (int t = 0; t < n_tokens; t++)
                for (int c = n_past + t + 1; c < width; c++)
                    m[(size_t)t * width + c] = ggml_fp32_to_fp16(-INFINITY);
            ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
        }
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> out((size_t)kDim * n_tokens);
        ggml_backend_tensor_get(x, out.data(), 0, ggml_nbytes(x));
        ggml_gallocr_free(alloc);
        ggml_free(g);
        return out;
    }
};

} // namespace

TEST_CASE("view-KV is on by default on every CPU, and the variables override it", "[unit][view_kv]") {
    EnvGuard all("CRISPASR_VIEW_KV"), own("CRISPASR_TEST_VIEW_KV");
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    CHECK(core_attn::view_kv_enabled(cpu));
    CHECK(core_attn::view_kv_enabled(cpu, nullptr, false)); // off on GPUs only
    CHECK_FALSE(core_attn::view_kv_enabled(nullptr));
    set_env("CRISPASR_VIEW_KV", "0");
    CHECK_FALSE(core_attn::view_kv_enabled(cpu));
    CHECK_FALSE(core_attn::view_kv_enabled(cpu, "CRISPASR_TEST_VIEW_KV"));
    set_env("CRISPASR_TEST_VIEW_KV", "1"); // a backend's own variable wins
    CHECK(core_attn::view_kv_enabled(cpu, "CRISPASR_TEST_VIEW_KV"));
    ggml_backend_free(cpu);
}

TEST_CASE("kv_history copies the cache only when it has to", "[unit][view_kv]") {
    ggml_context* g = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        ggml_tensor* cache = ggml_new_tensor_3d(g, type, 32, 8, 2);
        ggml_tensor* view = ggml_view_3d(g, cache, 32, 5, 2, cache->nb[1], cache->nb[2], 0);
        CHECK((core_attn::kv_history(g, view, true) == view) == (type != GGML_TYPE_Q8_0));
        CHECK(core_attn::kv_history(g, view, false)->op == GGML_OP_CONT);
    }
    ggml_free(g);
}

TEST_CASE("view-KV matches the repeated and copied K/V history bit for bit", "[unit][view_kv]") {
    Decoder copied, views;
    // 600 tokens of prefill, then single steps: from 512 cached tokens ggml
    // splits a one-query attention over the cache instead of the heads.
    int n_past = 0;
    for (int n_tokens : {7, 1, 1, 591, 1, 1, 5}) {
        const std::vector<float> a = copied.run(n_tokens, n_past, false);
        const std::vector<float> b = views.run(n_tokens, n_past, true);
        size_t differing = 0;
        bool finite = true;
        for (size_t i = 0; i < a.size(); i++) {
            differing += a[i] != b[i];
            finite = finite && std::isfinite(a[i]);
        }
        INFO("n_past " << n_past << ", tokens " << n_tokens);
        CHECK(finite);
        CHECK(differing == 0);
        n_past += n_tokens;
    }
}
