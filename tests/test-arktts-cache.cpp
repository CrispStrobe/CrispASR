// Exercise the production prefill and incremental graph builders with tiny
// deterministic weights. Full-prefix recomputation is the independent oracle
// for the state carried between decoding calls; no model download is required.
#include "core/ggml_cpu_backend.h"
#include "../src/arktts.cpp"

#include <catch2/catch_test_macros.hpp>

namespace {

struct TinyArkTTS {
    arktts_context ctx;
    ggml_context* weights = nullptr;
    ggml_backend_buffer_t weight_buffer = nullptr;

    explicit TinyArkTTS(int kv_heads) {
        ctx.params = arktts_context_default_params();
        ctx.params.n_threads = 1;
        ctx.params.use_gpu = false;
        ctx.backend = core_cpu_backend::init();
        REQUIRE(ctx.backend != nullptr);
        ctx.hp.dim = 16;
        ctx.hp.n_head = 2;
        ctx.hp.n_local_heads = kv_heads;
        ctx.hp.head_dim = 8;
        ctx.hp.n_layer = 3;
        ctx.hp.vocab_size = 32;
        ctx.max_seq_len = 16;
        ctx.hp.fast_dim = 16;
        ctx.hp.fast_n_head = 2;
        ctx.hp.fast_n_local_heads = kv_heads;
        ctx.hp.fast_head_dim = 8;
        ctx.hp.n_fast_layer = 2;
        ctx.hp.codebook_size = 24;
        weights = ggml_init({2 * 1024 * 1024, nullptr, true});
        REQUIRE(weights != nullptr);

        std::mt19937 rng(12345);
        std::vector<std::pair<ggml_tensor*, std::vector<float>>> values;
        auto weight = [&](const std::string& name, int a, int b, bool unit = false) {
            ggml_tensor* t = ggml_new_tensor_2d(weights, GGML_TYPE_F32, a, b);
            ggml_set_name(t, name.c_str());
            ctx.tensors[name] = t;
            std::vector<float> data((size_t)a * b);
            for (float& x : data)
                x = unit ? 1.0f : ((int)(rng() % 2001) - 1000) * 0.0002f;
            values.emplace_back(t, std::move(data));
        };
        const int kv_dim = kv_heads * 8;
        const int qkv_dim = 16 + 2 * kv_dim;
        for (int l = 0; l < 5; ++l) {
            const bool fast = l >= 3;
            const std::string p = (fast ? "fast_layers." : "layers.") + std::to_string(fast ? l - 3 : l) + ".";
            weight(p + "attention_norm.weight", 16, 1, true);
            weight(p + "attention.wqkv.weight", 16, qkv_dim);
            if (!fast)
                weight(p + "attention.wqkv.bias", qkv_dim, 1);
            weight(p + "attention.wo.weight", 16, 16);
            weight(p + "ffn_norm.weight", 16, 1, true);
            weight(p + "feed_forward.w1.weight", 16, 32);
            weight(p + "feed_forward.w2.weight", 32, 16);
            weight(p + "feed_forward.w3.weight", 16, 32);
        }
        weight("norm.weight", 16, 1, true);
        weight("embeddings.weight", 16, 32);
        weight("fast_norm.weight", 16, 1, true);
        weight("fast_embeddings.weight", 16, 24);
        weight("fast_output.weight", 16, 24);
        weight_buffer = ggml_backend_alloc_ctx_tensors(weights, ctx.backend);
        REQUIRE(weight_buffer != nullptr);
        for (const auto& value : values)
            ggml_backend_tensor_set(value.first, value.second.data(), 0, value.second.size() * sizeof(float));
        ctx.slow_kv_k.assign(3, std::vector<float>((size_t)ctx.max_seq_len * kv_dim, 0.0f));
        ctx.slow_kv_v = ctx.slow_kv_k;
    }

    ~TinyArkTTS() {
        ctx.slow_views.reset();
        ctx.fast_views.reset();
        ggml_backend_buffer_free(weight_buffer);
        ggml_free(weights);
        ggml_backend_free(ctx.backend);
    }

    TinyArkTTS(const TinyArkTTS&) = delete;
    TinyArkTTS& operator=(const TinyArkTTS&) = delete;
};

void require_close(const float* actual, const float* expected, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        CAPTURE(i, actual[i], expected[i]);
        REQUIRE(std::isfinite(actual[i]));
        REQUIRE(std::isfinite(expected[i]));
        // Batched matmul and single-token matmul can use different reduction
        // kernels. This tolerance is far below the corrupted-cache discrepancy.
        REQUIRE(std::abs(actual[i] - expected[i]) <= 2e-5f + 2e-5f * std::abs(expected[i]));
    }
}

using OwnedFloats = std::unique_ptr<float, decltype(&std::free)>;

} // namespace

TEST_CASE("ArkTTS cached decoding matches full-prefix recomputation", "[unit][arktts][cache]") {
    for (const int kv_heads : {1, 2}) {
        for (const int prompt_tokens : {1, 3}) {
            DYNAMIC_SECTION("KV heads=" << kv_heads << ", prompt tokens=" << prompt_tokens) {
                TinyArkTTS cached(kv_heads);
                TinyArkTTS full(kv_heads);
                std::mt19937 rng(7123);
                std::vector<float> embeddings((size_t)(prompt_tokens + 4) * 16);
                for (float& x : embeddings)
                    x = ((int)(rng() % 2001) - 1000) * 0.0002f;
                int vocab = 0;
                OwnedFloats prefill(arktts_run_slow_transformer(&cached.ctx, embeddings.data(), prompt_tokens, &vocab),
                                    std::free);
                REQUIRE(prefill != nullptr);
                REQUIRE(vocab == 32);
                for (int step = 0; step < 4; ++step) {
                    const int pos = prompt_tokens + step;
                    CAPTURE(step, pos);
                    OwnedFloats next(
                        arktts_step_slow_transformer(&cached.ctx, embeddings.data() + (size_t)pos * 16, pos, &vocab),
                        std::free);
                    OwnedFloats reference(arktts_run_slow_transformer(&full.ctx, embeddings.data(), pos + 1, &vocab),
                                          std::free);
                    REQUIRE(next != nullptr);
                    REQUIRE(reference != nullptr);
                    REQUIRE(vocab == 32);
                    require_close(next.get(), reference.get(), 32);
                    require_close(cached.ctx.last_slow_normed.data(), full.ctx.last_slow_normed.data(), 16);
                    for (int l = 0; l < 3; ++l) {
                        CAPTURE(l);
                        const size_t count = (size_t)(pos + 1) * kv_heads * 8;
                        require_close(cached.ctx.slow_kv_k[l].data(), full.ctx.slow_kv_k[l].data(), count);
                        require_close(cached.ctx.slow_kv_v[l].data(), full.ctx.slow_kv_v[l].data(), count);
                    }
                }
            }
        }
    }
}

TEST_CASE("ArkTTS in-place cache gives the bits of the host cache", "[unit][arktts][cache]") {
    for (const int kv_heads : {1, 2}) {
        CAPTURE(kv_heads);
        TinyArkTTS host(kv_heads), views(kv_heads);
        const int prompt_tokens = 3, steps = 9;
        std::mt19937 rng(911);
        std::vector<float> embeddings((size_t)(prompt_tokens + steps) * 16);
        for (float& x : embeddings)
            x = ((int)(rng() % 2001) - 1000) * 0.0002f;
        int vocab = 0;
        for (TinyArkTTS* t : {&host, &views})
            REQUIRE(OwnedFloats(arktts_run_slow_transformer(&t->ctx, embeddings.data(), prompt_tokens, &vocab),
                                std::free) != nullptr);
        for (int pos = prompt_tokens; pos < prompt_tokens + steps; ++pos) {
            CAPTURE(pos);
            const float* e = embeddings.data() + (size_t)pos * 16;
            OwnedFloats a(arktts_step_slow_transformer(&host.ctx, e, pos, &vocab), std::free);
            OwnedFloats b(arktts_step_slow_views(&views.ctx, e, pos, prompt_tokens + steps), std::free);
            REQUIRE(a != nullptr);
            REQUIRE(b != nullptr);
            REQUIRE(std::memcmp(a.get(), b.get(), 32 * sizeof(float)) == 0);
            REQUIRE(host.ctx.last_slow_normed == views.ctx.last_slow_normed);
        }
    }
}

TEST_CASE("ArkTTS scores only the tokens its sampler reads", "[unit][arktts][cache]") {
    TinyArkTTS t(1);
    t.ctx.hp.vocab_size = 155776;
    arktts_stack s = arktts_slow_stack(&t.ctx);
    REQUIRE(s.row_lo == ARKTTS_EOS_ID);
    REQUIRE(s.row_hi == (int64_t)t.ctx.hp.semantic_end_id + 1);
    t.ctx.hp.vocab_size = 32; // no semantic range inside the vocabulary: score all of it
    s = arktts_slow_stack(&t.ctx);
    REQUIRE(s.row_lo == 0);
    REQUIRE(s.row_hi == 32);
}

TEST_CASE("ArkTTS cached codebook decoder picks the codes of full recomputation", "[unit][arktts][cache]") {
    for (const int kv_heads : {1, 2}) {
        TinyArkTTS t(kv_heads);
        std::mt19937 rng(77);
        for (int frame = 0; frame < 8; ++frame) {
            CAPTURE(kv_heads, frame);
            t.ctx.last_slow_normed.resize(16);
            for (float& x : t.ctx.last_slow_normed)
                x = ((int)(rng() % 2001) - 1000) * 0.001f;
            std::vector<int32_t> cached(10, -1), recomputed(10, -1);
            cached[0] = recomputed[0] = (int32_t)(rng() % 24);
            REQUIRE(arktts_run_fast_views(&t.ctx, t.ctx.last_slow_normed.data(), cached.data()) == 0);
            REQUIRE(arktts_run_fast_recompute(&t.ctx, t.ctx.last_slow_normed.data(), recomputed.data()) == 0);
            REQUIRE(cached == recomputed);
        }
    }
}

// The vocoder's convolutions on tiles against ggml's, with K = 1 and 7, dilated, transposed and by channel.
TEST_CASE("ArkTTS vocoder convolutions match ggml's", "[unit][arktts][vocoder]") {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu);
    ggml_context* w_ctx = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor* conv = ggml_new_tensor_3d(w_ctx, GGML_TYPE_F16, 7, 32, 48);
    ggml_tensor* conv1 = ggml_new_tensor_3d(w_ctx, GGML_TYPE_F16, 1, 48, 48);
    ggml_tensor* up = ggml_new_tensor_3d(w_ctx, GGML_TYPE_F16, 8, 24, 48);
    ggml_tensor* dw = ggml_new_tensor_3d(w_ctx, GGML_TYPE_F16, 7, 1, 24);
    ggml_tensor* b48 = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, 48);
    ggml_tensor* b24 = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, 24);
    ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(w_ctx, cpu);
    REQUIRE(w_buf);
    std::mt19937 rng(5);
    auto fill = [&](ggml_tensor* t) {
        std::vector<float> v((size_t)ggml_nelements(t));
        for (float& x : v)
            x = ((int)(rng() % 2001) - 1000) * 0.0003f;
        if (t->type == GGML_TYPE_F16)
            ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t*)t->data, (int64_t)v.size());
        else
            std::memcpy(t->data, v.data(), v.size() * sizeof(float));
    };
    for (ggml_tensor* t : {conv, conv1, up, dw, b48, b24})
        fill(t);

    std::vector<float> want;
    for (const bool tiles : {false, true}) {
        arktts_context ctx;
        ctx.convs.on_cpu = tiles;
        ctx.tensors["up.weight"] = up;
        ctx.tensors["up.bias"] = b24;
        ggml_context* g = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        ggml_tensor* x = ggml_new_tensor_2d(g, GGML_TYPE_F32, 32, 40);
        ggml_set_input(x);
        ggml_tensor* y = causal_conv1d(g, ctx.convs, x, conv, b48, 7, 3);
        y = causal_conv1d(g, ctx.convs, y, conv1, b48, 1, 1);
        y = causal_convt1d(g, &ctx, y, "up.", 4);
        // without a bias tensor it takes ggml's path
        y = tiles ? causal_conv1d_dw(g, y, dw, b24, 7, 1) : ggml_add(g, causal_conv1d_dw(g, y, dw, nullptr, 7, 1), b24);
        REQUIRE(y->ne[0] == 24);
        REQUIRE(y->ne[1] == 160);
        ggml_cgraph* gf = ggml_new_graph(g);
        ggml_build_forward_expand(gf, y);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        REQUIRE(ggml_gallocr_alloc_graph(alloc, gf));
        rng.seed(6);
        fill(x);
        core_cpu_backend::set_n_threads(cpu, 3);
        REQUIRE(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        const std::vector<float> got((const float*)y->data, (const float*)y->data + ggml_nelements(y));
        if (tiles) {
            float worst = 0, size = 0;
            for (size_t i = 0; i < got.size(); i++) {
                worst = std::max(worst, std::fabs(got[i] - want[i]));
                size = std::max(size, std::fabs(want[i]));
            }
            CHECK(size > 0.01f);
            CHECK(worst < 1e-5f * size + 1e-6f);
        }
        want = got;
        ggml_gallocr_free(alloc);
        ggml_free(g);
    }
    ggml_backend_buffer_free(w_buf);
    ggml_free(w_ctx);
    ggml_backend_free(cpu);
}
