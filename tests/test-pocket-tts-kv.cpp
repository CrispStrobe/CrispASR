// The Pocket-TTS backbone step over a cache that stays on the backend must give the bits of the step that uploads
// the host cache every time. Tiny random weights; no model download.
#include "../src/pocket_tts.cpp"
#include "core/ggml_cpu_backend.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

namespace {

struct TinyPocket {
    pocket_tts_context ctx;

    explicit TinyPocket(int max_seq) {
        auto& hp = ctx.model.flow_lm_hp;
        hp.d_model = 32;
        hp.num_heads = 2;
        hp.num_layers = 3;
        hp.hidden_scale = 2;
        ctx.backend = ctx.backend_cpu = core_cpu_backend::init();
        REQUIRE(ctx.backend != nullptr);
        core_cpu_backend::set_n_threads(ctx.backend, 1);
        ctx.sched = ggml_backend_sched_new(&ctx.backend, nullptr, 1, 4096, false, false);
        REQUIRE(ctx.sched != nullptr);

        ctx.ctx_perm = ggml_init({256 * ggml_tensor_overhead(), nullptr, true});
        std::mt19937 rng(5);
        std::vector<std::pair<ggml_tensor*, std::vector<float>>> values;
        auto weight = [&](int a, int b, float scale) {
            ggml_tensor* t = ggml_new_tensor_2d(ctx.ctx_perm, GGML_TYPE_F32, a, b);
            std::vector<float> data((size_t)a * b);
            for (float& x : data)
                x = ((int)(rng() % 2001) - 1000) * 0.001f * scale;
            values.emplace_back(t, std::move(data));
            return t;
        };
        ctx.model.backbone_layers.resize(3);
        for (auto& L : ctx.model.backbone_layers) {
            L.attn_norm_w = weight(32, 1, 1.0f);
            L.attn_norm_b = weight(32, 1, 0.1f);
            L.attn_in_proj = weight(32, 96, 0.3f);
            L.attn_out_proj = weight(32, 32, 0.3f);
            L.ffn_norm_w = weight(32, 1, 1.0f);
            L.ffn_norm_b = weight(32, 1, 0.1f);
            L.ffn_linear1 = weight(32, 64, 0.3f);
            L.ffn_linear2 = weight(64, 32, 0.3f);
        }
        ctx.buf_perm = ggml_backend_alloc_ctx_tensors(ctx.ctx_perm, ctx.backend);
        REQUIRE(ctx.buf_perm != nullptr);
        for (const auto& v : values)
            ggml_backend_tensor_set(v.first, v.second.data(), 0, v.second.size() * sizeof(float));
        kv_cache_init(ctx.backbone_kv, 3, max_seq, 2, 16);
    }

    ~TinyPocket() {
        kv_live_free(ctx.backbone_kv);
        ggml_backend_sched_free(ctx.sched);
        ggml_backend_buffer_free(ctx.buf_perm);
        ggml_free(ctx.ctx_perm);
        ggml_backend_free(ctx.backend);
    }
    TinyPocket(const TinyPocket&) = delete;
    TinyPocket& operator=(const TinyPocket&) = delete;

    // One utterance: `n_voice` positions come from the host, as a prepared voice does, then `steps` are decoded.
    std::vector<float> run(bool view_kv, int max_seq, int n_voice, int steps, unsigned seed) {
        auto& kv = ctx.backbone_kv;
        kv_cache_init(kv, 3, max_seq, 2, 16);
        kv_cache_reset(kv);
        std::mt19937 rng(seed);
        auto noise = [&] { return ((int)(rng() % 2001) - 1000) * 0.001f; };
        for (int l = 0; l < 3; l++)
            for (int p = 0; p < n_voice; p++)
                for (int i = 0; i < 32; i++) {
                    kv_k_ptr(kv, l, p)[i] = noise();
                    kv_v_ptr(kv, l, p)[i] = noise();
                }
        kv.offset = n_voice;
        std::vector<float> all, in(32), out(32);
        for (int s = 0; s < steps; s++) {
            for (float& x : in)
                x = noise();
            REQUIRE(backbone_forward_ggml(&ctx, in.data(), 1, out.data(), view_kv));
            kv.offset++;
            all.insert(all.end(), out.begin(), out.end());
        }
        REQUIRE(kv.n_live == (view_kv ? n_voice + steps : 0));
        return all;
    }
};

} // namespace

TEST_CASE("Pocket-TTS in-place cache gives the bits of the host cache", "[unit][pocket_tts]") {
    TinyPocket t(8);
    // The second utterance is longer (the cache grows), the third shorter (it is reused with stale positions).
    const int runs[][2] = {{0, 6}, {5, 20}, {2, 4}};
    for (const auto& r : runs) {
        CAPTURE(r[0], r[1]);
        const int max_seq = r[0] + r[1] + 2;
        const std::vector<float> host = t.run(false, max_seq, r[0], r[1], 100 + r[1]);
        const std::vector<float> live = t.run(true, max_seq, r[0], r[1], 100 + r[1]);
        REQUIRE(host.size() == (size_t)r[1] * 32);
        for (float x : host)
            REQUIRE(std::isfinite(x));
        REQUIRE(std::memcmp(host.data(), live.data(), host.size() * sizeof(float)) == 0);
    }
}

TEST_CASE("Pocket-TTS refuses to speak without a voice", "[unit][pocket_tts]") {
    TinyPocket p(8);
    p.ctx.model.token_to_id = {{"<unk>", 0}, {"\u2581yes", 1}}; // the text has to get past the tokenizer
    p.ctx.model.spm_scores = {0.0f, -1.0f};
    int n = 7;
    REQUIRE(pocket_tts_synthesize(&p.ctx, "yes", &n) == nullptr);
    REQUIRE(n == 0);
}

TEST_CASE("Pocket-TTS reads a batch of positions like one at a time", "[unit][pocket_tts]") {
    const int n_first = 3, n_batch = 9, n_after = 2, n = n_first + n_batch + n_after;
    std::mt19937 rng(21);
    std::vector<float> in((size_t)n * 32);
    for (float& x : in)
        x = ((int)(rng() % 2001) - 1000) * 0.001f;

    TinyPocket t(n + 2);
    auto decode = [&](int batch, std::vector<float> x) {
        kv_cache_reset(t.ctx.backbone_kv);
        std::vector<float> all;
        for (int p = 0; p < n;) {
            const int now = p == n_first ? batch : 1;
            std::vector<float> out(32);
            REQUIRE(backbone_forward_ggml(&t.ctx, x.data() + (size_t)p * 32, now, out.data(), true));
            t.ctx.backbone_kv.offset += now;
            p += now;
            if (p >= n_first + n_batch)
                all.insert(all.end(), out.begin(), out.end());
        }
        REQUIRE(t.ctx.backbone_kv.n_live == n);
        return all;
    };
    const std::vector<float> single = decode(1, in), batched = decode(n_batch, in);
    REQUIRE(single.size() == (size_t)(n_after + 1) * 32);
    REQUIRE(batched.size() == single.size());
    // The kernels for one row and for several may add up in another order. The outputs are a few units large.
    float largest = 1.0f;
    for (float v : single)
        largest = std::max(largest, std::fabs(v));
    for (size_t i = 0; i < single.size(); i++) {
        CAPTURE(i, largest);
        REQUIRE(std::fabs(single[i] - batched[i]) < 1e-4f * largest);
    }
    // Every position of the batch counts.
    std::vector<float> other = in;
    other[(size_t)(n_first + 1) * 32] += 1.0f;
    const std::vector<float> changed = decode(n_batch, other);
    float moved = 0.0f;
    for (size_t i = 0; i < 32; i++)
        moved = std::max(moved, std::fabs(changed[i] - batched[i]));
    REQUIRE(moved > 1e-3f);

    // Without the in-place cache there is no batch, and nothing is written.
    kv_cache_reset(t.ctx.backbone_kv);
    std::vector<float> out(32, 7.0f);
    REQUIRE_FALSE(backbone_forward_ggml(&t.ctx, in.data(), 4, out.data(), false));
    REQUIRE(out == std::vector<float>(32, 7.0f));
}

TEST_CASE("Pocket-TTS flow graph matches the scalar flow network", "[unit][pocket_tts]") {
    const ggml_type type = GENERATE(GGML_TYPE_F32, GGML_TYPE_F16);
    const bool uncentered = GENERATE(false, true);
    CAPTURE((int)type, uncentered);
    const int FD = 24, LD = 8, D = 40, FES = 16;

    pocket_tts_context ctx;
    ctx.backend = ctx.backend_cpu = core_cpu_backend::init();
    REQUIRE(ctx.backend_cpu != nullptr);
    core_cpu_backend::set_n_threads(ctx.backend_cpu, 2);
    auto& m = ctx.model;
    m.flow_lm_hp.d_model = D;
    m.flow_lm_hp.latent_dim = LD;
    m.flow_lm_hp.time_rms_norm_uncentered = uncentered;
    m.flow_head_hp.flow_dim = FD;
    m.flow_head_hp.freq_embed_size = FES;
    m.flow_head_hp.flow_depth = 2;

    ggml_context* w = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    std::mt19937 rng(17);
    std::vector<std::pair<ggml_tensor*, std::vector<float>>> values;
    auto weight = [&](ggml_type ty, int a, int b, float scale) {
        ggml_tensor* t = b ? ggml_new_tensor_2d(w, ty, a, b) : ggml_new_tensor_1d(w, ty, a);
        std::vector<float> data((size_t)ggml_nelements(t));
        for (float& x : data)
            x = ((int)(rng() % 2001) - 1000) * 0.001f * scale;
        values.emplace_back(t, std::move(data));
        return t;
    };
    auto linear = [&](ggml_tensor*& W, ggml_tensor*& b, int in, int out) {
        W = weight(type, in, out, 0.4f);
        b = weight(GGML_TYPE_F32, out, 0, 0.2f);
    };
    auto& fn = m.flow_net;
    linear(fn.input_proj, fn.input_proj_b, LD, FD);
    linear(fn.cond_embed, fn.cond_embed_b, D, FD);
    fn.time_embeds.resize(2);
    for (auto& te : fn.time_embeds) {
        linear(te.linear1_w, te.linear1_b, FES, FD);
        linear(te.linear2_w, te.linear2_b, FD, FD);
        te.rms_alpha = weight(GGML_TYPE_F32, FD, 0, 1.0f);
        te.freqs = weight(GGML_TYPE_F32, FES / 2, 0, 3.0f);
    }
    fn.res_blocks.resize(2);
    for (auto& rb : fn.res_blocks) {
        rb.ln_w = weight(GGML_TYPE_F32, FD, 0, 1.0f);
        rb.ln_b = weight(GGML_TYPE_F32, FD, 0, 0.2f);
        linear(rb.mlp_linear1, rb.mlp_linear1_b, FD, FD);
        linear(rb.mlp_linear2, rb.mlp_linear2_b, FD, FD);
        linear(rb.ada_linear, rb.ada_bias, FD, 3 * FD);
    }
    linear(fn.final_ada, fn.final_ada_b, FD, 2 * FD);
    linear(fn.final_linear, fn.final_linear_b, FD, LD);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(w, ctx.backend_cpu);
    REQUIRE(buf != nullptr);
    for (const auto& v : values) {
        std::vector<char> bytes(ggml_nbytes(v.first));
        if (v.first->type == GGML_TYPE_F16)
            ggml_fp32_to_fp16_row(v.second.data(), (ggml_fp16_t*)bytes.data(), (int64_t)v.second.size());
        else
            std::memcpy(bytes.data(), v.second.data(), bytes.size());
        ggml_backend_tensor_set(v.first, bytes.data(), 0, bytes.size());
    }

    // The graph is reused across frames and timesteps, in any order.
    const float steps[][2] = {{0.0f, 1.0f}, {0.0f, 0.5f}, {0.5f, 1.0f}, {0.0f, 1.0f}};
    for (const auto& st : steps) {
        std::vector<float> cond(D), x(LD), want(LD), got(LD);
        for (float& v : cond)
            v = ((int)(rng() % 2001) - 1000) * 0.001f;
        for (float& v : x)
            v = ((int)(rng() % 2001) - 1000) * 0.002f;
        flow_net_eval(&ctx, cond.data(), st[0], st[1], x.data(), want.data());
        REQUIRE(flow_graph_eval(&ctx, cond.data(), st[0], st[1], x.data(), got.data()));
        for (int i = 0; i < LD; i++) {
            CAPTURE(st[0], st[1], i);
            REQUIRE(std::fabs(want[i] - got[i]) < 2e-5f);
        }
    }
    REQUIRE(ctx.flow_graph.timesteps.size() == 3);

    flow_graph_free(ctx.flow_graph);
    g_f16_cache.clear();
    ggml_backend_buffer_free(buf);
    ggml_free(w);
    ggml_backend_free(ctx.backend_cpu);
}
