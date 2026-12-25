// The Pocket-TTS backbone step over a cache that stays on the backend must give the bits of the step that uploads
// the host cache every time. Tiny random weights; no model download.
#include "../src/pocket_tts.cpp"

#include <catch2/catch_test_macros.hpp>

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
            backbone_forward_step_ggml(&ctx, in.data(), out.data(), view_kv);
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
