// acestep_dit.cpp — ACE-Step 1.5 Turbo 24-layer Diffusion Transformer (DiT)
// (ggml backend graph + GGUF loader + deterministic Turbo Euler sampler).
//
// Matches `ACE-Step/Ace-Step1.5` (`19671f406d603126926c1b7e2adc169acbcade22`, MIT):
//   - hidden_size = 2048, intermediate_size = 6144, num_hidden_layers = 24
//   - GQA: 16 query heads / 8 KV heads, head_dim = 128, QK-RMSNorm, RoPE theta=1e6
//   - Alternating sliding_attention (window=128, even layers) & full_attention (odd layers)
//   - AdaLN-Zero (`scale_shift_table [1, 6, 2048]`) + SwiGLU MLP + cross-attention
//   - Patchify `decoder.proj_in.1` (k=2, s=2) and unpatchify `decoder.proj_out.1` (k=2, s=2)

#include "acestep_dit.h"

#include "core/crispasr_license_policy.h"
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"
#include "core/gpu_backend_pref.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

struct linear_layer {
    ggml_tensor* w = nullptr;
    ggml_tensor* b = nullptr;
};

struct time_embed_layer {
    linear_layer linear_1;
    linear_layer linear_2;
    linear_layer time_proj;
};

struct attn_layer {
    ggml_tensor* q_proj = nullptr;
    ggml_tensor* k_proj = nullptr;
    ggml_tensor* v_proj = nullptr;
    ggml_tensor* o_proj = nullptr;
    ggml_tensor* q_norm = nullptr;
    ggml_tensor* k_norm = nullptr;
};

struct dit_block_layer {
    ggml_tensor* scale_shift_table = nullptr; // [2048, 6, 1]
    ggml_tensor* self_attn_norm = nullptr;
    attn_layer self_attn;
    ggml_tensor* cross_attn_norm = nullptr;
    attn_layer cross_attn;
    ggml_tensor* mlp_norm = nullptr;
    ggml_tensor* gate_proj = nullptr;
    ggml_tensor* up_proj = nullptr;
    ggml_tensor* down_proj = nullptr;
};

struct enc_block_layer {
    ggml_tensor* input_layernorm = nullptr;
    attn_layer self_attn;
    ggml_tensor* post_attention_layernorm = nullptr;
    ggml_tensor* gate_proj = nullptr;
    ggml_tensor* up_proj = nullptr;
    ggml_tensor* down_proj = nullptr;
};

struct acestep_dit_hparams {
    bool is_turbo = true;
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_hidden_layers = 24;
    int num_attention_heads = 16;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int in_channels = 192;
    int audio_acoustic_hidden_dim = 64;
    int text_hidden_dim = 1024;
    int patch_size = 2;
    int sliding_window = 128;
    float rope_theta = 1000000.0f;
    float rms_norm_eps = 1e-6f;
};

} // namespace

struct acestep_dit_ctx {
    acestep_dit_params params;
    acestep_dit_hparams hp;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_context* ctx_w = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    std::map<std::string, ggml_tensor*> tensors;

    ggml_backend_sched_t sched = nullptr;
    size_t sched_capacity = 0;
    std::vector<uint8_t> compute_meta;

    linear_layer proj_in;
    linear_layer proj_out;
    linear_layer cond_embedder;
    time_embed_layer time_embed;
    time_embed_layer time_embed_r;
    ggml_tensor* norm_out = nullptr;
    ggml_tensor* out_scale_shift_table = nullptr; // [2048, 2, 1]
    std::vector<dit_block_layer> layers;

    // Optional AceStepConditionEncoder weights (`encoder.*`, present in full DiT GGUF)
    linear_layer text_projector;
    linear_layer lyric_embed;
    ggml_tensor* lyric_norm = nullptr;
    std::vector<enc_block_layer> lyric_layers;

    ~acestep_dit_ctx() {
        if (sched)
            ggml_backend_sched_free(sched);
        if (buf_w)
            ggml_backend_buffer_free(buf_w);
        if (ctx_w)
            ggml_free(ctx_w);
        if (backend && backend != backend_cpu)
            ggml_backend_free(backend);
        if (backend_cpu)
            ggml_backend_free(backend_cpu);
    }
};

namespace {

ggml_tensor* find_t(const acestep_dit_ctx* c, const std::string& name, bool required = true) {
    auto it = c->tensors.find(name);
    if (it != c->tensors.end())
        return it->second;
    if (required)
        fprintf(stderr, "acestep_dit: missing required tensor '%s'\n", name.c_str());
    return nullptr;
}

ggml_tensor* build_linear(ggml_context* ctx, ggml_tensor* x, const linear_layer& l) {
    ggml_tensor* y = ggml_mul_mat(ctx, l.w, x);
    if (l.b)
        y = ggml_add(ctx, y, l.b);
    return y;
}

ggml_tensor* build_rmsnorm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, float eps) {
    ggml_tensor* y = ggml_rms_norm(ctx, x, eps);
    return w ? ggml_mul(ctx, y, w) : y;
}

void fill_sinusoidal_256(float val, float* out_256) {
    constexpr int kHalf = 128;
    const float max_period = 10000.0f;
    for (int i = 0; i < kHalf; ++i) {
        const float freq = std::exp(-std::log(max_period) * (float)i / (float)kHalf);
        const float arg = val * 1000.0f * freq;
        out_256[i] = std::cos(arg);
        out_256[kHalf + i] = std::sin(arg);
    }
}

ggml_tensor* build_time_mlp(ggml_context* ctx, ggml_tensor* sin_256, const time_embed_layer& te,
                            ggml_tensor** out_proj6) {
    ggml_tensor* h = build_linear(ctx, sin_256, te.linear_1);
    h = ggml_silu(ctx, h);
    h = build_linear(ctx, h, te.linear_2);
    ggml_tensor* h_silu = ggml_silu(ctx, h);
    *out_proj6 = build_linear(ctx, h_silu, te.time_proj); // [6 * hidden]
    return h;                                             // [hidden]
}

ggml_tensor* slice_adaln_col(ggml_context* ctx, ggml_tensor* table_d6, int col, int hidden) {
    return ggml_view_1d(ctx, table_d6, hidden, (size_t)col * (size_t)hidden * sizeof(float));
}

ggml_tensor* apply_adaln_mod(ggml_context* ctx, ggml_tensor* x_norm, ggml_tensor* scale, ggml_tensor* shift) {
    // x_norm * (1 + scale) + shift
    ggml_tensor* one_plus_s = ggml_scale_bias(ctx, scale, 1.0f, 1.0f);
    return ggml_add(ctx, ggml_mul(ctx, x_norm, one_plus_s), shift);
}

ggml_tensor* build_gqa_attention(ggml_context* ctx, ggml_tensor* q_in, ggml_tensor* kv_in, const attn_layer& attn,
                                 const acestep_dit_hparams& hp, ggml_tensor* pos, ggml_tensor* mask, bool apply_rope) {
    const int64_t sq = q_in->ne[1];
    const int64_t skv = kv_in->ne[1];
    const int D = hp.head_dim;
    const int Hq = hp.num_attention_heads;
    const int Hkv = hp.num_key_value_heads;

    ggml_tensor* q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, attn.q_proj, q_in), D, Hq, sq);
    ggml_tensor* k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, attn.k_proj, kv_in), D, Hkv, skv);
    ggml_tensor* v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, attn.v_proj, kv_in), D, Hkv, skv);

    if (attn.q_norm)
        q = build_rmsnorm(ctx, q, attn.q_norm, hp.rms_norm_eps);
    if (attn.k_norm)
        k = build_rmsnorm(ctx, k, attn.k_norm, hp.rms_norm_eps);

    if (apply_rope && pos) {
        q = ggml_rope_ext(ctx, q, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    }

    // Permute to [D, S, H] for ggml_flash_attn_ext.
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    const float scale = 1.0f / std::sqrt((float)D);
    ggml_tensor* attn_out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    // ggml_flash_attn_ext returns [D, Hq, sq] -> reshape to [Hq * D, sq].
    attn_out = ggml_reshape_2d(ctx, ggml_cont(ctx, attn_out), (int64_t)Hq * D, sq);
    return ggml_mul_mat(ctx, attn.o_proj, attn_out);
}

bool read_dit_metadata_and_check_license(acestep_dit_ctx* c, gguf_context* g, const char* path) {
    auto get_str = [&](const char* key) -> std::string {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_STRING)
            return {};
        const char* s = gguf_get_val_str(g, id);
        return s ? std::string(s) : std::string();
    };
    auto get_u32 = [&](const char* key, int def_val) -> int {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0)
            return def_val;
        if (gguf_get_kv_type(g, id) == GGUF_TYPE_UINT32)
            return (int)gguf_get_val_u32(g, id);
        if (gguf_get_kv_type(g, id) == GGUF_TYPE_INT32)
            return (int)gguf_get_val_i32(g, id);
        return def_val;
    };
    auto get_f32 = [&](const char* key, float def_val) -> float {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_FLOAT32)
            return def_val;
        return gguf_get_val_f32(g, id);
    };

    const std::string arch = get_str("general.architecture");
    if (arch != "acestep-dit") {
        fprintf(stderr, "acestep_dit: unexpected architecture '%s' in '%s' (expected 'acestep-dit')\n", arch.c_str(),
                path);
        return false;
    }

    // Enforce Step 1 commercial-safe GenerativeAudio licence gate BEFORE loading weights.
    core_license::ModelLicenseMetadata meta;
    meta.model_id = get_str("general.name");
    if (meta.model_id.empty())
        meta.model_id = "acestep-dit";
    meta.domain = core_license::ModelDomain::GenerativeAudio;
    meta.origin = core_license::ModelOrigin::RegistryOptional;
    meta.spdx_or_raw_license = get_str("general.license");
    meta.source_url = get_str("general.source.repository");
    meta.attribution_notice = meta.model_id + " (" + meta.spdx_or_raw_license + ")";

    core_license::LicenseGatePolicy pol;
    pol.commercial_only = true;
    pol.require_explicit_acceptance_for_gen = true;
    pol.accepted_gen_audio_tag = c->params.accepted_gen_audio_license;

    const auto dec = core_license::evaluate_license_gate(meta, pol);
    if (!dec.allowed()) {
        fprintf(stderr, "acestep_dit: licence gate refused '%s': %s\n", path, dec.reason.c_str());
        return false;
    }

    c->hp.hidden_size = get_u32("acestep.dit.hidden_size", 2048);
    c->hp.intermediate_size = get_u32("acestep.dit.intermediate_size", 6144);
    c->hp.num_hidden_layers = get_u32("acestep.dit.num_hidden_layers", 24);
    c->hp.num_attention_heads = get_u32("acestep.dit.num_attention_heads", 16);
    c->hp.num_key_value_heads = get_u32("acestep.dit.num_key_value_heads", 8);
    c->hp.head_dim = get_u32("acestep.dit.head_dim", 128);
    c->hp.in_channels = get_u32("acestep.dit.in_channels", 192);
    c->hp.audio_acoustic_hidden_dim = get_u32("acestep.dit.audio_acoustic_hidden_dim", 64);
    c->hp.text_hidden_dim = get_u32("acestep.dit.text_hidden_dim", 1024);
    c->hp.patch_size = get_u32("acestep.dit.patch_size", 2);
    c->hp.sliding_window = get_u32("acestep.dit.sliding_window", 128);
    c->hp.rope_theta = get_f32("acestep.dit.rope_theta", 1000000.0f);
    c->hp.rms_norm_eps = get_f32("acestep.dit.rms_norm_eps", 1e-6f);
    return true;
}

bool bind_dit_tensors(acestep_dit_ctx* c) {
    c->proj_in.w = find_t(c, "decoder.proj_in.1.weight");
    c->proj_in.b = find_t(c, "decoder.proj_in.1.bias", false);
    c->proj_out.w = find_t(c, "decoder.proj_out.1.weight");
    c->proj_out.b = find_t(c, "decoder.proj_out.1.bias", false);
    c->cond_embedder.w = find_t(c, "decoder.condition_embedder.weight");
    c->cond_embedder.b = find_t(c, "decoder.condition_embedder.bias", false);
    c->norm_out = find_t(c, "decoder.norm_out.weight");
    c->out_scale_shift_table = find_t(c, "decoder.scale_shift_table");

    auto bind_te = [&](const std::string& p, time_embed_layer& te) -> bool {
        te.linear_1.w = find_t(c, p + ".linear_1.weight");
        te.linear_1.b = find_t(c, p + ".linear_1.bias", false);
        te.linear_2.w = find_t(c, p + ".linear_2.weight");
        te.linear_2.b = find_t(c, p + ".linear_2.bias", false);
        te.time_proj.w = find_t(c, p + ".time_proj.weight");
        te.time_proj.b = find_t(c, p + ".time_proj.bias", false);
        return te.linear_1.w && te.linear_2.w && te.time_proj.w;
    };
    if (!c->proj_in.w || !c->proj_out.w || !c->cond_embedder.w || !c->norm_out || !c->out_scale_shift_table)
        return false;
    if (!bind_te("decoder.time_embed", c->time_embed) || !bind_te("decoder.time_embed_r", c->time_embed_r))
        return false;

    c->layers.resize((size_t)c->hp.num_hidden_layers);
    for (int i = 0; i < c->hp.num_hidden_layers; ++i) {
        auto& l = c->layers[(size_t)i];
        const std::string p = "decoder.layers." + std::to_string(i) + ".";
        l.scale_shift_table = find_t(c, p + "scale_shift_table");
        l.self_attn_norm = find_t(c, p + "self_attn_norm.weight");
        l.self_attn.q_proj = find_t(c, p + "self_attn.q_proj.weight");
        l.self_attn.k_proj = find_t(c, p + "self_attn.k_proj.weight");
        l.self_attn.v_proj = find_t(c, p + "self_attn.v_proj.weight");
        l.self_attn.o_proj = find_t(c, p + "self_attn.o_proj.weight");
        l.self_attn.q_norm = find_t(c, p + "self_attn.q_norm.weight", false);
        l.self_attn.k_norm = find_t(c, p + "self_attn.k_norm.weight", false);

        l.cross_attn_norm = find_t(c, p + "cross_attn_norm.weight");
        l.cross_attn.q_proj = find_t(c, p + "cross_attn.q_proj.weight");
        l.cross_attn.k_proj = find_t(c, p + "cross_attn.k_proj.weight");
        l.cross_attn.v_proj = find_t(c, p + "cross_attn.v_proj.weight");
        l.cross_attn.o_proj = find_t(c, p + "cross_attn.o_proj.weight");
        l.cross_attn.q_norm = find_t(c, p + "cross_attn.q_norm.weight", false);
        l.cross_attn.k_norm = find_t(c, p + "cross_attn.k_norm.weight", false);

        l.mlp_norm = find_t(c, p + "mlp_norm.weight");
        l.gate_proj = find_t(c, p + "mlp.gate_proj.weight");
        l.up_proj = find_t(c, p + "mlp.up_proj.weight");
        l.down_proj = find_t(c, p + "mlp.down_proj.weight");

        if (!l.scale_shift_table || !l.self_attn_norm || !l.self_attn.q_proj || !l.self_attn.k_proj ||
            !l.self_attn.v_proj || !l.self_attn.o_proj || !l.cross_attn_norm || !l.cross_attn.q_proj ||
            !l.cross_attn.k_proj || !l.cross_attn.v_proj || !l.cross_attn.o_proj || !l.mlp_norm || !l.gate_proj ||
            !l.up_proj || !l.down_proj)
            return false;
    }

    // Optional condition-encoder weights (`encoder.*`) inside the same DiT GGUF.
    c->text_projector.w = find_t(c, "encoder.text_projector.weight", false);
    c->text_projector.b = find_t(c, "encoder.text_projector.bias", false);

    c->lyric_embed.w = find_t(c, "encoder.lyric_encoder.embed_tokens.weight", false);
    c->lyric_embed.b = find_t(c, "encoder.lyric_encoder.embed_tokens.bias", false);
    c->lyric_norm = find_t(c, "encoder.lyric_encoder.norm.weight", false);
    if (c->lyric_embed.w && c->lyric_norm) {
        for (int i = 0; i < 64; ++i) {
            const std::string p = "encoder.lyric_encoder.layers." + std::to_string(i) + ".";
            ggml_tensor* in_ln = find_t(c, p + "input_layernorm.weight", false);
            if (!in_ln)
                break;
            enc_block_layer l;
            l.input_layernorm = in_ln;
            l.self_attn.q_proj = find_t(c, p + "self_attn.q_proj.weight", false);
            l.self_attn.k_proj = find_t(c, p + "self_attn.k_proj.weight", false);
            l.self_attn.v_proj = find_t(c, p + "self_attn.v_proj.weight", false);
            l.self_attn.o_proj = find_t(c, p + "self_attn.o_proj.weight", false);
            l.self_attn.q_norm = find_t(c, p + "self_attn.q_norm.weight", false);
            l.self_attn.k_norm = find_t(c, p + "self_attn.k_norm.weight", false);
            l.post_attention_layernorm = find_t(c, p + "post_attention_layernorm.weight", false);
            l.gate_proj = find_t(c, p + "mlp.gate_proj.weight", false);
            l.up_proj = find_t(c, p + "mlp.up_proj.weight", false);
            l.down_proj = find_t(c, p + "mlp.down_proj.weight", false);
            if (!l.self_attn.q_proj || !l.self_attn.k_proj || !l.self_attn.v_proj || !l.self_attn.o_proj ||
                !l.post_attention_layernorm || !l.gate_proj || !l.up_proj || !l.down_proj) {
                c->lyric_layers.clear();
                break;
            }
            c->lyric_layers.push_back(l);
        }
    }
    return true;
}

uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

void fill_standard_normal(uint64_t seed, std::vector<float>& out) {
    uint64_t st = seed ? seed : 1ull;
    constexpr double kTwoPi = 6.28318530717958647692;
    for (size_t i = 0; i < out.size(); i += 2) {
        const double u1 = std::max(1e-12, (double)(splitmix64_next(st) >> 11) * (1.0 / 9007199254740992.0));
        const double u2 = (double)(splitmix64_next(st) >> 11) * (1.0 / 9007199254740992.0);
        const double r = std::sqrt(-2.0 * std::log(u1));
        out[i] = (float)(r * std::cos(kTwoPi * u2));
        if (i + 1 < out.size())
            out[i + 1] = (float)(r * std::sin(kTwoPi * u2));
    }
}

} // namespace

acestep_dit_params acestep_dit_default_params() {
    return {};
}

acestep_dit_ctx* acestep_dit_init_from_file(const char* gguf_path, const acestep_dit_params& params) {
    if (!gguf_path)
        return nullptr;
    auto* c = new acestep_dit_ctx();
    c->params = params;

    gguf_context* g = core_gguf::open_metadata(gguf_path);
    if (!g) {
        fprintf(stderr, "acestep_dit: cannot open '%s'\n", gguf_path);
        delete c;
        return nullptr;
    }
    const bool ok = read_dit_metadata_and_check_license(c, g, gguf_path);
    core_gguf::free_metadata(g);
    if (!ok) {
        delete c;
        return nullptr;
    }

    if (params.use_gpu)
        c->backend = crispasr_init_gpu_backend(params.n_threads);
    c->backend_cpu = core_cpu_backend::init();
    if (!c->backend)
        c->backend = c->backend_cpu;

    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(gguf_path, c->backend, "acestep_dit", wl)) {
        fprintf(stderr, "acestep_dit: weight loading failed for '%s'\n", gguf_path);
        delete c;
        return nullptr;
    }
    c->ctx_w = wl.ctx;
    c->buf_w = wl.buf;
    c->tensors = std::move(wl.tensors);

    if (!bind_dit_tensors(c)) {
        delete c;
        return nullptr;
    }
    return c;
}

void acestep_dit_free(acestep_dit_ctx* ctx) {
    delete ctx;
}

int acestep_dit_hidden_size(const acestep_dit_ctx* ctx) {
    return ctx ? ctx->hp.hidden_size : 0;
}

int acestep_dit_num_layers(const acestep_dit_ctx* ctx) {
    return ctx ? ctx->hp.num_hidden_layers : 0;
}

int acestep_dit_in_channels(const acestep_dit_ctx* ctx) {
    return ctx ? ctx->hp.in_channels : 0;
}

int acestep_dit_acoustic_dim(const acestep_dit_ctx* ctx) {
    return ctx ? ctx->hp.audio_acoustic_hidden_dim : 0;
}

int acestep_dit_text_hidden_dim(const acestep_dit_ctx* ctx) {
    return ctx ? ctx->hp.text_hidden_dim : 0;
}

bool acestep_dit_has_text_projector(const acestep_dit_ctx* ctx) {
    return ctx && ctx->text_projector.w != nullptr;
}

bool acestep_dit_project_text(acestep_dit_ctx* ctx, const float* text_hidden_sd, int n_tokens,
                              std::vector<float>& cond_sd) {
    if (!ctx || !ctx->text_projector.w || !text_hidden_sd || n_tokens <= 0)
        return false;

    if (ctx->sched)
        ggml_backend_sched_reset(ctx->sched);

    const size_t capacity = 256;
    ctx->compute_meta.resize(capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false));
    ggml_init_params gparams{ctx->compute_meta.size(), ctx->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* gctx = ggml_init(gparams);
    if (!gctx)
        return false;

    ggml_tensor* x_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ctx->hp.text_hidden_dim, n_tokens);
    ggml_set_input(x_in);
    ggml_tensor* out = build_linear(gctx, x_in, ctx->text_projector); // [hidden_size, n_tokens]
    ggml_set_output(out);

    ggml_cgraph* gf = ggml_new_graph_custom(gctx, capacity, false);
    ggml_build_forward_expand(gf, out);

    const size_t required = (size_t)ggml_graph_n_nodes(gf) + ctx->tensors.size() + 64;
    if (!ctx->sched || ctx->sched_capacity < required) {
        if (ctx->sched)
            ggml_backend_sched_free(ctx->sched);
        ggml_backend_t backends[2] = {ctx->backend, ctx->backend_cpu};
        const int n_be = (ctx->backend != ctx->backend_cpu) ? 2 : 1;
        ctx->sched_capacity = required + 256;
        ctx->sched = ggml_backend_sched_new(backends, nullptr, n_be, ctx->sched_capacity, false, false);
    }
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        ggml_free(gctx);
        return false;
    }

    if (ctx->backend_cpu)
        ggml_backend_cpu_set_n_threads(ctx->backend_cpu, std::max(1, ctx->params.n_threads));

    ggml_backend_tensor_set(x_in, text_hidden_sd, 0, ggml_nbytes(x_in));
    const ggml_status st = ggml_backend_sched_graph_compute(ctx->sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(gctx);
        return false;
    }

    cond_sd.resize((size_t)ctx->hp.hidden_size * (size_t)n_tokens);
    ggml_backend_tensor_get(out, cond_sd.data(), 0, ggml_nbytes(out));
    ggml_free(gctx);
    return true;
}

bool acestep_dit_has_lyric_encoder(const acestep_dit_ctx* ctx) {
    return ctx && ctx->lyric_embed.w != nullptr && ctx->lyric_norm != nullptr && !ctx->lyric_layers.empty();
}

bool acestep_dit_encode_lyrics(acestep_dit_ctx* ctx, const float* lyric_hidden_sd, int n_tokens,
                               std::vector<float>& cond_sd) {
    if (!acestep_dit_has_lyric_encoder(ctx) || !lyric_hidden_sd || n_tokens <= 0)
        return false;

    if (ctx->sched)
        ggml_backend_sched_reset(ctx->sched);

    const size_t capacity = 2048;
    ctx->compute_meta.resize(capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false));
    ggml_init_params gparams{ctx->compute_meta.size(), ctx->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* gctx = ggml_init(gparams);
    if (!gctx)
        return false;

    ggml_tensor* x_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ctx->hp.text_hidden_dim, n_tokens);
    ggml_tensor* pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(x_in);
    ggml_set_input(pos);

    ggml_tensor* h = build_linear(gctx, x_in, ctx->lyric_embed); // [hidden_size, n_tokens]
    for (const auto& l : ctx->lyric_layers) {
        ggml_tensor* h_sa = build_rmsnorm(gctx, h, l.input_layernorm, ctx->hp.rms_norm_eps);
        ggml_tensor* sa_out = build_gqa_attention(gctx, h_sa, h_sa, l.self_attn, ctx->hp, pos, nullptr, true);
        h = ggml_add(gctx, h, sa_out);

        ggml_tensor* h_mlp = build_rmsnorm(gctx, h, l.post_attention_layernorm, ctx->hp.rms_norm_eps);
        ggml_tensor* gate = ggml_silu(gctx, ggml_mul_mat(gctx, l.gate_proj, h_mlp));
        ggml_tensor* up = ggml_mul_mat(gctx, l.up_proj, h_mlp);
        h = ggml_add(gctx, h, ggml_mul_mat(gctx, l.down_proj, ggml_mul(gctx, gate, up)));
    }
    ggml_tensor* out = build_rmsnorm(gctx, h, ctx->lyric_norm, ctx->hp.rms_norm_eps);
    ggml_set_output(out);

    ggml_cgraph* gf = ggml_new_graph_custom(gctx, capacity, false);
    ggml_build_forward_expand(gf, out);

    const size_t required = (size_t)ggml_graph_n_nodes(gf) + ctx->tensors.size() + 64;
    if (!ctx->sched || ctx->sched_capacity < required) {
        if (ctx->sched)
            ggml_backend_sched_free(ctx->sched);
        ggml_backend_t backends[2] = {ctx->backend, ctx->backend_cpu};
        const int n_be = (ctx->backend != ctx->backend_cpu) ? 2 : 1;
        ctx->sched_capacity = required + 256;
        ctx->sched = ggml_backend_sched_new(backends, nullptr, n_be, ctx->sched_capacity, false, false);
    }
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        ggml_free(gctx);
        return false;
    }

    if (ctx->backend_cpu)
        ggml_backend_cpu_set_n_threads(ctx->backend_cpu, std::max(1, ctx->params.n_threads));

    ggml_backend_tensor_set(x_in, lyric_hidden_sd, 0, ggml_nbytes(x_in));
    std::vector<int32_t> pos_buf((size_t)n_tokens);
    for (int i = 0; i < n_tokens; ++i)
        pos_buf[(size_t)i] = i;
    ggml_backend_tensor_set(pos, pos_buf.data(), 0, ggml_nbytes(pos));

    const ggml_status st = ggml_backend_sched_graph_compute(ctx->sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(gctx);
        return false;
    }

    cond_sd.resize((size_t)ctx->hp.hidden_size * (size_t)n_tokens);
    ggml_backend_tensor_get(out, cond_sd.data(), 0, ggml_nbytes(out));
    ggml_free(gctx);
    return true;
}

bool acestep_dit_forward_step(acestep_dit_ctx* ctx, const float* x_in_ct, int n_frames, const float* cond_sd,
                              int n_cond_tokens, float t, float r, std::vector<float>& vel_out_ct) {
    if (!ctx || !x_in_ct || !cond_sd || n_frames <= 0 || n_cond_tokens <= 0)
        return false;

    const int P = ctx->hp.patch_size;
    const int n_frames_pad = ((n_frames + P - 1) / P) * P;
    const int n_patches = n_frames_pad / P;
    const int D = ctx->hp.hidden_size;

    if (ctx->sched)
        ggml_backend_sched_reset(ctx->sched);

    const size_t capacity = 4096;
    ctx->compute_meta.resize(capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false));
    ggml_init_params gparams{ctx->compute_meta.size(), ctx->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* gctx = ggml_init(gparams);
    if (!gctx)
        return false;

    ggml_tensor* x_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_frames_pad, ctx->hp.in_channels);
    ggml_tensor* cond_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, n_cond_tokens);
    ggml_tensor* t_sin = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 256);
    ggml_tensor* r_sin = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 256);
    ggml_tensor* pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_patches);
    ggml_tensor* sw_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_patches, n_patches);

    ggml_set_input(x_in);
    ggml_set_input(cond_in);
    ggml_set_input(t_sin);
    ggml_set_input(r_sin);
    ggml_set_input(pos);
    ggml_set_input(sw_mask);

    // 1. Patchify [n_frames_pad, in_channels] -> [n_patches, D] -> transpose to [D, n_patches].
    ggml_tensor* h = ggml_conv_1d(gctx, ctx->proj_in.w, x_in, P, /*p0=*/0, /*d0=*/1);
    if (ctx->proj_in.b)
        h = ggml_add(gctx, h, ggml_reshape_2d(gctx, ctx->proj_in.b, 1, D));
    h = ggml_cont(gctx, ggml_transpose(gctx, h)); // [D, n_patches]

    // 2. Conditioning & timestep embeddings.
    ggml_tensor* cond = build_linear(gctx, cond_in, ctx->cond_embedder); // [D, n_cond_tokens]
    ggml_tensor* t_proj6 = nullptr;
    ggml_tensor* r_proj6 = nullptr;
    ggml_tensor* t_emb = build_time_mlp(gctx, t_sin, ctx->time_embed, &t_proj6);
    ggml_tensor* r_emb = build_time_mlp(gctx, r_sin, ctx->time_embed_r, &r_proj6);
    ggml_tensor* temb = ggml_add(gctx, t_emb, r_emb);
    ggml_tensor* temb_proj6 = ggml_reshape_2d(gctx, ggml_add(gctx, t_proj6, r_proj6), D, 6);

    // 3. 24 DiT transformer blocks (even layers = sliding window, odd = full attention).
    for (int i = 0; i < ctx->hp.num_hidden_layers; ++i) {
        const auto& l = ctx->layers[(size_t)i];
        ggml_tensor* tbl = ggml_add(gctx, ggml_reshape_2d(gctx, l.scale_shift_table, D, 6), temb_proj6);

        ggml_tensor* shift_msa = slice_adaln_col(gctx, tbl, 0, D);
        ggml_tensor* scale_msa = slice_adaln_col(gctx, tbl, 1, D);
        ggml_tensor* gate_msa = slice_adaln_col(gctx, tbl, 2, D);
        ggml_tensor* shift_mlp = slice_adaln_col(gctx, tbl, 3, D);
        ggml_tensor* scale_mlp = slice_adaln_col(gctx, tbl, 4, D);
        ggml_tensor* gate_mlp = slice_adaln_col(gctx, tbl, 5, D);

        // Self-attention
        ggml_tensor* h_sa =
            apply_adaln_mod(gctx, build_rmsnorm(gctx, h, l.self_attn_norm, ctx->hp.rms_norm_eps), scale_msa, shift_msa);
        ggml_tensor* sa_mask = (i % 2 == 0) ? sw_mask : nullptr;
        ggml_tensor* sa_out = build_gqa_attention(gctx, h_sa, h_sa, l.self_attn, ctx->hp, pos, sa_mask, true);
        h = ggml_add(gctx, h, ggml_mul(gctx, sa_out, gate_msa));

        // Cross-attention over conditioning tokens
        ggml_tensor* h_ca = build_rmsnorm(gctx, h, l.cross_attn_norm, ctx->hp.rms_norm_eps);
        ggml_tensor* ca_out = build_gqa_attention(gctx, h_ca, cond, l.cross_attn, ctx->hp, nullptr, nullptr, false);
        h = ggml_add(gctx, h, ca_out);

        // SwiGLU MLP
        ggml_tensor* h_mlp =
            apply_adaln_mod(gctx, build_rmsnorm(gctx, h, l.mlp_norm, ctx->hp.rms_norm_eps), scale_mlp, shift_mlp);
        ggml_tensor* gate = ggml_silu(gctx, ggml_mul_mat(gctx, l.gate_proj, h_mlp));
        ggml_tensor* up = ggml_mul_mat(gctx, l.up_proj, h_mlp);
        ggml_tensor* mlp_out = ggml_mul_mat(gctx, l.down_proj, ggml_mul(gctx, gate, up));
        h = ggml_add(gctx, h, ggml_mul(gctx, mlp_out, gate_mlp));
    }

    // 4. Final norm + output AdaLN + unpatchify [n_patches, D] -> [n_frames_pad, 64].
    ggml_tensor* out_tbl = ggml_reshape_2d(gctx, ctx->out_scale_shift_table, D, 2);
    ggml_tensor* shift_out = ggml_add(gctx, slice_adaln_col(gctx, out_tbl, 0, D), temb);
    ggml_tensor* scale_out = ggml_add(gctx, slice_adaln_col(gctx, out_tbl, 1, D), temb);
    h = apply_adaln_mod(gctx, build_rmsnorm(gctx, h, ctx->norm_out, ctx->hp.rms_norm_eps), scale_out, shift_out);

    ggml_tensor* h_t = ggml_cont(gctx, ggml_transpose(gctx, h)); // [n_patches, D]
    ggml_tensor* out = ggml_conv_transpose_1d(gctx, ctx->proj_out.w, h_t, P, /*p0=*/0, /*d0=*/1);
    out = ggml_reshape_2d(gctx, out, out->ne[0], out->ne[1]);
    if (ctx->proj_out.b)
        out = ggml_add(gctx, out, ggml_reshape_2d(gctx, ctx->proj_out.b, 1, ctx->hp.audio_acoustic_hidden_dim));
    ggml_set_output(out);

    ggml_cgraph* gf = ggml_new_graph_custom(gctx, capacity, false);
    ggml_build_forward_expand(gf, out);

    const size_t required = (size_t)ggml_graph_n_nodes(gf) + ctx->tensors.size() + 64;
    if (!ctx->sched || ctx->sched_capacity < required) {
        if (ctx->sched)
            ggml_backend_sched_free(ctx->sched);
        ggml_backend_t backends[2] = {ctx->backend, ctx->backend_cpu};
        const int n_be = (ctx->backend != ctx->backend_cpu) ? 2 : 1;
        ctx->sched_capacity = required + 256;
        ctx->sched = ggml_backend_sched_new(backends, nullptr, n_be, ctx->sched_capacity, false, false);
    }
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        ggml_free(gctx);
        return false;
    }

    if (ctx->backend_cpu)
        ggml_backend_cpu_set_n_threads(ctx->backend_cpu, std::max(1, ctx->params.n_threads));

    // Populate padded input [in_channels, n_frames_pad].
    std::vector<float> x_pad((size_t)ctx->hp.in_channels * (size_t)n_frames_pad, 0.0f);
    for (int ch = 0; ch < ctx->hp.in_channels; ++ch) {
        std::memcpy(x_pad.data() + (size_t)ch * (size_t)n_frames_pad, x_in_ct + (size_t)ch * (size_t)n_frames,
                    (size_t)n_frames * sizeof(float));
    }
    ggml_backend_tensor_set(x_in, x_pad.data(), 0, ggml_nbytes(x_in));
    ggml_backend_tensor_set(cond_in, cond_sd, 0, ggml_nbytes(cond_in));

    float t_buf[256];
    float r_buf[256];
    fill_sinusoidal_256(t, t_buf);
    fill_sinusoidal_256(r, r_buf);
    ggml_backend_tensor_set(t_sin, t_buf, 0, sizeof(t_buf));
    ggml_backend_tensor_set(r_sin, r_buf, 0, sizeof(r_buf));

    std::vector<int32_t> pos_buf((size_t)n_patches);
    for (int p = 0; p < n_patches; ++p)
        pos_buf[(size_t)p] = p;
    ggml_backend_tensor_set(pos, pos_buf.data(), 0, ggml_nbytes(pos));

    // Sliding-window attention mask (F16): 0 within window, -inf outside.
    std::vector<ggml_fp16_t> mask_buf((size_t)n_patches * (size_t)n_patches);
    const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf_h = ggml_fp32_to_fp16(-INFINITY);
    const int half_win = ctx->hp.sliding_window / 2;
    for (int q = 0; q < n_patches; ++q) {
        for (int k = 0; k < n_patches; ++k) {
            mask_buf[(size_t)q * (size_t)n_patches + (size_t)k] = (std::abs(q - k) <= half_win) ? zero_h : ninf_h;
        }
    }
    ggml_backend_tensor_set(sw_mask, mask_buf.data(), 0, ggml_nbytes(sw_mask));

    const ggml_status st = ggml_backend_sched_graph_compute(ctx->sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(gctx);
        return false;
    }

    const int ac = ctx->hp.audio_acoustic_hidden_dim;
    std::vector<float> out_pad((size_t)ac * (size_t)n_frames_pad);
    ggml_backend_tensor_get(out, out_pad.data(), 0, ggml_nbytes(out));
    ggml_free(gctx);

    vel_out_ct.resize((size_t)ac * (size_t)n_frames);
    for (int ch = 0; ch < ac; ++ch) {
        std::memcpy(vel_out_ct.data() + (size_t)ch * (size_t)n_frames,
                    out_pad.data() + (size_t)ch * (size_t)n_frames_pad, (size_t)n_frames * sizeof(float));
    }
    return true;
}

bool acestep_dit_sample_turbo(acestep_dit_ctx* ctx, int n_frames, const float* cond_sd, int n_cond_tokens,
                              const float* src_context_ct, uint64_t seed, int n_steps,
                              std::vector<float>& latents_out_ct, const std::function<bool()>& is_cancelled) {
    if (!ctx || n_frames <= 0 || !cond_sd || n_cond_tokens <= 0 || n_steps <= 0)
        return false;

    const int ac = ctx->hp.audio_acoustic_hidden_dim;
    const int in_ch = ctx->hp.in_channels;
    const int ctx_ch = in_ch - ac;
    if (ctx_ch < 0)
        return false;

    latents_out_ct.resize((size_t)ac * (size_t)n_frames);
    fill_standard_normal(seed, latents_out_ct);

    std::vector<float> x_in((size_t)in_ch * (size_t)n_frames, 0.0f);
    if (src_context_ct && ctx_ch > 0) {
        std::memcpy(x_in.data() + (size_t)ac * (size_t)n_frames, src_context_ct,
                    (size_t)ctx_ch * (size_t)n_frames * sizeof(float));
    }

    std::vector<float> vel;
    const float dt = 1.0f / (float)n_steps;
    for (int step = 0; step < n_steps; ++step) {
        if (is_cancelled && is_cancelled())
            return false;
        const float t = 1.0f - (float)step * dt;
        const float r = dt;
        std::memcpy(x_in.data(), latents_out_ct.data(), (size_t)ac * (size_t)n_frames * sizeof(float));
        if (!acestep_dit_forward_step(ctx, x_in.data(), n_frames, cond_sd, n_cond_tokens, t, r, vel))
            return false;
        for (size_t i = 0; i < latents_out_ct.size(); ++i)
            latents_out_ct[i] -= dt * vel[i];
    }
    return true;
}
