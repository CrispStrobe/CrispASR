// acestep_text.cpp — ACE-Step 1.5 Qwen3-Embedding-0.6B Text Encoder
// (ggml backend graph + GGUF loader).
//
// Matches `ACE-Step/Ace-Step1.5` (`Qwen3-Embedding-0.6B`, Apache-2.0):
//   - hidden_size = 1024, intermediate_size = 3072, num_hidden_layers = 28
//   - GQA: 16 query heads / 8 KV heads, head_dim = 128, QK-RMSNorm, RoPE theta=1e6
//   - Causal self-attention + SwiGLU MLP + final RMSNorm

#include "acestep_text.h"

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
#include <map>
#include <string>
#include <vector>

namespace {

struct text_block_layer {
    ggml_tensor* input_layernorm = nullptr;
    ggml_tensor* q_proj = nullptr;
    ggml_tensor* k_proj = nullptr;
    ggml_tensor* v_proj = nullptr;
    ggml_tensor* o_proj = nullptr;
    ggml_tensor* q_norm = nullptr;
    ggml_tensor* k_norm = nullptr;
    ggml_tensor* post_attention_layernorm = nullptr;
    ggml_tensor* gate_proj = nullptr;
    ggml_tensor* up_proj = nullptr;
    ggml_tensor* down_proj = nullptr;
};

struct acestep_text_hparams {
    int hidden_size = 1024;
    int intermediate_size = 3072;
    int num_hidden_layers = 28;
    int num_attention_heads = 16;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int vocab_size = 151669;
    float rope_theta = 1000000.0f;
    float rms_norm_eps = 1e-6f;
};

} // namespace

struct acestep_text_ctx {
    acestep_text_params params;
    acestep_text_hparams hp;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_context* ctx_w = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    std::map<std::string, ggml_tensor*> tensors;

    ggml_backend_sched_t sched = nullptr;
    size_t sched_capacity = 0;
    std::vector<uint8_t> compute_meta;

    ggml_tensor* embed_tokens = nullptr;
    ggml_tensor* norm = nullptr;
    std::vector<text_block_layer> layers;

    ~acestep_text_ctx() {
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

ggml_tensor* find_t(const acestep_text_ctx* c, const std::string& name, bool required = true) {
    auto it = c->tensors.find(name);
    if (it != c->tensors.end())
        return it->second;
    if (required)
        fprintf(stderr, "acestep_text: missing required tensor '%s'\n", name.c_str());
    return nullptr;
}

ggml_tensor* build_rmsnorm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, float eps) {
    ggml_tensor* y = ggml_rms_norm(ctx, x, eps);
    return w ? ggml_mul(ctx, y, w) : y;
}

bool read_text_metadata_and_check_license(acestep_text_ctx* c, gguf_context* g, const char* path) {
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
    if (arch != "acestep-text") {
        fprintf(stderr, "acestep_text: unexpected architecture '%s' in '%s' (expected 'acestep-text')\n", arch.c_str(),
                path);
        return false;
    }

    // Enforce Step 1 commercial-safe GenerativeAudio licence gate BEFORE loading weights.
    core_license::ModelLicenseMetadata meta;
    meta.model_id = get_str("general.name");
    if (meta.model_id.empty())
        meta.model_id = "acestep-text";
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
        fprintf(stderr, "acestep_text: licence gate refused '%s': %s\n", path, dec.reason.c_str());
        return false;
    }

    c->hp.hidden_size = get_u32("acestep.text.hidden_size", 1024);
    c->hp.intermediate_size = get_u32("acestep.text.intermediate_size", 3072);
    c->hp.num_hidden_layers = get_u32("acestep.text.num_hidden_layers", 28);
    c->hp.num_attention_heads = get_u32("acestep.text.num_attention_heads", 16);
    c->hp.num_key_value_heads = get_u32("acestep.text.num_key_value_heads", 8);
    c->hp.head_dim = get_u32("acestep.text.head_dim", 128);
    c->hp.vocab_size = get_u32("acestep.text.vocab_size", 151669);
    c->hp.rope_theta = get_f32("acestep.text.rope_theta", 1000000.0f);
    c->hp.rms_norm_eps = get_f32("acestep.text.rms_norm_eps", 1e-6f);
    return true;
}

bool bind_text_tensors(acestep_text_ctx* c) {
    c->embed_tokens = find_t(c, "embed_tokens.weight");
    c->norm = find_t(c, "norm.weight");
    if (!c->embed_tokens || !c->norm)
        return false;

    c->layers.resize((size_t)c->hp.num_hidden_layers);
    for (int i = 0; i < c->hp.num_hidden_layers; ++i) {
        auto& l = c->layers[(size_t)i];
        const std::string p = "layers." + std::to_string(i) + ".";
        l.input_layernorm = find_t(c, p + "input_layernorm.weight");
        l.q_proj = find_t(c, p + "self_attn.q_proj.weight");
        l.k_proj = find_t(c, p + "self_attn.k_proj.weight");
        l.v_proj = find_t(c, p + "self_attn.v_proj.weight");
        l.o_proj = find_t(c, p + "self_attn.o_proj.weight");
        l.q_norm = find_t(c, p + "self_attn.q_norm.weight", false);
        l.k_norm = find_t(c, p + "self_attn.k_norm.weight", false);
        l.post_attention_layernorm = find_t(c, p + "post_attention_layernorm.weight");
        l.gate_proj = find_t(c, p + "mlp.gate_proj.weight");
        l.up_proj = find_t(c, p + "mlp.up_proj.weight");
        l.down_proj = find_t(c, p + "mlp.down_proj.weight");

        if (!l.input_layernorm || !l.q_proj || !l.k_proj || !l.v_proj || !l.o_proj || !l.post_attention_layernorm ||
            !l.gate_proj || !l.up_proj || !l.down_proj)
            return false;
    }
    return true;
}

} // namespace

acestep_text_params acestep_text_default_params() {
    return {};
}

acestep_text_ctx* acestep_text_init_from_file(const char* gguf_path, const acestep_text_params& params) {
    if (!gguf_path)
        return nullptr;
    auto* c = new acestep_text_ctx();
    c->params = params;

    gguf_context* g = core_gguf::open_metadata(gguf_path);
    if (!g) {
        fprintf(stderr, "acestep_text: cannot open '%s'\n", gguf_path);
        delete c;
        return nullptr;
    }
    const bool ok = read_text_metadata_and_check_license(c, g, gguf_path);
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
    if (!core_gguf::load_weights(gguf_path, c->backend, "acestep_text", wl)) {
        fprintf(stderr, "acestep_text: weight loading failed for '%s'\n", gguf_path);
        delete c;
        return nullptr;
    }
    c->ctx_w = wl.ctx;
    c->buf_w = wl.buf;
    c->tensors = std::move(wl.tensors);

    if (!bind_text_tensors(c)) {
        delete c;
        return nullptr;
    }
    return c;
}

void acestep_text_free(acestep_text_ctx* ctx) {
    delete ctx;
}

int acestep_text_hidden_size(const acestep_text_ctx* ctx) {
    return ctx ? ctx->hp.hidden_size : 0;
}

int acestep_text_vocab_size(const acestep_text_ctx* ctx) {
    return ctx ? ctx->hp.vocab_size : 0;
}

int acestep_text_num_layers(const acestep_text_ctx* ctx) {
    return ctx ? ctx->hp.num_hidden_layers : 0;
}

bool acestep_text_encode_tokens(acestep_text_ctx* ctx, const int32_t* token_ids, int n_tokens,
                                std::vector<float>& hidden_sd) {
    if (!ctx || !token_ids || n_tokens <= 0)
        return false;
    for (int i = 0; i < n_tokens; ++i) {
        if (token_ids[i] < 0 || token_ids[i] >= ctx->hp.vocab_size)
            return false;
    }

    if (ctx->sched)
        ggml_backend_sched_reset(ctx->sched);

    const size_t capacity = 4096;
    ctx->compute_meta.resize(capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false));
    ggml_init_params gparams{ctx->compute_meta.size(), ctx->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* gctx = ggml_init(gparams);
    if (!gctx)
        return false;

    const int D = ctx->hp.head_dim;
    const int Hq = ctx->hp.num_attention_heads;
    const int Hkv = ctx->hp.num_key_value_heads;
    const float scale = 1.0f / std::sqrt((float)D);

    ggml_tensor* tok_t = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tokens);
    ggml_tensor* pos_t = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tokens);
    ggml_tensor* causal_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_tokens, n_tokens);
    ggml_set_input(tok_t);
    ggml_set_input(pos_t);
    ggml_set_input(causal_mask);

    ggml_tensor* h = ggml_get_rows(gctx, ctx->embed_tokens, tok_t); // [hidden_size, n_tokens]

    for (int i = 0; i < ctx->hp.num_hidden_layers; ++i) {
        const auto& l = ctx->layers[(size_t)i];
        ggml_tensor* h_norm = build_rmsnorm(gctx, h, l.input_layernorm, ctx->hp.rms_norm_eps);

        ggml_tensor* q = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, l.q_proj, h_norm), D, Hq, n_tokens);
        ggml_tensor* k = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, l.k_proj, h_norm), D, Hkv, n_tokens);
        ggml_tensor* v = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, l.v_proj, h_norm), D, Hkv, n_tokens);

        if (l.q_norm)
            q = build_rmsnorm(gctx, q, l.q_norm, ctx->hp.rms_norm_eps);
        if (l.k_norm)
            k = build_rmsnorm(gctx, k, l.k_norm, ctx->hp.rms_norm_eps);

        q = ggml_rope_ext(gctx, q, pos_t, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, ctx->hp.rope_theta, 1.0f, 0.0f, 1.0f,
                          0.0f, 0.0f);
        k = ggml_rope_ext(gctx, k, pos_t, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, ctx->hp.rope_theta, 1.0f, 0.0f, 1.0f,
                          0.0f, 0.0f);

        q = ggml_permute(gctx, q, 0, 2, 1, 3);
        k = ggml_permute(gctx, k, 0, 2, 1, 3);
        v = ggml_permute(gctx, v, 0, 2, 1, 3);

        ggml_tensor* attn = ggml_flash_attn_ext(gctx, q, k, v, causal_mask, scale, 0.0f, 0.0f);
        attn = ggml_reshape_2d(gctx, ggml_cont(gctx, attn), (int64_t)Hq * D, n_tokens);
        h = ggml_add(gctx, h, ggml_mul_mat(gctx, l.o_proj, attn));

        ggml_tensor* h_mlp = build_rmsnorm(gctx, h, l.post_attention_layernorm, ctx->hp.rms_norm_eps);
        ggml_tensor* gate = ggml_silu(gctx, ggml_mul_mat(gctx, l.gate_proj, h_mlp));
        ggml_tensor* up = ggml_mul_mat(gctx, l.up_proj, h_mlp);
        h = ggml_add(gctx, h, ggml_mul_mat(gctx, l.down_proj, ggml_mul(gctx, gate, up)));
    }

    ggml_tensor* out = build_rmsnorm(gctx, h, ctx->norm, ctx->hp.rms_norm_eps);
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

    ggml_backend_tensor_set(tok_t, token_ids, 0, ggml_nbytes(tok_t));

    std::vector<int32_t> pos_buf((size_t)n_tokens);
    for (int i = 0; i < n_tokens; ++i)
        pos_buf[(size_t)i] = i;
    ggml_backend_tensor_set(pos_t, pos_buf.data(), 0, ggml_nbytes(pos_t));

    std::vector<ggml_fp16_t> mask_buf((size_t)n_tokens * (size_t)n_tokens);
    const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf_h = ggml_fp32_to_fp16(-INFINITY);
    for (int q_idx = 0; q_idx < n_tokens; ++q_idx) {
        for (int k_idx = 0; k_idx < n_tokens; ++k_idx) {
            mask_buf[(size_t)q_idx * (size_t)n_tokens + (size_t)k_idx] = (k_idx <= q_idx) ? zero_h : ninf_h;
        }
    }
    ggml_backend_tensor_set(causal_mask, mask_buf.data(), 0, ggml_nbytes(causal_mask));

    const ggml_status st = ggml_backend_sched_graph_compute(ctx->sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(gctx);
        return false;
    }

    hidden_sd.resize((size_t)ctx->hp.hidden_size * (size_t)n_tokens);
    ggml_backend_tensor_get(out, hidden_sd.data(), 0, ggml_nbytes(out));
    ggml_free(gctx);
    return true;
}
