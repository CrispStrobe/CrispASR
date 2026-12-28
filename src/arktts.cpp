// arktts.cpp — ArkTTS backend (Audio8-TTS-Realistic-0.6b).
//
// Dual-stage transformer (slow AR causal transformer + fast RAS layers)
// with 44.1 kHz Snake-activated vocoder decoder.

#include "arktts.h"

#include "core/attention.h"
#include "core/bpe.h"
#include "core/conv.h"
#include "core/cpu_conv1d_op.h"
#include "core/cpu_convnext.h"
#include "core/cpu_snake.h"
#include "core/decoder_kv_views.h"
#include "core/ffn.h"
#include "core/gguf_loader.h"
#include "core/gpu_backend_pref.h"
#include "core/sdpa.h"
#include "gguf.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "core/ggml_cpu_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

struct arktts_hparams {
    uint32_t dim = 896;
    uint32_t intermediate_size = 4864;
    uint32_t n_layer = 24;
    uint32_t n_head = 14;
    uint32_t n_local_heads = 2;
    uint32_t head_dim = 64;
    float norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    uint32_t vocab_size = 155776;
    uint32_t num_codebooks = 10;
    uint32_t codebook_size = 4096;
    uint32_t semantic_begin_id = 151678;
    uint32_t semantic_end_id = 155773;
    uint32_t eos_token_id = 151645;

    uint32_t fast_dim = 896;
    uint32_t fast_intermediate_size = 4864;
    uint32_t n_fast_layer = 4;
    uint32_t fast_n_head = 14;
    uint32_t fast_n_local_heads = 2;
    uint32_t fast_head_dim = 64;

    uint32_t sample_rate = 44100;
    uint32_t frame_size = 2048;
    uint32_t hop_length = 512;
};

struct arktts_context {
    arktts_hparams hp;
    arktts_context_params params;
    core_gguf::WeightLoad wl;
    core_gguf::tensor_map tensors;
    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    std::mt19937_64 rng;
    std::vector<float> ref_audio;
    std::string ref_text;
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_rank;
    std::vector<float> last_slow_normed;

    // KV Cache for Slow Transformer (24 layers, up to max_seq_len tokens)
    int max_seq_len = 1024;
    std::vector<std::vector<float>> slow_kv_k;
    std::vector<std::vector<float>> slow_kv_v;

    // The same cache, and the fast stack's, read in place (CRISPASR_VIEW_KV).
    core_attn::DecoderKvViews slow_views;
    core_attn::DecoderKvViews fast_views;

    // Weights of the vocoder's upsamplers, permuted for matrix products.
    std::map<std::string, ggml_tensor*> up_perm;
    ggml_context* up_perm_ctx = nullptr;
    ggml_backend_buffer_t up_perm_buf = nullptr;
    bool up_perm_tried = false;
    core_cpu_conv1d::PackedConvs convs; // the vocoder's convolutions, which always run on the CPU
};

static constexpr int32_t ARKTTS_EOS_ID = 151645; // <|im_end|>

static ggml_tensor* get_tensor(const arktts_context* ctx, const std::string& name) {
    if (!ctx)
        return nullptr;
    auto it = ctx->tensors.find(name);
    return it != ctx->tensors.end() ? it->second : nullptr;
}

static void dequant_row(const ggml_tensor* t, int64_t row, float* dst) {
    if (!t || !dst)
        return;
    int64_t n = t->ne[0];
    const size_t row_bytes = t->nb[1];
    char stack_buf[4096];
    std::vector<char> heap_buf;
    char* src = stack_buf;
    if (row_bytes > sizeof(stack_buf)) {
        heap_buf.resize(row_bytes);
        src = heap_buf.data();
    }
    ggml_backend_tensor_get(t, src, (size_t)row * row_bytes, row_bytes);
    const auto* traits = ggml_get_type_traits(t->type);
    if (traits && traits->to_float) {
        traits->to_float(src, dst, n);
    } else if (t->type == GGML_TYPE_F32) {
        memcpy(dst, src, n * sizeof(float));
    }
}

struct arktts_context_params arktts_context_default_params(void) {
    struct arktts_context_params p;
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = true;
    p.temperature = 0.7f;
    p.top_p = 0.9f;
    p.top_k = 50;
    p.seed = 42;
    p.max_tokens = 512;
    p.flash_attn = false;
    return p;
}

int arktts_get_sample_rate(const struct arktts_context* ctx) {
    return ctx ? ctx->hp.sample_rate : 44100;
}

void arktts_set_temperature(struct arktts_context* ctx, float temperature) {
    if (ctx)
        ctx->params.temperature = temperature;
}

void arktts_set_seed(struct arktts_context* ctx, uint64_t seed) {
    if (ctx) {
        ctx->params.seed = seed;
        ctx->rng.seed(seed ? seed : 42);
    }
}

int arktts_set_max_new_tokens(struct arktts_context* ctx, int max_new_tokens) {
    if (!ctx)
        return -1;
    ctx->params.max_tokens = max_new_tokens > 0 ? max_new_tokens : 512;
    return 0;
}

int arktts_set_reference(struct arktts_context* ctx, const float* audio_44k, int n_samples,
                         const char* reference_text) {
    if (!ctx)
        return -1;
    if (audio_44k && n_samples > 0) {
        ctx->ref_audio.assign(audio_44k, audio_44k + n_samples);
        ctx->ref_text = reference_text ? reference_text : "";
    } else {
        ctx->ref_audio.clear();
        ctx->ref_text.clear();
    }
    return 0;
}

int arktts_load_tokenizer(struct arktts_context* /*ctx*/, const char* /*tokenizer_json_path*/) {
    return 0;
}

struct arktts_context* arktts_init_from_file(const char* path_model, struct arktts_context_params params) {
    std::unique_ptr<arktts_context, decltype(&arktts_free)> c(new arktts_context(), arktts_free);
    c->params = params;
    c->rng.seed(params.seed ? params.seed : 42);

    c->backend_cpu = core_cpu_backend::init();
    c->backend = core_cpu_backend::gpu_or_cpu(
        params.use_gpu ? crispasr_init_gpu_backend(params.n_threads) : c->backend_cpu, c->backend_cpu);

    gguf_context* meta = core_gguf::open_metadata(path_model);
    if (!meta) {
        return nullptr;
    }

    c->hp.dim = core_gguf::kv_u32(meta, "arktts.dim", c->hp.dim);
    c->hp.intermediate_size = core_gguf::kv_u32(meta, "arktts.intermediate_size", c->hp.intermediate_size);
    c->hp.n_layer = core_gguf::kv_u32(meta, "arktts.n_layer", c->hp.n_layer);
    c->hp.n_head = core_gguf::kv_u32(meta, "arktts.n_head", c->hp.n_head);
    c->hp.n_local_heads = core_gguf::kv_u32(meta, "arktts.n_local_heads", c->hp.n_local_heads);
    c->hp.head_dim = core_gguf::kv_u32(meta, "arktts.head_dim", c->hp.head_dim);
    c->hp.norm_eps = core_gguf::kv_f32(meta, "arktts.norm_eps", c->hp.norm_eps);
    c->hp.rope_theta = core_gguf::kv_f32(meta, "arktts.rope_theta", c->hp.rope_theta);
    c->hp.vocab_size = core_gguf::kv_u32(meta, "arktts.vocab_size", c->hp.vocab_size);
    c->hp.num_codebooks = core_gguf::kv_u32(meta, "arktts.num_codebooks", c->hp.num_codebooks);
    c->hp.codebook_size = core_gguf::kv_u32(meta, "arktts.codebook_size", c->hp.codebook_size);
    c->hp.semantic_begin_id = core_gguf::kv_u32(meta, "arktts.semantic_begin_id", c->hp.semantic_begin_id);
    c->hp.semantic_end_id = core_gguf::kv_u32(meta, "arktts.semantic_end_id", c->hp.semantic_end_id);
    c->hp.sample_rate = core_gguf::kv_u32(meta, "arktts.codec.sample_rate", c->hp.sample_rate);
    c->hp.frame_size = core_gguf::kv_u32(meta, "arktts.codec.frame_size", c->hp.frame_size);
    c->hp.hop_length = core_gguf::kv_u32(meta, "arktts.codec.hop_length", c->hp.hop_length);

    c->id_to_token = core_gguf::kv_str_array(meta, "tokenizer.ggml.tokens");
    for (size_t i = 0; i < c->id_to_token.size(); i++) {
        c->token_to_id[c->id_to_token[i]] = (int32_t)i;
    }
    auto merges = core_gguf::kv_str_array(meta, "tokenizer.ggml.merges");
    for (size_t i = 0; i < merges.size(); i++) {
        c->merge_rank[merges[i]] = (int32_t)i;
    }
    core_gguf::free_metadata(meta);

    if (c->backend != c->backend_cpu) {
        auto is_gpu = [](const char* name, void* /*user*/) -> bool { return std::strncmp(name, "codec.", 6) != 0; };
        if (!core_gguf::load_weights_split(path_model, c->backend, c->backend_cpu, is_gpu, nullptr, "arktts", c->wl)) {
            return nullptr;
        }
    } else {
        // Q4_K files: packed for the matrix products of the two language models
        if (!core_gguf::load_weights_repack(path_model, c->backend, {"layers.", "fast_layers."}, "arktts", c->wl,
                                            /*prefer_amx=*/true))
            return nullptr;
    }
    c->tensors = std::move(c->wl.tensors);
    c->convs.on_cpu = true;
    c->convs.n_threads = params.n_threads;
    c->convs.fast = true;

    c->max_seq_len = 1024;
    const int kv_dim = c->hp.n_local_heads * c->hp.head_dim;
    c->slow_kv_k.resize(c->hp.n_layer, std::vector<float>((size_t)c->max_seq_len * kv_dim, 0.0f));
    c->slow_kv_v.resize(c->hp.n_layer, std::vector<float>((size_t)c->max_seq_len * kv_dim, 0.0f));

    return c.release();
}

float* arktts_run_embed(struct arktts_context* ctx, const int32_t* input_ids, int n_tokens, int* out_dim) {
    if (!ctx || !input_ids || n_tokens <= 0)
        return nullptr;
    const int dim = ctx->hp.dim;
    if (out_dim)
        *out_dim = dim;
    float* embeds = (float*)malloc((size_t)n_tokens * dim * sizeof(float));
    if (!embeds)
        return nullptr;

    ggml_tensor* emb_w = get_tensor(ctx, "embeddings.weight");
    ggml_tensor* cb_w = get_tensor(ctx, "codebook_embeddings.weight");
    if (!emb_w) {
        free(embeds);
        return nullptr;
    }

    std::vector<float> row_buf(dim);
    for (int t = 0; t < n_tokens; t++) {
        int32_t text_id = input_ids[0 * n_tokens + t];
        if (text_id < 0 || text_id >= (int32_t)emb_w->ne[1])
            text_id = 0;
        dequant_row(emb_w, text_id, embeds + (size_t)t * dim);

        if (cb_w && text_id >= (int32_t)ctx->hp.semantic_begin_id && text_id <= (int32_t)ctx->hp.semantic_end_id) {
            for (int c = 0; c < (int)ctx->hp.num_codebooks; c++) {
                int32_t code = input_ids[(c + 1) * n_tokens + t];
                if (code >= 0 && code < (int32_t)ctx->hp.codebook_size) {
                    int32_t cb_idx = code + c * (int32_t)ctx->hp.codebook_size;
                    if (cb_idx < (int32_t)cb_w->ne[1]) {
                        dequant_row(cb_w, cb_idx, row_buf.data());
                        for (int d = 0; d < dim; d++) {
                            embeds[(size_t)t * dim + d] += row_buf[d];
                        }
                    }
                }
            }
        }
    }
    return embeds;
}

float* arktts_run_slow_transformer(struct arktts_context* ctx, const float* embeds, int n_tokens, int* out_vocab) {
    if (!ctx || !embeds || n_tokens <= 0)
        return nullptr;
    const int dim = ctx->hp.dim;
    const int vocab_size = ctx->hp.vocab_size;
    if (out_vocab)
        *out_vocab = vocab_size;

    size_t mem_size = (size_t)8 * 1024 * 1024 + (size_t)n_tokens * 64 * 1024;
    ggml_init_params gip = {mem_size, nullptr, true};
    ggml_context* gctx = ggml_init(gip);
    if (!gctx)
        return nullptr;

    ggml_tensor* cur_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, dim, n_tokens);
    ggml_set_input(cur_in);
    ggml_tensor* cur = cur_in;
    ggml_tensor* pos_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(pos_ids);
    ggml_tensor* mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_tokens, n_tokens);
    ggml_set_input(mask);

    const int n_head = ctx->hp.n_head;
    const int n_local_heads = ctx->hp.n_local_heads;
    const int head_dim = ctx->hp.head_dim;
    const int q_dim = n_head * head_dim;
    const int kv_dim = n_local_heads * head_dim;
    const int total_dim = q_dim + 2 * kv_dim;
    const size_t esz = sizeof(float);

    std::vector<ggml_tensor*> k_saved(ctx->hp.n_layer);
    std::vector<ggml_tensor*> v_saved(ctx->hp.n_layer);

    for (int l = 0; l < (int)ctx->hp.n_layer; l++) {
        char name[128];
        snprintf(name, sizeof(name), "layers.%d.attention_norm.weight", l);
        ggml_tensor* attn_norm_w = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.attention.wqkv.weight", l);
        ggml_tensor* wqkv = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.attention.wqkv.bias", l);
        ggml_tensor* wqkv_b = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.attention.wo.weight", l);
        ggml_tensor* wo = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.ffn_norm.weight", l);
        ggml_tensor* ffn_norm_w = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.feed_forward.w1.weight", l);
        ggml_tensor* w1 = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.feed_forward.w2.weight", l);
        ggml_tensor* w2 = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.feed_forward.w3.weight", l);
        ggml_tensor* w3 = get_tensor(ctx, name);

        ggml_tensor* an = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
        if (attn_norm_w)
            an = ggml_mul(gctx, an, attn_norm_w);

        ggml_tensor* qkv = ggml_mul_mat(gctx, wqkv, an);
        if (wqkv_b)
            qkv = ggml_add(gctx, qkv, wqkv_b);

        ggml_tensor* q = ggml_cont(gctx, ggml_view_2d(gctx, qkv, q_dim, n_tokens, total_dim * esz, 0));
        ggml_tensor* k = ggml_cont(gctx, ggml_view_2d(gctx, qkv, kv_dim, n_tokens, total_dim * esz, q_dim * esz));
        ggml_tensor* v =
            ggml_cont(gctx, ggml_view_2d(gctx, qkv, kv_dim, n_tokens, total_dim * esz, (q_dim + kv_dim) * esz));

        q = ggml_reshape_3d(gctx, q, head_dim, n_head, n_tokens);
        k = ggml_reshape_3d(gctx, k, head_dim, n_local_heads, n_tokens);
        v = ggml_reshape_3d(gctx, v, head_dim, n_local_heads, n_tokens);

        q = ggml_rope_ext(gctx, q, pos_ids, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, ctx->hp.rope_theta, 1.0f, 0.0f,
                          1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(gctx, k, pos_ids, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, ctx->hp.rope_theta, 1.0f, 0.0f,
                          1.0f, 0.0f, 0.0f);

        // These tensors are read back after the complete graph has run. Merely
        // expanding them into the graph does not extend their allocator lifetime.
        ggml_set_output(k);
        ggml_set_output(v);
        k_saved[l] = k;
        v_saved[l] = v;

        const int grp = n_head / n_local_heads;
        if (grp > 1) {
            ggml_tensor* K4 = ggml_reshape_4d(gctx, k, head_dim, 1, n_local_heads, n_tokens);
            ggml_tensor* V4 = ggml_reshape_4d(gctx, v, head_dim, 1, n_local_heads, n_tokens);
            K4 = ggml_repeat_4d(gctx, K4, head_dim, grp, n_local_heads, n_tokens);
            V4 = ggml_repeat_4d(gctx, V4, head_dim, grp, n_local_heads, n_tokens);
            k = ggml_cont(gctx, ggml_reshape_3d(gctx, K4, head_dim, n_head, n_tokens));
            v = ggml_cont(gctx, ggml_reshape_3d(gctx, V4, head_dim, n_head, n_tokens));
        }

        q = ggml_permute(gctx, q, 0, 2, 1, 3);
        k = ggml_permute(gctx, k, 0, 2, 1, 3);
        v = ggml_permute(gctx, v, 0, 2, 1, 3);

        ggml_tensor* attn = core_sdpa::attn(gctx, q, k, v, mask, dim, n_tokens, 1.0f / sqrtf((float)head_dim), false);
        ggml_tensor* attn_out = ggml_mul_mat(gctx, wo, attn);
        cur = ggml_add(gctx, cur, attn_out);

        ggml_tensor* fn = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
        if (ffn_norm_w)
            fn = ggml_mul(gctx, fn, ffn_norm_w);

        ggml_tensor* mlp = core_ffn::swiglu(gctx, fn, w1, w3, w2);
        cur = ggml_add(gctx, cur, mlp);
    }

    ggml_tensor* norm_w = get_tensor(ctx, "norm.weight");
    cur = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
    if (norm_w)
        cur = ggml_mul(gctx, cur, norm_w);

    ggml_tensor* last_hidden = ggml_view_1d(gctx, cur, dim, (size_t)(n_tokens - 1) * dim * sizeof(float));
    ggml_set_output(last_hidden);
    ggml_tensor* emb_w = get_tensor(ctx, "embeddings.weight");
    ggml_tensor* logits = ggml_mul_mat(gctx, emb_w, last_hidden);

    ggml_cgraph* gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, logits);
    ggml_build_forward_expand(gf, last_hidden);
    for (int l = 0; l < (int)ctx->hp.n_layer; l++) {
        ggml_build_forward_expand(gf, k_saved[l]);
        ggml_build_forward_expand(gf, v_saved[l]);
    }

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
        if (alloc)
            ggml_gallocr_free(alloc);
        ggml_free(gctx);
        return nullptr;
    }

    ggml_backend_tensor_set(cur_in, embeds, 0, (size_t)n_tokens * dim * sizeof(float));

    std::vector<int32_t> pos_data(n_tokens);
    for (int i = 0; i < n_tokens; i++) {
        pos_data[i] = i;
    }
    ggml_backend_tensor_set(pos_ids, pos_data.data(), 0, (size_t)n_tokens * sizeof(int32_t));

    std::vector<float> mask_data((size_t)n_tokens * n_tokens);
    for (int i = 0; i < n_tokens; i++) {
        for (int j = 0; j < n_tokens; j++) {
            mask_data[i * n_tokens + j] = (j <= i) ? 0.0f : -1e9f;
        }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, (size_t)n_tokens * n_tokens * sizeof(float));

    if (core_cpu_backend::is_cpu(ctx->backend)) {
        core_cpu_backend::set_n_threads(ctx->backend, ctx->params.n_threads);
    }
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "arktts: slow transformer prefill failed\n");
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        return nullptr;
    }

    ctx->last_slow_normed.resize(dim);
    ggml_backend_tensor_get(last_hidden, ctx->last_slow_normed.data(), 0, (size_t)dim * sizeof(float));

    if ((int)ctx->slow_kv_k.size() < (int)ctx->hp.n_layer) {
        ctx->slow_kv_k.resize(ctx->hp.n_layer);
        ctx->slow_kv_v.resize(ctx->hp.n_layer);
    }
    for (int l = 0; l < (int)ctx->hp.n_layer; l++) {
        if ((int)ctx->slow_kv_k[l].size() < ctx->max_seq_len * kv_dim) {
            ctx->slow_kv_k[l].resize((size_t)ctx->max_seq_len * kv_dim, 0.0f);
            ctx->slow_kv_v[l].resize((size_t)ctx->max_seq_len * kv_dim, 0.0f);
        }
        ggml_backend_tensor_get(k_saved[l], ctx->slow_kv_k[l].data(), 0, (size_t)n_tokens * kv_dim * sizeof(float));
        ggml_backend_tensor_get(v_saved[l], ctx->slow_kv_v[l].data(), 0, (size_t)n_tokens * kv_dim * sizeof(float));
    }

    float* out = (float*)malloc(vocab_size * sizeof(float));
    if (out) {
        ggml_backend_tensor_get(logits, out, 0, (size_t)vocab_size * sizeof(float));
    }
    ggml_gallocr_free(alloc);
    ggml_free(gctx);
    return out;
}

static float* arktts_step_slow_transformer(struct arktts_context* ctx, const float* single_embed, int pos,
                                           int* out_vocab) {
    if (!ctx || !single_embed || pos < 0)
        return nullptr;
    const int dim = ctx->hp.dim;
    const int vocab_size = ctx->hp.vocab_size;
    if (out_vocab)
        *out_vocab = vocab_size;

    const int n_head = ctx->hp.n_head;
    const int n_local_heads = ctx->hp.n_local_heads;
    const int head_dim = ctx->hp.head_dim;
    const int q_dim = n_head * head_dim;
    const int kv_dim = n_local_heads * head_dim;
    const int total_dim = q_dim + 2 * kv_dim;
    const size_t esz = sizeof(float);
    const int grp = n_head / n_local_heads;

    if (pos >= ctx->max_seq_len) {
        int new_max = std::max(pos + 512, ctx->max_seq_len * 2);
        for (int l = 0; l < (int)ctx->hp.n_layer; l++) {
            ctx->slow_kv_k[l].resize((size_t)new_max * kv_dim, 0.0f);
            ctx->slow_kv_v[l].resize((size_t)new_max * kv_dim, 0.0f);
        }
        ctx->max_seq_len = new_max;
    }

    size_t mem_size = (size_t)4 * 1024 * 1024;
    ggml_init_params gip = {mem_size, nullptr, true};
    ggml_context* gctx = ggml_init(gip);
    if (!gctx)
        return nullptr;

    ggml_tensor* cur_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, dim, 1);
    ggml_set_input(cur_in);
    ggml_tensor* cur = cur_in;
    ggml_tensor* pos_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
    ggml_set_input(pos_ids);

    std::vector<ggml_tensor*> k_step_saved(ctx->hp.n_layer);
    std::vector<ggml_tensor*> v_step_saved(ctx->hp.n_layer);
    std::vector<ggml_tensor*> k_past_saved(ctx->hp.n_layer, nullptr);
    std::vector<ggml_tensor*> v_past_saved(ctx->hp.n_layer, nullptr);

    for (int l = 0; l < (int)ctx->hp.n_layer; l++) {
        char name[128];
        snprintf(name, sizeof(name), "layers.%d.attention_norm.weight", l);
        ggml_tensor* attn_norm_w = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.attention.wqkv.weight", l);
        ggml_tensor* wqkv = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.attention.wqkv.bias", l);
        ggml_tensor* wqkv_b = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.attention.wo.weight", l);
        ggml_tensor* wo = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.ffn_norm.weight", l);
        ggml_tensor* ffn_norm_w = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.feed_forward.w1.weight", l);
        ggml_tensor* w1 = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.feed_forward.w2.weight", l);
        ggml_tensor* w2 = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "layers.%d.feed_forward.w3.weight", l);
        ggml_tensor* w3 = get_tensor(ctx, name);

        ggml_tensor* an = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
        if (attn_norm_w)
            an = ggml_mul(gctx, an, attn_norm_w);

        ggml_tensor* qkv = ggml_mul_mat(gctx, wqkv, an);
        if (wqkv_b)
            qkv = ggml_add(gctx, qkv, wqkv_b);

        ggml_tensor* q = ggml_cont(gctx, ggml_view_2d(gctx, qkv, q_dim, 1, total_dim * esz, 0));
        ggml_tensor* k_new = ggml_cont(gctx, ggml_view_2d(gctx, qkv, kv_dim, 1, total_dim * esz, q_dim * esz));
        ggml_tensor* v_new =
            ggml_cont(gctx, ggml_view_2d(gctx, qkv, kv_dim, 1, total_dim * esz, (q_dim + kv_dim) * esz));

        q = ggml_reshape_3d(gctx, q, head_dim, n_head, 1);
        k_new = ggml_reshape_3d(gctx, k_new, head_dim, n_local_heads, 1);
        v_new = ggml_reshape_3d(gctx, v_new, head_dim, n_local_heads, 1);

        q = ggml_rope_ext(gctx, q, pos_ids, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, ctx->hp.rope_theta, 1.0f, 0.0f,
                          1.0f, 0.0f, 0.0f);
        k_new = ggml_rope_ext(gctx, k_new, pos_ids, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, ctx->hp.rope_theta,
                              1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // Keep the new cache entries live through the post-compute readback.
        ggml_set_output(k_new);
        ggml_set_output(v_new);
        k_step_saved[l] = k_new;
        v_step_saved[l] = v_new;

        ggml_tensor* k_all = k_new;
        ggml_tensor* v_all = v_new;
        if (pos > 0) {
            ggml_tensor* k_past = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_local_heads, pos);
            ggml_set_input(k_past);
            ggml_tensor* v_past = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_local_heads, pos);
            ggml_set_input(v_past);
            k_past_saved[l] = k_past;
            v_past_saved[l] = v_past;

            k_all = ggml_concat(gctx, k_past, k_new, 2);
            v_all = ggml_concat(gctx, v_past, v_new, 2);
        }

        const int total_len = pos + 1;
        if (grp > 1) {
            ggml_tensor* K4 = ggml_reshape_4d(gctx, k_all, head_dim, 1, n_local_heads, total_len);
            ggml_tensor* V4 = ggml_reshape_4d(gctx, v_all, head_dim, 1, n_local_heads, total_len);
            K4 = ggml_repeat_4d(gctx, K4, head_dim, grp, n_local_heads, total_len);
            V4 = ggml_repeat_4d(gctx, V4, head_dim, grp, n_local_heads, total_len);
            k_all = ggml_cont(gctx, ggml_reshape_3d(gctx, K4, head_dim, n_head, total_len));
            v_all = ggml_cont(gctx, ggml_reshape_3d(gctx, V4, head_dim, n_head, total_len));
        }

        q = ggml_permute(gctx, q, 0, 2, 1, 3);
        k_all = ggml_permute(gctx, k_all, 0, 2, 1, 3);
        v_all = ggml_permute(gctx, v_all, 0, 2, 1, 3);

        ggml_tensor* attn =
            core_sdpa::attn(gctx, q, k_all, v_all, nullptr, dim, 1, 1.0f / sqrtf((float)head_dim), false);
        ggml_tensor* attn_out = ggml_mul_mat(gctx, wo, attn);
        cur = ggml_add(gctx, cur, attn_out);

        ggml_tensor* fn = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
        if (ffn_norm_w)
            fn = ggml_mul(gctx, fn, ffn_norm_w);

        ggml_tensor* mlp = core_ffn::swiglu(gctx, fn, w1, w3, w2);
        cur = ggml_add(gctx, cur, mlp);
    }

    ggml_tensor* norm_w = get_tensor(ctx, "norm.weight");
    cur = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
    if (norm_w)
        cur = ggml_mul(gctx, cur, norm_w);

    ggml_tensor* last_hidden = cur;
    ggml_set_output(last_hidden);
    ggml_tensor* emb_w = get_tensor(ctx, "embeddings.weight");
    ggml_tensor* logits = ggml_mul_mat(gctx, emb_w, last_hidden);

    ggml_cgraph* gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, logits);
    ggml_build_forward_expand(gf, last_hidden);
    for (int l = 0; l < (int)ctx->hp.n_layer; l++) {
        ggml_build_forward_expand(gf, k_step_saved[l]);
        ggml_build_forward_expand(gf, v_step_saved[l]);
    }

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
        if (alloc)
            ggml_gallocr_free(alloc);
        ggml_free(gctx);
        return nullptr;
    }

    ggml_backend_tensor_set(cur_in, single_embed, 0, (size_t)dim * sizeof(float));
    int32_t pos_val = pos;
    ggml_backend_tensor_set(pos_ids, &pos_val, 0, sizeof(int32_t));
    if (pos > 0) {
        for (int l = 0; l < (int)ctx->hp.n_layer; l++) {
            if (k_past_saved[l]) {
                ggml_backend_tensor_set(k_past_saved[l], ctx->slow_kv_k[l].data(), 0,
                                        (size_t)pos * kv_dim * sizeof(float));
            }
            if (v_past_saved[l]) {
                ggml_backend_tensor_set(v_past_saved[l], ctx->slow_kv_v[l].data(), 0,
                                        (size_t)pos * kv_dim * sizeof(float));
            }
        }
    }

    if (core_cpu_backend::is_cpu(ctx->backend)) {
        core_cpu_backend::set_n_threads(ctx->backend, ctx->params.n_threads);
    }
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "arktts: slow step compute failed\n");
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        return nullptr;
    }

    for (int l = 0; l < (int)ctx->hp.n_layer; l++) {
        ggml_backend_tensor_get(k_step_saved[l], ctx->slow_kv_k[l].data() + (size_t)pos * kv_dim, 0,
                                (size_t)kv_dim * sizeof(float));
        ggml_backend_tensor_get(v_step_saved[l], ctx->slow_kv_v[l].data() + (size_t)pos * kv_dim, 0,
                                (size_t)kv_dim * sizeof(float));
    }

    ctx->last_slow_normed.resize(dim);
    ggml_backend_tensor_get(last_hidden, ctx->last_slow_normed.data(), 0, (size_t)dim * sizeof(float));

    float* out = (float*)malloc(vocab_size * sizeof(float));
    if (out) {
        ggml_backend_tensor_get(logits, out, 0, (size_t)vocab_size * sizeof(float));
    }
    ggml_gallocr_free(alloc);
    ggml_free(gctx);
    return out;
}

// One decoder stack for arktts_step_views: the slow transformer, or the fast one that writes a frame's codebooks.
struct arktts_stack {
    const char* prefix;
    int n_layer, dim, n_head, n_kv_head, head_dim;
    bool qkv_bias;
    const char* norm;
    const char* head;       // output matrix
    int64_t row_lo, row_hi; // its rows to score, [row_lo, row_hi)
};

static arktts_stack arktts_slow_stack(const arktts_context* ctx) {
    const arktts_hparams& hp = ctx->hp;
    // The sampler reads the semantic tokens and the end token only.
    int64_t lo = std::min<int64_t>(ARKTTS_EOS_ID, hp.semantic_begin_id);
    int64_t hi = std::min<int64_t>(std::max<int64_t>(ARKTTS_EOS_ID, hp.semantic_end_id) + 1, hp.vocab_size);
    if (lo >= hi) {
        lo = 0;
        hi = hp.vocab_size;
    }
    return {"layers.",
            (int)hp.n_layer,
            (int)hp.dim,
            (int)hp.n_head,
            (int)hp.n_local_heads,
            (int)hp.head_dim,
            true,
            "norm.weight",
            "embeddings.weight",
            lo,
            hi};
}

static arktts_stack arktts_fast_stack(const arktts_context* ctx) {
    const arktts_hparams& hp = ctx->hp;
    return {"fast_layers.",
            (int)hp.n_fast_layer,
            (int)hp.fast_dim,
            (int)hp.fast_n_head,
            (int)hp.fast_n_local_heads,
            (int)hp.fast_head_dim,
            false,
            "fast_norm.weight",
            "fast_output.weight",
            0,
            (int64_t)hp.codebook_size};
}

static bool arktts_views_init(arktts_context* ctx, const arktts_stack& s, core_attn::DecoderKvViews& views,
                              int max_steps) {
    if (!views.self_k.empty() && views.self_k[0]->ne[1] >= max_steps)
        return true;
    return views.init(ctx->backend, s.n_layer, s.head_dim, s.n_head, s.n_kv_head, max_steps, /*T_enc=*/0, GGML_TYPE_F32,
                      /*B=*/1, 1.0f / sqrtf((float)s.head_dim));
}

// Runs one position through a stack whose cache holds positions 0..pos-1. `hidden` (dim) and `logits`
// (row_hi - row_lo) are optional.
static bool arktts_step_views(arktts_context* ctx, const arktts_stack& s, core_attn::DecoderKvViews& views, int pos,
                              const float* embed, float* hidden, float* logits) {
    GGML_ASSERT((int)views.self_k.size() == s.n_layer && pos < views.self_k[0]->ne[1]);
    const int q_dim = s.n_head * s.head_dim, kv_dim = s.n_kv_head * s.head_dim;
    const size_t esz = sizeof(float);
    ggml_context* gctx = ggml_init({(size_t)2 * 1024 * 1024, nullptr, true});
    if (!gctx)
        return false;
    ggml_tensor* cur_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, s.dim, 1);
    ggml_set_input(cur_in);
    ggml_tensor* pos_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
    ggml_set_input(pos_ids);

    ggml_tensor* cur = cur_in;
    for (int l = 0; l < s.n_layer; l++) {
        const std::string p = s.prefix + std::to_string(l) + ".";
        ggml_tensor* an = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
        if (ggml_tensor* w = get_tensor(ctx, p + "attention_norm.weight"))
            an = ggml_mul(gctx, an, w);
        ggml_tensor* qkv = ggml_mul_mat(gctx, get_tensor(ctx, p + "attention.wqkv.weight"), an);
        ggml_tensor* bias = s.qkv_bias ? get_tensor(ctx, p + "attention.wqkv.bias") : nullptr;
        if (bias)
            qkv = ggml_add(gctx, qkv, bias);
        ggml_tensor* q = ggml_view_3d(gctx, qkv, s.head_dim, s.n_head, 1, s.head_dim * esz, q_dim * esz, 0);
        ggml_tensor* k =
            ggml_view_3d(gctx, qkv, s.head_dim, s.n_kv_head, 1, s.head_dim * esz, kv_dim * esz, q_dim * esz);
        ggml_tensor* v = ggml_view_1d(gctx, qkv, kv_dim, (q_dim + kv_dim) * esz);
        q = ggml_rope_ext(gctx, q, pos_ids, nullptr, s.head_dim, GGML_ROPE_TYPE_NORMAL, 0, ctx->hp.rope_theta, 1.0f,
                          0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(gctx, k, pos_ids, nullptr, s.head_dim, GGML_ROPE_TYPE_NORMAL, 0, ctx->hp.rope_theta, 1.0f,
                          0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor* attn = views.self_attend(gctx, l, pos, q, k, v);
        cur = ggml_add(gctx, cur, ggml_mul_mat(gctx, get_tensor(ctx, p + "attention.wo.weight"), attn));

        ggml_tensor* fn = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
        if (ggml_tensor* w = get_tensor(ctx, p + "ffn_norm.weight"))
            fn = ggml_mul(gctx, fn, w);
        cur = ggml_add(gctx, cur,
                       core_ffn::swiglu(gctx, fn, get_tensor(ctx, p + "feed_forward.w1.weight"),
                                        get_tensor(ctx, p + "feed_forward.w3.weight"),
                                        get_tensor(ctx, p + "feed_forward.w2.weight")));
    }
    cur = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
    if (ggml_tensor* w = get_tensor(ctx, s.norm))
        cur = ggml_mul(gctx, cur, w);
    ggml_set_output(cur);

    ggml_cgraph* gf = ggml_new_graph(gctx);
    views.expand_writes(gf);
    ggml_build_forward_expand(gf, cur);
    ggml_tensor* out = nullptr;
    if (logits) {
        ggml_tensor* head = get_tensor(ctx, s.head);
        head = ggml_view_2d(gctx, head, head->ne[0], s.row_hi - s.row_lo, head->nb[1], s.row_lo * head->nb[1]);
        out = ggml_mul_mat(gctx, head, cur);
        ggml_build_forward_expand(gf, out);
    }

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    bool ok = alloc && ggml_gallocr_alloc_graph(alloc, gf);
    if (ok) {
        const int32_t pos_val = pos;
        ggml_backend_tensor_set(cur_in, embed, 0, s.dim * esz);
        ggml_backend_tensor_set(pos_ids, &pos_val, 0, sizeof(pos_val));
        if (core_cpu_backend::is_cpu(ctx->backend))
            core_cpu_backend::set_n_threads(ctx->backend, ctx->params.n_threads);
        ok = ggml_backend_graph_compute(ctx->backend, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok && hidden)
        ggml_backend_tensor_get(cur, hidden, 0, s.dim * esz);
    if (ok && logits)
        ggml_backend_tensor_get(out, logits, 0, (size_t)(s.row_hi - s.row_lo) * esz);
    if (alloc)
        ggml_gallocr_free(alloc);
    ggml_free(gctx);
    return ok;
}

// arktts_step_slow_transformer over the in-place cache, which the prefill's host copy seeds when it is empty.
// Tokens outside the sampler's range score -inf.
static float* arktts_step_slow_views(arktts_context* ctx, const float* single_embed, int pos, int max_steps) {
    const arktts_stack s = arktts_slow_stack(ctx);
    if (ctx->slow_views.self_k.empty()) {
        if (!arktts_views_init(ctx, s, ctx->slow_views, std::max(max_steps, pos + 1)))
            return nullptr;
        for (int l = 0; l < s.n_layer; l++)
            ctx->slow_views.set_self(l, ctx->slow_kv_k[l].data(), ctx->slow_kv_v[l].data(), pos);
    }
    float* out = (float*)malloc((size_t)ctx->hp.vocab_size * sizeof(float));
    if (!out)
        return nullptr;
    std::fill(out, out + ctx->hp.vocab_size, -INFINITY);
    ctx->last_slow_normed.resize(s.dim);
    if (!arktts_step_views(ctx, s, ctx->slow_views, pos, single_embed, ctx->last_slow_normed.data(), out + s.row_lo)) {
        fprintf(stderr, "arktts: slow step compute failed\n");
        free(out);
        return nullptr;
    }
    return out;
}

// The codebooks 1.. of one frame, one position at a time over a cache.
static int arktts_run_fast_views(arktts_context* ctx, const float* h0, int32_t* out_codebooks) {
    const arktts_stack s = arktts_fast_stack(ctx);
    const int n_cb = ctx->hp.num_codebooks;
    if (!arktts_views_init(ctx, s, ctx->fast_views, n_cb))
        return -1;
    ggml_tensor* fast_emb_w = get_tensor(ctx, "fast_embeddings.weight");
    std::vector<float> embed(h0, h0 + s.dim), logits((size_t)s.row_hi);
    for (int pos = 0; pos < n_cb; pos++) {
        if (pos > 0)
            dequant_row(fast_emb_w, out_codebooks[pos - 1], embed.data());
        if (!arktts_step_views(ctx, s, ctx->fast_views, pos, embed.data(), nullptr, pos > 0 ? logits.data() : nullptr))
            return -1;
        if (pos > 0)
            out_codebooks[pos] = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    return 0;
}

// The same by running the whole prefix again for each codebook.
static int arktts_run_fast_recompute(arktts_context* ctx, const float* h0, int32_t* out_codebooks) {
    const int dim = ctx->hp.fast_dim;
    const int n_cb = ctx->hp.num_codebooks;
    ggml_tensor* fast_emb_w = get_tensor(ctx, "fast_embeddings.weight");
    ggml_tensor* fast_norm_w = get_tensor(ctx, "fast_norm.weight");
    ggml_tensor* fast_out_w = get_tensor(ctx, "fast_output.weight");

    // Fast subnetwork autoregressive generation across 10 steps (seq_len <= 10)
    for (int pos = 1; pos < n_cb; pos++) {
        int seq_len = pos + 1;
        size_t mem_size = (size_t)8 * 1024 * 1024 + (size_t)seq_len * 64 * 1024;
        ggml_init_params gip = {mem_size, nullptr, true};
        ggml_context* gctx = ggml_init(gip);
        if (!gctx)
            return -1;

        ggml_tensor* cur_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, dim, seq_len);
        ggml_set_input(cur_in);
        ggml_tensor* cur = cur_in;

        ggml_tensor* pos_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, seq_len);
        ggml_set_input(pos_ids);

        ggml_tensor* mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, seq_len, seq_len);
        ggml_set_input(mask);

        const int n_head = ctx->hp.fast_n_head;
        const int n_local_heads = ctx->hp.fast_n_local_heads;
        const int head_dim = ctx->hp.fast_head_dim;
        const int q_dim = n_head * head_dim;
        const int kv_dim = n_local_heads * head_dim;
        const int total_dim = q_dim + 2 * kv_dim;
        const size_t esz = sizeof(float);

        for (int l = 0; l < (int)ctx->hp.n_fast_layer; l++) {
            char name[128];
            snprintf(name, sizeof(name), "fast_layers.%d.attention_norm.weight", l);
            ggml_tensor* attn_norm_w = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "fast_layers.%d.attention.wqkv.weight", l);
            ggml_tensor* wqkv = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "fast_layers.%d.attention.wo.weight", l);
            ggml_tensor* wo = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "fast_layers.%d.ffn_norm.weight", l);
            ggml_tensor* ffn_norm_w = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "fast_layers.%d.feed_forward.w1.weight", l);
            ggml_tensor* w1 = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "fast_layers.%d.feed_forward.w2.weight", l);
            ggml_tensor* w2 = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "fast_layers.%d.feed_forward.w3.weight", l);
            ggml_tensor* w3 = get_tensor(ctx, name);

            ggml_tensor* an = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
            if (attn_norm_w)
                an = ggml_mul(gctx, an, attn_norm_w);

            ggml_tensor* qkv = ggml_mul_mat(gctx, wqkv, an);

            ggml_tensor* q = ggml_cont(gctx, ggml_view_2d(gctx, qkv, q_dim, seq_len, total_dim * esz, 0));
            ggml_tensor* k = ggml_cont(gctx, ggml_view_2d(gctx, qkv, kv_dim, seq_len, total_dim * esz, q_dim * esz));
            ggml_tensor* v =
                ggml_cont(gctx, ggml_view_2d(gctx, qkv, kv_dim, seq_len, total_dim * esz, (q_dim + kv_dim) * esz));

            q = ggml_reshape_3d(gctx, q, head_dim, n_head, seq_len);
            k = ggml_reshape_3d(gctx, k, head_dim, n_local_heads, seq_len);
            v = ggml_reshape_3d(gctx, v, head_dim, n_local_heads, seq_len);

            q = ggml_rope_ext(gctx, q, pos_ids, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, ctx->hp.rope_theta, 1.0f,
                              0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, pos_ids, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, ctx->hp.rope_theta, 1.0f,
                              0.0f, 1.0f, 0.0f, 0.0f);

            const int grp = n_head / n_local_heads;
            if (grp > 1) {
                ggml_tensor* K4 = ggml_reshape_4d(gctx, k, head_dim, 1, n_local_heads, seq_len);
                ggml_tensor* V4 = ggml_reshape_4d(gctx, v, head_dim, 1, n_local_heads, seq_len);
                K4 = ggml_repeat_4d(gctx, K4, head_dim, grp, n_local_heads, seq_len);
                V4 = ggml_repeat_4d(gctx, V4, head_dim, grp, n_local_heads, seq_len);
                k = ggml_cont(gctx, ggml_reshape_3d(gctx, K4, head_dim, n_head, seq_len));
                v = ggml_cont(gctx, ggml_reshape_3d(gctx, V4, head_dim, n_head, seq_len));
            }

            q = ggml_permute(gctx, q, 0, 2, 1, 3);
            k = ggml_permute(gctx, k, 0, 2, 1, 3);
            v = ggml_permute(gctx, v, 0, 2, 1, 3);

            ggml_tensor* attn =
                core_sdpa::attn(gctx, q, k, v, mask, dim, seq_len, 1.0f / sqrtf((float)head_dim), false);
            ggml_tensor* attn_out = ggml_mul_mat(gctx, wo, attn);
            cur = ggml_add(gctx, cur, attn_out);

            ggml_tensor* fn = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
            if (ffn_norm_w)
                fn = ggml_mul(gctx, fn, ffn_norm_w);

            ggml_tensor* mlp = core_ffn::swiglu(gctx, fn, w1, w3, w2);
            cur = ggml_add(gctx, cur, mlp);
        }

        cur = ggml_rms_norm(gctx, cur, ctx->hp.norm_eps);
        if (fast_norm_w)
            cur = ggml_mul(gctx, cur, fast_norm_w);

        ggml_tensor* last_cur = ggml_view_1d(gctx, cur, dim, (size_t)pos * dim * sizeof(float));
        ggml_tensor* logits = ggml_mul_mat(gctx, fast_out_w, last_cur);

        ggml_cgraph* gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, logits);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
            if (alloc)
                ggml_gallocr_free(alloc);
            ggml_free(gctx);
            return -1;
        }

        std::vector<float> cur_data((size_t)seq_len * dim);
        memcpy(cur_data.data(), h0, dim * sizeof(float));
        for (int p = 1; p <= pos; p++) {
            int32_t prev_code = out_codebooks[p - 1];
            dequant_row(fast_emb_w, prev_code, cur_data.data() + (size_t)p * dim);
        }
        ggml_backend_tensor_set(cur_in, cur_data.data(), 0, (size_t)seq_len * dim * sizeof(float));

        std::vector<int32_t> pos_data(seq_len);
        for (int i = 0; i < seq_len; i++)
            pos_data[i] = i;
        ggml_backend_tensor_set(pos_ids, pos_data.data(), 0, (size_t)seq_len * sizeof(int32_t));

        std::vector<float> mask_data((size_t)seq_len * seq_len);
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < seq_len; j++) {
                mask_data[i * seq_len + j] = (j <= i) ? 0.0f : -1e9f;
            }
        }
        ggml_backend_tensor_set(mask, mask_data.data(), 0, (size_t)seq_len * seq_len * sizeof(float));

        if (core_cpu_backend::is_cpu(ctx->backend)) {
            core_cpu_backend::set_n_threads(ctx->backend, ctx->params.n_threads);
        }
        if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_gallocr_free(alloc);
            ggml_free(gctx);
            return -1;
        }

        std::vector<float> logit_data(ctx->hp.codebook_size);
        ggml_backend_tensor_get(logits, logit_data.data(), 0, (size_t)ctx->hp.codebook_size * sizeof(float));

        int best_idx = 0;
        float best_val = logit_data[0];
        for (int i = 1; i < (int)ctx->hp.codebook_size; i++) {
            if (logit_data[i] > best_val) {
                best_val = logit_data[i];
                best_idx = i;
            }
        }
        out_codebooks[pos] = best_idx;

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
    }
    return 0;
}

int arktts_run_fast_subnetwork(struct arktts_context* ctx, const float* slow_hidden, int32_t semantic_code,
                               int32_t* out_codebooks) {
    if (!ctx || !out_codebooks)
        return -1;

    // Codebook 0 is direct semantic offset
    int32_t c0 = semantic_code - (int32_t)ctx->hp.semantic_begin_id;
    if (c0 < 0 || c0 >= (int32_t)ctx->hp.codebook_size) {
        c0 = std::clamp(c0, 0, (int32_t)ctx->hp.codebook_size - 1);
    }
    out_codebooks[0] = c0;

    const float* h0 = slow_hidden ? slow_hidden : ctx->last_slow_normed.data();
    if (!h0 || ctx->last_slow_normed.empty())
        return -1;

    ggml_tensor* fast_emb_w = get_tensor(ctx, "fast_embeddings.weight");
    ggml_tensor* fast_norm_w = get_tensor(ctx, "fast_norm.weight");
    ggml_tensor* fast_out_w = get_tensor(ctx, "fast_output.weight");
    if (!fast_emb_w || !fast_norm_w || !fast_out_w)
        return -1;

    return core_attn::view_kv_enabled(ctx->backend, nullptr, false) ? arktts_run_fast_views(ctx, h0, out_codebooks)
                                                                    : arktts_run_fast_recompute(ctx, h0, out_codebooks);
}

static inline ggml_tensor* causal_conv1d(ggml_context* ctx, core_cpu_conv1d::PackedConvs& convs, ggml_tensor* x,
                                         ggml_tensor* w, ggml_tensor* b, int K, int dil = 1) {
    if (ggml_tensor* y = convs.conv1d_causal(ctx, x, w, b, dil))
        return y;
    if (K == 1) {
        // FASTCONV: k=1 conv is pure channel matmul on (Cin, T) -> (Cout, T)
        const int Cin = (int)w->ne[1];
        const int Cout = (int)w->ne[2];
        ggml_tensor* w2 = ggml_reshape_2d(ctx, w, Cin, Cout);
        ggml_tensor* y = ggml_mul_mat(ctx, w2, x);
        if (b) {
            y = ggml_add(ctx, y, b);
        }
        return y;
    }
    const int pad_left = (K - 1) * dil;
    ggml_tensor* xT = ggml_cont(ctx, ggml_transpose(ctx, x)); // (T, Cin)
    if (pad_left > 0) {
        xT = ggml_pad_ext(ctx, xT, pad_left, 0, 0, 0, 0, 0, 0, 0);
    }
    ggml_tensor* y = ggml_conv_1d(ctx, w, xT, /*stride=*/1, /*padding=*/0, dil); // (T, Cout)
    const int Cout = (int)w->ne[2];
    const int T_out = (int)x->ne[1];
    y = ggml_reshape_2d(ctx, y, T_out, Cout);
    y = ggml_cont(ctx, ggml_transpose(ctx, y)); // (Cout, T)
    if (b) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}

static inline ggml_tensor* causal_conv1d_dw(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int K,
                                            int dil = 1) {
    if (core_cpu_convnext::dw_conv_supported(w, b))
        return core_cpu_convnext::causal_dw_conv(ctx, x, w, b, dil);
    const int pad_left = (K - 1) * dil;
    ggml_tensor* xT = ggml_cont(ctx, ggml_transpose(ctx, x)); // (T, C)
    if (pad_left > 0) {
        xT = ggml_pad_ext(ctx, xT, pad_left, 0, 0, 0, 0, 0, 0, 0);
    }
    ggml_tensor* y = ggml_conv_1d_dw(ctx, w, xT, /*stride=*/1, /*padding=*/0, dil);
    const int C = (int)w->ne[2];
    const int T_out = (int)x->ne[1];
    y = ggml_reshape_2d(ctx, y, T_out, C);
    y = ggml_cont(ctx, ggml_transpose(ctx, y)); // (C, T)
    if (b) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}

// `name` + "weight" / "bias". Uses the permuted weight of arktts_permute_upsamplers when there is one.
static ggml_tensor* causal_convt1d(ggml_context* gctx, arktts_context* ctx, ggml_tensor* x, const std::string& name,
                                   int stride) {
    ggml_tensor* w = get_tensor(ctx, name + "weight");
    ggml_tensor* b = get_tensor(ctx, name + "bias");
    const int K = (int)w->ne[0];
    if (ctx->convs.can_transpose(w, stride))
        return ctx->convs.conv_transpose_1d(gctx, x, w, b, stride, /*crop_left=*/0, /*crop_right=*/K - stride);
    const auto perm = ctx->up_perm.find(name);
    if (perm != ctx->up_perm.end())
        return core_convt::convt1d_causal_decomp(gctx, x, perm->second, b, stride, K);
    return core_convt::convt1d_crop(gctx, x, w, b, stride, /*crop_left=*/0, /*crop_right=*/K - stride);
}

// The vocoder's transposed convolutions as matrix products, which take a permuted copy of the weights. Made on the
// first decode; without memory for it the plain convolution runs instead.
static void arktts_permute_upsamplers(arktts_context* ctx) {
    if (ctx->up_perm_tried || ctx->convs.usable())
        return;
    ctx->up_perm_tried = true;
    std::vector<std::string> names;
    for (int s = 0; s < 2; s++)
        names.push_back("codec.quantizer.upsample." + std::to_string(s) + ".0.conv.");
    for (int b = 1; b <= 4; b++)
        names.push_back("codec.decoder.model." + std::to_string(b) + ".block.1.conv.");
    std::vector<ggml_tensor*> src, dst(names.size(), nullptr);
    std::vector<ggml_tensor**> dst_ptrs;
    for (size_t i = 0; i < names.size(); i++) {
        src.push_back(get_tensor(ctx, names[i] + "weight"));
        dst_ptrs.push_back(&dst[i]);
    }
    if (!core_convt::permute_convt1d_weights_batch(src.data(), dst_ptrs.data(), (int)names.size(), ctx->backend_cpu,
                                                   &ctx->up_perm_ctx, &ctx->up_perm_buf))
        return;
    for (size_t i = 0; i < names.size(); i++)
        if (dst[i])
            ctx->up_perm[names[i]] = dst[i];
}

static inline ggml_tensor* arktts_res_unit(ggml_context* ctx, core_cpu_conv1d::PackedConvs& convs, ggml_tensor* x,
                                           ggml_tensor* a0, ggml_tensor* c0_w, ggml_tensor* c0_b, ggml_tensor* a1,
                                           ggml_tensor* c1_w, ggml_tensor* c1_b, int dil) {
    ggml_tensor* y = core_cpu_snake::snake_alpha(ctx, x, a0);
    y = causal_conv1d(ctx, convs, y, c0_w, c0_b, 7, dil);
    y = core_cpu_snake::snake_alpha(ctx, y, a1);
    y = causal_conv1d(ctx, convs, y, c1_w, c1_b, 1, 1);
    return ggml_add(ctx, x, y);
}

static inline ggml_tensor* arktts_convnext(ggml_context* ctx, ggml_tensor* x, ggml_tensor* dw_w, ggml_tensor* dw_b,
                                           ggml_tensor* norm_w, ggml_tensor* norm_b, ggml_tensor* pw1_w,
                                           ggml_tensor* pw1_b, ggml_tensor* pw2_w, ggml_tensor* pw2_b,
                                           ggml_tensor* gamma) {
    ggml_tensor* res = x;
    ggml_tensor* y = causal_conv1d_dw(ctx, x, dw_w, dw_b, 7, 1);
    // LayerNorm over channel dimension (ne[0] = 1024)
    y = ggml_norm(ctx, y, 1e-6f);
    if (norm_w)
        y = ggml_mul(ctx, y, norm_w);
    if (norm_b)
        y = ggml_add(ctx, y, norm_b);

    // pw1: 1024 -> 4096
    y = ggml_mul_mat(ctx, pw1_w, y);
    if (pw1_b)
        y = ggml_add(ctx, y, pw1_b);
    y = ggml_gelu(ctx, y);

    // pw2: 4096 -> 1024
    y = ggml_mul_mat(ctx, pw2_w, y);
    if (pw2_b)
        y = ggml_add(ctx, y, pw2_b);

    // gamma scale
    if (gamma)
        y = ggml_mul(ctx, y, gamma);
    return ggml_add(ctx, res, y);
}

// The input tensors of a codec graph and their data, which is copied in once the graph has memory.
struct arktts_codec_inputs {
    std::vector<std::pair<ggml_tensor*, std::vector<char>>> list;

    template <typename T>
    ggml_tensor* add(ggml_context* gctx, ggml_type type, const std::vector<T>& data, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor* t = ggml_new_tensor_2d(gctx, type, ne0, ne1);
        GGML_ASSERT(ggml_nbytes(t) == data.size() * sizeof(T));
        ggml_set_input(t);
        const char* bytes = (const char*)data.data();
        list.emplace_back(t, std::vector<char>(bytes, bytes + ggml_nbytes(t)));
        return t;
    }
};

// codes: (n_frames, n_codebooks).
static ggml_tensor* build_quant_sum(ggml_context* gctx, arktts_context* ctx, arktts_codec_inputs& inputs,
                                    const int32_t* codes, int n_codebooks, int n_frames) {
    ggml_tensor* quant_sum = nullptr;
    for (int k = 0; k < n_codebooks; k++) {
        ggml_tensor* cb_w = nullptr;
        ggml_tensor* proj_w = nullptr;
        ggml_tensor* proj_b = nullptr;
        if (k == 0) {
            cb_w = get_tensor(ctx, "codec.quantizer.semantic_quantizer.quantizers.0.codebook.weight");
            proj_w = get_tensor(ctx, "codec.quantizer.semantic_quantizer.quantizers.0.out_proj.weight");
            proj_b = get_tensor(ctx, "codec.quantizer.semantic_quantizer.quantizers.0.out_proj.bias");
        } else {
            char name[128];
            snprintf(name, sizeof(name), "codec.quantizer.quantizer.quantizers.%d.codebook.weight", k - 1);
            cb_w = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "codec.quantizer.quantizer.quantizers.%d.out_proj.weight", k - 1);
            proj_w = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "codec.quantizer.quantizer.quantizers.%d.out_proj.bias", k - 1);
            proj_b = get_tensor(ctx, name);
        }
        if (!cb_w || !proj_w)
            continue;

        std::vector<int32_t> cdata(n_frames);
        int32_t max_c = (int32_t)cb_w->ne[1] - 1;
        for (int t = 0; t < n_frames; t++) {
            int32_t c = codes[k * n_frames + t];
            cdata[t] = std::clamp(c, 0, max_c);
        }
        ggml_tensor* code_ids = inputs.add(gctx, GGML_TYPE_I32, cdata, n_frames);
        ggml_tensor* z = ggml_get_rows(gctx, cb_w, code_ids); // [8, n_frames]
        z = ggml_cast(gctx, z, GGML_TYPE_F32);
        ggml_tensor* w2d = ggml_reshape_2d(gctx, proj_w, 8, 1024);
        ggml_tensor* out_k = ggml_mul_mat(gctx, w2d, z); // [1024, n_frames]
        if (proj_b)
            out_k = ggml_add(gctx, out_k, proj_b);
        quant_sum = quant_sum ? ggml_add(gctx, quant_sum, out_k) : out_k;
    }
    return quant_sum;
}

static constexpr int ARKTTS_POST_WINDOW = 128; // frames each layer of the post module attends to, itself included
static constexpr int ARKTTS_POST_LAYERS = 8;

static ggml_tensor* build_post_module(ggml_context* gctx, arktts_context* ctx, arktts_codec_inputs& inputs,
                                      ggml_tensor* cur, int n_frames) {
    std::vector<int32_t> pos_data(n_frames);
    for (int i = 0; i < n_frames; i++) {
        pos_data[i] = i;
    }

    ggml_tensor* pos_ids = inputs.add(gctx, GGML_TYPE_I32, pos_data, n_frames);

    std::vector<float> mask_data((size_t)n_frames * n_frames);
    for (int i = 0; i < n_frames; i++) {
        for (int j = 0; j < n_frames; j++) {
            mask_data[(size_t)i * n_frames + j] = (j <= i && (i - j < ARKTTS_POST_WINDOW)) ? 0.0f : -1e9f;
        }
    }
    ggml_tensor* mask = inputs.add(gctx, GGML_TYPE_F32, mask_data, n_frames, n_frames);

    for (int l = 0; l < ARKTTS_POST_LAYERS; l++) {
        char name[128];
        snprintf(name, sizeof(name), "codec.quantizer.post_module.layers.%d.attention_norm.weight", l);
        ggml_tensor* attn_norm_w = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.post_module.layers.%d.attention.wqkv.weight", l);
        ggml_tensor* wqkv = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.post_module.layers.%d.attention.wo.weight", l);
        ggml_tensor* wo = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.post_module.layers.%d.attention_layer_scale.gamma", l);
        ggml_tensor* attn_scale = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.post_module.layers.%d.ffn_norm.weight", l);
        ggml_tensor* ffn_norm_w = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.post_module.layers.%d.feed_forward.w1.weight", l);
        ggml_tensor* w1 = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.post_module.layers.%d.feed_forward.w2.weight", l);
        ggml_tensor* w2 = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.post_module.layers.%d.feed_forward.w3.weight", l);
        ggml_tensor* w3 = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.post_module.layers.%d.ffn_layer_scale.gamma", l);
        ggml_tensor* ffn_scale = get_tensor(ctx, name);

        ggml_tensor* an = ggml_rms_norm(gctx, cur, 1e-5f);
        if (attn_norm_w)
            an = ggml_mul(gctx, an, attn_norm_w);

        ggml_tensor* qkv = ggml_mul_mat(gctx, wqkv, an);
        ggml_tensor* q = ggml_view_2d(gctx, qkv, 1024, n_frames, qkv->nb[1], 0);
        ggml_tensor* k = ggml_view_2d(gctx, qkv, 512, n_frames, qkv->nb[1], 1024 * sizeof(float));
        ggml_tensor* v = ggml_view_2d(gctx, qkv, 512, n_frames, qkv->nb[1], (1024 + 512) * sizeof(float));

        q = ggml_reshape_3d(gctx, ggml_cont(gctx, q), 64, 16, n_frames);
        k = ggml_reshape_3d(gctx, ggml_cont(gctx, k), 64, 8, n_frames);
        v = ggml_reshape_3d(gctx, ggml_cont(gctx, v), 64, 8, n_frames);

        q = ggml_rope_ext(gctx, q, pos_ids, nullptr, 64, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f,
                          0.0f);
        k = ggml_rope_ext(gctx, k, pos_ids, nullptr, 64, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f,
                          0.0f);

        ggml_tensor* K4 = ggml_reshape_4d(gctx, k, 64, 1, 8, n_frames);
        ggml_tensor* V4 = ggml_reshape_4d(gctx, v, 64, 1, 8, n_frames);
        K4 = ggml_repeat_4d(gctx, K4, 64, 2, 8, n_frames);
        V4 = ggml_repeat_4d(gctx, V4, 64, 2, 8, n_frames);
        k = ggml_cont(gctx, ggml_reshape_3d(gctx, K4, 64, 16, n_frames));
        v = ggml_cont(gctx, ggml_reshape_3d(gctx, V4, 64, 16, n_frames));

        q = ggml_permute(gctx, q, 0, 2, 1, 3);
        k = ggml_permute(gctx, k, 0, 2, 1, 3);
        v = ggml_permute(gctx, v, 0, 2, 1, 3);

        ggml_tensor* attn = core_sdpa::attn(gctx, q, k, v, mask, 1024, n_frames, 1.0f / sqrtf(64.0f), false);
        ggml_tensor* attn_out = ggml_mul_mat(gctx, wo, attn);
        if (attn_scale)
            attn_out = ggml_mul(gctx, attn_out, attn_scale);
        cur = ggml_add(gctx, cur, attn_out);

        ggml_tensor* fn = ggml_rms_norm(gctx, cur, 1e-5f);
        if (ffn_norm_w)
            fn = ggml_mul(gctx, fn, ffn_norm_w);

        ggml_tensor* mlp = core_ffn::swiglu(gctx, fn, w1, w3, w2);
        if (ffn_scale)
            mlp = ggml_mul(gctx, mlp, ffn_scale);
        cur = ggml_add(gctx, cur, mlp);
    }

    ggml_tensor* post_norm_w = get_tensor(ctx, "codec.quantizer.post_module.norm.weight");
    cur = ggml_rms_norm(gctx, cur, 1e-5f);
    if (post_norm_w)
        cur = ggml_mul(gctx, cur, post_norm_w);
    return cur;
}

static ggml_tensor* build_upsample(ggml_context* gctx, arktts_context* ctx, ggml_tensor* cur, int n_frames) {
    (void)n_frames;
    for (int s = 0; s < 2; s++) {
        char name[128];

        snprintf(name, sizeof(name), "codec.quantizer.upsample.%d.1.dwconv.conv.weight", s);
        ggml_tensor* dw_w = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.upsample.%d.1.dwconv.conv.bias", s);
        ggml_tensor* dw_b = get_tensor(ctx, name);

        snprintf(name, sizeof(name), "codec.quantizer.upsample.%d.1.norm.weight", s);
        ggml_tensor* norm_w = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.upsample.%d.1.norm.bias", s);
        ggml_tensor* norm_b = get_tensor(ctx, name);

        snprintf(name, sizeof(name), "codec.quantizer.upsample.%d.1.pwconv1.weight", s);
        ggml_tensor* pw1_w = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.upsample.%d.1.pwconv1.bias", s);
        ggml_tensor* pw1_b = get_tensor(ctx, name);

        snprintf(name, sizeof(name), "codec.quantizer.upsample.%d.1.pwconv2.weight", s);
        ggml_tensor* pw2_w = get_tensor(ctx, name);
        snprintf(name, sizeof(name), "codec.quantizer.upsample.%d.1.pwconv2.bias", s);
        ggml_tensor* pw2_b = get_tensor(ctx, name);

        snprintf(name, sizeof(name), "codec.quantizer.upsample.%d.1.gamma", s);
        ggml_tensor* gamma = get_tensor(ctx, name);

        cur = causal_convt1d(gctx, ctx, cur, "codec.quantizer.upsample." + std::to_string(s) + ".0.conv.", 2);
        cur = arktts_convnext(gctx, cur, dw_w, dw_b, norm_w, norm_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma);
    }
    return cur;
}

static ggml_tensor* build_decoder(ggml_context* gctx, arktts_context* ctx, ggml_tensor* cur) {
    // 1. Initial causal Conv1d (1024 -> 1536, k=7)
    ggml_tensor* in_conv_w = get_tensor(ctx, "codec.decoder.model.0.conv.weight");
    ggml_tensor* in_conv_b = get_tensor(ctx, "codec.decoder.model.0.conv.bias");
    cur = causal_conv1d(gctx, ctx->convs, cur, in_conv_w, in_conv_b, 7, 1);

    // 2. 4 Decoder blocks (strides 8, 8, 4, 2)
    const int strides[4] = {8, 8, 4, 2};
    for (int b = 0; b < 4; b++) {
        int b_idx = b + 1;
        char name[128];
        snprintf(name, sizeof(name), "codec.decoder.model.%d.block.0.alpha", b_idx);
        ggml_tensor* alpha0 = get_tensor(ctx, name);

        cur = core_cpu_snake::snake_alpha(gctx, cur, alpha0);
        cur = causal_convt1d(gctx, ctx, cur, "codec.decoder.model." + std::to_string(b_idx) + ".block.1.conv.",
                             strides[b]);

        // 3 Residual units (d = 1, 3, 9)
        const int dils[3] = {1, 3, 9};
        for (int r = 0; r < 3; r++) {
            int r_idx = r + 2;
            snprintf(name, sizeof(name), "codec.decoder.model.%d.block.%d.block.0.alpha", b_idx, r_idx);
            ggml_tensor* ra0 = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "codec.decoder.model.%d.block.%d.block.1.conv.weight", b_idx, r_idx);
            ggml_tensor* rc0_w = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "codec.decoder.model.%d.block.%d.block.1.conv.bias", b_idx, r_idx);
            ggml_tensor* rc0_b = get_tensor(ctx, name);

            snprintf(name, sizeof(name), "codec.decoder.model.%d.block.%d.block.2.alpha", b_idx, r_idx);
            ggml_tensor* ra1 = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "codec.decoder.model.%d.block.%d.block.3.conv.weight", b_idx, r_idx);
            ggml_tensor* rc1_w = get_tensor(ctx, name);
            snprintf(name, sizeof(name), "codec.decoder.model.%d.block.%d.block.3.conv.bias", b_idx, r_idx);
            ggml_tensor* rc1_b = get_tensor(ctx, name);

            cur = arktts_res_unit(gctx, ctx->convs, cur, ra0, rc0_w, rc0_b, ra1, rc1_w, rc1_b, dils[r]);
        }
    }

    // 3. Final Snake + Conv1d(96, 1, k=7) + Tanh
    ggml_tensor* out_alpha = get_tensor(ctx, "codec.decoder.model.5.alpha");
    ggml_tensor* out_conv_w = get_tensor(ctx, "codec.decoder.model.6.conv.weight");
    ggml_tensor* out_conv_b = get_tensor(ctx, "codec.decoder.model.6.conv.bias");

    cur = core_cpu_snake::snake_alpha(gctx, cur, out_alpha);
    cur = causal_conv1d(gctx, ctx->convs, cur, out_conv_w, out_conv_b, 7, 1);
    cur = ggml_tanh(gctx, cur);

    const int total_samples = (int)cur->ne[1];
    cur = ggml_reshape_1d(gctx, cur, total_samples);
    return cur;
}

// Builds and runs one codec graph on the CPU, where the codec's weights are, and appends its output from `skip`
// floats on. `alloc` keeps the working memory between calls.
template <typename Build>
static bool arktts_codec_run(arktts_context* ctx, ggml_gallocr_t alloc, const Build& build, size_t skip,
                             std::vector<float>& out) {
    const size_t max_nodes = 4096;
    ggml_context* gctx =
        ggml_init({max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false), nullptr, true});
    if (!gctx)
        return false;
    arktts_codec_inputs inputs;
    ggml_tensor* result = build(gctx, inputs);
    ggml_cgraph* gf = ggml_new_graph_custom(gctx, max_nodes, false);
    if (result)
        ggml_build_forward_expand(gf, result);
    bool ok = result && ggml_gallocr_alloc_graph(alloc, gf);
    if (ok) {
        for (const auto& in : inputs.list)
            ggml_backend_tensor_set(in.first, in.second.data(), 0, in.second.size());
        core_cpu_backend::set_n_threads(ctx->backend_cpu, ctx->params.n_threads);
        ok = ggml_backend_graph_compute(ctx->backend_cpu, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        const size_t n = (size_t)ggml_nelements(result), at = out.size();
        GGML_ASSERT(skip <= n);
        out.resize(at + n - skip);
        ggml_backend_tensor_get(result, out.data() + at, skip * sizeof(float), (n - skip) * sizeof(float));
    }
    ggml_free(gctx);
    return ok;
}

static float* arktts_malloc_copy(const std::vector<float>& v) {
    float* out = (float*)malloc(v.size() * sizeof(float));
    if (out)
        memcpy(out, v.data(), v.size() * sizeof(float));
    return out;
}

// One codec stage over (T, C) data, the layout of the reference dumps; the stages themselves work on (C, T).
template <typename Build> static float* arktts_run_codec_stage(arktts_context* ctx, const Build& build) {
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend_cpu));
    if (!alloc)
        return nullptr;
    std::vector<float> out;
    const bool ok = arktts_codec_run(
        ctx, alloc,
        [&](ggml_context* gctx, arktts_codec_inputs& inputs) -> ggml_tensor* {
            ggml_tensor* y = build(gctx, inputs);
            return y ? ggml_cont(gctx, ggml_transpose(gctx, y)) : nullptr;
        },
        0, out);
    ggml_gallocr_free(alloc);
    return ok ? arktts_malloc_copy(out) : nullptr;
}

static ggml_tensor* arktts_stage_input(ggml_context* gctx, arktts_codec_inputs& inputs, const float* data,
                                       int n_frames) {
    const std::vector<float> v(data, data + (size_t)1024 * n_frames);
    return ggml_cont(gctx, ggml_transpose(gctx, inputs.add(gctx, GGML_TYPE_F32, v, n_frames, 1024)));
}

float* arktts_run_quant_sum(struct arktts_context* ctx, const int32_t* codes, int n_codebooks, int n_frames) {
    if (!ctx || !codes || n_codebooks <= 0 || n_frames <= 0)
        return nullptr;
    return arktts_run_codec_stage(ctx, [&](ggml_context* gctx, arktts_codec_inputs& inputs) {
        return build_quant_sum(gctx, ctx, inputs, codes, n_codebooks, n_frames);
    });
}

float* arktts_run_post_module(struct arktts_context* ctx, const float* latents, int n_frames) {
    if (!ctx || !latents || n_frames <= 0)
        return nullptr;
    return arktts_run_codec_stage(ctx, [&](ggml_context* gctx, arktts_codec_inputs& inputs) {
        return build_post_module(gctx, ctx, inputs, arktts_stage_input(gctx, inputs, latents, n_frames), n_frames);
    });
}

float* arktts_run_upsample(struct arktts_context* ctx, const float* post_out, int n_frames) {
    if (!ctx || !post_out || n_frames <= 0)
        return nullptr;
    return arktts_run_codec_stage(ctx, [&](ggml_context* gctx, arktts_codec_inputs& inputs) {
        return build_upsample(gctx, ctx, arktts_stage_input(gctx, inputs, post_out, n_frames), n_frames);
    });
}

// The codec is causal, so its two halves run over spans of frames that start `context` frames early and drop
// what that gives. A context of the full receptive field makes the result that of one pass over all frames.
struct arktts_span {
    int chunk;   // new frames per run
    int context; // earlier frames each run repeats
};
static constexpr arktts_span ARKTTS_POST_SPAN = {1024, ARKTTS_POST_LAYERS*(ARKTTS_POST_WINDOW - 1)};

// Frames before a sample's own that the upsampler and decoder read, from the output back to the input.
static constexpr int arktts_conv_context() {
    int n = 6; // output convolution, 7 taps
    for (int stride : {2, 4, 8, 8}) {
        n += 6 * (1 + 3 + 9);          // three residual units, 7 taps dilated by 1, 3 and 9
        n = (n + stride - 1) / stride; // transposed convolution, 2 * stride taps
        n += 1;
    }
    n += 6; // input convolution
    for (int stage = 0; stage < 2; stage++)
        n = (n + 6 + 1) / 2; // ConvNeXt, 7 taps, then a transposed convolution of stride 2 and 2 taps
    return n;
}
static constexpr arktts_span ARKTTS_CONV_SPAN = {64, arktts_conv_context()};
static_assert(ARKTTS_CONV_SPAN.context == 10, "measured: 10 frames give the bits of one pass, 8 do not");

static float* arktts_decode_codes_spans(arktts_context* ctx, const int32_t* codes, int n_codebooks, int n_frames,
                                        int* out_samples, arktts_span post, arktts_span conv) {
    if (!ctx || !codes || n_codebooks <= 0 || n_frames <= 0)
        return nullptr;
    arktts_permute_upsamplers(ctx);
    const int dim = 1024, frame_samples = 2048;
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend_cpu));
    if (!alloc)
        return nullptr;
    std::vector<float> latents, pcm; // (dim, n_frames); samples
    bool ok = true;
    for (int start = 0; ok && start < n_frames; start += post.chunk) {
        const int from = std::max(0, start - post.context), n = std::min(start + post.chunk, n_frames) - from;
        std::vector<int32_t> part((size_t)n_codebooks * n);
        for (int k = 0; k < n_codebooks; k++)
            std::copy_n(codes + (size_t)k * n_frames + from, n, part.begin() + (size_t)k * n);
        ok = arktts_codec_run(
            ctx, alloc,
            [&](ggml_context* gctx, arktts_codec_inputs& inputs) -> ggml_tensor* {
                ggml_tensor* sum = build_quant_sum(gctx, ctx, inputs, part.data(), n_codebooks, n);
                return sum ? build_post_module(gctx, ctx, inputs, sum, n) : nullptr;
            },
            (size_t)(start - from) * dim, latents);
    }
    for (int start = 0; ok && start < n_frames; start += conv.chunk) {
        const int from = std::max(0, start - conv.context), n = std::min(start + conv.chunk, n_frames) - from;
        const std::vector<float> part(latents.begin() + (size_t)from * dim, latents.begin() + (size_t)(from + n) * dim);
        ok = arktts_codec_run(
            ctx, alloc,
            [&](ggml_context* gctx, arktts_codec_inputs& inputs) {
                ggml_tensor* z = inputs.add(gctx, GGML_TYPE_F32, part, dim, n);
                return build_decoder(gctx, ctx, build_upsample(gctx, ctx, z, n));
            },
            (size_t)(start - from) * frame_samples, pcm);
    }
    ggml_gallocr_free(alloc);
    if (!ok)
        return nullptr;
    if (out_samples)
        *out_samples = (int)pcm.size();
    return arktts_malloc_copy(pcm);
}

float* arktts_decode_codes(struct arktts_context* ctx, const int32_t* codes, int n_codebooks, int n_frames,
                           int* out_samples) {
    return arktts_decode_codes_spans(ctx, codes, n_codebooks, n_frames, out_samples, ARKTTS_POST_SPAN,
                                     ARKTTS_CONV_SPAN);
}

static std::vector<int32_t> arktts_tokenize(const arktts_context* ctx, const std::string& text) {
    std::vector<int32_t> ids;
    if (!ctx)
        return ids;

    std::string cleaned;
    bool in_space = false;
    for (char ch : text) {
        if (std::isspace((unsigned char)ch)) {
            if (!in_space && !cleaned.empty()) {
                cleaned.push_back(' ');
                in_space = true;
            }
        } else {
            cleaned.push_back(ch);
            in_space = false;
        }
    }
    while (!cleaned.empty() && std::isspace((unsigned char)cleaned.back())) {
        cleaned.pop_back();
    }
    if (cleaned.empty())
        return ids;

    // Format prompt matching ArkttsProcessor:
    // <|im_start|>system\nconvert the provided text to speech<|im_end|>\n
    // <|im_start|>user\n{cleaned}<|im_end|>\n
    // <|im_start|>assistant\n<|voice|>
    ids.push_back(151644); // <|im_start|>
    for (int32_t tok : {8948, 198, 14166, 279, 3897, 1467, 311, 8806}) {
        ids.push_back(tok);
    }
    ids.push_back(151645); // <|im_end|>
    ids.push_back(198);    // \n

    ids.push_back(151644);           // <|im_start|>
    for (int32_t tok : {872, 198}) { // user\n
        ids.push_back(tok);
    }

    if (!ctx->merge_rank.empty()) {
        for (const std::string& piece : core_bpe::qwen_pretokenize(cleaned)) {
            std::string enc = core_bpe::bytes_to_unicode(piece.data(), piece.size());
            core_bpe::bpe_one(ctx->token_to_id, ctx->merge_rank, enc, ids);
        }
    } else {
        for (const std::string& piece : core_bpe::qwen_pretokenize(cleaned)) {
            auto it = ctx->token_to_id.find(piece);
            if (it != ctx->token_to_id.end()) {
                ids.push_back(it->second);
            }
        }
    }

    ids.push_back(151645); // <|im_end|>
    ids.push_back(198);    // \n

    ids.push_back(151644);             // <|im_start|>
    for (int32_t tok : {77091, 198}) { // assistant\n
        ids.push_back(tok);
    }
    ids.push_back(151673); // <|voice|>

    return ids;
}

float* arktts_synthesize(struct arktts_context* ctx, const char* text, int* out_n) {
    if (!ctx || !text || !out_n)
        return nullptr;
    *out_n = 0;

    std::vector<int32_t> prompt_ids = arktts_tokenize(ctx, text);
    if (prompt_ids.empty())
        return nullptr;

    const int n_prompt = (int)prompt_ids.size();
    const int dim = ctx->hp.dim;
    const int max_tokens = ctx->params.max_tokens > 0 ? ctx->params.max_tokens : 512;

    std::vector<float> embeds;
    embeds.reserve((size_t)(n_prompt + max_tokens) * dim);

    int emb_dim = 0;
    float* p_embeds = arktts_run_embed(ctx, prompt_ids.data(), n_prompt, &emb_dim);
    if (!p_embeds)
        return nullptr;
    embeds.assign(p_embeds, p_embeds + (size_t)n_prompt * dim);
    free(p_embeds);

    ggml_tensor* emb_w = get_tensor(ctx, "embeddings.weight");
    ggml_tensor* cb_w = get_tensor(ctx, "codebook_embeddings.weight");
    if (!emb_w || !cb_w)
        return nullptr;

    std::vector<std::vector<int32_t>> generated_frames;
    std::vector<int32_t> prev_tokens;
    const int32_t sem_beg = (int32_t)ctx->hp.semantic_begin_id;
    const int32_t sem_end = (int32_t)ctx->hp.semantic_end_id;
    const int32_t eos_id = ARKTTS_EOS_ID;
    const bool view_kv = core_attn::view_kv_enabled(ctx->backend, nullptr, false);
    ctx->slow_views.reset();

    int vocab_size = 0;
    float* logits = arktts_run_slow_transformer(ctx, embeds.data(), n_prompt, &vocab_size);
    if (!logits)
        return nullptr;

    for (int step = 0; step < max_tokens; step++) {
        int32_t best_tok = sem_beg;
        float best_val = -1e30f;

        if (ctx->params.temperature <= 1e-4f) {
            for (int32_t id = sem_beg; id <= sem_end; id++) {
                if (id < vocab_size && logits[id] > best_val) {
                    best_val = logits[id];
                    best_tok = id;
                }
            }
            if (eos_id < vocab_size && logits[eos_id] > best_val) {
                best_val = logits[eos_id];
                best_tok = eos_id;
            }
        } else {
            std::vector<float> cands;
            std::vector<int32_t> cand_ids;
            float max_l = -1e30f;
            for (int32_t id = sem_beg; id <= sem_end; id++) {
                if (id < vocab_size) {
                    float l = logits[id] / ctx->params.temperature;
                    cands.push_back(l);
                    cand_ids.push_back(id);
                    if (l > max_l)
                        max_l = l;
                }
            }
            if (eos_id < vocab_size) {
                float l = logits[eos_id] / ctx->params.temperature;
                cands.push_back(l);
                cand_ids.push_back(eos_id);
                if (l > max_l)
                    max_l = l;
            }

            float sum_exp = 0.0f;
            for (float& val : cands) {
                val = expf(val - max_l);
                sum_exp += val;
            }
            float inv_sum = 1.0f / (sum_exp > 0.0f ? sum_exp : 1.0f);
            for (float& val : cands) {
                val *= inv_sum;
            }

            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            float r = dist(ctx->rng);
            float cum = 0.0f;
            best_tok = cand_ids.back();
            for (size_t i = 0; i < cands.size(); i++) {
                cum += cands[i];
                if (r <= cum) {
                    best_tok = cand_ids[i];
                    break;
                }
            }
        }
        free(logits);
        logits = nullptr;

        if (best_tok == eos_id) {
            break;
        }

        auto t0_fast = std::chrono::steady_clock::now();
        std::vector<int32_t> frame_cb(10, 0);
        if (arktts_run_fast_subnetwork(ctx, ctx->last_slow_normed.data(), best_tok, frame_cb.data()) != 0) {
            break;
        }
        auto t1_fast = std::chrono::steady_clock::now();
        generated_frames.push_back(frame_cb);
        prev_tokens.push_back(best_tok);

        std::vector<float> step_embed(dim, 0.0f);
        dequant_row(emb_w, best_tok, step_embed.data());

        std::vector<float> cb_row(dim);
        for (int k = 0; k < 10; k++) {
            int64_t cb_idx = (int64_t)frame_cb[k] + (int64_t)k * ctx->hp.codebook_size;
            dequant_row(cb_w, cb_idx, cb_row.data());
            for (int d = 0; d < dim; d++) {
                step_embed[d] += cb_row[d];
            }
        }

        const int cur_pos = n_prompt + step;
        auto t0_slow = std::chrono::steady_clock::now();
        logits = view_kv ? arktts_step_slow_views(ctx, step_embed.data(), cur_pos, n_prompt + max_tokens)
                         : arktts_step_slow_transformer(ctx, step_embed.data(), cur_pos, &vocab_size);
        auto t1_slow = std::chrono::steady_clock::now();

        if (ctx->params.verbosity >= 1) {
            double ms_fast = std::chrono::duration<double, std::milli>(t1_fast - t0_fast).count();
            double ms_slow = std::chrono::duration<double, std::milli>(t1_slow - t0_slow).count();
            fprintf(stderr, "arktts: frame %d: fast=%.1fms, slow=%.1fms (total=%.1fms)\n", step + 1, ms_fast, ms_slow,
                    ms_fast + ms_slow);
        }

        if (!logits) {
            break;
        }
    }
    if (logits) {
        free(logits);
        logits = nullptr;
    }

    if (generated_frames.empty())
        return nullptr;

    const int n_frames = (int)generated_frames.size();
    if (ctx->params.verbosity >= 1) {
        fprintf(stderr, "arktts: decoding %d acoustic frames to 44.1 kHz audio...\n", n_frames);
    }
    std::vector<int32_t> flat_codes((size_t)10 * n_frames);
    for (int k = 0; k < 10; k++) {
        for (int t = 0; t < n_frames; t++) {
            flat_codes[(size_t)k * n_frames + t] = generated_frames[t][k];
        }
    }

    return arktts_decode_codes(ctx, flat_codes.data(), 10, n_frames, out_n);
}

void arktts_free_audio(float* pcm) {
    if (pcm)
        free(pcm);
}

void arktts_free(struct arktts_context* ctx) {
    if (!ctx)
        return;
    ctx->slow_views.reset();
    ctx->fast_views.reset();
    if (ctx->up_perm_buf)
        ggml_backend_buffer_free(ctx->up_perm_buf);
    if (ctx->up_perm_ctx)
        ggml_free(ctx->up_perm_ctx);
    core_gguf::free_weights(ctx->wl);
    if (ctx->backend && ctx->backend != ctx->backend_cpu) {
        ggml_backend_free(ctx->backend);
    }
    if (ctx->backend_cpu) {
        ggml_backend_free(ctx->backend_cpu);
    }
    delete ctx;
}
