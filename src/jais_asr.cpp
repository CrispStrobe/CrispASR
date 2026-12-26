// jais_asr.cpp — IFM/Jais-ASR ggml runtime (issue #614)
//
// Stock Qwen3-Omni-MoE audio encoder + LayerNorm/GELU projector + K2-Horizon
// dense LM with audio-token injection. See jais_asr.h for the architecture.
//
// Adapted from moss_transcribe.cpp, which runs the same audio tower: mel,
// conv stem, windowed encoder and KV-cache decode are unchanged. New here:
// the projector, the LM's grouped RMSNorm (no QK-norm, untied lm_head), the
// chat-template prompt baked by the converter, HF repetition_penalty over the
// prompt + generated ids, two EOS ids, and the leading decision tag.

#include "jais_asr.h"
#include "core/win_compat.h"

#include "core/beam_decode.h"
#include "core/kv_slots.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "crispasr_imatrix.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// Core helpers
#include "core/gguf_loader.h"
#include "core/ffn.h"
#include "core/attention.h"
#include "core/mel.h"
#include "core/bpe.h"
#include "core/gpu_backend_pref.h" // crispasr_init_gpu_backend (#214)
#include "core/ngram_loop_fix.h"   // core_ngram::fix_loops (issue #218)
#include "core/crispasr_env.h"
#include "core/ggml_cpu_backend.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ===========================================================================
// Bench instrumentation — `JAIS_ASR_BENCH=1` for per-stage timings.
// ===========================================================================

static bool jais_asr_bench_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_JAIS_ASR_BENCH");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

struct jais_asr_bench_stage {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit jais_asr_bench_stage(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~jais_asr_bench_stage() {
        if (!jais_asr_bench_enabled())
            return;
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::fprintf(stderr, "  jais_asr_bench: %-22s %.2f ms\n", name, ms);
    }
};

// ===========================================================================
// Hyperparameters
// ===========================================================================

struct jais_asr_hparams {
    // Mel front-end (README MelConfig: 128 bins, n_fft 400, hop 160)
    uint32_t n_mels = 128;
    uint32_t n_fft = 400;
    uint32_t hop_length = 160;
    uint32_t sample_rate = 16000;

    // Audio encoder (qwen3_omni_moe_audio_encoder)
    uint32_t enc_layers = 32;
    uint32_t enc_d_model = 1280;
    uint32_t enc_n_heads = 20;
    uint32_t enc_head_dim = 64; // 1280 / 20
    uint32_t enc_ffn_dim = 5120;
    uint32_t enc_ds_hidden = 480; // downsample_hidden_size (Conv2d channels)
    uint32_t enc_max_pos = 1500;
    uint32_t enc_output_dim = 2048; // proj2 output (adapter input)
    uint32_t n_window = 50;         // chunk = n_window*2 = 100 mel frames
    uint32_t n_window_infer = 800;  // attention window groups n_window_infer/(2*n_window) chunks
    float enc_ln_eps = 1e-5f;

    // Projector LayerNorm
    float adapter_ln_eps = 1e-5f;

    // LLM (K2-Horizon dense)
    uint32_t llm_hidden = 2560;
    uint32_t llm_layers = 36;
    uint32_t llm_n_heads = 32;
    uint32_t llm_n_kv_heads = 8;
    uint32_t llm_head_dim = 128;
    uint32_t llm_ff_dim = 10240;
    uint32_t llm_vocab_size = 250624;
    uint32_t llm_norm_groups = 2; // K2HorizonRMSNorm n_groups
    float llm_rope_theta = 10000000.0f;
    float llm_rms_eps = 1e-6f;

    // Special tokens / generation_config
    uint32_t audio_placeholder_id = 250062; // <|ifm|audio|>
    uint32_t eos_token_id = 250019;         // <|ifm|im_end|> (beam search uses this one)
    std::vector<int32_t> eos_ids = {1, 250019};
    float repetition_penalty = 1.05f;
    uint32_t max_new_tokens = 256;
    std::vector<int32_t> prompt_prefix; // ... user\n<audio>
    std::vector<int32_t> prompt_suffix; // </audio> ... </ifm|think>
    uint32_t bracket_open_id = 60, bracket_close_id = 62;
    std::vector<std::string> lang_tags;
    std::vector<int32_t> lang_tag_ids;
};

// ===========================================================================
// Per-layer tensor containers
// ===========================================================================

struct jais_asr_enc_block {
    // Pre-LN self-attention (Whisper-style; q/k/v/out all have bias)
    ggml_tensor *attn_norm_w = nullptr, *attn_norm_b = nullptr;
    ggml_tensor *attn_q_w = nullptr, *attn_q_b = nullptr;
    ggml_tensor *attn_k_w = nullptr, *attn_k_b = nullptr;
    ggml_tensor *attn_v_w = nullptr, *attn_v_b = nullptr;
    ggml_tensor *attn_o_w = nullptr, *attn_o_b = nullptr;
    // Pre-LN FFN (GELU)
    ggml_tensor *ffn_norm_w = nullptr, *ffn_norm_b = nullptr;
    ggml_tensor *ffn_fc1_w = nullptr, *ffn_fc1_b = nullptr;
    ggml_tensor *ffn_fc2_w = nullptr, *ffn_fc2_b = nullptr;
};

struct jais_asr_encoder {
    // Conv stem: 3 × Conv2d(stride=2)
    ggml_tensor *conv1_w = nullptr, *conv1_b = nullptr;
    ggml_tensor *conv2_w = nullptr, *conv2_b = nullptr;
    ggml_tensor *conv3_w = nullptr, *conv3_b = nullptr;
    // conv_out: Linear(ds_hidden*16 = 7680, d_model = 1280), NO bias
    ggml_tensor* conv_out_w = nullptr;
    // ln_post (post-layer LayerNorm)
    ggml_tensor *ln_post_w = nullptr, *ln_post_b = nullptr;
    // proj1 (d→d) + proj2 (d→output_dim), both with bias
    ggml_tensor *proj1_w = nullptr, *proj1_b = nullptr;
    ggml_tensor *proj2_w = nullptr, *proj2_b = nullptr;
    // Transformer layers
    std::vector<jais_asr_enc_block> blocks;
};

// JaisASRProjector: LayerNorm → Linear → GELU → Linear (all with bias)
struct jais_asr_projector {
    ggml_tensor *norm_w = nullptr, *norm_b = nullptr;
    ggml_tensor *fc1_w = nullptr, *fc1_b = nullptr;
    ggml_tensor *fc2_w = nullptr, *fc2_b = nullptr;
};

struct jais_asr_llm_block {
    ggml_tensor* attn_norm_w = nullptr;
    ggml_tensor* attn_q_w = nullptr;
    ggml_tensor* attn_k_w = nullptr;
    ggml_tensor* attn_v_w = nullptr;
    ggml_tensor* attn_o_w = nullptr;
    ggml_tensor* ffn_norm_w = nullptr;
    ggml_tensor* ffn_gate_w = nullptr;
    ggml_tensor* ffn_up_w = nullptr;
    ggml_tensor* ffn_down_w = nullptr;
};

struct jais_asr_llm {
    ggml_tensor* embed_w = nullptr;
    std::vector<jais_asr_llm_block> blocks;
    ggml_tensor* final_norm_w = nullptr;
    ggml_tensor* lm_head_w = nullptr; // untied
};

struct jais_asr_model {
    jais_asr_hparams hparams;
    jais_asr_encoder enc;
    jais_asr_projector adapter;
    jais_asr_llm llm;

    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::map<std::string, ggml_tensor*> tensors;

    // Sinusoidal position embeddings (max_pos × d_model), precomputed
    std::vector<float> audio_pe;
};

struct jais_asr_vocab {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> token_to_id;
};

struct jais_asr_context {
    jais_asr_context_params params;
    jais_asr_model model;
    jais_asr_vocab vocab;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;

    std::vector<uint8_t> compute_meta;

    // KV cache for LLM
    ggml_context* kv_ctx = nullptr;
    ggml_backend_buffer_t kv_buf = nullptr;
    ggml_tensor* kv_k = nullptr;
    ggml_tensor* kv_v = nullptr;
    int kv_max_ctx = 0;
    int kv_n_used = 0;

    // Cached conv-stem graph (fixed 100-frame chunk).
    ggml_cgraph* cached_conv_gf = nullptr;
    ggml_context* cached_conv_ctx = nullptr;
    std::vector<uint8_t> cached_conv_meta;

    int n_threads = 4;
    std::string model_path;
    int beam_size = 1;
    // Decode cap: --max-new-tokens when set, else generation_config's max_new_tokens.
    int max_new_tokens = 0;
    // Language prefill tag id (-1 = none, the model decides) and the last raw output.
    int prefill_tag_id = -1;
    size_t prefill_tag_index = 0;
    std::string last_raw;

    // Encoder attention path. flash_attn_ext is fast on CPU/Metal/CUDA but
    // segfaults on Vulkan during graph/command-pool cleanup (issue #215, both
    // NVIDIA and AMD) — its split-k / mask-opt resource path mismanages command
    // buffers on the Vulkan backend. On Vulkan we fall back to the manual
    // mul_mat + soft_max_ext + mul_mat path (mathematically identical, the same
    // op sequence the LLM decode already runs safely on Vulkan). Overridable:
    //   CRISPASR_JAIS_ASR_ENC_FLASH=1  → force flash_attn_ext everywhere
    //   CRISPASR_JAIS_ASR_ENC_MANUAL=1 → force the manual path everywhere
    bool enc_use_flash = true;
};

// ===========================================================================
// Helpers
// ===========================================================================

static ggml_tensor* try_get(jais_asr_model& m, const char* name) {
    return core_gguf::try_get(m.tensors, name);
}
static ggml_tensor* require(jais_asr_model& m, const char* name) {
    return core_gguf::require(m.tensors, name, "jais_asr");
}

static bool backend_is_vulkan(ggml_backend_t b) {
    if (!b)
        return false;
    const char* name = ggml_backend_name(b);
    return name && std::strncmp(name, "Vulkan", 6) == 0;
}

// Conv2d stride-2 downsampling output length (kernel 3, pad 1).
static int conv_out_len(int L) {
    return (L - 1) / 2 + 1;
}

// HF processing_Moss._get_feat_extract_output_lengths: mel frames → audio tokens.
static int feat_output_len(int L) {
    int leave = L % 100;
    int feat = (leave - 1) / 2 + 1;
    return ((feat - 1) / 2 + 1 - 1) / 2 + 1 + (L / 100) * 13;
}

// INT32 / UINT32 array from GGUF metadata (the converter writes Python ints).
static std::vector<int32_t> kv_int_array(gguf_context* gctx, const char* key) {
    std::vector<int32_t> out;
    const int64_t k = gguf_find_key(gctx, key);
    if (k < 0 || gguf_get_kv_type(gctx, k) != GGUF_TYPE_ARRAY)
        return out;
    const auto t = gguf_get_arr_type(gctx, k);
    if (t != GGUF_TYPE_INT32 && t != GGUF_TYPE_UINT32)
        return out;
    const size_t n = gguf_get_arr_n(gctx, k);
    out.resize(n);
    std::memcpy(out.data(), gguf_get_arr_data(gctx, k), n * sizeof(int32_t));
    return out;
}

// ===========================================================================
// Model loading
// ===========================================================================

static bool jais_asr_load_model(jais_asr_model& model, jais_asr_vocab& vocab, const char* path,
                                ggml_backend_t backend) {
    // ---- pass 1: metadata + vocab ----
    {
        gguf_context* gctx = core_gguf::open_metadata(path);
        if (!gctx)
            return false;

        auto& hp = model.hparams;
        hp.n_mels = core_gguf::kv_u32(gctx, "jais_asr.enc.num_mel_bins", hp.n_mels);
        hp.enc_layers = core_gguf::kv_u32(gctx, "jais_asr.enc.encoder_layers", hp.enc_layers);
        hp.enc_d_model = core_gguf::kv_u32(gctx, "jais_asr.enc.d_model", hp.enc_d_model);
        hp.enc_n_heads = core_gguf::kv_u32(gctx, "jais_asr.enc.encoder_attention_heads", hp.enc_n_heads);
        hp.enc_ffn_dim = core_gguf::kv_u32(gctx, "jais_asr.enc.encoder_ffn_dim", hp.enc_ffn_dim);
        hp.enc_ds_hidden = core_gguf::kv_u32(gctx, "jais_asr.enc.downsample_hidden_size", hp.enc_ds_hidden);
        hp.enc_max_pos = core_gguf::kv_u32(gctx, "jais_asr.enc.max_source_positions", hp.enc_max_pos);
        hp.enc_output_dim = core_gguf::kv_u32(gctx, "jais_asr.enc.output_dim", hp.enc_output_dim);
        hp.n_window = core_gguf::kv_u32(gctx, "jais_asr.enc.n_window", hp.n_window);
        hp.n_window_infer = core_gguf::kv_u32(gctx, "jais_asr.enc.n_window_infer", hp.n_window_infer);
        hp.enc_ln_eps = core_gguf::kv_f32(gctx, "jais_asr.enc.layer_norm_eps", hp.enc_ln_eps);
        hp.enc_head_dim = hp.enc_d_model / hp.enc_n_heads;

        hp.adapter_ln_eps = core_gguf::kv_f32(gctx, "jais_asr.adapter.layer_norm_eps", hp.adapter_ln_eps);

        hp.llm_hidden = core_gguf::kv_u32(gctx, "jais_asr.llm.hidden_size", hp.llm_hidden);
        hp.llm_layers = core_gguf::kv_u32(gctx, "jais_asr.llm.num_layers", hp.llm_layers);
        hp.llm_n_heads = core_gguf::kv_u32(gctx, "jais_asr.llm.num_heads", hp.llm_n_heads);
        hp.llm_n_kv_heads = core_gguf::kv_u32(gctx, "jais_asr.llm.num_kv_heads", hp.llm_n_kv_heads);
        hp.llm_head_dim = core_gguf::kv_u32(gctx, "jais_asr.llm.head_dim", hp.llm_head_dim);
        hp.llm_ff_dim = core_gguf::kv_u32(gctx, "jais_asr.llm.intermediate_size", hp.llm_ff_dim);
        hp.llm_vocab_size = core_gguf::kv_u32(gctx, "jais_asr.llm.vocab_size", hp.llm_vocab_size);
        hp.llm_norm_groups = core_gguf::kv_u32(gctx, "jais_asr.llm.norm_groups", hp.llm_norm_groups);
        hp.llm_rope_theta = core_gguf::kv_f32(gctx, "jais_asr.llm.rope_theta", hp.llm_rope_theta);
        hp.llm_rms_eps = core_gguf::kv_f32(gctx, "jais_asr.llm.rms_norm_eps", hp.llm_rms_eps);

        hp.audio_placeholder_id = core_gguf::kv_u32(gctx, "jais_asr.audio_token_id", hp.audio_placeholder_id);
        hp.repetition_penalty = core_gguf::kv_f32(gctx, "jais_asr.repetition_penalty", hp.repetition_penalty);
        hp.max_new_tokens = core_gguf::kv_u32(gctx, "jais_asr.max_new_tokens", hp.max_new_tokens);
        hp.bracket_open_id = core_gguf::kv_u32(gctx, "jais_asr.bracket_open_id", hp.bracket_open_id);
        hp.bracket_close_id = core_gguf::kv_u32(gctx, "jais_asr.bracket_close_id", hp.bracket_close_id);
        auto eos = kv_int_array(gctx, "jais_asr.eos_token_ids");
        if (!eos.empty())
            hp.eos_ids = eos;
        hp.eos_token_id = (uint32_t)hp.eos_ids.back();
        hp.prompt_prefix = kv_int_array(gctx, "jais_asr.prompt_prefix_ids");
        hp.prompt_suffix = kv_int_array(gctx, "jais_asr.prompt_suffix_ids");
        hp.lang_tags = core_gguf::kv_str_array(gctx, "jais_asr.lang_tags");
        hp.lang_tag_ids = kv_int_array(gctx, "jais_asr.lang_tag_ids");
        if (hp.prompt_prefix.empty() || hp.prompt_suffix.empty() || hp.lang_tags.size() != hp.lang_tag_ids.size() ||
            hp.llm_hidden % hp.llm_norm_groups != 0) {
            fprintf(stderr, "jais_asr: GGUF is missing the prompt / language metadata (re-run the converter)\n");
            core_gguf::free_metadata(gctx);
            return false;
        }

        auto tokens = core_gguf::kv_str_array(gctx, "tokenizer.ggml.tokens");
        if (!tokens.empty()) {
            vocab.id_to_token = std::move(tokens);
            vocab.token_to_id.reserve(vocab.id_to_token.size());
            for (int i = 0; i < (int)vocab.id_to_token.size(); i++)
                vocab.token_to_id[vocab.id_to_token[i]] = i;
        }


        core_gguf::free_metadata(gctx);
    }

    // ---- pass 2: tensor data ----
    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(path, backend, "jais_asr", wl))
        return false;
    model.ctx = wl.ctx;
    model.buf = wl.buf;
    model.tensors = std::move(wl.tensors);

    // ---- bind tensors ----
    auto& enc = model.enc;
    enc.conv1_w = require(model, "enc.conv1.weight");
    enc.conv1_b = require(model, "enc.conv1.bias");
    enc.conv2_w = require(model, "enc.conv2.weight");
    enc.conv2_b = require(model, "enc.conv2.bias");
    enc.conv3_w = require(model, "enc.conv3.weight");
    enc.conv3_b = require(model, "enc.conv3.bias");
    enc.conv_out_w = require(model, "enc.conv_out.weight");
    enc.ln_post_w = require(model, "enc.ln_post.weight");
    enc.ln_post_b = require(model, "enc.ln_post.bias");
    enc.proj1_w = require(model, "enc.proj1.weight");
    enc.proj1_b = require(model, "enc.proj1.bias");
    enc.proj2_w = require(model, "enc.proj2.weight");
    enc.proj2_b = require(model, "enc.proj2.bias");

    enc.blocks.resize(model.hparams.enc_layers);
    for (uint32_t i = 0; i < model.hparams.enc_layers; i++) {
        char buf[128];
        auto& b = enc.blocks[i];
        auto get = [&](const char* suf) -> ggml_tensor* {
            snprintf(buf, sizeof(buf), "enc.blk.%u.%s", i, suf);
            return require(model, buf);
        };
        b.attn_norm_w = get("attn_norm.weight");
        b.attn_norm_b = get("attn_norm.bias");
        b.attn_q_w = get("attn.q.weight");
        b.attn_q_b = get("attn.q.bias");
        b.attn_k_w = get("attn.k.weight");
        b.attn_k_b = get("attn.k.bias");
        b.attn_v_w = get("attn.v.weight");
        b.attn_v_b = get("attn.v.bias");
        b.attn_o_w = get("attn.o.weight");
        b.attn_o_b = get("attn.o.bias");
        b.ffn_norm_w = get("ffn_norm.weight");
        b.ffn_norm_b = get("ffn_norm.bias");
        b.ffn_fc1_w = get("ffn.fc1.weight");
        b.ffn_fc1_b = get("ffn.fc1.bias");
        b.ffn_fc2_w = get("ffn.fc2.weight");
        b.ffn_fc2_b = get("ffn.fc2.bias");
    }

    // Projector
    model.adapter.norm_w = require(model, "adapter.norm.weight");
    model.adapter.norm_b = require(model, "adapter.norm.bias");
    model.adapter.fc1_w = require(model, "adapter.fc1.weight");
    model.adapter.fc1_b = require(model, "adapter.fc1.bias");
    model.adapter.fc2_w = require(model, "adapter.fc2.weight");
    model.adapter.fc2_b = require(model, "adapter.fc2.bias");

    // LLM
    auto& llm = model.llm;
    llm.embed_w = require(model, "llm.embed.weight");
    llm.final_norm_w = require(model, "llm.final_norm.weight");
    llm.lm_head_w = require(model, "llm.lm_head.weight"); // tie_word_embeddings=false

    llm.blocks.resize(model.hparams.llm_layers);
    for (uint32_t i = 0; i < model.hparams.llm_layers; i++) {
        char buf[128];
        auto& b = llm.blocks[i];
        auto get = [&](const char* suf) -> ggml_tensor* {
            snprintf(buf, sizeof(buf), "llm.blk.%u.%s", i, suf);
            return require(model, buf);
        };
        b.attn_norm_w = get("attn_norm.weight");
        b.attn_q_w = get("attn.q.weight");
        b.attn_k_w = get("attn.k.weight");
        b.attn_v_w = get("attn.v.weight");
        b.attn_o_w = get("attn.o.weight");
        b.ffn_norm_w = get("ffn_norm.weight");
        b.ffn_gate_w = get("ffn.gate.weight");
        b.ffn_up_w = get("ffn.up.weight");
        b.ffn_down_w = get("ffn.down.weight");
    }

    // ---- precompute sinusoidal position embeddings ----
    {
        const int C = (int)model.hparams.enc_d_model;
        const int L = (int)model.hparams.enc_max_pos;
        const int half = C / 2;
        const float log_inc = std::log(10000.0f) / (float)(half - 1);
        std::vector<float> inv_t(half);
        for (int i = 0; i < half; i++)
            inv_t[i] = std::exp(-log_inc * (float)i);
        model.audio_pe.assign((size_t)L * C, 0.0f);
        for (int p = 0; p < L; p++) {
            float* row = model.audio_pe.data() + (size_t)p * C;
            for (int i = 0; i < half; i++) {
                float angle = (float)p * inv_t[i];
                row[i] = std::sin(angle);
                row[half + i] = std::cos(angle);
            }
        }
    }

    const auto& hp = model.hparams;
    fprintf(stderr, "jais_asr: loaded %u enc layers (d=%u, out=%u), %u LLM layers (d=%u, norm groups %u), vocab=%u\n",
            hp.enc_layers, hp.enc_d_model, hp.enc_output_dim, hp.llm_layers, hp.llm_hidden, hp.llm_norm_groups,
            hp.llm_vocab_size);
    return true;
}

// ===========================================================================
// FFT (radix-2 with DFT fallback) — for the Whisper-style mel
// ===========================================================================

static void jais_asr_dft(const float* in, int N, float* out) {
    for (int k = 0; k < N; k++) {
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < N; n++) {
            float ang = -2.0f * (float)M_PI * (float)k * (float)n / (float)N;
            re += in[n] * std::cos(ang);
            im += in[n] * std::sin(ang);
        }
        out[2 * k] = re;
        out[2 * k + 1] = im;
    }
}

static void jais_asr_fft(float* in, int N, float* out) {
    if (N == 1) {
        out[0] = in[0];
        out[1] = 0.0f;
        return;
    }
    int half_N = N / 2;
    if (N - half_N * 2 == 1) {
        jais_asr_dft(in, N, out);
        return;
    }
    std::vector<float> even_in(half_N), odd_in(half_N);
    for (int i = 0; i < half_N; i++) {
        even_in[i] = in[2 * i];
        odd_in[i] = in[2 * i + 1];
    }
    std::vector<float> even_out(2 * half_N), odd_out(2 * half_N);
    jais_asr_fft(even_in.data(), half_N, even_out.data());
    jais_asr_fft(odd_in.data(), half_N, odd_out.data());
    for (int k = 0; k < half_N; k++) {
        float ang = -2.0f * (float)M_PI * (float)k / (float)N;
        float cos_a = std::cos(ang), sin_a = std::sin(ang);
        float tre = odd_out[2 * k] * cos_a - odd_out[2 * k + 1] * sin_a;
        float tim = odd_out[2 * k] * sin_a + odd_out[2 * k + 1] * cos_a;
        out[2 * k] = even_out[2 * k] + tre;
        out[2 * k + 1] = even_out[2 * k + 1] + tim;
        out[2 * (k + half_N)] = even_out[2 * k] - tre;
        out[2 * (k + half_N) + 1] = even_out[2 * k + 1] - tim;
    }
}

// ===========================================================================
// Mel spectrogram (Whisper-style, 128-bin). No 30 s padding — MOSS-Transcribe
// runs the feature extractor on the raw waveform (feature_lens = raw frames).
// ===========================================================================

extern "C" float* jais_asr_compute_mel(struct jais_asr_context* ctx, const float* samples, int n_samples,
                                       int* out_n_mels, int* out_T_mel) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;
    const auto& hp = ctx->model.hparams;
    const int n_fft = (int)hp.n_fft;
    const int hop = (int)hp.hop_length;
    const int n_mels_val = (int)hp.n_mels;
    const int n_freqs = n_fft / 2 + 1;

    std::vector<float> hann(n_fft);
    for (int i = 0; i < n_fft; i++)
        hann[i] = 0.5f * (1.0f - std::cos(2.0f * (float)M_PI * (float)i / (float)n_fft));

    std::vector<float> mel_filters =
        core_mel::build_slaney_fb((int)hp.sample_rate, n_fft, n_mels_val, 0.0f, -1.0f, core_mel::FbLayout::MelsFreqs);

    core_mel::FftR2C fft_fn = [](const float* in, int N, float* out) { jais_asr_fft(const_cast<float*>(in), N, out); };
    core_mel::Params mel_params;
    mel_params.n_fft = n_fft;
    mel_params.hop_length = hop;
    mel_params.win_length = n_fft;
    mel_params.n_mels = n_mels_val;
    mel_params.log_base = core_mel::LogBase::Log10;
    mel_params.spec_kind = core_mel::SpecKind::Power;
    mel_params.norm = core_mel::Normalization::GlobalClipMax;
    mel_params.layout = core_mel::Layout::MelsTime;
    mel_params.log_guard = core_mel::LogGuard::MaxClip;
    mel_params.log_eps = 1e-10f;
    mel_params.center_pad = true;
    mel_params.center_pad_reflect = true;

    int T_mel_actual = 0;
    std::vector<float> mel_out = core_mel::compute(samples, n_samples, hann.data(), n_fft, mel_filters.data(), n_freqs,
                                                   fft_fn, mel_params, T_mel_actual);

    // WhisperFeatureExtractor drops the trailing STFT frame (stft[..., :-1]),
    // yielding exactly n_samples/hop frames. core_mel's center padding produces
    // one extra; truncate to match the Python reference (else the audio-token
    // count and per-bin layout drift by one frame).
    const int T_target = n_samples / hop;
    if (T_mel_actual > T_target && T_target > 0) {
        std::vector<float> trunc((size_t)n_mels_val * T_target);
        for (int f = 0; f < n_mels_val; f++)
            memcpy(trunc.data() + (size_t)f * T_target, mel_out.data() + (size_t)f * T_mel_actual,
                   (size_t)T_target * sizeof(float));
        mel_out = std::move(trunc);
        T_mel_actual = T_target;
    }

    float* result = (float*)malloc(mel_out.size() * sizeof(float));
    memcpy(result, mel_out.data(), mel_out.size() * sizeof(float));
    if (const char* dp = crispasr_env::get("CRISPASR_JAIS_ASR_MEL_DUMP")) {
        FILE* f = fopen(dp, "wb");
        if (f) {
            fwrite(result, sizeof(float), mel_out.size(), f);
            fclose(f);
            fprintf(stderr, "jais_asr: dumped mel (%d,%d) to %s\n", n_mels_val, T_mel_actual, dp);
        }
    }
    if (out_n_mels)
        *out_n_mels = n_mels_val;
    if (out_T_mel)
        *out_T_mel = T_mel_actual;
    return result;
}

// ===========================================================================
// Audio encoder — conv stem graph (per 100-frame chunk)
// ===========================================================================

// Builds the conv front-end for one fixed CHUNK_T=100 mel-frame chunk:
//   mel(128,100) → conv1/2/3(gelu) → conv_out(no bias) → (d_model, T_down=13).
// Output tensor "conv_stem_out". Sinusoidal pos embed is added on the host
// side after extraction (per-chunk reset 0..T_down-1).
static ggml_cgraph* jais_asr_build_conv_graph(jais_asr_context* ctx, int chunk_T, ggml_context* arena_ctx) {
    const auto& hp = ctx->model.hparams;
    const auto& enc = ctx->model.enc;
    const int n_mels = (int)hp.n_mels;

    ggml_context* ctx0 = arena_ctx;
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 4096, false);

    // mel input as ggml ne=(n_mels, chunk_T) — freq fastest (see moss_audio note).
    ggml_tensor* mel_in = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_mels, chunk_T);
    ggml_set_name(mel_in, "mel_input");
    ggml_set_input(mel_in);
    ggml_tensor* x = ggml_reshape_4d(ctx0, mel_in, n_mels, chunk_T, 1, 1);

    // Kernel stored (KW,KH,IC,OC); with data ne[0]=freq we need (KH,KW,IC,OC).
    auto kt = [&](ggml_tensor* w) -> ggml_tensor* { return ggml_cont(ctx0, ggml_permute(ctx0, w, 1, 0, 2, 3)); };
    auto bias4 = [&](ggml_tensor* b) -> ggml_tensor* { return ggml_reshape_4d(ctx0, b, 1, 1, b->ne[0], 1); };

    x = ggml_conv_2d(ctx0, kt(enc.conv1_w), x, 2, 2, 1, 1, 1, 1);
    x = ggml_add(ctx0, x, bias4(enc.conv1_b));
    x = ggml_gelu_erf(ctx0, x);
    x = ggml_conv_2d(ctx0, kt(enc.conv2_w), x, 2, 2, 1, 1, 1, 1);
    x = ggml_add(ctx0, x, bias4(enc.conv2_b));
    x = ggml_gelu_erf(ctx0, x);
    x = ggml_conv_2d(ctx0, kt(enc.conv3_w), x, 2, 2, 1, 1, 1, 1);
    x = ggml_add(ctx0, x, bias4(enc.conv3_b));
    x = ggml_gelu_erf(ctx0, x);

    // After conv3: ggml ne=(F_down, T_down, C=480, 1). PyTorch flattens
    // (b,c,f,t)->(b,t,c*f) with f fastest → merge ne[0]=F_down and ne[2]=C.
    int F_down = conv_out_len(conv_out_len(conv_out_len(n_mels)));
    int T_down = conv_out_len(conv_out_len(conv_out_len(chunk_T)));
    int C_out = (int)hp.enc_ds_hidden;
    int conv_in = F_down * C_out;
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3)); // (F, C, T, 1)
    x = ggml_reshape_2d(ctx0, x, conv_in, T_down);

    // conv_out: Linear(conv_in, d_model), NO bias.
    x = ggml_mul_mat(ctx0, enc.conv_out_w, x); // (d, T_down)

    ggml_set_name(x, "conv_stem_out");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return gf;
}

// ===========================================================================
// Audio encoder — transformer graph (32 layers + ln_post + proj1/2) over the
// full concatenated sequence with a block-diagonal windowed attention mask.
// ===========================================================================

static ggml_cgraph* jais_asr_build_encoder_xf_graph(jais_asr_context* ctx, int T_enc) {
    const auto& hp = ctx->model.hparams;
    const auto& enc = ctx->model.enc;
    const int d = (int)hp.enc_d_model;
    const int n_heads = (int)hp.enc_n_heads;
    const int head_dim = (int)hp.enc_head_dim;
    const int out_dim = (int)hp.enc_output_dim;

    struct ggml_init_params gparams = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(gparams);
    const ggml_context_ptr ctx0_owner(ctx0);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 16384, false);

    // Input: hidden states (d, T_enc), conv_out + pos already applied on host.
    ggml_tensor* x = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d, T_enc);
    ggml_set_name(x, "xf_input");
    ggml_set_input(x);

    // Block-diagonal windowed attention mask (F16 for flash_attn_ext).
    ggml_tensor* attn_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, T_enc, T_enc);
    ggml_set_name(attn_mask, "attn_mask");
    ggml_set_input(attn_mask);

    const float attn_scale = 1.0f / std::sqrt((float)head_dim);

    for (uint32_t il = 0; il < hp.enc_layers; il++) {
        const auto& blk = enc.blocks[il];
        ggml_tensor* residual = x;

        // Pre-LN self-attention
        ggml_tensor* h = ggml_norm(ctx0, x, hp.enc_ln_eps);
        h = ggml_add(ctx0, ggml_mul(ctx0, h, blk.attn_norm_w), blk.attn_norm_b);

        ggml_tensor* Q = ggml_add(ctx0, ggml_mul_mat(ctx0, blk.attn_q_w, h), blk.attn_q_b);
        ggml_tensor* K = ggml_add(ctx0, ggml_mul_mat(ctx0, blk.attn_k_w, h), blk.attn_k_b);
        ggml_tensor* V = ggml_add(ctx0, ggml_mul_mat(ctx0, blk.attn_v_w, h), blk.attn_v_b);

        Q = ggml_reshape_3d(ctx0, Q, head_dim, n_heads, T_enc);
        K = ggml_reshape_3d(ctx0, K, head_dim, n_heads, T_enc);
        V = ggml_reshape_3d(ctx0, V, head_dim, n_heads, T_enc);
        Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3)); // (hd, T, n_h)
        K = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));
        V = ggml_cont(ctx0, ggml_permute(ctx0, V, 0, 2, 1, 3));

        ggml_tensor* attn;
        if (ctx->enc_use_flash) {
            // flash_attn_ext output: (hd, n_h, T) → reshape to (d, T).
            attn = ggml_flash_attn_ext(ctx0, Q, K, V, attn_mask, attn_scale, 0.0f, 0.0f);
            attn = ggml_reshape_2d(ctx0, attn, d, T_enc);
        } else {
            // Manual masked-softmax attention (Vulkan-safe, issue #215). Produces
            // the identical (hd, n_h, T) → (d, T) layout as flash_attn_ext above.
            // Q,K,V are (hd, T, n_h) contiguous.
            ggml_tensor* scores = ggml_mul_mat(ctx0, K, Q);                           // (T_k, T_q, n_h)
            scores = ggml_soft_max_ext(ctx0, scores, attn_mask, attn_scale, 0.0f);    // mask over T_k
            ggml_tensor* V_perm = ggml_cont(ctx0, ggml_permute(ctx0, V, 1, 0, 2, 3)); // (T_k, hd, n_h)
            attn = ggml_mul_mat(ctx0, V_perm, scores);                                // (hd, T_q, n_h)
            attn = ggml_cont(ctx0, ggml_permute(ctx0, attn, 0, 2, 1, 3));             // (hd, n_h, T_q)
            attn = ggml_reshape_2d(ctx0, attn, d, T_enc);
        }

        ggml_tensor* attn_out = ggml_add(ctx0, ggml_mul_mat(ctx0, blk.attn_o_w, attn), blk.attn_o_b);
        x = ggml_add(ctx0, residual, attn_out);

        // Pre-LN FFN
        residual = x;
        h = ggml_norm(ctx0, x, hp.enc_ln_eps);
        h = ggml_add(ctx0, ggml_mul(ctx0, h, blk.ffn_norm_w), blk.ffn_norm_b);
        h = ggml_add(ctx0, ggml_mul_mat(ctx0, blk.ffn_fc1_w, h), blk.ffn_fc1_b);
        h = ggml_gelu_erf(ctx0, h);
        h = ggml_add(ctx0, ggml_mul_mat(ctx0, blk.ffn_fc2_w, h), blk.ffn_fc2_b);
        x = ggml_add(ctx0, residual, h);

        if (il == 0) {
            ggml_tensor* l0 = ggml_cont(ctx0, x);
            ggml_set_name(l0, "enc_layer_0");
            ggml_set_output(l0);
            ggml_build_forward_expand(gf, l0);
        }
    }

    // ln_post
    x = ggml_norm(ctx0, x, hp.enc_ln_eps);
    x = ggml_add(ctx0, ggml_mul(ctx0, x, enc.ln_post_w), enc.ln_post_b);

    // proj1 → gelu → proj2 (→ output_dim)
    x = ggml_add(ctx0, ggml_mul_mat(ctx0, enc.proj1_w, x), enc.proj1_b);
    x = ggml_gelu_erf(ctx0, x);
    x = ggml_add(ctx0, ggml_mul_mat(ctx0, enc.proj2_w, x), enc.proj2_b);
    (void)out_dim;

    ggml_set_name(x, "encoder_output");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return gf;
}

// ===========================================================================
// Audio encoder — execution
// ===========================================================================

extern "C" float* jais_asr_run_encoder(struct jais_asr_context* ctx, const float* mel, int n_mels, int T_mel,
                                       int* out_T_enc, int* out_d) {
    if (!ctx || !mel)
        return nullptr;
    const auto& hp = ctx->model.hparams;
    const int d = (int)hp.enc_d_model;
    const int out_dim = (int)hp.enc_output_dim;
    const int chunk_T = (int)hp.n_window * 2;                                   // 100
    const int T_chunk_down = conv_out_len(conv_out_len(conv_out_len(chunk_T))); // 13

    // ---- 1. Chunk + conv stem → concatenated hidden (d, T_enc) ----
    int num_chunks = (T_mel + chunk_T - 1) / chunk_T;
    if (num_chunks < 1)
        num_chunks = 1;
    std::vector<int> chunk_len(num_chunks, chunk_T);
    int tail = T_mel % chunk_T;
    if (tail > 0)
        chunk_len[num_chunks - 1] = tail;

    std::vector<int> valid_len(num_chunks);
    int T_enc = 0;
    for (int c = 0; c < num_chunks; c++) {
        valid_len[c] = feat_output_len(chunk_len[c]);
        if (valid_len[c] > T_chunk_down)
            valid_len[c] = T_chunk_down;
        T_enc += valid_len[c];
    }

    std::vector<float> hidden((size_t)d * T_enc, 0.0f); // (d, T_enc) ne-order (d fast)

    // Build the conv-stem graph fresh on every encoder invocation (#215).
    // The graph is still reused across the per-chunk loop below, which is
    // safe: the chunk allocs are identical, so the sched's gallocr never
    // regrows in between. Caching it ACROSS invocations is a use-after-free:
    // the larger xf/adapter/decode graphs regrow the shared sched's gallocr,
    // freeing the ggml_backend_buffer structs this graph's tensors still
    // point to, and the next sched_alloc_graph reads them (ASan:
    // heap-use-after-free in ggml_backend_sched_backend_from_buffer). On
    // native Vulkan the stale pointers instead corrupt the driver heap and
    // fault later, at vkResetCommandPool — the #215 RADV/NVIDIA segfault.
    if (ctx->cached_conv_ctx) {
        ggml_free(ctx->cached_conv_ctx);
        ctx->cached_conv_ctx = nullptr;
        ctx->cached_conv_gf = nullptr;
    }
    ctx->cached_conv_meta.assign(ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), 0);
    ggml_init_params aip = {ctx->cached_conv_meta.size(), ctx->cached_conv_meta.data(), true};
    ctx->cached_conv_ctx = ggml_init(aip);
    ctx->cached_conv_gf = jais_asr_build_conv_graph(ctx, chunk_T, ctx->cached_conv_ctx);

    int out_off = 0;
    for (int c = 0; c < num_chunks; c++) {
        std::vector<float> chunk_mel((size_t)n_mels * chunk_T, 0.0f);
        int t_start = c * chunk_T;
        int t_len = chunk_len[c];
        for (int t = 0; t < t_len; t++)
            for (int f = 0; f < n_mels; f++)
                chunk_mel[(size_t)f + n_mels * (size_t)t] = mel[(size_t)f * T_mel + t_start + t];

        ggml_cgraph* gf = ctx->cached_conv_gf;
        ggml_backend_sched_reset(ctx->sched);
        if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
            fprintf(stderr, "jais_asr: conv graph alloc failed (chunk %d)\n", c);
            return nullptr;
        }
        ggml_tensor* mel_in = ggml_graph_get_tensor(gf, "mel_input");
        ggml_backend_tensor_set(mel_in, chunk_mel.data(), 0, (size_t)n_mels * chunk_T * sizeof(float));
        if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "jais_asr: conv graph compute failed (chunk %d)\n", c);
            return nullptr;
        }
        ggml_tensor* cs = ggml_graph_get_tensor(gf, "conv_stem_out"); // (d, T_chunk_down)
        std::vector<float> chunk_out((size_t)d * T_chunk_down);
        ggml_backend_tensor_get(cs, chunk_out.data(), 0, chunk_out.size() * sizeof(float));

        // Keep first valid_len[c] frames; add per-chunk sinusoidal pos (0..valid-1).
        int valid = valid_len[c];
        for (int t = 0; t < valid; t++) {
            const float* pe = ctx->model.audio_pe.data() + (size_t)t * d;
            float* dst = hidden.data() + (size_t)(out_off + t) * d;
            const float* src = chunk_out.data() + (size_t)t * d;
            for (int j = 0; j < d; j++)
                dst[j] = src[j] + pe[j];
        }
        out_off += valid;
    }

    // ---- 2. Transformer over full sequence with block-diagonal windows ----
    // window_aftercnn = T_chunk_down * (n_window_infer / (2*n_window)).
    const int win = T_chunk_down * ((int)hp.n_window_infer / chunk_T);
    ggml_cgraph* gf = jais_asr_build_encoder_xf_graph(ctx, T_enc);
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        fprintf(stderr, "jais_asr: encoder xf alloc failed\n");
        return nullptr;
    }
    ggml_tensor* xin = ggml_graph_get_tensor(gf, "xf_input");
    ggml_backend_tensor_set(xin, hidden.data(), 0, (size_t)d * T_enc * sizeof(float));

    // Block-diagonal mask: window blocks of `win` frames, bidirectional within.
    {
        ggml_tensor* mask_t = ggml_graph_get_tensor(gf, "attn_mask");
        std::vector<ggml_fp16_t> mask((size_t)T_enc * T_enc);
        const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf_h = ggml_fp32_to_fp16(-INFINITY);
        std::vector<int> block_of(T_enc);
        for (int i = 0; i < T_enc; i++)
            block_of[i] = (win > 0) ? (i / win) : 0;
        for (int q = 0; q < T_enc; q++)
            for (int k = 0; k < T_enc; k++)
                mask[(size_t)q * T_enc + k] = (block_of[q] == block_of[k]) ? zero_h : ninf_h;
        ggml_backend_tensor_set(mask_t, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
    }

    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "jais_asr: encoder xf compute failed\n");
        return nullptr;
    }
    ggml_tensor* eo = ggml_graph_get_tensor(gf, "encoder_output"); // (out_dim, T_enc)
    float* result = (float*)malloc((size_t)out_dim * T_enc * sizeof(float));
    ggml_backend_tensor_get(eo, result, 0, (size_t)out_dim * T_enc * sizeof(float));
    if (const char* dp = crispasr_env::get("CRISPASR_JAIS_ASR_L0_DUMP")) {
        ggml_tensor* l0 = ggml_graph_get_tensor(gf, "enc_layer_0");
        if (l0) {
            std::vector<float> b((size_t)d * T_enc);
            ggml_backend_tensor_get(l0, b.data(), 0, b.size() * sizeof(float));
            FILE* f = fopen(dp, "wb");
            if (f) {
                fwrite(b.data(), sizeof(float), b.size(), f);
                fclose(f);
                fprintf(stderr, "jais_asr: dumped enc_layer_0 (%d,%d)\n", d, T_enc);
            }
        }
    }
    if (const char* dp = crispasr_env::get("CRISPASR_JAIS_ASR_ENC_DUMP")) {
        FILE* f = fopen(dp, "wb");
        if (f) {
            fwrite(result, sizeof(float), (size_t)out_dim * T_enc, f);
            fclose(f);
            fprintf(stderr, "jais_asr: dumped encoder_output (%d,%d) win=%d\n", out_dim, T_enc, win);
        }
    }

    if (out_T_enc)
        *out_T_enc = T_enc;
    if (out_d)
        *out_d = out_dim;
    return result;
}

// ===========================================================================
// Projector (LayerNorm → Linear → GELU → Linear: output_dim → llm_hidden)
// ===========================================================================

static ggml_cgraph* jais_asr_build_adapter_graph(jais_asr_context* ctx, int T_enc) {
    const auto& hp = ctx->model.hparams;
    const int d_enc = (int)hp.enc_output_dim;

    struct ggml_init_params gparams = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(gparams);
    const ggml_context_ptr ctx0_owner(ctx0);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 4096, false);

    ggml_tensor* enc_out = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d_enc, T_enc);
    ggml_set_name(enc_out, "enc_output_in");
    ggml_set_input(enc_out);

    const auto& pj = ctx->model.adapter;
    ggml_tensor* adapted = ggml_norm(ctx0, enc_out, hp.adapter_ln_eps);
    adapted = ggml_add(ctx0, ggml_mul(ctx0, adapted, pj.norm_w), pj.norm_b);
    adapted = ggml_add(ctx0, ggml_mul_mat(ctx0, pj.fc1_w, adapted), pj.fc1_b);
    adapted = ggml_gelu_erf(ctx0, adapted); // ACT2FN["gelu"] is the exact erf GELU
    adapted = ggml_add(ctx0, ggml_mul_mat(ctx0, pj.fc2_w, adapted), pj.fc2_b);
    ggml_set_name(adapted, "adapter_output");
    ggml_set_output(adapted);
    ggml_build_forward_expand(gf, adapted);
    return gf;
}

extern "C" float* jais_asr_run_adapter(struct jais_asr_context* ctx, const float* encoder_out, int T_enc, int d_enc,
                                       int* out_T, int* out_d) {
    if (!ctx || !encoder_out)
        return nullptr;
    const auto& hp = ctx->model.hparams;
    const int d_llm = (int)hp.llm_hidden;

    ggml_cgraph* gf = jais_asr_build_adapter_graph(ctx, T_enc);
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        fprintf(stderr, "jais_asr: adapter alloc failed\n");
        return nullptr;
    }
    ggml_tensor* in = ggml_graph_get_tensor(gf, "enc_output_in");
    ggml_backend_tensor_set(in, encoder_out, 0, (size_t)d_enc * T_enc * sizeof(float));
    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "jais_asr: adapter compute failed\n");
        return nullptr;
    }
    ggml_tensor* out = ggml_graph_get_tensor(gf, "adapter_output");
    if (!out)
        return nullptr;
    if (out_T)
        *out_T = T_enc;
    if (out_d)
        *out_d = d_llm;
    float* result = (float*)malloc((size_t)d_llm * T_enc * sizeof(float));
    ggml_backend_tensor_get(out, result, 0, (size_t)d_llm * T_enc * sizeof(float));
    return result;
}

// ===========================================================================
// LLM graph with KV cache (K2-Horizon dense)
// ===========================================================================

// K2HorizonRMSNorm: RMS statistics per group of d/G channels, then the full
// [d] weight. Rows are contiguous, so (d, T) → (d/G, G*T) is a free reshape.
static ggml_tensor* grouped_rms_norm(ggml_context* ctx0, ggml_tensor* x, ggml_tensor* w, int groups, float eps) {
    const int64_t d = x->ne[0], T = x->ne[1];
    ggml_tensor* h = ggml_cont(ctx0, x);
    h = ggml_reshape_2d(ctx0, h, d / groups, groups * T);
    h = ggml_rms_norm(ctx0, h, eps);
    h = ggml_reshape_2d(ctx0, h, d, T);
    return ggml_mul(ctx0, h, w);
}

static ggml_cgraph* jais_asr_build_llm_kv_graph(jais_asr_context* ctx, int n_tokens, int n_past, bool last_token_only) {
    const auto& hp = ctx->model.hparams;
    const auto& llm = ctx->model.llm;
    const int d = (int)hp.llm_hidden;
    const int n_heads = (int)hp.llm_n_heads;
    const int n_kv_heads = (int)hp.llm_n_kv_heads;
    const int head_dim = (int)hp.llm_head_dim;
    const int G = (int)hp.llm_norm_groups;
    const int Lk = n_past + n_tokens;

    struct ggml_init_params gparams = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(gparams);
    const ggml_context_ptr ctx0_owner(ctx0);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 16384, false);

    ggml_tensor* embeds_in = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d, n_tokens);
    ggml_set_name(embeds_in, "inputs_embeds");
    ggml_set_input(embeds_in);

    ggml_tensor* positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    ggml_tensor* causal_mask = nullptr;
    if (n_tokens > 1) {
        causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, Lk, n_tokens);
        ggml_set_name(causal_mask, "causal_mask");
        ggml_set_input(causal_mask);
    }

    core_attn::KvSelfAttnParams attn_p = {};
    attn_p.n_heads = n_heads;
    attn_p.n_kv_heads = n_kv_heads;
    attn_p.head_dim = head_dim;
    attn_p.n_kv_grp = n_heads / n_kv_heads;
    attn_p.n_ctx_orig = 0;
    attn_p.rope_theta = hp.llm_rope_theta;
    attn_p.rope_beta_fast = 32.0f;
    attn_p.rope_beta_slow = 1.0f;
    attn_p.attn_scale = 1.0f / std::sqrt((float)head_dim);
    attn_p.qk_norm_eps = hp.llm_rms_eps;
    attn_p.gqa_mode = core_attn::GQA_MANUAL_CONT;
    core_attn::use_view_kv(attn_p, core_attn::view_kv_enabled(ctx->backend, nullptr, false));
    attn_p.rope_type = GGML_ROPE_TYPE_NEOX;

    ggml_tensor* cur = embeds_in;
    for (uint32_t il = 0; il < hp.llm_layers; il++) {
        const auto& blk = llm.blocks[il];
        ggml_tensor* residual = cur;

        ggml_tensor* h = grouped_rms_norm(ctx0, cur, blk.attn_norm_w, G, hp.llm_rms_eps);

        ggml_tensor* attn_out =
            core_attn::kv_self_attn(ctx0, gf, h, blk.attn_q_w, blk.attn_k_w, blk.attn_v_w, blk.attn_o_w, nullptr,
                                    nullptr, positions, causal_mask, ctx->kv_k, ctx->kv_v, (int)il, n_past, attn_p);
        cur = ggml_add(ctx0, residual, attn_out);

        residual = cur;
        h = grouped_rms_norm(ctx0, cur, blk.ffn_norm_w, G, hp.llm_rms_eps);
        ggml_tensor* mlp = core_ffn::swiglu(ctx0, h, blk.ffn_gate_w, blk.ffn_up_w, blk.ffn_down_w);
        cur = ggml_add(ctx0, residual, mlp);
    }

    cur = grouped_rms_norm(ctx0, cur, llm.final_norm_w, G, hp.llm_rms_eps);

    if (last_token_only && n_tokens > 1)
        cur = ggml_view_2d(ctx0, cur, d, 1, cur->nb[1], (size_t)(n_tokens - 1) * cur->nb[1]);
    cur = ggml_mul_mat(ctx0, llm.lm_head_w, cur);
    ggml_set_name(cur, "logits");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    return gf;
}

// ===========================================================================
// KV cache management
// ===========================================================================

extern "C" bool jais_asr_kv_init(struct jais_asr_context* ctx, int max_ctx) {
    if (!ctx)
        return false;
    const auto& hp = ctx->model.hparams;
    const int n_layers = (int)hp.llm_layers;
    const int n_kv = (int)hp.llm_n_kv_heads;
    const int hd = (int)hp.llm_head_dim;

    ggml_type kv_type = core_attn::kv_dtype_from_env("jais_asr");

    struct ggml_init_params kv_params = {2 * ggml_tensor_overhead(), nullptr, true};
    ctx->kv_ctx = ggml_init(kv_params);
    ctx->kv_k = ggml_new_tensor_4d(ctx->kv_ctx, kv_type, hd, max_ctx, n_kv, n_layers);
    ctx->kv_v = ggml_new_tensor_4d(ctx->kv_ctx, kv_type, hd, max_ctx, n_kv, n_layers);
    ggml_set_name(ctx->kv_k, "kv_k");
    ggml_set_name(ctx->kv_v, "kv_v");

    ctx->kv_buf = ggml_backend_alloc_ctx_tensors(ctx->kv_ctx, ctx->backend);
    if (!ctx->kv_buf) {
        fprintf(stderr, "jais_asr: kv alloc failed for max_ctx=%d\n", max_ctx);
        ggml_free(ctx->kv_ctx);
        ctx->kv_ctx = nullptr;
        return false;
    }
    ctx->kv_max_ctx = max_ctx;
    ctx->kv_n_used = 0;
    ggml_backend_buffer_clear(ctx->kv_buf, 0);
    return true;
}

extern "C" void jais_asr_kv_reset(struct jais_asr_context* ctx) {
    if (ctx && ctx->kv_buf) {
        ggml_backend_buffer_clear(ctx->kv_buf, 0);
        ctx->kv_n_used = 0;
    }
}

extern "C" const char* jais_asr_token_text(struct jais_asr_context* ctx, int token_id) {
    if (!ctx || token_id < 0 || token_id >= (int)ctx->vocab.id_to_token.size())
        return nullptr;
    return ctx->vocab.id_to_token[token_id].c_str();
}

// ===========================================================================
// Embed tokens
// ===========================================================================

extern "C" float* jais_asr_embed_tokens(struct jais_asr_context* ctx, const int32_t* token_ids, int n_tokens) {
    if (!ctx || !token_ids || n_tokens <= 0)
        return nullptr;
    const int d = (int)ctx->model.hparams.llm_hidden;

    if (n_tokens == 1 && ctx->model.llm.embed_w) {
        const ggml_tensor* w = ctx->model.llm.embed_w;
        const size_t row_bytes = ggml_row_size(w->type, d);
        float* result = (float*)malloc((size_t)d * sizeof(float));
        if (!result)
            return nullptr;
        std::vector<uint8_t> raw(row_bytes);
        ggml_backend_tensor_get(w, raw.data(), (size_t)token_ids[0] * row_bytes, row_bytes);
        if (w->type == GGML_TYPE_F32)
            std::memcpy(result, raw.data(), (size_t)d * sizeof(float));
        else
            ggml_get_type_traits(w->type)->to_float(raw.data(), result, d);
        return result;
    }

    struct ggml_init_params gp = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(gp);
    ggml_cgraph* gf = ggml_new_graph(ctx0);
    ggml_tensor* ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(ids, "token_ids");
    ggml_set_input(ids);
    ggml_tensor* emb = ggml_get_rows(ctx0, ctx->model.llm.embed_w, ids);
    ggml_set_name(emb, "embeds");
    ggml_set_output(emb);
    ggml_build_forward_expand(gf, emb);

    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        ggml_free(ctx0);
        return nullptr;
    }
    ggml_backend_tensor_set(ids, token_ids, 0, (size_t)n_tokens * sizeof(int32_t));
    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx0);
        return nullptr;
    }
    ggml_tensor* out = ggml_graph_get_tensor(gf, "embeds");
    float* result = (float*)malloc((size_t)d * n_tokens * sizeof(float));
    ggml_backend_tensor_get(out, result, 0, (size_t)d * n_tokens * sizeof(float));
    ggml_free(ctx0);
    return result;
}

// ===========================================================================
// Run LLM with KV cache (prefill or single-step)
// ===========================================================================

extern "C" float* jais_asr_run_llm_kv(struct jais_asr_context* ctx, const float* inputs_embeds, int n_tokens,
                                      int n_past, int* out_n_tokens, int* out_vocab_size) {
    if (!ctx || !inputs_embeds || n_tokens <= 0 || !ctx->kv_k)
        return nullptr;
    const auto& hp = ctx->model.hparams;
    const int d = (int)hp.llm_hidden;
    const int vocab = (int)hp.llm_vocab_size;
    const int Lk = n_past + n_tokens;

    ggml_cgraph* gf = jais_asr_build_llm_kv_graph(ctx, n_tokens, n_past, /*last_token_only=*/true);
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        fprintf(stderr, "jais_asr: llm alloc failed\n");
        return nullptr;
    }
    ggml_tensor* emb_in = ggml_graph_get_tensor(gf, "inputs_embeds");
    ggml_backend_tensor_set(emb_in, inputs_embeds, 0, (size_t)d * n_tokens * sizeof(float));

    ggml_tensor* pos_in = ggml_graph_get_tensor(gf, "positions");
    std::vector<int32_t> positions(n_tokens);
    for (int i = 0; i < n_tokens; i++)
        positions[i] = n_past + i;
    ggml_backend_tensor_set(pos_in, positions.data(), 0, (size_t)n_tokens * sizeof(int32_t));

    if (n_tokens > 1) {
        ggml_tensor* mask_in = ggml_graph_get_tensor(gf, "causal_mask");
        std::vector<ggml_fp16_t> mask((size_t)Lk * n_tokens);
        const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t neginf_h = ggml_fp32_to_fp16(-INFINITY);
        for (int q = 0; q < n_tokens; q++) {
            int abs_q = n_past + q;
            for (int k = 0; k < Lk; k++)
                mask[(size_t)q * Lk + k] = (k <= abs_q) ? zero_h : neginf_h;
        }
        ggml_backend_tensor_set(mask_in, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
    }

    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "jais_asr: llm compute failed\n");
        return nullptr;
    }
    ggml_tensor* logits_t = ggml_graph_get_tensor(gf, "logits");
    if (!logits_t)
        return nullptr;
    if (out_n_tokens)
        *out_n_tokens = 1;
    if (out_vocab_size)
        *out_vocab_size = vocab;
    float* result = (float*)malloc((size_t)vocab * sizeof(float));
    ggml_backend_tensor_get(logits_t, result, 0, (size_t)vocab * sizeof(float));
    ctx->kv_n_used = Lk;
    return result;
}

// ===========================================================================
// Prompt — chat_template.jinja, default mode, add_generation_prompt=True:
//   <|ifm|begin_of_text|><|ifm|im_start|>user\n<audio> [audio×N] </audio>
//   <|ifm|im_end|><|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>
// The converter tokenizes the text around the placeholders with the
// checkpoint's tokenizer. A language prefill appends `[TAG]` (the template's
// language_prefill), which rules out the [IFM-NoTranscript] abstention.
// ===========================================================================

extern "C" int jais_asr_build_prompt(struct jais_asr_context* ctx, int n_audio, int32_t* out_ids, int max_ids) {
    if (!ctx || !out_ids || n_audio < 0)
        return -1;
    const auto& hp = ctx->model.hparams;
    const int n_total =
        (int)(hp.prompt_prefix.size() + hp.prompt_suffix.size()) + n_audio + (ctx->prefill_tag_id >= 0 ? 3 : 0);
    if (n_total > max_ids)
        return -1;
    int n = 0;
    for (int32_t id : hp.prompt_prefix)
        out_ids[n++] = id;
    for (int i = 0; i < n_audio; i++)
        out_ids[n++] = (int32_t)hp.audio_placeholder_id;
    for (int32_t id : hp.prompt_suffix)
        out_ids[n++] = id;
    if (ctx->prefill_tag_id >= 0) {
        out_ids[n++] = (int32_t)hp.bracket_open_id;
        out_ids[n++] = ctx->prefill_tag_id;
        out_ids[n++] = (int32_t)hp.bracket_close_id;
    }
    return n;
}

// postprocess.split_text: leading `[...]` spans (no newline, <= 64 chars each,
// within the first 160 chars) are decision metadata. A span whose body starts
// with "IF" (any case) is the [IFM-NoTranscript] abstention → empty text.
static std::string jais_asr_strip_decision_tag(const std::string& text) {
    size_t pos = 0;
    bool any = false;
    while (pos <= 160) {
        size_t p = pos;
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t'))
            p++;
        if (p >= text.size() || text[p] != '[')
            break;
        const size_t close = text.find_first_of("]\n", p + 1);
        if (close == std::string::npos || text[close] != ']' || close - p - 1 > 64)
            break;
        std::string body = text.substr(p + 1, close - p - 1);
        const size_t b0 = body.find_first_not_of(" \t\r\n");
        if (b0 != std::string::npos && body.size() >= b0 + 2 && std::toupper((unsigned char)body[b0]) == 'I' &&
            std::toupper((unsigned char)body[b0 + 1]) == 'F')
            return "";
        any = true;
        pos = close + 1;
    }
    if (!any)
        return text;
    const size_t start = text.find_first_not_of(" \t\r\n", pos);
    return start == std::string::npos ? std::string() : text.substr(start);
}

// ===========================================================================
// High-level transcribe
// ===========================================================================

static char* jais_asr_impl(struct jais_asr_context* ctx, const float* samples, int n_samples, jais_asr_token_cb on_tok,
                           void* userdata) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;
    const auto& hp = ctx->model.hparams;
    const int d_llm = (int)hp.llm_hidden;
    jais_asr_bench_stage _b_total("total");

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "jais_asr: %d samples (%.1f s)\n", n_samples, (float)n_samples / (float)hp.sample_rate);

    // 1. Mel
    int n_mels = 0, T_mel = 0;
    float* mel = nullptr;
    {
        jais_asr_bench_stage _b("mel");
        mel = jais_asr_compute_mel(ctx, samples, n_samples, &n_mels, &T_mel);
    }
    if (!mel) {
        fprintf(stderr, "jais_asr: mel failed\n");
        return nullptr;
    }

    // 2. Encoder
    int T_enc = 0, enc_d = 0;
    float* encoder_out = nullptr;
    {
        jais_asr_bench_stage _b("encoder");
        encoder_out = jais_asr_run_encoder(ctx, mel, n_mels, T_mel, &T_enc, &enc_d);
    }
    free(mel);
    if (!encoder_out) {
        fprintf(stderr, "jais_asr: encoder failed\n");
        return nullptr;
    }
    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "jais_asr: encoder %d frames × %d dims\n", T_enc, enc_d);

    // 3. Adapter
    int adapt_T = 0, adapt_d = 0;
    float* audio_embeds = nullptr;
    {
        jais_asr_bench_stage _b("adapter");
        audio_embeds = jais_asr_run_adapter(ctx, encoder_out, T_enc, enc_d, &adapt_T, &adapt_d);
    }
    free(encoder_out);
    if (!audio_embeds)
        return nullptr;

    // 4. Build prompt + embed text tokens
    std::vector<int32_t> prompt_ids((size_t)T_enc + hp.prompt_prefix.size() + hp.prompt_suffix.size() + 3);
    int n_prompt = jais_asr_build_prompt(ctx, T_enc, prompt_ids.data(), (int)prompt_ids.size());
    if (n_prompt < 0) {
        free(audio_embeds);
        return nullptr;
    }
    prompt_ids.resize(n_prompt);

    if (ctx->params.verbosity >= 1) {
        fprintf(stderr, "jais_asr: %d mel frames, %d enc tokens, %d prompt tokens\n", T_mel, T_enc, n_prompt);
        fprintf(stderr, "jais_asr: prompt first6:");
        for (int i = 0; i < std::min(6, n_prompt); i++)
            fprintf(stderr, " %d", prompt_ids[i]);
        fprintf(stderr, " ... last3:");
        for (int i = std::max(0, n_prompt - 3); i < n_prompt; i++)
            fprintf(stderr, " %d", prompt_ids[i]);
        fprintf(stderr, "\n");
    }

    float* text_embeds = jais_asr_embed_tokens(ctx, prompt_ids.data(), n_prompt);
    if (!text_embeds) {
        free(audio_embeds);
        return nullptr;
    }

    // 5. Scatter audio embeddings at placeholder positions
    {
        int audio_idx = 0;
        for (int pos = 0; pos < n_prompt; pos++) {
            if (prompt_ids[pos] == (int32_t)hp.audio_placeholder_id && audio_idx < T_enc) {
                memcpy(text_embeds + (size_t)pos * d_llm, audio_embeds + (size_t)audio_idx * d_llm,
                       (size_t)d_llm * sizeof(float));
                audio_idx++;
            }
        }
    }
    free(audio_embeds);

    // 6. KV cache + prefill
    const int max_new = ctx->max_new_tokens > 0 ? ctx->max_new_tokens : (int)hp.max_new_tokens;
    int max_ctx = n_prompt + max_new;
    if (ctx->kv_k) {
        if (ctx->kv_max_ctx < max_ctx) {
            if (ctx->kv_buf)
                ggml_backend_buffer_free(ctx->kv_buf);
            if (ctx->kv_ctx)
                ggml_free(ctx->kv_ctx);
            ctx->kv_buf = nullptr;
            ctx->kv_ctx = nullptr;
            ctx->kv_k = nullptr;
            ctx->kv_v = nullptr;
            jais_asr_kv_init(ctx, max_ctx);
        } else {
            jais_asr_kv_reset(ctx);
        }
    } else {
        jais_asr_kv_init(ctx, max_ctx);
    }

    int vocab = 0;
    float* logits = jais_asr_run_llm_kv(ctx, text_embeds, n_prompt, 0, nullptr, &vocab);
    free(text_embeds);
    if (!logits)
        return nullptr;

    // 7. Decode  (max_new computed above, honors --max-new-tokens, #292)
    std::vector<int32_t> generated;
    if (ctx->beam_size > 1) {
        auto replay = [&vocab](jais_asr_context* c, const int32_t* toks, int n, int prompt_len) -> float* {
            float* emb = jais_asr_embed_tokens(c, toks, n);
            if (!emb)
                return nullptr;
            int dummy = 0;
            float* lg = jais_asr_run_llm_kv(c, emb, n, prompt_len, &dummy, &vocab);
            std::free(emb);
            return lg;
        };
        core_beam_decode::Config cfg;
        cfg.max_new_tokens = max_new;
        cfg.eos_id = (int)hp.eos_token_id;
        cfg.vocab_size = vocab;
        cfg.beam_size = ctx->beam_size;
        cfg.prompt_len = n_prompt;
        core_kv_slots::keep_words(cfg, {ctx->kv_k, ctx->kv_v});
        auto br = core_beam_decode::run_with_probs(ctx, logits, replay, cfg);
        generated = std::move(br.tokens);
        logits = nullptr;
        while (!generated.empty() &&
               std::find(hp.eos_ids.begin(), hp.eos_ids.end(), generated.back()) != hp.eos_ids.end())
            generated.pop_back();
    } else {
        // HF RepetitionPenaltyLogitsProcessor (generation_config repetition_penalty):
        // every id already in input_ids — the prompt included — has its logit
        // divided by p when positive and multiplied by p when negative.
        const float rp = hp.repetition_penalty;
        std::vector<char> seen((size_t)vocab, 0);
        for (int32_t id : prompt_ids)
            if (id >= 0 && id < vocab)
                seen[id] = 1;
        auto is_eos = [&](int id) { return std::find(hp.eos_ids.begin(), hp.eos_ids.end(), id) != hp.eos_ids.end(); };
        for (int step = 0; step < max_new; step++) {
            if (rp != 1.0f)
                for (int i = 0; i < vocab; i++)
                    if (seen[i])
                        logits[i] = logits[i] > 0.0f ? logits[i] / rp : logits[i] * rp;
            // NaN-robust argmax (see canary_qwen note): seed -inf, skip non-finite,
            // abort if the whole row is non-finite.
            int best_id = -1;
            float best_val = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < vocab; i++)
                if (std::isfinite(logits[i]) && logits[i] > best_val) {
                    best_val = logits[i];
                    best_id = i;
                }
            if (best_id < 0) {
                free(logits);
                logits = nullptr;
                fprintf(stderr, "jais_asr: non-finite logits at step %d — aborting decode\n", step);
                break;
            }
            float tok_prob = 0.0f;
            if (on_tok && !is_eos(best_id)) {
                float s = 0.0f;
                for (int i = 0; i < vocab; i++)
                    if (std::isfinite(logits[i]))
                        s += expf(logits[i] - best_val);
                tok_prob = (s > 0.0f) ? (1.0f / s) : 0.0f;
            }
            free(logits);
            logits = nullptr;
            if (ctx->params.verbosity >= 1 && step < 5)
                fprintf(stderr, "jais_asr: step %d argmax=%d (%.4f)\n", step, best_id, best_val);
            if (is_eos(best_id))
                break;
            generated.push_back(best_id);
            seen[best_id] = 1;
            if (on_tok)
                on_tok(best_id, tok_prob, userdata);
            float* next_emb = jais_asr_embed_tokens(ctx, &best_id, 1);
            if (!next_emb)
                break;
            int dummy = 0;
            logits = jais_asr_run_llm_kv(ctx, next_emb, 1, n_prompt + (int)generated.size() - 1, &dummy, &vocab);
            free(next_emb);
            if (!logits)
                break;
        }
        if (logits)
            free(logits);
    }

    // 8. Detokenize
    std::string result;
    for (int id : generated) {
        const char* t = jais_asr_token_text(ctx, id);
        if (t)
            result += core_bpe::token_bytes_to_utf8(t);
    }
    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "jais_asr: %zu tokens: \"%s\"\n", generated.size(), result.substr(0, 120).c_str());

    // Collapse degenerate greedy n-gram loops (issue #218). Greedy decode
    // occasionally falls into a repeated-phrase attractor ("Hey, hey, hey, ..."
    // / "run hey hey hey run ...") and emits it up to max_new; upstream MOSS has
    // no post-process for this, so we clean the text here. The transform is a
    // no-op on non-degenerate transcripts (only immediate n-gram repeats beyond
    // the cap are trimmed), so it leaves clean slices byte-identical. Opt out
    // with CRISPASR_JAIS_ASR_NO_LOOPFIX=1 for raw upstream-parity output
    // (e.g. token/text diff-harness comparisons against the Python reference).
    {
        const char* no_fix = std::getenv("CRISPASR_JAIS_ASR_NO_LOOPFIX");
        if (!(no_fix && no_fix[0] == '1')) {
            std::string fixed = core_ngram::fix_loops(result);
            if (fixed != result && ctx->params.verbosity >= 1)
                fprintf(stderr, "jais_asr: collapsed n-gram loop(s) (%zu → %zu chars)\n", result.size(), fixed.size());
            result = std::move(fixed);
        }
    }

    ctx->last_raw = result;
    if (ctx->prefill_tag_id >= 0) // the prefilled tag is in the prompt, not the output
        ctx->last_raw = "[" + ctx->model.hparams.lang_tags[ctx->prefill_tag_index] + "]" + result;
    result = jais_asr_strip_decision_tag(result);

    char* out = (char*)malloc(result.size() + 1);
    memcpy(out, result.c_str(), result.size() + 1);
    return out;
}

extern "C" char* jais_asr_transcribe(struct jais_asr_context* ctx, const float* samples, int n_samples) {
    return jais_asr_impl(ctx, samples, n_samples, nullptr, nullptr);
}

extern "C" void jais_asr_transcribe_cb(struct jais_asr_context* ctx, const float* samples, int n_samples,
                                       jais_asr_token_cb cb, void* userdata) {
    char* s = jais_asr_impl(ctx, samples, n_samples, cb, userdata);
    free(s);
}

// ===========================================================================
// Init / Free
// ===========================================================================

extern "C" struct jais_asr_context_params jais_asr_context_default_params(void) {
    jais_asr_context_params p;
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = false;
    p.flash_attn = false;
    return p;
}

extern "C" struct jais_asr_context* jais_asr_init_from_file(const char* path_model,
                                                            struct jais_asr_context_params params) {
    auto* ctx = new jais_asr_context();
    ctx->params = params;
    ctx->n_threads = params.n_threads;
    ctx->model_path = path_model;

    ctx->backend =
        params.use_gpu ? crispasr_init_gpu_backend(params.n_threads) : core_cpu_backend::init(params.n_threads);
    if (!ctx->backend)
        ctx->backend = core_cpu_backend::init();
    ctx->backend_cpu = core_cpu_backend::init();
    if (ctx->backend_cpu)
        core_cpu_backend::set_n_threads(ctx->backend_cpu, ctx->n_threads);

    // #215 resolved: the native-Vulkan (RADV/NVIDIA) segfault was a use-after-free
    // in run_encoder's conv-stem graph cached across encoder invocations (see the
    // comment there); the GPU is the default again on all Vulkan drivers.
    // CRISPASR_JAIS_ASR_FORCE_CPU=1 remains as an escape hatch.
    {
        const char* force_cpu = std::getenv("CRISPASR_JAIS_ASR_FORCE_CPU");
        if (force_cpu && force_cpu[0] == '1')
            ctx->backend = ctx->backend_cpu;
    }
    if (core_cpu_backend::is_cpu(ctx->backend))
        core_cpu_backend::set_n_threads(ctx->backend, ctx->n_threads);

    // Encoder attention path (issue #215). On Vulkan the encoder uses the manual
    // soft_max_ext attention rather than flash_attn_ext (avoids the FA split-k /
    // mask-opt resource path; it is the same op sequence the LM decode runs).
    {
        const char* force_flash = std::getenv("CRISPASR_JAIS_ASR_ENC_FLASH");
        const char* force_manual = std::getenv("CRISPASR_JAIS_ASR_ENC_MANUAL");
        if (force_flash && force_flash[0] == '1') {
            ctx->enc_use_flash = true;
        } else if (force_manual && force_manual[0] == '1') {
            ctx->enc_use_flash = false;
        } else {
            ctx->enc_use_flash = !backend_is_vulkan(ctx->backend);
        }
        if (!ctx->enc_use_flash && backend_is_vulkan(ctx->backend)) {
            fprintf(stderr, "jais_asr: Vulkan backend detected — encoder using manual "
                            "soft_max_ext attention (flash_attn_ext segfaults on Vulkan, issue #215; "
                            "set CRISPASR_JAIS_ASR_ENC_FLASH=1 to override)\n");
        }
    }

    if (!jais_asr_load_model(ctx->model, ctx->vocab, path_model, ctx->backend)) {
        fprintf(stderr, "jais_asr: failed to load model from %s\n", path_model);
        jais_asr_free(ctx);
        return nullptr;
    }

    {
        int n_be = 0;
        ggml_backend_t backends[2];
        backends[n_be++] = ctx->backend;
        if (ctx->backend_cpu && ctx->backend_cpu != ctx->backend)
            backends[n_be++] = ctx->backend_cpu;
        ctx->sched = ggml_backend_sched_new(backends, nullptr, n_be, 16384, false, false);
        crispasr_imatrix_install(ctx->sched); // no-op unless CRISPASR_IMATRIX_OUT is set
    }
    ctx->compute_meta.resize(ggml_tensor_overhead() * 16384 + ggml_graph_overhead_custom(16384, false));
    return ctx;
}

extern "C" void jais_asr_free(struct jais_asr_context* ctx) {
    if (!ctx)
        return;
    if (ctx->cached_conv_ctx)
        ggml_free(ctx->cached_conv_ctx);
    if (ctx->kv_buf)
        ggml_backend_buffer_free(ctx->kv_buf);
    if (ctx->kv_ctx)
        ggml_free(ctx->kv_ctx);
    if (ctx->sched)
        ggml_backend_sched_free(ctx->sched);
    if (ctx->model.buf)
        core_gguf::release_weight_buffer(ctx->model.buf);
    if (ctx->model.ctx)
        ggml_free(ctx->model.ctx);
    if (ctx->backend_cpu && ctx->backend_cpu != ctx->backend)
        ggml_backend_free(ctx->backend_cpu);
    if (ctx->backend)
        ggml_backend_free(ctx->backend);
    delete ctx;
}

extern "C" const char* jais_asr_last_raw(struct jais_asr_context* ctx) {
    return ctx ? ctx->last_raw.c_str() : "";
}

extern "C" bool jais_asr_set_language(struct jais_asr_context* ctx, const char* language) {
    if (!ctx)
        return false;
    std::string lang = language ? language : "";
    for (auto& c : lang)
        c = (char)std::tolower((unsigned char)c);
    ctx->prefill_tag_id = -1;
    if (lang.empty() || lang == "auto" || lang == "ar" || lang == "ara")
        return true;
    const auto& hp = ctx->model.hparams;
    for (size_t i = 0; i < hp.lang_tags.size(); i++) {
        std::string t = hp.lang_tags[i];
        for (auto& c : t)
            c = (char)std::tolower((unsigned char)c);
        if (t == lang) {
            ctx->prefill_tag_id = hp.lang_tag_ids[i];
            ctx->prefill_tag_index = i;
            return true;
        }
    }
    return false;
}

extern "C" void jais_asr_set_beam_size(struct jais_asr_context* ctx, int beam_size) {
    if (ctx)
        ctx->beam_size = beam_size > 0 ? beam_size : 1;
}

// Forward --max-new-tokens; <= 0 keeps generation_config's max_new_tokens.
extern "C" void jais_asr_set_max_new_tokens(struct jais_asr_context* ctx, int max_new_tokens) {
    if (ctx && max_new_tokens > 0)
        ctx->max_new_tokens = max_new_tokens;
}
