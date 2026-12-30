// granite_speech.cpp — ibm-granite/granite-4.0-1b-speech ggml runtime
//
// Three-module speech-LLM:
//   1. 16-layer Conformer encoder (Macaron FFN, depthwise conv, rel pos emb)
//   2. 2-layer BLIP-2 Q-Former projector (3 learned query tokens → 3 LLM tokens)
//   3. 40-layer Granite 1B LLM (GQA 16/4, μP multipliers, RoPE)

#include "granite_speech.h"
#include "core/gguf_loader.h"
#include "core/thread_object.h"
#include "core/gpu_layers.h"
#include "core/crispasr_env.h"
#include <chrono>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include "core/ffn.h"
#include "core/attention.h"
#include "core/bpe.h"
#include "core/conformer_ibm.h"
#include "core/cpu_ops.h"
#include "core/fft.h"
#include "core/granite_llm.h"
#include "core/granite_q8_policy.h"
#include "core/mel.h"
#include "core/qformer.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "crispasr_imatrix.h"
#include "ggml-cpu.h"
#include "gguf.h"

#if defined(HAVE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

// §176d: env-gated fallback to scalar cpu_linear for A/B testing.
static bool granite_force_scalar() {
    static int v = -1;
    if (v < 0)
        v = (crispasr_env::get("CRISPASR_GRANITE_FORCE_SCALAR") != nullptr) ? 1 : 0;
    return v != 0;
}

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <algorithm>
#include <climits>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ===========================================================================
// Bench instrumentation
// ===========================================================================
//
// Enable per-stage timing with `GRANITE_BENCH=1`. The cost when disabled is
// one cached env-var read per stage (≈1 ns) — safe to leave compiled in.
// Useful for A/B-ing the CPU-loop encoder vs the GRANITE_ENCODER_GRAPH=1
// path and for spotting which stage dominates after future changes.

static bool granite_bench_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_GRANITE_BENCH");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

struct granite_bench_stage {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit granite_bench_stage(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~granite_bench_stage() {
        if (!granite_bench_enabled())
            return;
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        fprintf(stderr, "  bench: %-22s %.2f ms\n", name, ms);
    }
};

// ===========================================================================
// Hyperparameters
// ===========================================================================

struct granite_speech_hparams {
    uint32_t sample_rate = 16000;
    uint32_t n_mels = 80;

    // Encoder
    uint32_t enc_n_layers = 16;
    uint32_t enc_d_model = 1024;
    uint32_t enc_n_heads = 8;
    uint32_t enc_head_dim = 128;
    uint32_t enc_input_dim = 160;
    uint32_t enc_conv_kernel = 15;
    uint32_t enc_ff_dim = 4096;
    uint32_t enc_context_size = 200; // block-local attention window
    uint32_t enc_max_pos_emb = 512;  // Shaw RPE table half-width

    // Projector (Q-Former)
    uint32_t proj_n_layers = 2;
    uint32_t proj_d_model = 1024;
    uint32_t proj_n_heads = 16;
    uint32_t proj_ff_dim = 4096;
    // For granite-speech-4.1-2b-plus: encoder feeds the projector a
    // concatenation of (cat_layers + final_layer). Default = same as
    // proj_d_model (no concat). Plus sets it to 2 * proj_d_model = 2048.
    uint32_t proj_encoder_hidden_size = 1024;
    // Comma-separated 0-indexed encoder layer indices to concatenate
    // with the final layer output before the projector. Empty = no
    // concat (base / 4.0 / 4.1 base behaviour). Plus = "3".
    std::string proj_cat_layers = "";

    // LLM
    uint32_t llm_n_layers = 40;
    uint32_t llm_d_model = 2048;
    uint32_t llm_n_heads = 16;
    uint32_t llm_n_kv_heads = 4;
    uint32_t llm_head_dim = 128;
    uint32_t llm_ff_dim = 4096;
    float llm_rope_theta = 10000.0f;
    core_granite_llm::RopeScaling llm_rope;
    float llm_rms_eps = 1e-5f;
    uint32_t llm_vocab_size = 100353;

    // μP multipliers
    float embedding_multiplier = 12.0f;
    float attention_multiplier = 0.0078125f; // 1/128
    float residual_multiplier = 0.22f;
    float logits_scaling = 8.0f;

    uint32_t downsample_rate = 5;
    uint32_t window_size = 15;
    uint32_t audio_token_index = 100352;

    // Control-token ids used by the CLI adapter (the C++ decode loop needs
    // them to stop on EOS and to splice audio features at the correct
    // position). Default to the granite-4.0-1b values so older GGUFs
    // without these keys keep working unchanged.
    uint32_t eos_token_id = 100257;
    uint32_t bos_token_id = 100257;
};

// ===========================================================================
// Model tensors
// ===========================================================================

struct granite_enc_block {
    // Attention
    ggml_tensor* attn_norm_w = nullptr;
    ggml_tensor* attn_norm_b = nullptr;
    ggml_tensor* attn_q_w = nullptr;
    ggml_tensor* attn_kv_w = nullptr; // combined K+V: (2*head_dim*n_heads, d_model)
    ggml_tensor* attn_out_w = nullptr;
    ggml_tensor* attn_out_b = nullptr;
    ggml_tensor* attn_rel_pos_w = nullptr; // (max_pos*2+1, head_dim)

    // Conv module
    ggml_tensor* conv_up_w = nullptr;
    ggml_tensor* conv_up_b = nullptr;
    ggml_tensor* conv_dw_w = nullptr; // depthwise: (2*d_model, 1, kernel)
    ggml_tensor* conv_bn_w = nullptr;
    ggml_tensor* conv_bn_b = nullptr;
    ggml_tensor* conv_bn_mean = nullptr;
    ggml_tensor* conv_bn_var = nullptr;
    ggml_tensor* conv_down_w = nullptr;
    ggml_tensor* conv_down_b = nullptr;
    ggml_tensor* conv_norm_w = nullptr;
    ggml_tensor* conv_norm_b = nullptr;

    // FFN1 (Macaron pre)
    ggml_tensor* ff1_norm_w = nullptr;
    ggml_tensor* ff1_norm_b = nullptr;
    ggml_tensor* ff1_up_w = nullptr;
    ggml_tensor* ff1_up_b = nullptr;
    ggml_tensor* ff1_down_w = nullptr;
    ggml_tensor* ff1_down_b = nullptr;

    // FFN2 (Macaron post)
    ggml_tensor* ff2_norm_w = nullptr;
    ggml_tensor* ff2_norm_b = nullptr;
    ggml_tensor* ff2_up_w = nullptr;
    ggml_tensor* ff2_up_b = nullptr;
    ggml_tensor* ff2_down_w = nullptr;
    ggml_tensor* ff2_down_b = nullptr;

    // Post-norm
    ggml_tensor* post_norm_w = nullptr;
    ggml_tensor* post_norm_b = nullptr;
};

struct granite_proj_block {
    // Self-attention
    ggml_tensor *sa_q_w = nullptr, *sa_q_b = nullptr;
    ggml_tensor *sa_k_w = nullptr, *sa_k_b = nullptr;
    ggml_tensor *sa_v_w = nullptr, *sa_v_b = nullptr;
    ggml_tensor *sa_out_w = nullptr, *sa_out_b = nullptr;
    ggml_tensor *sa_norm_w = nullptr, *sa_norm_b = nullptr;

    // Cross-attention
    ggml_tensor *ca_q_w = nullptr, *ca_q_b = nullptr;
    ggml_tensor *ca_k_w = nullptr, *ca_k_b = nullptr;
    ggml_tensor *ca_v_w = nullptr, *ca_v_b = nullptr;
    ggml_tensor *ca_out_w = nullptr, *ca_out_b = nullptr;
    ggml_tensor *ca_norm_w = nullptr, *ca_norm_b = nullptr;

    // FFN
    ggml_tensor *ffn_up_w = nullptr, *ffn_up_b = nullptr;
    ggml_tensor *ffn_down_w = nullptr, *ffn_down_b = nullptr;
    ggml_tensor *ffn_norm_w = nullptr, *ffn_norm_b = nullptr;
};

struct granite_llm_block {
    ggml_tensor* attn_norm_w = nullptr;
    ggml_tensor* attn_q_w = nullptr;
    ggml_tensor* attn_k_w = nullptr;
    ggml_tensor* attn_v_w = nullptr;
    ggml_tensor* attn_out_w = nullptr;
    ggml_tensor* ffn_norm_w = nullptr;
    ggml_tensor* ffn_gate_w = nullptr;
    ggml_tensor* ffn_up_w = nullptr;
    ggml_tensor* ffn_down_w = nullptr;
};

struct granite_speech_model {
    granite_speech_hparams hparams;

    struct {
        ggml_tensor* input_w = nullptr;
        ggml_tensor* input_b = nullptr;
        ggml_tensor* mel_filters = nullptr;
        ggml_tensor* mel_window = nullptr;
        // Mid-CTC residual (applied after layer 8)
        ggml_tensor* ctc_out_w = nullptr; // (1024, 348)
        ggml_tensor* ctc_out_b = nullptr; // (348,)
        ggml_tensor* ctc_mid_w = nullptr; // (348, 1024)
        ggml_tensor* ctc_mid_b = nullptr; // (1024,)
        std::vector<granite_enc_block> blocks;
    } encoder;

    struct {
        ggml_tensor* query = nullptr; // (1, n_query, d_model)
        ggml_tensor* ln_w = nullptr;
        ggml_tensor* ln_b = nullptr;
        ggml_tensor* linear_w = nullptr; // (llm_d, proj_d)
        ggml_tensor* linear_b = nullptr;
        std::vector<granite_proj_block> blocks;
    } projector;

    struct {
        ggml_tensor* token_embd_w = nullptr;
        ggml_tensor* output_norm_w = nullptr;
        ggml_tensor* output_w = nullptr; // separate lm_head (not tied)
        std::vector<granite_llm_block> blocks;
    } llm;

    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    // PLAN #69a: optional second buffer for layers spilled to CPU.
    ggml_backend_buffer_t buf_cpu = nullptr;
    core_gguf::Q8Copies q8, llm_q8; // matrices of the encoder and of the LLM, see quantize_matrices()
    std::map<std::string, ggml_tensor*> tensors;
};

struct granite_speech_context {
    granite_speech_context_params params;
    granite_speech_model model;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    std::vector<uint8_t> compute_meta;

    ggml_context* kv_ctx = nullptr;
    ggml_backend_buffer_t kv_buf = nullptr;
    ggml_tensor* kv_k = nullptr;
    ggml_tensor* kv_v = nullptr;

    int n_threads = 4;
    // Explicit provisional CPU policy; capture the option at model load so
    // cached decoding graphs never disagree with newly built graphs.
    bool stable_q8_sgemm = false;

    // Cached bucketed LLM-decode graph: fixed KV read extent (dec_bucket_len)
    // keeps topology shape-stable across steps for CUDA-graph capture. nullptr
    // until granite_speech_set_decode_bucket is called.
    ggml_cgraph* cached_dec_gf = nullptr;
    ggml_context* cached_dec_ctx = nullptr;
    std::vector<uint8_t> cached_dec_meta;
    int cached_dec_bucket = 0;         // fixed Lk the cached graph was built for
    std::vector<uint8_t> dec_mask_buf; // host staging for the Lk fp16 mask
    int dec_bucket_len = 0;
    // Argmax-fused variant: appends ggml_argmax so the greedy loop D2Hs one
    // int32 token id instead of the full vocab logits. Built lazily.
    ggml_cgraph* cached_argmax_gf = nullptr;
    // True when cached_argmax_gf folds the embed lookup inline (non-quantized
    // token embedding); otherwise the caller supplies a pre-computed embeds.
    bool dec_fused_embed = false;

    // Raw-gallocr allocate-once decode (Metal/Vulkan/CPU — i.e. backends with
    // no CUDA-graph capture). The bucketed decode graph is shape-stable, so we
    // allocate it ONCE via a persistent ggml_gallocr on the single GPU backend
    // and reuse it across steps with ggml_backend_graph_compute — skipping the
    // per-step ggml_backend_sched_reset + sched_alloc_graph (which CUDA capture
    // requires but which is pure overhead without it). gallocr_alloc_graph does
    // not mutate the graph, so the same object is re-fed each step. Mirrors the
    // chatterbox s3gen §208 single-backend path. CUDA keeps the sched path so
    // ggml-cuda graph capture still engages. One allocator per cached graph.
    ggml_gallocr_t dec_galloc = nullptr;    // for cached_dec_gf (logits)
    ggml_gallocr_t argmax_galloc = nullptr; // for cached_argmax_gf (greedy)
    int dec_use_gallocr = -1;               // -1 undecided, 0 sched, 1 gallocr
    // Decode profiling accumulators (CRISPASR_GRANITE_DEC_PROFILE). Measure the
    // per-step alloc vs compute split directly — deterministic, unlike noisy
    // end-to-end wall time on M1.
    int64_t dec_prof_alloc_us = 0;
    int64_t dec_prof_compute_us = 0;

    // §176s: cached encoder graph — reused when (T, with_rpe) matches.
    ggml_cgraph* cached_enc_gf = nullptr;
    ggml_context* cached_enc_ctx = nullptr;
    std::vector<uint8_t> cached_enc_meta;
    int cached_enc_T = 0;
    bool cached_enc_rpe = false;

    // The rows of the relative position embeddings that a block of enc_context_size frames uses, per encoder block
    // (core_conformer_ibm::shaw_positions).
    // granite-speech-4.1-2b stores DIFFERENT attn_rel_pos.weight per encoder
    // block — they are NOT tied across layers, despite older comments in the
    // tree. The graph encoder used to reuse layer 0's table for all 16 blocks
    // and silently dropped half the JFK transcript (PLAN #16).
    std::vector<std::vector<float>> shaw_positions;

    // For granite-speech-4.1-2b-plus: 0-indexed encoder layer indices whose
    // hidden states are concatenated (along the feature dim) with the final
    // encoder output before the projector. Empty for base / 4.0 / 4.1 base.
    // Plus = {3}. Convention: index N means "the output of encoder block N"
    // (after `il == N` in the per-layer loop).
    std::vector<int> proj_cat_layers_parsed;

    // Tokenizer (GPT-2-style byte-level BPE).
    //
    // id_to_token holds the byte-encoded unicode form of each vocab
    // entry, used for detokenization (granite_speech_decode_tokens).
    //
    // token_to_id is the reverse map, populated alongside id_to_token
    // at load time so granite_speech_tokenize() can do constant-time
    // lookups.
    //
    // merge_rank is loaded from `tokenizer.ggml.merges` if the GGUF
    // includes it (newer converter writes it; older GGUFs don't).
    // Empty merge_rank means tokenize() can only handle text that
    // already maps to a single vocab entry — fine for the hardcoded
    // prompt fragments, but not for arbitrary user text.
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_rank; // "left right" -> rank
};

// ===========================================================================
// GGUF loader helpers
// ===========================================================================

// Loader helpers moved to src/core/gguf_loader.

// ===========================================================================
// Model loading
// ===========================================================================

#include "core/gpu_backend_pref.h" // crispasr_init_gpu_backend (#214)
#include "core/ggml_cpu_backend.h"
#include "core/sched_prof.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
static bool granite_speech_load_model(granite_speech_model& model, const char* path, ggml_backend_t backend,
                                      ggml_backend_t backend_cpu) {
    // Pass 1: metadata
    {
        gguf_context* g = core_gguf::open_metadata(path);
        if (!g)
            return false;
        auto& hp = model.hparams;

        hp.enc_n_layers = core_gguf::kv_u32(g, "granite_speech.enc.n_layers", hp.enc_n_layers);
        hp.enc_d_model = core_gguf::kv_u32(g, "granite_speech.enc.d_model", hp.enc_d_model);
        hp.enc_n_heads = core_gguf::kv_u32(g, "granite_speech.enc.n_heads", hp.enc_n_heads);
        hp.enc_head_dim = core_gguf::kv_u32(g, "granite_speech.enc.head_dim", hp.enc_head_dim);
        hp.enc_input_dim = core_gguf::kv_u32(g, "granite_speech.enc.input_dim", hp.enc_input_dim);
        hp.enc_conv_kernel = core_gguf::kv_u32(g, "granite_speech.enc.conv_kernel", hp.enc_conv_kernel);
        hp.enc_ff_dim = core_gguf::kv_u32(g, "granite_speech.enc.ff_dim", hp.enc_ff_dim);
        hp.enc_context_size = core_gguf::kv_u32(g, "granite_speech.enc.context_size", hp.enc_context_size);
        hp.enc_max_pos_emb = core_gguf::kv_u32(g, "granite_speech.enc.max_pos_emb", hp.enc_max_pos_emb);

        hp.proj_n_layers = core_gguf::kv_u32(g, "granite_speech.proj.n_layers", hp.proj_n_layers);
        hp.proj_d_model = core_gguf::kv_u32(g, "granite_speech.proj.d_model", hp.proj_d_model);
        hp.proj_n_heads = core_gguf::kv_u32(g, "granite_speech.proj.n_heads", hp.proj_n_heads);
        hp.proj_ff_dim = core_gguf::kv_u32(g, "granite_speech.proj.ff_dim", hp.proj_ff_dim);
        // Default proj_encoder_hidden_size to proj_d_model so non-plus
        // GGUFs keep the old single-layer-output behaviour.
        hp.proj_encoder_hidden_size = core_gguf::kv_u32(g, "granite_speech.proj.encoder_hidden_size", hp.proj_d_model);
        hp.proj_cat_layers = core_gguf::kv_str(g, "granite_speech.proj.cat_layers", hp.proj_cat_layers.c_str());

        hp.llm_n_layers = core_gguf::kv_u32(g, "granite_speech.llm.n_layers", hp.llm_n_layers);
        hp.llm_d_model = core_gguf::kv_u32(g, "granite_speech.llm.d_model", hp.llm_d_model);
        hp.llm_n_heads = core_gguf::kv_u32(g, "granite_speech.llm.n_heads", hp.llm_n_heads);
        hp.llm_n_kv_heads = core_gguf::kv_u32(g, "granite_speech.llm.n_kv_heads", hp.llm_n_kv_heads);
        hp.llm_head_dim = core_gguf::kv_u32(g, "granite_speech.llm.head_dim", hp.llm_head_dim);
        hp.llm_ff_dim = core_gguf::kv_u32(g, "granite_speech.llm.ff_dim", hp.llm_ff_dim);
        hp.llm_rope_theta = core_gguf::kv_f32(g, "granite_speech.llm.rope_theta", hp.llm_rope_theta);
        const std::string rope_type = core_gguf::kv_str(g, "granite_speech.llm.rope_scaling.type", "default");
        if (rope_type != "default") {
            const float factor = core_gguf::kv_f32(g, "granite_speech.llm.rope_scaling.factor", 0.0f);
            const int original_ctx = core_gguf::kv_u32(g, "granite_speech.llm.rope_scaling.original_context", 0);
            const float attention_factor =
                core_gguf::kv_f32(g, "granite_speech.llm.rope_scaling.attention_factor", 0.0f);
            const float beta_fast = core_gguf::kv_f32(g, "granite_speech.llm.rope_scaling.beta_fast", 32.0f);
            const float beta_slow = core_gguf::kv_f32(g, "granite_speech.llm.rope_scaling.beta_slow", 1.0f);
            if (rope_type != "yarn" || !core_granite_llm::configure_yarn(hp.llm_rope, factor, original_ctx,
                                                                         attention_factor, beta_fast, beta_slow)) {
                fprintf(stderr, "granite_speech: unsupported or invalid RoPE scaling metadata\n");
                core_gguf::free_metadata(g);
                return false;
            }
        }
        hp.llm_rms_eps = core_gguf::kv_f32(g, "granite_speech.llm.rms_norm_eps", hp.llm_rms_eps);
        hp.llm_vocab_size = core_gguf::kv_u32(g, "granite_speech.llm.vocab_size", hp.llm_vocab_size);

        hp.embedding_multiplier =
            core_gguf::kv_f32(g, "granite_speech.llm.embedding_multiplier", hp.embedding_multiplier);
        hp.attention_multiplier =
            core_gguf::kv_f32(g, "granite_speech.llm.attention_multiplier", hp.attention_multiplier);
        hp.residual_multiplier = core_gguf::kv_f32(g, "granite_speech.llm.residual_multiplier", hp.residual_multiplier);
        hp.logits_scaling = core_gguf::kv_f32(g, "granite_speech.llm.logits_scaling", hp.logits_scaling);

        hp.downsample_rate = core_gguf::kv_u32(g, "granite_speech.downsample_rate", hp.downsample_rate);
        hp.window_size = core_gguf::kv_u32(g, "granite_speech.window_size", hp.window_size);
        hp.audio_token_index = core_gguf::kv_u32(g, "granite_speech.audio_token_index", hp.audio_token_index);
        hp.eos_token_id = core_gguf::kv_u32(g, "granite_speech.llm.eos_token_id", hp.eos_token_id);
        hp.bos_token_id = core_gguf::kv_u32(g, "granite_speech.llm.bos_token_id", hp.bos_token_id);

        core_gguf::free_metadata(g);
    }

    // Pass 2: tensor data via shared helper.
    // PLAN #69a: when CRISPASR_N_GPU_LAYERS is set and < total layers,
    // route LLM layers [N..total) onto the CPU backend. Encoder blocks
    // (`enc.blk.*`) stay on GPU — the shared predicate only matches
    // `blk.<N>.*` (the LLM naming), treating encoder tensors as
    // non-layered.
    core_gguf::WeightLoad wl;
    // Session n_gpu_layers, else CRISPASR_N_GPU_LAYERS (#610).
    const int n_gpu_layers_env = core_gpu_layers::resolve();
    const int total_layers = (int)model.hparams.llm_n_layers;
    const bool do_split =
        backend_cpu && backend_cpu != backend && n_gpu_layers_env >= 0 && n_gpu_layers_env < total_layers;
    if (do_split) {
        int threshold = n_gpu_layers_env;
        if (!core_gguf::load_weights_split(path, backend, backend_cpu, core_gguf::is_gpu_tensor_blk, &threshold,
                                           "granite_speech", wl)) {
            return false;
        }
        fprintf(stderr, "granite_speech: layer offload: gpu=[0,%d), cpu=[%d,%d) (CRISPASR_N_GPU_LAYERS=%d)\n",
                n_gpu_layers_env, n_gpu_layers_env, total_layers, n_gpu_layers_env);
    } else if (core_cpu_backend::is_cpu(backend)) {
        // The matrices of the LLM and of the encoder's feed-forward and attention layers, which only matrix
        // products read, go into ggml's packed layouts. Those that are not quantized stay plain, like the encoder
        // in most files.
        const auto is_matrix = [](const char* name, void*) {
            const std::string t(name);
            if (t.size() <= 7 || t.compare(t.size() - 7, 7, ".weight") != 0 || t.find("norm") != std::string::npos)
                return false;
            if (t.rfind("enc.blk.", 0) == 0)
                return core_conformer_ibm::is_matrix(t);
            return t == "output.weight" || t.rfind("blk.", 0) == 0;
        };
        // A forced CPU_REPACK override on VNNI reproduced the Granite 5
        // fixed-input logit failure. Select the previously validated plain
        // layout on this path (including native VNNI builds); keep AVX2,
        // AMX and other backends unchanged.
        if (!core_gguf::load_weights_repack_if_faster(path, backend, is_matrix, nullptr, "granite_speech", wl, nullptr,
                                                      /*on_others=*/true,
                                                      core_gguf::VnniRepackPolicy::PreferPlainCpuRepack)) {
            return false;
        }
    } else {
        if (!core_gguf::load_weights(path, backend, "granite_speech", wl)) {
            return false;
        }
    }
    model.ctx = wl.ctx;
    model.buf = wl.buf;
    model.buf_cpu = wl.buf_cpu;
    model.tensors = std::move(wl.tensors);

    // Bind tensors
    auto get = [&](const std::string& n) -> ggml_tensor* {
        auto it = model.tensors.find(n);
        return it != model.tensors.end() ? it->second : nullptr;
    };
    auto require = [&](const std::string& n) -> ggml_tensor* {
        auto* t = get(n);
        if (!t)
            fprintf(stderr, "granite_speech: missing '%s'\n", n.c_str());
        return t;
    };

    // Encoder
    auto& e = model.encoder;
    e.input_w = require("enc.input.weight");
    e.input_b = require("enc.input.bias");
    e.mel_filters = get("audio.mel_filters");
    e.mel_window = get("audio.mel_window");
    e.ctc_out_w = get("enc.ctc_out.weight");
    e.ctc_out_b = get("enc.ctc_out.bias");
    e.ctc_mid_w = get("enc.ctc_mid.weight");
    e.ctc_mid_b = get("enc.ctc_mid.bias");

    e.blocks.resize(model.hparams.enc_n_layers);
    for (uint32_t il = 0; il < model.hparams.enc_n_layers; il++) {
        auto p = "enc.blk." + std::to_string(il) + ".";
        auto& b = e.blocks[il];
        b.attn_norm_w = get(p + "attn_norm.weight");
        b.attn_norm_b = get(p + "attn_norm.bias");
        b.attn_q_w = require(p + "attn_q.weight");
        b.attn_kv_w = require(p + "attn_kv.weight");
        b.attn_out_w = require(p + "attn_out.weight");
        b.attn_out_b = get(p + "attn_out.bias");
        b.attn_rel_pos_w = get(p + "attn_rel_pos.weight");

        b.conv_up_w = get(p + "conv_up.weight");
        b.conv_up_b = get(p + "conv_up.bias");
        b.conv_dw_w = get(p + "conv_dw.weight");
        b.conv_bn_w = get(p + "conv_bn.weight");
        b.conv_bn_b = get(p + "conv_bn.bias");
        b.conv_bn_mean = get(p + "conv_bn.running_mean");
        b.conv_bn_var = get(p + "conv_bn.running_var");
        b.conv_down_w = get(p + "conv_down.weight");
        b.conv_down_b = get(p + "conv_down.bias");
        b.conv_norm_w = get(p + "conv_norm.weight");
        b.conv_norm_b = get(p + "conv_norm.bias");

        b.ff1_norm_w = get(p + "ff1_norm.weight");
        b.ff1_norm_b = get(p + "ff1_norm.bias");
        b.ff1_up_w = require(p + "ff1_up.weight");
        b.ff1_up_b = get(p + "ff1_up.bias");
        b.ff1_down_w = require(p + "ff1_down.weight");
        b.ff1_down_b = get(p + "ff1_down.bias");

        b.ff2_norm_w = get(p + "ff2_norm.weight");
        b.ff2_norm_b = get(p + "ff2_norm.bias");
        b.ff2_up_w = require(p + "ff2_up.weight");
        b.ff2_up_b = get(p + "ff2_up.bias");
        b.ff2_down_w = require(p + "ff2_down.weight");
        b.ff2_down_b = get(p + "ff2_down.bias");

        b.post_norm_w = get(p + "post_norm.weight");
        b.post_norm_b = get(p + "post_norm.bias");
    }

    // Projector
    auto& pr = model.projector;
    pr.query = require("proj.query");
    pr.ln_w = get("proj.ln.weight");
    pr.ln_b = get("proj.ln.bias");
    pr.linear_w = require("proj.linear.weight");
    pr.linear_b = get("proj.linear.bias");

    pr.blocks.resize(model.hparams.proj_n_layers);
    for (uint32_t il = 0; il < model.hparams.proj_n_layers; il++) {
        auto p = "proj.blk." + std::to_string(il) + ".";
        auto& b = pr.blocks[il];
        b.sa_q_w = require(p + "sa_query.weight");
        b.sa_q_b = get(p + "sa_query.bias");
        b.sa_k_w = require(p + "sa_key.weight");
        b.sa_k_b = get(p + "sa_key.bias");
        b.sa_v_w = require(p + "sa_value.weight");
        b.sa_v_b = get(p + "sa_value.bias");
        b.sa_out_w = require(p + "sa_out.weight");
        b.sa_out_b = get(p + "sa_out.bias");
        b.sa_norm_w = get(p + "sa_norm.weight");
        b.sa_norm_b = get(p + "sa_norm.bias");

        b.ca_q_w = require(p + "ca_query.weight");
        b.ca_q_b = get(p + "ca_query.bias");
        b.ca_k_w = require(p + "ca_key.weight");
        b.ca_k_b = get(p + "ca_key.bias");
        b.ca_v_w = require(p + "ca_value.weight");
        b.ca_v_b = get(p + "ca_value.bias");
        b.ca_out_w = require(p + "ca_out.weight");
        b.ca_out_b = get(p + "ca_out.bias");
        b.ca_norm_w = get(p + "ca_norm.weight");
        b.ca_norm_b = get(p + "ca_norm.bias");

        b.ffn_up_w = require(p + "ffn_up.weight");
        b.ffn_up_b = get(p + "ffn_up.bias");
        b.ffn_down_w = require(p + "ffn_down.weight");
        b.ffn_down_b = get(p + "ffn_down.bias");
        b.ffn_norm_w = get(p + "ffn_norm.weight");
        b.ffn_norm_b = get(p + "ffn_norm.bias");
    }

    // LLM
    auto& l = model.llm;
    l.token_embd_w = require("token_embd.weight");
    l.output_norm_w = require("output_norm.weight");
    l.output_w = require("output.weight");

    l.blocks.resize(model.hparams.llm_n_layers);
    for (uint32_t il = 0; il < model.hparams.llm_n_layers; il++) {
        auto p = "blk." + std::to_string(il) + ".";
        auto& b = l.blocks[il];
        b.attn_norm_w = require(p + "attn_norm.weight");
        b.attn_q_w = require(p + "attn_q.weight");
        b.attn_k_w = require(p + "attn_k.weight");
        b.attn_v_w = require(p + "attn_v.weight");
        b.attn_out_w = require(p + "attn_output.weight");
        b.ffn_norm_w = require(p + "ffn_norm.weight");
        b.ffn_gate_w = require(p + "ffn_gate.weight");
        b.ffn_up_w = require(p + "ffn_up.weight");
        b.ffn_down_w = require(p + "ffn_down.weight");
    }

    return true;
}

// The published Q4_K files keep the encoder in F32, 1.6 GB that a CPU has to read for every 200 frames, and some keep
// a part of the LLM in F16, two thirds of what it reads for a token. There these matrices are converted to Q8_0 while
// loading. Only for files whose LLM is quantized, so that F16 files stay the reference. CRISPASR_GRANITE_ENC_Q8=0 and
// CRISPASR_GRANITE_LLM_Q8=0 leave them as they are.
static void quantize_matrices(granite_speech_model& m, ggml_backend_t backend, int n_threads, int verbosity) {
    if (m.llm.blocks.empty())
        return;
    const ggml_tensor* like = m.llm.blocks[0].ffn_up_w;
    m.q8.convert(core_conformer_ibm::matrices(m.encoder.blocks), like, backend, n_threads, "CRISPASR_GRANITE_ENC_Q8",
                 "granite_speech", verbosity >= 1);
    std::vector<ggml_tensor**> slots{&m.llm.output_w};
    for (auto& b : m.llm.blocks)
        slots.insert(slots.end(),
                     {&b.attn_q_w, &b.attn_k_w, &b.attn_v_w, &b.attn_out_w, &b.ffn_gate_w, &b.ffn_up_w, &b.ffn_down_w});
    m.llm_q8.convert(slots, like, backend, n_threads, "CRISPASR_GRANITE_LLM_Q8", "granite_speech", verbosity >= 1);
}

// ===========================================================================
// Public API (stubs — to be implemented)
// ===========================================================================

extern "C" struct granite_speech_context_params granite_speech_context_default_params(void) {
    return {/*n_threads=*/4, /*verbosity=*/1, /*use_gpu=*/true,
            /*flash_attn=*/true};
}

// ---- Tokenizer encode side (delegates to src/core/bpe.h) ----

// Pre-split text at Granite-style special-token markers (<|foo|>) so
// they resolve to their single vocab id instead of being byte-encoded
// and BPE-merged. The text between them is split by the regex of the
// model's published tokenizer.
//
// Markers are picked up from token_to_id: we look for any vocab entry
// matching "<|...|>" and sort them by length descending so overlapping
// markers match the longest form first.
extern "C" int32_t* granite_speech_tokenize(struct granite_speech_context* ctx, const char* text, int* out_n) {
    if (!ctx || !text) {
        if (out_n)
            *out_n = 0;
        return nullptr;
    }
    const std::string input(text);

    // Build the marker list once (lazily, cached on the context would be
    // cleaner, but the cost is negligible — O(vocab) string compares).
    static thread_local core_tls::object<std::vector<std::pair<std::string, int32_t>>> tls_specials;
    std::vector<std::pair<std::string, int32_t>>& specials = *tls_specials;
    static thread_local const granite_speech_context* specials_for = nullptr;
    if (specials_for != ctx) {
        specials.clear();
        for (const auto& kv : ctx->token_to_id) {
            const std::string& s = kv.first;
            if (s.size() >= 4 && s.front() == '<' && s.back() == '>' && s[1] == '|' && s[s.size() - 2] == '|') {
                specials.emplace_back(s, kv.second);
            }
        }
        std::sort(specials.begin(), specials.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        specials_for = ctx;
    }

    std::vector<int32_t> out_ids;
    size_t i = 0;
    size_t plain_start = 0;

    auto flush_plain = [&](size_t end) {
        if (end <= plain_start)
            return;
        std::string seg = input.substr(plain_start, end - plain_start);
        // granite-4.x (audio token >= 50000) uses the Llama-3 pre-tokenizer
        // (\p{N}{1,3}, punctuation keeps its trailing newlines: "?\n" is ONE
        // token). tokenize_simple split on whitespace and dropped the "\n"
        // entirely, so every non-default prompt (-l, --hotwords, --ask,
        // translate) differed from transformers' apply_chat_template ids.
        // Verified id-for-id against the HF tokenizer on the backend's prompt
        // shapes. granite-3.x has GPT-2's; there the "\n" between two turns
        // was missing from every prompt.
        auto ids = ctx->model.hparams.audio_token_index >= 50000
                       ? core_bpe::tokenize_qwen(ctx->token_to_id, ctx->merge_rank, seg, 3)
                       : core_bpe::tokenize_gpt2(ctx->token_to_id, ctx->merge_rank, seg);
        out_ids.insert(out_ids.end(), ids.begin(), ids.end());
    };

    while (i < input.size()) {
        // Try to match a special token starting at input[i].
        bool matched = false;
        if (input[i] == '<' && i + 1 < input.size() && input[i + 1] == '|') {
            for (const auto& p : specials) {
                const std::string& s = p.first;
                if (i + s.size() <= input.size() && std::memcmp(input.data() + i, s.data(), s.size()) == 0) {
                    flush_plain(i);
                    out_ids.push_back(p.second);
                    i += s.size();
                    plain_start = i;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched)
            i++;
    }
    flush_plain(i);

    int* out_arr = (int*)malloc(out_ids.size() * sizeof(int));
    if (!out_arr) {
        if (out_n)
            *out_n = 0;
        return nullptr;
    }
    std::memcpy(out_arr, out_ids.data(), out_ids.size() * sizeof(int));
    if (out_n)
        *out_n = (int)out_ids.size();
    return out_arr;
}

extern "C" struct granite_speech_context* granite_speech_init_from_file(const char* path,
                                                                        struct granite_speech_context_params params) {
    auto* ctx = new granite_speech_context();
    ctx->params = params;
    ctx->n_threads = params.n_threads > 0 ? params.n_threads : 4;

    ctx->backend =
        params.use_gpu ? crispasr_init_gpu_backend(params.n_threads) : core_cpu_backend::init(params.n_threads);
    if (!ctx->backend)
        ctx->backend = core_cpu_backend::init();
    ctx->backend_cpu = core_cpu_backend::init();
    if (ctx->backend_cpu)
        core_cpu_backend::set_n_threads(ctx->backend_cpu, ctx->n_threads);
    if (core_cpu_backend::is_cpu(ctx->backend))
        core_cpu_backend::set_n_threads(ctx->backend, ctx->n_threads);
    ctx->stable_q8_sgemm = core_granite_q8::enabled(std::getenv("CRISPASR_GRANITE_LLM_Q8_SGEMM_FALLBACK"),
                                                    core_cpu_backend::is_cpu(ctx->backend));
    if (ctx->stable_q8_sgemm && params.verbosity >= 1)
        fprintf(stderr, "granite_speech: opt-in AVX512 Q8 SGEMM fallback\n");

    if (!granite_speech_load_model(ctx->model, path, ctx->backend, ctx->backend_cpu)) {
        granite_speech_free(ctx); // frees the backends this ctx already owns
        return nullptr;
    }

    quantize_matrices(ctx->model, ctx->backend, ctx->n_threads, params.verbosity);

    // Load tokenizer vocab + (optional) BPE merges. The vocab is needed
    // for both decode (id->string) and encode (string->id); the merges
    // are only required for tokenizing arbitrary text. When the merges
    // table is missing (older GGUF written before the encoder existed)
    // granite_speech_tokenize() falls back to single-token vocab
    // lookups, which is enough for the kPrefix/kSuffix integer-ID
    // path used by the default transcribe prompt but not for runtime
    // user text like a translate instruction.
    {
        gguf_init_params mp = {true, nullptr};
        gguf_context* g = gguf_init_from_file(path, mp);
        if (g) {
            int ki = gguf_find_key(g, "tokenizer.ggml.tokens");
            if (ki >= 0) {
                int n = gguf_get_arr_n(g, ki);
                ctx->id_to_token.resize(n);
                ctx->token_to_id.reserve((size_t)n);
                for (int i = 0; i < n; i++) {
                    std::string tok = gguf_get_arr_str(g, ki, i);
                    ctx->id_to_token[i] = tok;
                    ctx->token_to_id.emplace(std::move(tok), i);
                }
                if (params.verbosity >= 1)
                    fprintf(stderr, "granite_speech: loaded %d vocab tokens\n", n);
            }
            int mi = gguf_find_key(g, "tokenizer.ggml.merges");
            if (mi >= 0) {
                int n = gguf_get_arr_n(g, mi);
                ctx->merge_rank.reserve((size_t)n);
                for (int i = 0; i < n; i++) {
                    ctx->merge_rank[gguf_get_arr_str(g, mi, i)] = i;
                }
                if (params.verbosity >= 1)
                    fprintf(stderr, "granite_speech: loaded %d BPE merges\n", n);
            }
            gguf_free(g);
        }
    }

    // Parse cat_layers ("3,7,11" or empty) into vector<int> for the
    // PLUS variant's encoder layer concatenation feature.
    {
        const std::string& s = ctx->model.hparams.proj_cat_layers;
        size_t i = 0;
        while (i < s.size()) {
            size_t j = s.find(',', i);
            if (j == std::string::npos)
                j = s.size();
            std::string tok = s.substr(i, j - i);
            // strip whitespace
            while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t'))
                tok.pop_back();
            while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t'))
                tok.erase(0, 1);
            if (!tok.empty()) {
                try {
                    ctx->proj_cat_layers_parsed.push_back(std::stoi(tok));
                } catch (...) {
                    fprintf(stderr, "granite_speech: ignoring unparseable cat_layers entry '%s'\n", tok.c_str());
                }
            }
            i = j + 1;
        }
        if (!ctx->proj_cat_layers_parsed.empty() && params.verbosity >= 1) {
            fprintf(stderr, "granite_speech: PLUS variant — concatenating encoder layers [");
            for (size_t k = 0; k < ctx->proj_cat_layers_parsed.size(); k++)
                fprintf(stderr, "%s%d", k > 0 ? "," : "", ctx->proj_cat_layers_parsed[k]);
            fprintf(stderr, "] + final → projector input width = %u\n", ctx->model.hparams.proj_encoder_hidden_size);
        }
    }

    // Fold batch norm into scale+shift tensors (load-time, once)
    // BN: y = gamma * (x - mean) / sqrt(var + eps) + beta
    //       = x * scale + shift
    // where scale = gamma/sqrt(var+eps), shift = beta - mean*scale
    {
        const float eps = 1e-5f;
        const int inner = 2 * (int)ctx->model.hparams.enc_d_model; // conv expansion = 2 * d_model
        int folded = 0;
        for (uint32_t il = 0; il < ctx->model.hparams.enc_n_layers; il++) {
            auto& b = ctx->model.encoder.blocks[il];
            if (!b.conv_bn_w || !b.conv_bn_b || !b.conv_bn_mean || !b.conv_bn_var)
                continue;

            std::vector<float> gamma(inner), beta(inner), mean(inner), var(inner);
            ggml_backend_tensor_get(b.conv_bn_w, gamma.data(), 0, inner * sizeof(float));
            ggml_backend_tensor_get(b.conv_bn_b, beta.data(), 0, inner * sizeof(float));
            ggml_backend_tensor_get(b.conv_bn_mean, mean.data(), 0, inner * sizeof(float));
            ggml_backend_tensor_get(b.conv_bn_var, var.data(), 0, inner * sizeof(float));

            std::vector<float> scale(inner), shift(inner);
            for (int c = 0; c < inner; c++) {
                scale[c] = gamma[c] / std::sqrt(var[c] + eps);
                shift[c] = beta[c] - mean[c] * scale[c];
            }

            // Write precomputed scale/shift back into bn_w/bn_b tensors
            ggml_backend_tensor_set(b.conv_bn_w, scale.data(), 0, inner * sizeof(float));
            ggml_backend_tensor_set(b.conv_bn_b, shift.data(), 0, inner * sizeof(float));
            folded++;
        }
        if (params.verbosity >= 1)
            fprintf(stderr, "granite_speech: BN folded for %d encoder layers\n", folded);
    }

    // Shaw's position embeddings of each layer as F32.
    // granite-speech-4.1-2b stores DIFFERENT attn_rel_pos.weight per encoder
    // block — they are NOT tied across layers. The earlier "tied" assumption
    // silently used layer 0's RPE for all 16 layers in the graph encoder
    // path, which is what regressed JFK on `GRANITE_ENCODER_GRAPH=1` (PLAN #16).
    {
        const int C = (int)ctx->model.hparams.enc_context_size;
        const int max_pos = (int)ctx->model.hparams.enc_max_pos_emb;
        const int hd = (int)ctx->model.hparams.enc_head_dim;
        const int n_layers = (int)ctx->model.hparams.enc_n_layers;
        ctx->shaw_positions.assign(n_layers, {});
        int built = 0;
        for (int il = 0; il < n_layers; il++) {
            ggml_tensor* rpe_w = ctx->model.encoder.blocks[il].attn_rel_pos_w;
            if (!rpe_w)
                continue;
            if (!core_conformer_ibm::shaw_positions(rpe_w, C, hd, max_pos, ctx->shaw_positions[il])) {
                fprintf(stderr, "granite_speech: unsupported RPE type %s at layer %d — skipping\n",
                        ggml_type_name(rpe_w->type), il);
                ctx->shaw_positions[il].clear();
            } else {
                built++;
            }
        }
        if (params.verbosity >= 1)
            fprintf(stderr, "granite_speech: RPE rows (%d × %d, %d/%d layers)\n", 2 * C - 1, hd, built, n_layers);
    }

    // Create scheduler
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

    if (params.verbosity >= 1) {
        const auto& hp = ctx->model.hparams;
        fprintf(stderr, "granite_speech: loaded %s (enc %u layers, proj %u layers, llm %u layers, vocab %u)\n", path,
                hp.enc_n_layers, hp.proj_n_layers, hp.llm_n_layers, hp.llm_vocab_size);
    }
    return ctx;
}

extern "C" void granite_speech_free(struct granite_speech_context* ctx) {
    if (!ctx)
        return;
    if (ctx->cached_enc_ctx)
        ggml_free(ctx->cached_enc_ctx);
    if (ctx->dec_galloc)
        ggml_gallocr_free(ctx->dec_galloc);
    if (ctx->argmax_galloc)
        ggml_gallocr_free(ctx->argmax_galloc);
    if (ctx->sched)
        ggml_backend_sched_free(ctx->sched);
    if (ctx->kv_buf)
        ggml_backend_buffer_free(ctx->kv_buf);
    if (ctx->kv_ctx)
        ggml_free(ctx->kv_ctx);
    if (ctx->model.buf)
        core_gguf::release_weight_buffer(ctx->model.buf);
    if (ctx->model.buf_cpu)
        core_gguf::release_weight_buffer(ctx->model.buf_cpu);
    if (ctx->model.ctx)
        ggml_free(ctx->model.ctx);
    if (ctx->backend_cpu && ctx->backend_cpu != ctx->backend)
        ggml_backend_free(ctx->backend_cpu);
    if (ctx->backend)
        ggml_backend_free(ctx->backend);
    delete ctx;
}

// ===========================================================================
// Mel spectrogram (80 bins, n_fft=512, hop=160, per-utterance max norm).
// FFT lives in core/fft.h (shared with granite_nle).
// ===========================================================================

extern "C" float* granite_speech_compute_mel(struct granite_speech_context* ctx, const float* samples, int n_samples,
                                             int* out_n_mels, int* out_T_mel) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;
    granite_bench_stage _b("compute_mel");
    const int n_fft = 512, win_length = 400, hop = 160, n_mels = 80, n_freqs = n_fft / 2 + 1;

    // Load mel filters from GGUF (shape: [n_freqs, n_mels], HF layout).
    std::vector<float> filt((size_t)n_freqs * n_mels);
    if (!ctx->model.encoder.mel_filters)
        return nullptr;
    ggml_backend_tensor_get(ctx->model.encoder.mel_filters, filt.data(), 0, filt.size() * sizeof(float));

    // Hann window: win_length=400 samples, synthesized here (granite
    // doesn't ship a window tensor in the GGUF like the other models).
    // core_mel::compute() handles the center-pad from win_length to n_fft
    // internally, so we only construct the win_length-sized version.
    std::vector<float> hann((size_t)win_length);
    for (int i = 0; i < win_length; i++) {
        hann[i] = 0.5f * (1.0f - std::cos(2.0f * (float)M_PI * i / win_length));
    }

    // HF / Whisper cluster parameters, NOT dropping the last STFT frame
    // (torchaudio's MelSpectrogram keeps it; granite's PyTorch reference
    // does the same). Output layout is TimeMels so the per-frame stacking
    // below can use plain std::memcpy on consecutive rows.
    //
    // Granite's original normalization was `v / 4.0 + 1.0`, which is
    // mathematically identical to core_mel's GlobalClipMax
    // `(v + 4.0) / 4.0`. No new knob needed.
    // HF / Whisper cluster parameters, NOT dropping the last STFT frame
    // (torchaudio's MelSpectrogram keeps it; granite's PyTorch reference
    // does the same). stacked_frames=2 folds consecutive pairs of 80-mel
    // frames into a single 160-column row; trailing odd frames are
    // dropped automatically by core_mel::compute(). The encoder receives
    // (T_stacked, 160) directly — no post-processing.
    //
    // Granite's original normalization was `v / 4.0 + 1.0`, which is
    // mathematically identical to core_mel's GlobalClipMax
    // `(v + 4.0) / 4.0`. No new knob needed.
    core_mel::Params p;
    p.n_fft = n_fft;
    p.hop_length = hop;
    p.win_length = win_length;
    p.n_mels = n_mels;
    p.log_base = core_mel::LogBase::Log10;
    p.log_guard = core_mel::LogGuard::MaxClip;
    p.norm = core_mel::Normalization::GlobalClipMax;
    p.layout = core_mel::Layout::TimeMels;
    p.fb_layout = core_mel::FbLayout::FreqsMels;
    p.matmul = core_mel::MatmulPrecision::Double;
    p.log_eps = 1e-10f;
    p.center_pad = true;
    p.drop_last_frame = false;
    p.stacked_frames = 2;

    int T_stacked = 0;
    auto stacked = core_mel::compute(samples, n_samples, hann.data(), win_length, filt.data(), n_freqs,
                                     core_fft::fft_radix2_wrapper, p, T_stacked);

    if (stacked.empty())
        return nullptr;

    if (ctx->params.verbosity >= 2) {
        float mn = 1e30f, mx = -1e30f, sum = 0;
        for (size_t i = 0; i < stacked.size(); i++) {
            if (stacked[i] < mn)
                mn = stacked[i];
            if (stacked[i] > mx)
                mx = stacked[i];
            sum += stacked[i];
        }
        fprintf(stderr, "  mel: (%d, 160) min=%.4f max=%.4f mean=%.6f\n", T_stacked, mn, mx, sum / stacked.size());
    }

    if (out_n_mels)
        *out_n_mels = 160;
    if (out_T_mel)
        *out_T_mel = T_stacked;

    float* result = (float*)malloc(stacked.size() * sizeof(float));
    std::memcpy(result, stacked.data(), stacked.size() * sizeof(float));
    return result;
}

// ===========================================================================
// Encoder, Projector, LLM — stubs (to be implemented in next step)
// ===========================================================================

// ===========================================================================
// Depthwise conv helper (CPU, applied between ggml graph segments)
// Each channel c has its own K-tap filter: out[c,t] = sum_k w[k,c] * in[c,t+k-pad]
// ===========================================================================

static void depthwise_conv_1d_cpu(float* out, const float* in, const float* weight, int channels, int T,
                                  int kernel_size, int pad) {
    for (int c = 0; c < channels; c++) {
        for (int t = 0; t < T; t++) {
            float sum = 0.0f;
            for (int k = 0; k < kernel_size; k++) {
                int ti = t + k - pad;
                if (ti >= 0 && ti < T) {
                    // weight layout from GGUF: ne[0]=K, ne[1]=1, ne[2]=C
                    // Data: weight[k + 0*K + c*1*K] = weight[k + c*K]
                    // But GGUF ne ordering: element at [k, 0, c] = data[c * 1 * K + 0 * K + k] = data[c*K + k]
                    sum += weight[(size_t)c * kernel_size + k] * in[(size_t)c * T + ti];
                }
            }
            out[(size_t)c * T + t] = sum;
        }
    }
}

// Block-local Shaw RPE attention lives in core/conformer_ibm.h
// (shared with granite_nle).

// ===========================================================================
// CPU-based linear layer helper (builds tiny ggml graph per matmul)
// ===========================================================================

// Apply: out = W @ x + b, where x is (d_in, T), W is (d_in, d_out), out is (d_out, T)
// ctx is kept in the signature for symmetry with the graph-building
// helpers in this file; the body pulls W/bias via ggml_backend_tensor_get
// which doesn't need the context.
static void cpu_linear(granite_speech_context* /*ctx*/, float* out, const float* x, ggml_tensor* W, ggml_tensor* bias,
                       int d_in, int d_out, int T) {
    // W in ggml: ne[0]=d_in, ne[1]=d_out. Row-major: W[o * d_in + i].
    // out[o + t * d_out] = sum_i W[o * d_in + i] * x[i + t * d_in] + bias[o]
    // = W @ x^T in BLAS terms: C(d_out, T) = W(d_out, d_in) * x^T(d_in, T)

    // Dequantize weight to F32.
    std::vector<float> w_f32((size_t)d_in * d_out);
    if (W->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(W, w_f32.data(), 0, w_f32.size() * sizeof(float));
    } else {
        const size_t row_bytes = ggml_row_size(W->type, d_in);
        std::vector<uint8_t> raw(row_bytes * (size_t)d_out);
        ggml_backend_tensor_get(W, raw.data(), 0, raw.size());
        for (int o = 0; o < d_out; o++)
            ggml_get_type_traits(W->type)->to_float(raw.data() + (size_t)o * row_bytes, w_f32.data() + (size_t)o * d_in,
                                                    d_in);
    }

    std::vector<float> b_f32;
    if (bias) {
        b_f32.resize(d_out);
        ggml_backend_tensor_get(bias, b_f32.data(), 0, d_out * sizeof(float));
    }

#if defined(HAVE_ACCELERATE)
    if (!granite_force_scalar()) {
        // C(d_out, T) = W(d_out, d_in) * X(d_in, T)
        // X is stored as x[t * d_in + i], so X is (T, d_in) row-major = (d_in, T) col-major.
        // W is (d_out, d_in) row-major.
        // out is (T, d_out) row-major → we want out[t * d_out + o].
        // BLAS: C = alpha * A * B + beta * C
        //   A = W (d_out × d_in, row-major)
        //   B = X^T (d_in × T, but X is row-major (T × d_in))
        // Use CblasRowMajor, CblasNoTrans for A, CblasTrans for B:
        //   C(d_out, T) = W(d_out, d_in) * X^T(d_in, T) but we want (T, d_out) output.
        // Easier: transpose the whole thing.
        // out^T(d_out, T) = W(d_out, d_in) @ x^T(d_in, T)
        // Then transpose out to (T, d_out).
        std::vector<float> tmp((size_t)d_out * T);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d_out, T, d_in, 1.0f, w_f32.data(), d_in, x, d_in, 0.0f,
                    tmp.data(), T);
        // tmp is (d_out, T) row-major → transpose to (T, d_out) into out.
        for (int t = 0; t < T; t++)
            for (int o = 0; o < d_out; o++)
                out[(size_t)t * d_out + o] = tmp[(size_t)o * T + t] + (bias ? b_f32[o] : 0.0f);
    } else
#endif
    {
        for (int t = 0; t < T; t++) {
            for (int o = 0; o < d_out; o++) {
                float sum = 0.0f;
                for (int i = 0; i < d_in; i++)
                    sum += w_f32[(size_t)o * d_in + i] * x[(size_t)i + (size_t)t * d_in];
                if (bias)
                    sum += b_f32[o];
                out[(size_t)o + (size_t)t * d_out] = sum;
            }
        }
    }
}

// ===========================================================================
// Conformer encoder — CPU-based forward (not ggml graph)
//
// The encoder uses block-local attention (context_size=200) with Shaw
// relative position embeddings. This is hard to express as a single ggml
// graph, so we implement the encoder as a hybrid: ggml graphs for the
// per-block matmuls, and CPU loops for the block chunking and relative
// position logic.
//
// For simplicity in V1, we use a simplified global attention encoder
// (same as before) and note that block-local attention + rel pos +
// depthwise conv are needed for accuracy. These will be added when
// we have ground truth to compare against.
// ===========================================================================

// NOTE: This function is the legacy "global attention" encoder path
// retained as a reference implementation. The live granite path uses the
// hybrid CPU-loop encoder at granite_speech_run_encoder() below with
// Shaw-style block-local attention. This builder is currently not called
// from any caller; it stays in tree as a simpler baseline we can diff
// against if the CPU path ever drifts. The unused-local casts below
// keep the file warning-free without deleting the reference.
static ggml_cgraph* granite_build_encoder(granite_speech_context* ctx, int T, bool with_rpe,
                                          ggml_context* arena_ctx = nullptr) {
    const auto& m = ctx->model;
    const auto& hp = m.hparams;
    const int d = (int)hp.enc_d_model;       // 1024
    const int n_heads = (int)hp.enc_n_heads; // 8
    const int hd = (int)hp.enc_head_dim;     // 128
    const int ff = (int)hp.enc_ff_dim;       // 4096
    const int n_layers = (int)hp.enc_n_layers;
    const int input_dim = (int)hp.enc_input_dim; // 160
    const float attn_scale = 1.0f / std::sqrt((float)hd);
    (void)d;
    (void)ff; // reserved for future use (see header comment)

    ggml_context* ctx0;
    if (arena_ctx) {
        ctx0 = arena_ctx;
    } else {
        ggml_init_params ip = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
        ctx0 = ggml_init(ip);
    }
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 16384, false);

    // Input: (T, input_dim=160) stacked mel frames
    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, input_dim, T);
    ggml_set_name(inp, "enc_input");
    ggml_set_input(inp);

    // Input linear: (160 → 1024)
    ggml_tensor* cur = ggml_mul_mat(ctx0, m.encoder.input_w, inp);
    if (m.encoder.input_b)
        cur = ggml_add(ctx0, cur, m.encoder.input_b);

    // PLUS variant: collect post-norm hidden states from configured cat_layers.
    // HF convention: index N = output of encoder block N-1. Index 0 means the
    // input embedding (this point in the graph). The captured tensors stay
    // alive because they're sources of the final ggml_concat below — fanout
    // off the residual stream, no extra compute.
    const auto& cat_idx = ctx->proj_cat_layers_parsed;
    const bool do_cat_concat = !cat_idx.empty();
    std::vector<ggml_tensor*> cat_taps(cat_idx.size(), nullptr);
    for (size_t k = 0; k < cat_idx.size(); k++) {
        if (cat_idx[k] == 0)
            cat_taps[k] = cur;
    }

    // Block-local attention with Shaw relative position embeddings
    const int ctx_size = (int)hp.enc_context_size;
    const int n_blocks_attn = (T + ctx_size - 1) / ctx_size;
    const int T_padded = n_blocks_attn * ctx_size;
    (void)T_padded; // reserved — the block path would clip-pad here

    // Block-diagonal mask: (T, T) F16. Only used by the approximate
    // (with_rpe=false) flash-attn path; the per-block subgraph path
    // doesn't need it because block boundaries are explicit.
    ggml_tensor* block_mask = nullptr;
    if (!with_rpe) {
        block_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, T, T);
        ggml_set_name(block_mask, "block_mask");
        ggml_set_input(block_mask);
    }

    // RPE lookup as input: stacked across layers.
    // Shape: (ctx_size * head_dim, ctx_size, n_layers) F32.
    // Memory layout per layer: rpe[k=(r*hd + d), c]; element flat-offset =
    // (r*hd + d) + (ctx_size*hd) * c. That matches the CPU vector layout
    // cpu_rpe[c * ctx_size * hd + r * hd + d] so each layer's upload is a
    // direct memcpy at offset il * (ctx_size * hd * ctx_size).
    // Reshaping to ne=[hd, ctx_size, ctx_size, n_layers] gives axes
    // [d, r, c, layer]; per-layer slicing uses ggml_view_3d on the layer dim.
    // With the CPU operations: the 2 * ctx_size - 1 distinct rows of each layer, [hd, 2 * ctx_size - 1, n_layers].
    const bool ops = with_rpe && core_conformer_ibm::cpu_ops(ctx->backend);
    ggml_tensor *rpe_tensor = nullptr, *rpe_4d = nullptr;
    if (ops) {
        rpe_tensor = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, hd, 2 * ctx_size - 1, n_layers);
        ggml_set_name(rpe_tensor, "rpe_positions");
        ggml_set_input(rpe_tensor);
    } else if (with_rpe) {
        rpe_tensor = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, ctx_size * hd, ctx_size, n_layers);
        ggml_set_name(rpe_tensor, "rpe_lookup");
        ggml_set_input(rpe_tensor);
        rpe_4d = ggml_reshape_4d(ctx0, rpe_tensor, hd, ctx_size, ctx_size, n_layers);
    }

    // 16 × Conformer blocks
    for (int il = 0; il < n_layers; il++) {
        const auto& b = m.encoder.blocks[il];

        // --- FFN1 (Macaron half-step) ---
        {
            ggml_tensor* x = ggml_norm(ctx0, cur, 1e-5f);
            if (b.ff1_norm_w)
                x = ggml_mul(ctx0, x, b.ff1_norm_w);
            if (b.ff1_norm_b)
                x = ggml_add(ctx0, x, b.ff1_norm_b);
            x = ggml_mul_mat(ctx0, b.ff1_up_w, x);
            if (b.ff1_up_b)
                x = ggml_add(ctx0, x, b.ff1_up_b);
            x = ggml_silu(ctx0, x);
            x = ggml_mul_mat(ctx0, b.ff1_down_w, x);
            if (b.ff1_down_b)
                x = ggml_add(ctx0, x, b.ff1_down_b);
            cur = ggml_add(ctx0, cur, ggml_scale(ctx0, x, 0.5f)); // half-step residual
        }

        // --- MHSA (Block-local attention, context_size=200, Shaw rel pos) ---
        {
            ggml_tensor* x = ggml_norm(ctx0, cur, 1e-5f);
            if (b.attn_norm_w)
                x = ggml_mul(ctx0, x, b.attn_norm_w);
            if (b.attn_norm_b)
                x = ggml_add(ctx0, x, b.attn_norm_b);

            // Q: (d → d), KV: (d → 2d) combined
            ggml_tensor* Q = ggml_mul_mat(ctx0, b.attn_q_w, x);   // (d, T)
            ggml_tensor* KV = ggml_mul_mat(ctx0, b.attn_kv_w, x); // (2*d, T)

            ggml_tensor* attn = nullptr;
            if (ops) {
                ggml_tensor* positions = ggml_view_2d(ctx0, rpe_tensor, hd, 2 * ctx_size - 1, rpe_tensor->nb[1],
                                                      (size_t)il * rpe_tensor->nb[2]);
                attn = core_conformer_ibm::shaw_attention(ctx0, Q, KV, positions, hd, ctx_size);
            } else {
                // Split KV
                int kv_dim = n_heads * hd;
                ggml_tensor* K = ggml_cont(ctx0, ggml_view_2d(ctx0, KV, kv_dim, T, KV->nb[1], 0));
                ggml_tensor* V =
                    ggml_cont(ctx0, ggml_view_2d(ctx0, KV, kv_dim, T, KV->nb[1], kv_dim * ggml_type_size(KV->type)));

                // Reshape to (hd, nh, T) then permute to (hd, T, nh)
                Q = ggml_reshape_3d(ctx0, Q, hd, n_heads, T);
                K = ggml_reshape_3d(ctx0, K, hd, n_heads, T);
                V = ggml_reshape_3d(ctx0, V, hd, n_heads, T);
                Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));
                K = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));
                V = ggml_cont(ctx0, ggml_permute(ctx0, V, 0, 2, 1, 3));

                if (with_rpe) {
                    // Per-block manual attention with Shaw RPE bias. Mirrors the
                    // CPU path in core_conformer_ibm::shaw_block_attention_cpu —
                    // bit-identical math, but emitted as ggml ops so the whole
                    // 16-layer encoder stays a single graph dispatch. For each
                    // block we compute scores = Q·K^T + Q·RPE, softmax, then ·V.
                    //
                    // This layer's RPE = a (hd, ctx_size, ctx_size) view into the
                    // stacked rpe_4d on the layer (4th) axis.
                    ggml_tensor* rpe_3d_il = ggml_view_3d(ctx0, rpe_4d, hd, ctx_size, ctx_size, rpe_4d->nb[1],
                                                          rpe_4d->nb[2], (size_t)il * rpe_4d->nb[3]);

                    std::vector<ggml_tensor*> block_outs;
                    block_outs.reserve(n_blocks_attn);
                    for (int blk = 0; blk < n_blocks_attn; blk++) {
                        const int blk_start = blk * ctx_size;
                        const int blk_len = std::min(ctx_size, T - blk_start);

                        // Slice Q/K/V over the time axis [blk_start, blk_start+blk_len).
                        ggml_tensor* Q_blk = ggml_cont(ctx0, ggml_view_3d(ctx0, Q, hd, blk_len, n_heads, Q->nb[1],
                                                                          Q->nb[2], (size_t)blk_start * Q->nb[1]));
                        ggml_tensor* K_blk = ggml_cont(ctx0, ggml_view_3d(ctx0, K, hd, blk_len, n_heads, K->nb[1],
                                                                          K->nb[2], (size_t)blk_start * K->nb[1]));
                        ggml_tensor* V_blk = ggml_cont(ctx0, ggml_view_3d(ctx0, V, hd, blk_len, n_heads, V->nb[1],
                                                                          V->nb[2], (size_t)blk_start * V->nb[1]));

                        // QK^T: (blk_len_r=K, blk_len_c=Q, nh)
                        ggml_tensor* scores = ggml_mul_mat(ctx0, K_blk, Q_blk);

                        // Q·RPE: vectorised across heads via 4D broadcast matmul.
                        //   A = rpe_blk_4d : (hd, blk_len_r, blk_len_c, 1)
                        //   B = Q_blk_4d   : (hd, 1,         blk_len_c, n_heads)
                        //   out            : (blk_len_r, 1, blk_len_c, n_heads)
                        // Broadcasting in batch dim 0 (1 → n_heads).
                        ggml_tensor* rpe_blk = ggml_cont(ctx0, ggml_view_3d(ctx0, rpe_3d_il, hd, blk_len, blk_len,
                                                                            rpe_3d_il->nb[1], rpe_3d_il->nb[2], 0));
                        ggml_tensor* rpe_blk_4d = ggml_reshape_4d(ctx0, rpe_blk, hd, blk_len, blk_len, 1);
                        ggml_tensor* Q_blk_4d = ggml_reshape_4d(ctx0, Q_blk, hd, 1, blk_len, n_heads);
                        ggml_tensor* pos_bias_4d = ggml_mul_mat(ctx0, rpe_blk_4d, Q_blk_4d);
                        ggml_tensor* pos_bias = ggml_reshape_3d(ctx0, pos_bias_4d, blk_len, blk_len, n_heads);

                        scores = ggml_add(ctx0, scores, pos_bias);
                        scores = ggml_soft_max_ext(ctx0, scores, /*mask*/ nullptr, attn_scale, 0.0f);

                        // attn_blk = V_blk^T @ scores → (hd, blk_len_c, n_heads).
                        // ggml_mul_mat contracts ne[0]; we permute V_blk to put
                        // blk_len_r on ne[0] so the contraction is over r.
                        ggml_tensor* V_blk_T = ggml_cont(ctx0, ggml_permute(ctx0, V_blk, 1, 0, 2, 3));
                        ggml_tensor* out_blk = ggml_mul_mat(ctx0, V_blk_T, scores);
                        block_outs.push_back(out_blk);
                    }

                    // Concatenate block outputs along the time axis (ne[1]) →
                    // [hd, T, n_heads]. Then permute axes 1 and 2 to land at
                    // [hd, n_heads, T], which matches `ggml_flash_attn_ext`'s
                    // output convention so the downstream reshape + attn_out_w
                    // matmul is bit-identical to the no-RPE path.
                    attn = block_outs[0];
                    for (size_t i = 1; i < block_outs.size(); i++)
                        attn = ggml_concat(ctx0, attn, block_outs[i], 1);
                    attn = ggml_cont(ctx0, ggml_permute(ctx0, attn, 0, 2, 1, 3));
                    attn = ggml_reshape_2d(ctx0, attn, n_heads * hd, T);
                } else {
                    // Approximate (no RPE) flash-attn path with block-diagonal mask.
                    // Kept available via GRANITE_ENCODER_GRAPH=1 (without
                    // GRANITE_ENCODER_GRAPH_RPE) for A/B comparison.
                    attn = ggml_flash_attn_ext(ctx0, Q, K, V, block_mask, attn_scale, 0.0f, 0.0f);
                    attn = ggml_reshape_2d(ctx0, attn, n_heads * hd, T);
                }
            }

            // Output projection
            attn = ggml_mul_mat(ctx0, b.attn_out_w, attn);
            if (b.attn_out_b)
                attn = ggml_add(ctx0, attn, b.attn_out_b);
            cur = ggml_add(ctx0, cur, attn);
        }

        // --- Conv module ---
        // LayerNorm → pointwise up → GLU → depthwise conv → BN → SiLU → pointwise down
        {
            // LayerNorm at the start (the HF ConformerConvModule.norm)
            ggml_tensor* x = ggml_norm(ctx0, cur, 1e-5f);
            if (b.conv_norm_w)
                x = ggml_mul(ctx0, x, b.conv_norm_w);
            if (b.conv_norm_b)
                x = ggml_add(ctx0, x, b.conv_norm_b);
            if (b.conv_up_w) {
                // conv_up_w ne=(1, 1024, 4096) — 1×1 conv, reshape to (1024, 4096) for matmul
                x = core_conformer_ibm::pointwise(ctx0, b.conv_up_w, x);
                if (b.conv_up_b)
                    x = ggml_add(ctx0, x, b.conv_up_b);
            }

            // GLU: split into two halves, first half * sigmoid(second half)
            int half_dim = (int)x->ne[0] / 2;
            ggml_tensor* x1 = ggml_cont(ctx0, ggml_view_2d(ctx0, x, half_dim, T, x->nb[1], 0));
            ggml_tensor* x2 =
                ggml_cont(ctx0, ggml_view_2d(ctx0, x, half_dim, T, x->nb[1], half_dim * ggml_type_size(x->type)));
            x = ggml_mul(ctx0, x1, ggml_sigmoid(ctx0, x2));

            // Depthwise conv (kernel=15, groups=2048, pad=7) + batch norm + SiLU
            // conv_dw_w ne=(15, 1, 2048) — each of 2048 channels has its own 15-tap filter
            // ggml doesn't support grouped conv, so we use ggml_conv_1d per-channel
            // by treating x as (T, 2048) and convolving with (15, 1, 2048) with pad=7
            //
            // For a depthwise conv: output[c, t] = sum_k weight[k, 0, c] * input[c, t+k-pad]
            // This is equivalent to a standard conv with C_in=1 applied independently per channel.
            // ggml_conv_1d(kernel=(15, 1, 2048), input=(T, 2048)) should work IF ggml
            // treats ne[1]=1 as the input channel dim.
            //
            // Actually, ggml_conv_1d does: output = kernel^T @ im2col(input)
            // With kernel (K=15, C_in=1, C_out=2048) and input (T, C_in=2048):
            //   This is a 15-tap conv with 2048 input channels and 2048 output channels,
            //   NOT depthwise. It would produce cross-channel mixing.
            //
            // For true depthwise, we'd need to loop over channels or use a diagonal weight.
            // WORKAROUND: skip the depthwise conv and just apply batch_norm + SiLU.
            // The batch norm at least preserves the per-channel statistics.
            // Batch norm (applied to x of shape (inner_dim=2048, T)):
            // BN: y = gamma * (x - mean) / sqrt(var + eps) + beta
            //       = x * scale + shift
            // where scale = gamma / sqrt(var + eps), shift = beta - gamma * mean / sqrt(var + eps)
            // These 1D (2048,) tensors broadcast over T via ggml_mul/ggml_add
            // Depthwise conv (kernel=15, groups=inner_dim, pad=7)
            // Uses ggml_conv_2d_dw_direct (same pattern as Parakeet encoder)
            // Re-enabled for testing — using same pattern as Parakeet
            if (b.conv_dw_w)
                x = core_conformer_ibm::depthwise(ctx0, b.conv_dw_w, x, ops);

            // BN (precomputed at load time): bn_w = scale, bn_b = shift
            if (b.conv_bn_w && b.conv_bn_b) {
                x = ggml_mul(ctx0, x, b.conv_bn_w);
                x = ggml_add(ctx0, x, b.conv_bn_b);
            }
            x = ggml_silu(ctx0, x);

            // Pointwise down: conv_down_w ne=(1, 2048, 1024)
            if (b.conv_down_w) {
                x = core_conformer_ibm::pointwise(ctx0, b.conv_down_w, x);
                if (b.conv_down_b)
                    x = ggml_add(ctx0, x, b.conv_down_b);
            }

            cur = ggml_add(ctx0, cur, x);
        }

        // --- FFN2 (Macaron half-step) ---
        {
            ggml_tensor* x = ggml_norm(ctx0, cur, 1e-5f);
            if (b.ff2_norm_w)
                x = ggml_mul(ctx0, x, b.ff2_norm_w);
            if (b.ff2_norm_b)
                x = ggml_add(ctx0, x, b.ff2_norm_b);
            x = ggml_mul_mat(ctx0, b.ff2_up_w, x);
            if (b.ff2_up_b)
                x = ggml_add(ctx0, x, b.ff2_up_b);
            x = ggml_silu(ctx0, x);
            x = ggml_mul_mat(ctx0, b.ff2_down_w, x);
            if (b.ff2_down_b)
                x = ggml_add(ctx0, x, b.ff2_down_b);
            cur = ggml_add(ctx0, cur, ggml_scale(ctx0, x, 0.5f));
        }

        // --- Post LayerNorm ---
        {
            cur = ggml_norm(ctx0, cur, 1e-5f);
            if (b.post_norm_w)
                cur = ggml_mul(ctx0, cur, b.post_norm_w);
            if (b.post_norm_b)
                cur = ggml_add(ctx0, cur, b.post_norm_b);
        }

        // PLUS: snapshot the post-norm hidden state for any cat_layer index
        // that maps to this block. HF index il+1 = output of block il.
        // Captured BEFORE the mid-CTC residual so it matches HF's
        // output_hidden_states tuple (CPU loop does the same).
        for (size_t k = 0; k < cat_idx.size(); k++) {
            if (cat_idx[k] == il + 1)
                cat_taps[k] = cur;
        }

        // Mid-CTC residual at layer 8 (after 8th layer = index 7)
        if (il == n_layers / 2 - 1 && m.encoder.ctc_out_w && m.encoder.ctc_mid_w) {
            // out: (d → ctc_dim) → softmax → out_mid: (ctc_dim → d) → add to hidden
            ggml_tensor* mid = ggml_mul_mat(ctx0, m.encoder.ctc_out_w, cur);
            if (m.encoder.ctc_out_b)
                mid = ggml_add(ctx0, mid, m.encoder.ctc_out_b);
            mid = ggml_soft_max(ctx0, mid); // softmax over last dim (348)
            mid = ggml_mul_mat(ctx0, m.encoder.ctc_mid_w, mid);
            if (m.encoder.ctc_mid_b)
                mid = ggml_add(ctx0, mid, m.encoder.ctc_mid_b);
            cur = ggml_add(ctx0, cur, mid);
        }
    }

    // PLUS: concat captured cat_layer hiddens + final encoder output along
    // the feature dim (ne[0]). Layout per frame: [cat_0, cat_1, ..., final],
    // each (d) wide → total (n_cat + 1) * d. Matches the projector's
    // expected input width and the CPU loop's wide buffer layout.
    if (do_cat_concat) {
        ggml_tensor* wide = nullptr;
        for (size_t k = 0; k < cat_taps.size(); k++) {
            ggml_tensor* t = cat_taps[k] ? cat_taps[k] : cur; // safety: shouldn't happen
            wide = wide ? ggml_concat(ctx0, wide, t, 0) : t;
        }
        wide = ggml_concat(ctx0, wide, cur, 0);
        cur = wide;
    }

    ggml_set_name(cur, "enc_output");
    ggml_build_forward_expand(gf, cur);
    if (!arena_ctx)
        ggml_free(ctx0);
    return gf;
}

// Run the full encoder as a single ggml compute graph (replaces the manual
// per-op CPU loop path). Currently uses flash_attn_ext with a block-diagonal
// mask but omits Shaw relative position embeddings — this produces slightly
// different output from the CPU path. The main benefit is that the graph
// automatically uses ggml's optimised matmul/conv kernels and can run on
// GPU via the scheduler.
static float* granite_run_encoder_graph(granite_speech_context* ctx, const float* mel, int n_mels, int T, int d,
                                        int* out_dim) {
    (void)d;
    const auto& hp = ctx->model.hparams;
    const int hd = (int)hp.enc_head_dim; // 128
    const int ctx_size = (int)hp.enc_context_size;

    // Default: per-block manual-attention path with Shaw RPE bias
    // (bit-identical to the CPU loop). Falls back to flash_attn_ext without
    // RPE only when shaw_positions is missing entries — that path is
    // numerically approximate and is kept just so the encoder still runs on
    // models with an unsupported RPE weight type.
    const int n_layers = (int)ctx->model.hparams.enc_n_layers;
    bool with_rpe = (int)ctx->shaw_positions.size() == n_layers;
    for (int il = 0; il < n_layers && with_rpe; il++) {
        if (ctx->shaw_positions[il].empty())
            with_rpe = false;
    }
    if (!with_rpe)
        fprintf(stderr, "granite_encoder_graph: shaw_positions missing entries — using approximate no-RPE path\n");

    // #235: always rebuild — cached graph has stale GPU buffer handles after sched regrow
    ggml_cgraph* gf;
    {
        if (ctx->cached_enc_ctx) {
            ggml_free(ctx->cached_enc_ctx);
            ctx->cached_enc_ctx = nullptr;
            ctx->cached_enc_gf = nullptr;
        }
        ctx->cached_enc_meta.assign(ctx->compute_meta.size(), 0);
        ggml_init_params aip = {ctx->cached_enc_meta.size(), ctx->cached_enc_meta.data(), true};
        ctx->cached_enc_ctx = ggml_init(aip);
        gf = granite_build_encoder(ctx, T, with_rpe, ctx->cached_enc_ctx);
        ctx->cached_enc_gf = gf;
        ctx->cached_enc_T = T;
        ctx->cached_enc_rpe = with_rpe;
    }

    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        fprintf(stderr, "granite_encoder_graph: alloc failed\n");
        return nullptr;
    }

    // Fill input mel
    ggml_tensor* inp = ggml_graph_get_tensor(gf, "enc_input");
    ggml_backend_tensor_set(inp, mel, 0, (size_t)n_mels * T * sizeof(float));

    // Fill block-diagonal attention mask: only present in the no-RPE path.
    // Within each ctx_size block = 0 (attend), across blocks = -inf (masked).
    ggml_tensor* mask_t = ggml_graph_get_tensor(gf, "block_mask");
    if (mask_t) {
        std::vector<ggml_fp16_t> mask_data((size_t)T * T);
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
        for (int r = 0; r < T; r++)
            for (int c = 0; c < T; c++)
                mask_data[(size_t)r * T + c] = (r / ctx_size == c / ctx_size) ? zero : neg_inf;
        ggml_backend_tensor_set(mask_t, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));
    }

    if (with_rpe)
        core_conformer_ibm::set_shaw_inputs(gf, ctx->shaw_positions, ctx_size, hd);

    if (core_sched_prof::compute(ctx->sched, gf, "granite-speech") != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "granite_encoder_graph: compute failed\n");
        return nullptr;
    }

    ggml_tensor* out = ggml_graph_get_tensor(gf, "enc_output");
    if (!out)
        return nullptr;
    // ne[0] is the feature dim — `d` for the base graph, `(n_cat + 1) * d`
    // for the PLUS variant after the in-graph concat.
    const int actual_dim = (int)out->ne[0];
    if (out_dim)
        *out_dim = actual_dim;
    size_t total = (size_t)T * actual_dim;
    float* result = (float*)malloc(total * sizeof(float));
    ggml_backend_tensor_get(out, result, 0, total * sizeof(float));
    return result;
}

// Single-matmul dispatcher (out = W @ x [+ bias]) lives in
// core/cpu_ops.h::matmul. Local wrapper that adapts the call to take
// `ctx` so existing call sites stay readable.
static inline bool run_matmul(granite_speech_context* ctx, float* out, const float* x, int d_in, int T, ggml_tensor* W,
                              ggml_tensor* bias, int d_out) {
    return core_cpu::matmul(ctx->compute_meta, ctx->sched, out, x, d_in, T, W, bias, d_out);
}

// Run two matmuls with the same input in a single graph dispatch. ggml
// schedules both branches in parallel, saving one scheduler reset / Metal
// command-buffer round-trip per encoder layer (~16 dispatches saved per
// encoder forward at T=550). Used for fusing the encoder attention's
// Q (d -> d) and KV (d -> 2d) projections, which share the same `normed`
// input.
static bool run_matmul_pair(granite_speech_context* ctx, float* out_a, ggml_tensor* W_a, int d_out_a, float* out_b,
                            ggml_tensor* W_b, int d_out_b, const float* x, int d_in, int T) {
    ggml_init_params ip = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 64, false);

    ggml_tensor* inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d_in, T);
    ggml_set_name(inp, "mm_pair_in");
    ggml_set_input(inp);

    ggml_tensor* r_a = ggml_mul_mat(ctx0, W_a, inp);
    ggml_set_name(r_a, "mm_pair_out_a");
    ggml_set_output(r_a);

    ggml_tensor* r_b = ggml_mul_mat(ctx0, W_b, inp);
    ggml_set_name(r_b, "mm_pair_out_b");
    ggml_set_output(r_b);

    ggml_build_forward_expand(gf, r_a);
    ggml_build_forward_expand(gf, r_b);
    ggml_free(ctx0);

    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
        return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "mm_pair_in"), x, 0, (size_t)d_in * T * sizeof(float));
    if (core_sched_prof::compute(ctx->sched, gf, "granite-speech") != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "mm_pair_out_a"), out_a, 0, (size_t)d_out_a * T * sizeof(float));
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "mm_pair_out_b"), out_b, 0, (size_t)d_out_b * T * sizeof(float));
    return true;
}

// FFN, fused norm+Q/KV matmul pair, and conv module helpers all live in
// core/conformer_ibm.h (shared with granite_nle).

// CPU LayerNorm lives in core/cpu_ops.h::layernorm.

extern "C" float* granite_speech_run_encoder(struct granite_speech_context* ctx, const float* mel, int n_mels,
                                             int T_mel, int* out_N, int* out_dim) {
    if (!ctx || !mel || n_mels != 160)
        return nullptr;
    granite_bench_stage _b("run_encoder");
    const auto& hp = ctx->model.hparams;
    const int d = (int)hp.enc_d_model; // 1024

    // Default path: run the full 16-layer encoder as a single ggml graph
    // (PLAN #16). The graph encoder includes Shaw RPE per-layer and is
    // bit-near-identical to the per-op CPU loop while being ~2.3× faster
    // end-to-end on M1 + Q4_K. PLUS variant (cat_layers) is supported via
    // an in-graph concat of the captured per-layer post-norm hiddens with
    // the final encoder output. Set GRANITE_DISABLE_ENCODER_GRAPH=1 to
    // fall back to the CPU loop (slower but kept around for debugging).
    bool use_graph = true;
    if (const char* e = crispasr_env::get("CRISPASR_GRANITE_DISABLE_ENCODER_GRAPH"))
        if (e[0] != '0' && e[0] != '\0')
            use_graph = false;
    if (use_graph) {
        if (ctx->params.verbosity >= 1)
            fprintf(stderr, "  encoder: using ggml graph path%s\n",
                    ctx->proj_cat_layers_parsed.empty() ? "" : " (PLUS in-graph concat)");
        int graph_dim = d;
        float* result = granite_run_encoder_graph(ctx, mel, n_mels, T_mel, d, &graph_dim);
        if (result) {
            if (out_N)
                *out_N = T_mel;
            if (out_dim)
                *out_dim = graph_dim;
            return result;
        }
        fprintf(stderr, "  encoder: graph path failed, falling back to CPU loops\n");
    }

    const int n_heads = (int)hp.enc_n_heads;   // 8
    const int hd = (int)hp.enc_head_dim;       // 128
    const int n_layers = (int)hp.enc_n_layers; // 16
    const int ctx_size = (int)hp.enc_context_size;
    const float attn_scale = 1.0f / std::sqrt((float)hd);
    const int T = T_mel;
    const int remainder = T % ctx_size;

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "  encoder: per-layer processing T=%d d=%d layers=%d ctx=%d\n", T, d, n_layers, ctx_size);

    // For the PLUS variant, capture intermediate hidden states at the
    // configured cat_layers indices. After the last layer we concatenate
    // them along the feature dim with the final encoder output.
    //
    // INDEXING CONVENTION: cat_layers indices follow HuggingFace's
    // `output_hidden_states` tuple — index 0 is the *input embedding*
    // (after input_linear, before any encoder block), index N is the
    // output of encoder block N-1. So `cat_layers: [3]` captures after
    // the 3rd encoder block, which is `il == 2` in our 0-indexed loop.
    const bool do_cat_concat = !ctx->proj_cat_layers_parsed.empty();
    std::vector<std::vector<float>> cat_layer_outputs;
    if (do_cat_concat)
        cat_layer_outputs.resize(ctx->proj_cat_layers_parsed.size());

    // Input linear: mel (160, T) → hidden (d, T)
    std::vector<float> hidden((size_t)d * T);
    run_matmul(ctx, hidden.data(), mel, n_mels, T, ctx->model.encoder.input_w, ctx->model.encoder.input_b, d);

    // PLUS: snapshot the input embedding for any cat_layer index 0.
    if (do_cat_concat) {
        for (size_t k = 0; k < ctx->proj_cat_layers_parsed.size(); k++) {
            if (ctx->proj_cat_layers_parsed[k] == 0) {
                cat_layer_outputs[k].assign(hidden.begin(), hidden.end());
            }
        }
    }

    if (ctx->params.verbosity >= 2) {
        float mn = 1e30, mx = -1e30, s = 0;
        for (size_t i = 0; i < (size_t)d * T; i++) {
            if (hidden[i] < mn)
                mn = hidden[i];
            if (hidden[i] > mx)
                mx = hidden[i];
            s += hidden[i];
        }
        fprintf(stderr, "  input_linear: min=%.4f max=%.4f mean=%.6f first_4=[%.4f,%.4f,%.4f,%.4f]\n", mn, mx,
                s / (d * T), hidden[0], hidden[1], hidden[2], hidden[3]);
    }

    // Buffers
    std::vector<float> ffn_out((size_t)d * T);
    std::vector<float> Q((size_t)d * T), KV((size_t)d * 2 * T);
    std::vector<float> attn_out((size_t)d * T);
    std::vector<float> conv_out((size_t)d * T);

    std::vector<float> pairs; // the positions of a layer for every pair of frames

    for (int il = 0; il < n_layers; il++) {
        const auto& b = ctx->model.encoder.blocks[il];

        // --- FFN1 (Macaron half-step) ---
        core_conformer_ibm::run_ffn(ctx->compute_meta, ctx->sched, ffn_out.data(), hidden.data(), d, T, b.ff1_norm_w,
                                    b.ff1_norm_b, b.ff1_up_w, b.ff1_up_b, b.ff1_down_w, b.ff1_down_b);
        for (size_t i = 0; i < (size_t)d * T; i++)
            hidden[i] += 0.5f * ffn_out[i];

        if (ctx->params.verbosity >= 2 && il == 0)
            fprintf(stderr, "  L0 after FFN1: [%.4f,%.4f,%.4f,%.4f]\n", hidden[0], hidden[1], hidden[2], hidden[3]);

        // --- Attention: norm + Q/KV projections (fused graph) → Shaw attention on CPU ---
        // The norm + Q + KV go in a single graph dispatch: the layernorm
        // runs on the same backend as the matmuls (Metal-accelerated when
        // available) and we skip the CPU normalisation pass.
        core_conformer_ibm::run_norm_matmul_pair(ctx->compute_meta, ctx->sched, Q.data(), b.attn_q_w, d, KV.data(),
                                                 b.attn_kv_w, d * 2, hidden.data(), d, T, b.attn_norm_w, b.attn_norm_b,
                                                 1e-5f);

        // Split KV: KV layout is (2*d, T) — ne[0]=2*d per frame
        // First d values = K, next d values = V
        std::vector<float> K((size_t)d * T), V((size_t)d * T);
        for (int t = 0; t < T; t++) {
            std::memcpy(K.data() + (size_t)t * d, KV.data() + (size_t)t * 2 * d, d * sizeof(float));
            std::memcpy(V.data() + (size_t)t * d, KV.data() + (size_t)t * 2 * d + d, d * sizeof(float));
        }

        // Shaw block attention on CPU
        const bool with_positions = !ctx->shaw_positions[il].empty();
        if (with_positions)
            core_conformer_ibm::expand_shaw_positions(ctx->shaw_positions[il], ctx_size, hd, pairs);
        core_conformer_ibm::shaw_block_attention_cpu(attn_out.data(), Q.data(), K.data(), V.data(),
                                                     with_positions ? pairs.data() : nullptr, T, n_heads, hd, ctx_size,
                                                     attn_scale, remainder, ctx->n_threads);

        if (ctx->params.verbosity >= 2 && il == 0) {
            fprintf(stderr, "  L0 after attn[0][:4] = %.4f %.4f %.4f %.4f\n", attn_out[0], attn_out[1], attn_out[2],
                    attn_out[3]);
        }

        // Output projection + residual
        std::vector<float> proj_out((size_t)d * T);
        run_matmul(ctx, proj_out.data(), attn_out.data(), d, T, b.attn_out_w, b.attn_out_b, d);
        for (size_t i = 0; i < (size_t)d * T; i++)
            hidden[i] += proj_out[i];

        if (ctx->params.verbosity >= 2 && il == 0)
            fprintf(stderr, "  L0 after attn: [%.4f,%.4f,%.4f,%.4f]\n", hidden[0], hidden[1], hidden[2], hidden[3]);

        // --- Conv module ---
        core_conformer_ibm::run_conv_module(ctx->compute_meta, ctx->sched, conv_out.data(), hidden.data(), d, T,
                                            b.conv_norm_w, b.conv_norm_b, b.conv_up_w, b.conv_up_b, b.conv_dw_w,
                                            b.conv_bn_w, b.conv_bn_b, b.conv_down_w, b.conv_down_b);
        for (size_t i = 0; i < (size_t)d * T; i++)
            hidden[i] += conv_out[i];

        if (ctx->params.verbosity >= 2 && il == 0)
            fprintf(stderr, "  L0 after conv: [%.4f,%.4f,%.4f,%.4f]\n", hidden[0], hidden[1], hidden[2], hidden[3]);

        // --- FFN2 (Macaron half-step) ---
        core_conformer_ibm::run_ffn(ctx->compute_meta, ctx->sched, ffn_out.data(), hidden.data(), d, T, b.ff2_norm_w,
                                    b.ff2_norm_b, b.ff2_up_w, b.ff2_up_b, b.ff2_down_w, b.ff2_down_b);
        for (size_t i = 0; i < (size_t)d * T; i++)
            hidden[i] += 0.5f * ffn_out[i];

        // --- Post LayerNorm ---
        {
            std::vector<float> nw(d), nb(d);
            if (b.post_norm_w)
                ggml_backend_tensor_get(b.post_norm_w, nw.data(), 0, d * sizeof(float));
            if (b.post_norm_b)
                ggml_backend_tensor_get(b.post_norm_b, nb.data(), 0, d * sizeof(float));
            core_cpu::layernorm(hidden.data(), hidden.data(), b.post_norm_w ? nw.data() : nullptr,
                                b.post_norm_b ? nb.data() : nullptr, d, T, 1e-5f, ctx->n_threads);
        }

        // PLUS: snapshot the post-norm hidden state at any cat_layer index.
        // HF convention: `output_hidden_states[il + 1]` is the output of
        // encoder block `il`. So a config index of N corresponds to our
        // `il == N - 1`. Done before mid-CTC residual so the snapshot
        // matches what HF stores in its hidden_states tuple.
        if (do_cat_concat) {
            for (size_t k = 0; k < ctx->proj_cat_layers_parsed.size(); k++) {
                if (ctx->proj_cat_layers_parsed[k] == il + 1) {
                    cat_layer_outputs[k].assign(hidden.begin(), hidden.end());
                }
            }
        }

        // --- Mid-CTC residual at layer 8 ---
        if (il == n_layers / 2 - 1 && ctx->model.encoder.ctc_out_w && ctx->model.encoder.ctc_mid_w) {
            const int ctc_dim = (int)ctx->model.encoder.ctc_out_w->ne[1]; // output_dim from tensor shape
            std::vector<float> mid_out((size_t)ctc_dim * T), mid_back((size_t)d * T);
            run_matmul(ctx, mid_out.data(), hidden.data(), d, T, ctx->model.encoder.ctc_out_w,
                       ctx->model.encoder.ctc_out_b, ctc_dim);
            // Softmax per frame
            for (int t = 0; t < T; t++) {
                float* row = mid_out.data() + t * ctc_dim;
                float mx = -1e30f;
                for (int i = 0; i < ctc_dim; i++)
                    if (row[i] > mx)
                        mx = row[i];
                float sum = 0;
                for (int i = 0; i < ctc_dim; i++) {
                    row[i] = std::exp(row[i] - mx);
                    sum += row[i];
                }
                for (int i = 0; i < ctc_dim; i++)
                    row[i] /= sum;
            }
            run_matmul(ctx, mid_back.data(), mid_out.data(), ctc_dim, T, ctx->model.encoder.ctc_mid_w,
                       ctx->model.encoder.ctc_mid_b, d);
            for (size_t i = 0; i < (size_t)d * T; i++)
                hidden[i] += mid_back[i];
        }

        if (ctx->params.verbosity >= 2) {
            if (il == 0 || il == 3 || il == 7 || il == n_layers - 1) {
                float mn = 1e30, mx = -1e30, s = 0;
                for (size_t i = 0; i < (size_t)d * T; i++) {
                    if (hidden[i] < mn)
                        mn = hidden[i];
                    if (hidden[i] > mx)
                        mx = hidden[i];
                    s += hidden[i];
                }
                fprintf(stderr, "  layer %d/%d: min=%.4f max=%.4f mean=%.6f first_4=[%.4f,%.4f,%.4f,%.4f]\n", il + 1,
                        n_layers, mn, mx, s / (d * T), hidden[0], hidden[1], hidden[2], hidden[3]);
            }
        }
    }

    // PLUS variant: concat captured cat_layers + final into a wider tensor.
    // Layout per frame: [cat_layer_0[d], cat_layer_1[d], ..., final[d]] →
    // total feature dim = (n_cat + 1) * d. Frame-major so the projector's
    // existing per-frame input stride works unchanged.
    if (do_cat_concat) {
        const int n_cat = (int)cat_layer_outputs.size();
        const int wide_d = (n_cat + 1) * d;
        const int expect_d = (int)ctx->model.hparams.proj_encoder_hidden_size;
        if (wide_d != expect_d) {
            fprintf(stderr,
                    "granite_speech: cat_layers width mismatch — cat=%d * d=%d + final=%d → %d, but "
                    "proj.encoder_hidden_size = %d\n",
                    n_cat, d, d, wide_d, expect_d);
        }
        std::vector<float> wide((size_t)wide_d * T);
        for (int t = 0; t < T; t++) {
            float* dst = wide.data() + (size_t)t * wide_d;
            for (int k = 0; k < n_cat; k++) {
                if (cat_layer_outputs[k].empty())
                    continue;
                std::memcpy(dst + (size_t)k * d, cat_layer_outputs[k].data() + (size_t)t * d,
                            (size_t)d * sizeof(float));
            }
            std::memcpy(dst + (size_t)n_cat * d, hidden.data() + (size_t)t * d, (size_t)d * sizeof(float));
        }
        size_t wide_total = (size_t)T * wide_d;
        float* result = (float*)malloc(wide_total * sizeof(float));
        std::memcpy(result, wide.data(), wide_total * sizeof(float));
        if (ctx->params.verbosity >= 1)
            fprintf(stderr, "  encoder: PLUS concat output (%d, %d)\n", T_mel, wide_d);
        if (out_N)
            *out_N = T_mel;
        if (out_dim)
            *out_dim = wide_d;
        return result;
    }

    size_t total = (size_t)T * d;
    float* result = (float*)malloc(total * sizeof(float));
    std::memcpy(result, hidden.data(), total * sizeof(float));

    if (ctx->params.verbosity >= 2) {
        float mn = 1e30f, mx = -1e30f, sum = 0;
        for (size_t i = 0; i < total; i++) {
            if (result[i] < mn)
                mn = result[i];
            if (result[i] > mx)
                mx = result[i];
            sum += result[i];
        }
        fprintf(stderr, "  encoder output: (%d, %d) min=%.4f max=%.4f mean=%.6f\n", T_mel, d, mn, mx, sum / total);
        fprintf(stderr, "  encoder[0][:4] = %.4f %.4f %.4f %.4f\n", result[0], result[1], result[2], result[3]);
    }

    if (out_N)
        *out_N = T_mel;
    if (out_dim)
        *out_dim = d;
    return result;
}

// ===========================================================================
// Q-Former projector (2 layers: self-attn + cross-attn + FFN per layer)
// ===========================================================================

// `windows` windows of enc_len frames, which do not see each other: the input is [enc_d, enc_len * windows], the output [llm_d,
// n_query * windows].
static ggml_cgraph* granite_build_projector(granite_speech_context* ctx, int enc_len, int windows) {
    const auto& m = ctx->model;
    const auto& hp = m.hparams;
    const int d = (int)hp.proj_d_model;                 // 1024 (queries / K-V output dim)
    const int enc_d = (int)hp.proj_encoder_hidden_size; // 1024 (base) / 2048 (plus, cat-layers)
    const int n_heads = (int)hp.proj_n_heads;           // 16
    const int hd = d / n_heads;                         // 64
    const int n_layers = (int)hp.proj_n_layers;
    const float attn_scale = 1.0f / std::sqrt((float)hd);

    // Query tokens: (1, n_query=3, 1024)
    int n_query = (int)m.projector.query->ne[1]; // 3

    ggml_init_params ip = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 4096, false);

    // Encoder output as input
    ggml_tensor* enc = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, enc_d, (int64_t)enc_len * windows);
    ggml_set_name(enc, "proj_enc_input");
    ggml_set_input(enc);

    // Learned query tokens: extract from (1, n_query, d) → (d, n_query)
    ggml_tensor* query = ggml_reshape_2d(ctx0, m.projector.query, d, n_query);

    // Apply input LayerNorm to query embeddings (NOT encoder features)
    // This matches HF BLIP-2 QFormer: self.layernorm(query_embeds)
    ggml_tensor* cur = query; // (d, n_query)
    if (m.projector.ln_w) {
        cur = ggml_norm(ctx0, cur, 1e-12f);
        cur = ggml_mul(ctx0, cur, m.projector.ln_w);
        if (m.projector.ln_b)
            cur = ggml_add(ctx0, cur, m.projector.ln_b);
    }

    for (int il = 0; il < n_layers; il++) {
        const auto& b = m.projector.blocks[il];

        // --- Self-attention among query tokens ---
        {
            const int same = (int)cur->ne[1] / n_query; // windows
            ggml_tensor* Q = ggml_mul_mat(ctx0, b.sa_q_w, cur);
            if (b.sa_q_b)
                Q = ggml_add(ctx0, Q, b.sa_q_b);
            ggml_tensor* K = ggml_mul_mat(ctx0, b.sa_k_w, cur);
            if (b.sa_k_b)
                K = ggml_add(ctx0, K, b.sa_k_b);
            ggml_tensor* V = ggml_mul_mat(ctx0, b.sa_v_w, cur);
            if (b.sa_v_b)
                V = ggml_add(ctx0, V, b.sa_v_b);

            Q = ggml_reshape_4d(ctx0, Q, hd, n_heads, n_query, same);
            K = ggml_reshape_4d(ctx0, K, hd, n_heads, n_query, same);
            V = ggml_reshape_4d(ctx0, V, hd, n_heads, n_query, same);
            Q = ggml_permute(ctx0, Q, 0, 2, 1, 3);
            K = ggml_permute(ctx0, K, 0, 2, 1, 3);
            V = ggml_permute(ctx0, V, 0, 2, 1, 3);

            ggml_tensor* sa = ggml_flash_attn_ext(ctx0, Q, K, V, nullptr, attn_scale, 0.0f, 0.0f);
            sa = ggml_reshape_2d(ctx0, sa, d, n_query * same);
            sa = ggml_mul_mat(ctx0, b.sa_out_w, sa);
            if (b.sa_out_b)
                sa = ggml_add(ctx0, sa, b.sa_out_b);

            cur = ggml_add(ctx0, cur, sa);
            // LayerNorm
            if (b.sa_norm_w) {
                cur = ggml_norm(ctx0, cur, 1e-12f);
                cur = ggml_mul(ctx0, cur, b.sa_norm_w);
                if (b.sa_norm_b)
                    cur = ggml_add(ctx0, cur, b.sa_norm_b);
            }
        }

        // --- Cross-attention: queries attend to encoder output ---
        // Up to the first one the queries are the same for every window.
        if (il == 0)
            cur =
                ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, cur, d, n_query, windows, 1), d, (int64_t)n_query * windows);
        {
            ggml_tensor* Q = ggml_mul_mat(ctx0, b.ca_q_w, cur);
            if (b.ca_q_b)
                Q = ggml_add(ctx0, Q, b.ca_q_b);
            ggml_tensor* K = ggml_mul_mat(ctx0, b.ca_k_w, enc);
            if (b.ca_k_b)
                K = ggml_add(ctx0, K, b.ca_k_b);
            ggml_tensor* V = ggml_mul_mat(ctx0, b.ca_v_w, enc);
            if (b.ca_v_b)
                V = ggml_add(ctx0, V, b.ca_v_b);

            Q = ggml_reshape_4d(ctx0, Q, hd, n_heads, n_query, windows);
            K = ggml_reshape_4d(ctx0, K, hd, n_heads, enc_len, windows);
            V = ggml_reshape_4d(ctx0, V, hd, n_heads, enc_len, windows);
            Q = ggml_permute(ctx0, Q, 0, 2, 1, 3);
            K = ggml_permute(ctx0, K, 0, 2, 1, 3);
            V = ggml_permute(ctx0, V, 0, 2, 1, 3);

            ggml_tensor* ca = ggml_flash_attn_ext(ctx0, Q, K, V, nullptr, attn_scale, 0.0f, 0.0f);
            ca = ggml_reshape_2d(ctx0, ca, d, (int64_t)n_query * windows);
            ca = ggml_mul_mat(ctx0, b.ca_out_w, ca);
            if (b.ca_out_b)
                ca = ggml_add(ctx0, ca, b.ca_out_b);

            cur = ggml_add(ctx0, cur, ca);
            if (b.ca_norm_w) {
                cur = ggml_norm(ctx0, cur, 1e-12f);
                cur = ggml_mul(ctx0, cur, b.ca_norm_w);
                if (b.ca_norm_b)
                    cur = ggml_add(ctx0, cur, b.ca_norm_b);
            }
        }

        // --- FFN ---
        {
            ggml_tensor* x = ggml_mul_mat(ctx0, b.ffn_up_w, cur);
            if (b.ffn_up_b)
                x = ggml_add(ctx0, x, b.ffn_up_b);
            x = ggml_gelu_erf(ctx0, x);
            x = ggml_mul_mat(ctx0, b.ffn_down_w, x);
            if (b.ffn_down_b)
                x = ggml_add(ctx0, x, b.ffn_down_b);

            cur = ggml_add(ctx0, cur, x);
            if (b.ffn_norm_w) {
                cur = ggml_norm(ctx0, cur, 1e-12f);
                cur = ggml_mul(ctx0, cur, b.ffn_norm_w);
                if (b.ffn_norm_b)
                    cur = ggml_add(ctx0, cur, b.ffn_norm_b);
            }
        }
    }

    // Final linear projection: (1024 → 2048)
    cur = ggml_mul_mat(ctx0, m.projector.linear_w, cur);
    if (m.projector.linear_b)
        cur = ggml_add(ctx0, cur, m.projector.linear_b);

    ggml_set_name(cur, "proj_output");
    ggml_build_forward_expand(gf, cur);
    ggml_free(ctx0);
    return gf;
}

extern "C" float* granite_speech_run_projector(struct granite_speech_context* ctx, const float* enc_out, int enc_len,
                                               int enc_dim, int* out_N, int* out_dim) {
    // Plus variant supplies a wider (concat) encoder output. Accept either
    // proj_d_model (base / 4.1) or proj_encoder_hidden_size (plus = 2048).
    if (!ctx || !enc_out)
        return nullptr;
    const int expect_d = (int)ctx->model.hparams.proj_encoder_hidden_size;
    if (enc_dim != expect_d) {
        fprintf(stderr, "granite_speech: projector expected enc_dim=%d, got %d\n", expect_d, enc_dim);
        return nullptr;
    }
    granite_bench_stage _b("run_projector");
    const int d = enc_dim;                                          // 1024 (base) or 2048 (plus)
    const int llm_d = (int)ctx->model.hparams.llm_d_model;          // 2048
    const int window_size = (int)ctx->model.hparams.window_size;    // 15
    const int downsample = (int)ctx->model.hparams.downsample_rate; // 5
    const int n_query = window_size / downsample;                   // 3
    const int nblocks = (enc_len + window_size - 1) / window_size;  // ceil
    const int total_tokens = nblocks * n_query;

    if (ctx->params.verbosity >= 2)
        fprintf(stderr, "  projector: enc_len=%d window=%d nblocks=%d n_query=%d total_tokens=%d\n", enc_len,
                window_size, nblocks, n_query, total_tokens);

    // Pad encoder output to multiple of window_size
    int padded_len = nblocks * window_size;
    std::vector<float> padded((size_t)padded_len * d, 0.0f);
    std::memcpy(padded.data(), enc_out, (size_t)enc_len * d * sizeof(float));

    // Run the Q-Former, many windows per graph
    std::vector<float> all_proj((size_t)total_tokens * llm_d);

    for (int blk = 0, windows; blk < nblocks; blk += windows) {
        windows = std::min(core_qformer::windows_per_graph(), nblocks - blk);
        ggml_cgraph* gf = granite_build_projector(ctx, window_size, windows);
        ggml_backend_sched_reset(ctx->sched);
        if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
            return nullptr;

        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "proj_enc_input"),
                                padded.data() + (size_t)blk * window_size * d, 0,
                                (size_t)windows * window_size * d * sizeof(float));

        if (core_sched_prof::compute(ctx->sched, gf, "granite-speech") != GGML_STATUS_SUCCESS)
            return nullptr;

        ggml_tensor* out = ggml_graph_get_tensor(gf, "proj_output");
        ggml_backend_tensor_get(out, all_proj.data() + (size_t)blk * n_query * llm_d, 0,
                                (size_t)windows * n_query * llm_d * sizeof(float));
    }

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "  projector: %d windows × %d queries = %d audio tokens (dim=%d)\n", nblocks, n_query,
                total_tokens, llm_d);

    if (ctx->params.verbosity >= 2) {
        float mn = 1e30f, mx = -1e30f, s = 0;
        for (size_t i = 0; i < all_proj.size(); i++) {
            if (all_proj[i] < mn)
                mn = all_proj[i];
            if (all_proj[i] > mx)
                mx = all_proj[i];
            s += all_proj[i];
        }
        fprintf(stderr, "  projector out: min=%.6f max=%.6f mean=%.6f first_4=[%.6f,%.6f,%.6f,%.6f]\n", mn, mx,
                s / all_proj.size(), all_proj[0], all_proj[1], all_proj[2], all_proj[3]);
    }

    float* result = (float*)malloc(all_proj.size() * sizeof(float));
    std::memcpy(result, all_proj.data(), all_proj.size() * sizeof(float));
    if (out_N)
        *out_N = total_tokens;
    if (out_dim)
        *out_dim = llm_d;
    return result;
}

extern "C" bool granite_speech_kv_init(struct granite_speech_context* ctx, int max_ctx) {
    if (!ctx || max_ctx <= 0)
        return false;
    // Idempotent: same per-chunk re-init pattern as voxtral4b (issue
    // #54). Without this guard, the per-transcribe call in
    // crispasr_backend_granite leaks the entire KV backend buffer
    // every chunk.
    if (ctx->kv_k)
        return true;
    const auto& hp = ctx->model.hparams;
    const int hd = (int)hp.llm_head_dim;
    const int n_kv = (int)hp.llm_n_kv_heads;
    const int nl = (int)hp.llm_n_layers;

    ggml_init_params ip = {2 * ggml_tensor_overhead(), nullptr, true};
    ctx->kv_ctx = ggml_init(ip);
    // PLAN #60e + #69e: per-half KV dtype. CRISPASR_KV_QUANT sets both,
    // CRISPASR_KV_QUANT_{K,V} override per half. Default f16/f16.
    const auto kv_pair = core_attn::kv_dtype_pair_from_env("granite_speech");
    ctx->kv_k = ggml_new_tensor_4d(ctx->kv_ctx, kv_pair.k, hd, max_ctx, n_kv, nl);
    ctx->kv_v = ggml_new_tensor_4d(ctx->kv_ctx, kv_pair.v, hd, max_ctx, n_kv, nl);
    // Size the backend buffer from actual ggml_nbytes (was hardcoded F16
    // byte count, which over-allocated for quant types).
    const size_t k_size = ggml_nbytes(ctx->kv_k);
    const size_t v_size = ggml_nbytes(ctx->kv_v);
    // PLAN #69b: optional KV-on-CPU spill for long-context / tight-VRAM users.
    ggml_backend_t kv_backend = core_attn::kv_backend_from_env(ctx->backend, ctx->backend_cpu, "granite_speech");
    ctx->kv_buf = ggml_backend_alloc_buffer(kv_backend, k_size + v_size);
    char* base = (char*)ggml_backend_buffer_get_base(ctx->kv_buf);
    ggml_backend_tensor_alloc(ctx->kv_buf, ctx->kv_k, base);
    ggml_backend_tensor_alloc(ctx->kv_buf, ctx->kv_v, base + k_size);

    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "granite_speech: kv cache %.0f MiB k=%s v=%s (on %s)\n", (k_size + v_size) / 1048576.0,
                ggml_type_name(kv_pair.k), ggml_type_name(kv_pair.v), kv_backend == ctx->backend_cpu ? "cpu" : "gpu");
    return true;
}

extern "C" void granite_speech_kv_reset(struct granite_speech_context* ctx) {
    if (ctx && ctx->kv_buf)
        ggml_backend_buffer_clear(ctx->kv_buf, 0);
}

extern "C" int granite_speech_kv_tensors(struct granite_speech_context* ctx, struct ggml_tensor** out, int cap) {
    if (!ctx || !ctx->kv_k)
        return 0;
    if (cap >= 2) {
        out[0] = ctx->kv_k;
        out[1] = ctx->kv_v;
    }
    return 2;
}

// ===========================================================================
// Granite LLM graph (40 layers, GQA 16/4, μP multipliers)
// ===========================================================================

static ggml_cgraph* granite_build_llm_kv(granite_speech_context* ctx, int n_past, int n_tokens) {
    const auto& m = ctx->model;
    const auto& hp = m.hparams;
    const int d = (int)hp.llm_d_model; // 2048
    const int n_layers = (int)hp.llm_n_layers;

    ggml_init_params ip = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 16384, false);

    ggml_tensor* embeds = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d, n_tokens);
    ggml_set_name(embeds, "inputs_embeds");
    ggml_set_input(embeds);

    ggml_tensor* positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    ggml_tensor* causal_mask = nullptr;
    if (n_tokens > 1) {
        causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_past + n_tokens, n_tokens);
        ggml_set_name(causal_mask, "causal_mask");
        ggml_set_input(causal_mask);
    }

    core_granite_llm::Hparams llm_hp = {};
    llm_hp.n_layers = n_layers;
    llm_hp.d_model = d;
    llm_hp.n_heads = (int)hp.llm_n_heads;
    llm_hp.n_kv_heads = (int)hp.llm_n_kv_heads;
    llm_hp.head_dim = (int)hp.llm_head_dim;
    llm_hp.rms_eps = hp.llm_rms_eps;
    llm_hp.rope_theta = hp.llm_rope_theta;
    llm_hp.rope = hp.llm_rope;
    llm_hp.embedding_multiplier = hp.embedding_multiplier;
    llm_hp.attention_multiplier = hp.attention_multiplier;
    llm_hp.residual_multiplier = hp.residual_multiplier;

    std::vector<core_granite_llm::LayerWeights> blocks(n_layers);
    for (int il = 0; il < n_layers; il++) {
        const auto& b = m.llm.blocks[il];
        blocks[il] = {b.attn_norm_w, b.attn_q_w,   b.attn_k_w, b.attn_v_w,  b.attn_out_w,
                      b.ffn_norm_w,  b.ffn_gate_w, b.ffn_up_w, b.ffn_down_w};
    }

    ggml_tensor* cur = core_granite_llm::build_decoder(ctx0, gf, embeds, positions, causal_mask, ctx->kv_k, ctx->kv_v,
                                                       n_past, blocks, m.llm.output_norm_w, llm_hp, /*is_causal*/ true);

    // LM head (separate, not tied) with μP logits scaling
    if (n_tokens > 1) {
        cur = ggml_view_1d(ctx0, cur, d, (size_t)(n_tokens - 1) * d * sizeof(float));
        cur = ggml_reshape_2d(ctx0, cur, d, 1);
    }
    cur = ggml_mul_mat(ctx0, m.llm.output_w, cur);
    cur = ggml_scale(ctx0, cur, 1.0f / hp.logits_scaling); // μP logits scaling

    ggml_set_name(cur, "logits");
    ggml_build_forward_expand(gf, cur);
    if (ctx->stable_q8_sgemm)
        core_granite_q8::mark_stable_q8_matmuls(gf);
    ggml_free(ctx0);
    return gf;
}

// Forward decl for the bucketed decode path (defined below).
static float* granite_run_bucket_decode(granite_speech_context* ctx, const float* input_embed, int n_past,
                                        int bucket_len);

extern "C" float* granite_speech_run_llm_kv(struct granite_speech_context* ctx, const float* inputs_embeds,
                                            int n_tokens, int n_past, int* out_n_tokens, int* out_vocab_size) {
    if (!ctx || !inputs_embeds || n_tokens <= 0)
        return nullptr;
    const auto& hp = ctx->model.hparams;
    const int d = (int)hp.llm_d_model;
    const int vocab = (int)hp.llm_vocab_size;

    // Single-token decode with a configured bucket reuses the cached graph
    // (CUDA-graph capture). Prefill and no-bucket fall through to the rebuild path.
    if (n_tokens == 1 && ctx->dec_bucket_len > 0 && n_past < ctx->dec_bucket_len) {
        float* r = granite_run_bucket_decode(ctx, inputs_embeds, n_past, ctx->dec_bucket_len);
        if (r) {
            if (out_n_tokens)
                *out_n_tokens = 1;
            if (out_vocab_size)
                *out_vocab_size = vocab;
            return r;
        }
        // fall through to legacy path on failure
    }

    std::vector<int32_t> positions(n_tokens);
    for (int i = 0; i < n_tokens; i++)
        positions[i] = n_past + i;

    std::vector<ggml_fp16_t> mask;
    if (n_tokens > 1) {
        int Lk = n_past + n_tokens;
        mask.resize((size_t)n_tokens * Lk, ggml_fp32_to_fp16(0.0f));
        ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
        for (int q = 0; q < n_tokens; q++)
            for (int k = 0; k < Lk; k++)
                if (k > n_past + q)
                    mask[(size_t)q * Lk + k] = neg_inf;
    }

    ggml_cgraph* gf = granite_build_llm_kv(ctx, n_past, n_tokens);
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
        return nullptr;

    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "inputs_embeds"), inputs_embeds, 0,
                            (size_t)d * n_tokens * sizeof(float));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "positions"), positions.data(), 0,
                            positions.size() * sizeof(int32_t));
    if (n_tokens > 1)
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "causal_mask"), mask.data(), 0,
                                mask.size() * sizeof(ggml_fp16_t));

    if (core_sched_prof::compute(ctx->sched, gf, "granite-speech") != GGML_STATUS_SUCCESS)
        return nullptr;

    // Debug: dump per-layer values during prefill
    if (ctx->params.verbosity >= 2 && n_tokens > 1) {
        auto dump = [&](const char* name) {
            ggml_tensor* t = ggml_graph_get_tensor(gf, name);
            if (!t)
                return;
            float buf[8];
            ggml_backend_tensor_get(t, buf, 0, 4 * sizeof(float));
            float buf2[4];
            size_t last_off = (size_t)(n_tokens - 1) * d * sizeof(float);
            ggml_backend_tensor_get(t, buf2, last_off, 4 * sizeof(float));
            fprintf(stderr, "  %s: [0,:4]=[%.4f,%.4f,%.4f,%.4f] [-1,:4]=[%.4f,%.4f,%.4f,%.4f]\n", name, buf[0], buf[1],
                    buf[2], buf[3], buf2[0], buf2[1], buf2[2], buf2[3]);
        };
        dump("emb_scaled");

        // Q/K before/after RoPE for layer 0
        // Q shape: (hd, n_q, n_tokens) = (128, 16, 89) in ggml
        // To read head 0, pos 0: offset 0, 4 floats
        // To read head 0, pos 88: offset = 88 * hd * n_q * sizeof(float)? No...
        // ggml layout: ne[0]=hd=128, ne[1]=n_q=16, ne[2]=n_tokens=89
        // element [d, head, tok] = data[tok * n_q * hd + head * hd + d]
        // head 0, tok 0: offset=0
        // head 0, tok 88: offset = 88 * 16 * 128 * sizeof(float)
        {
            const int hd_loc = (int)hp.llm_head_dim;
            const int n_q_loc = (int)hp.llm_n_heads;
            auto dump_qk = [&](const char* name) {
                ggml_tensor* t = ggml_graph_get_tensor(gf, name);
                if (!t)
                    return;
                float buf0[4], buf88[4];
                // head0, pos0
                ggml_backend_tensor_get(t, buf0, 0, 4 * sizeof(float));
                // head0, pos 88
                size_t off88 = (size_t)(n_tokens - 1) * n_q_loc * hd_loc * sizeof(float);
                ggml_backend_tensor_get(t, buf88, off88, 4 * sizeof(float));
                fprintf(stderr, "  %s [h0,p0,:4]=[%.4f,%.4f,%.4f,%.4f] [h0,p88,:4]=[%.4f,%.4f,%.4f,%.4f]\n", name,
                        buf0[0], buf0[1], buf0[2], buf0[3], buf88[0], buf88[1], buf88[2], buf88[3]);
            };
            dump_qk("L0_Q_pre");
            dump_qk("L0_Q_post");
            dump_qk("L0_K_pre");
            dump_qk("L0_K_post");
        }

        dump("layer_0");
        dump("layer_1");
        dump("layer_19");
        dump("layer_38");
        dump("layer_39");
    }

    ggml_tensor* logits_t = ggml_graph_get_tensor(gf, "logits");
    float* result = (float*)malloc((size_t)vocab * sizeof(float));
    ggml_backend_tensor_get(logits_t, result, 0, (size_t)vocab * sizeof(float));
    if (out_n_tokens)
        *out_n_tokens = 1;
    if (out_vocab_size)
        *out_vocab_size = vocab;
    return result;
}

// Decide once whether the bucket decode uses the raw-gallocr allocate-once path
// (no per-step sched reset+alloc) instead of the sched. Enabled when the whole
// decode graph runs on a single GPU/CPU backend that has no CUDA-graph capture:
//   - not CUDA/HIP (those want the sched so ggml-cuda capture engages)
//   - no CPU layer split (CRISPASR_N_GPU_LAYERS) — a split graph spans two
//     backends and must go through the sched.
// Override: CRISPASR_GRANITE_DEC_GALLOCR=0 forces the sched path, =1 forces the
// gallocr path (debug/bench).
static bool granite_dec_use_gallocr(granite_speech_context* ctx) {
    if (ctx->dec_use_gallocr >= 0)
        return ctx->dec_use_gallocr != 0;
    bool use = true;
    if (!ctx->backend) {
        use = false;
    } else {
        const char* name = ggml_backend_name(ctx->backend);
        const bool is_cuda = name && (std::strstr(name, "CUDA") || std::strstr(name, "ROCm") ||
                                      std::strstr(name, "HIP") || std::strstr(name, "MUSA"));
        // some weights on the CPU; a CPU backend with packed weights also has two buffers
        const bool split = ctx->model.buf_cpu != nullptr && !core_cpu_backend::is_cpu(ctx->backend);
        use = !is_cuda && !split;
    }
    if (const char* s = std::getenv("CRISPASR_GRANITE_DEC_GALLOCR"))
        use = (std::atoi(s) != 0);
    ctx->dec_use_gallocr = use ? 1 : 0;
    if (std::getenv("CRISPASR_GRANITE_DEC_PROFILE"))
        fprintf(stderr, "[granite dec-profile] backend=%s split=%d -> gallocr=%d\n",
                ctx->backend ? ggml_backend_name(ctx->backend) : "(null)", ctx->model.buf_cpu != nullptr ? 1 : 0, use);
    return use;
}

// Free the persistent decode allocators (on bucket change / teardown).
static void granite_free_dec_gallocs(granite_speech_context* ctx) {
    if (ctx->dec_galloc) {
        ggml_gallocr_free(ctx->dec_galloc);
        ctx->dec_galloc = nullptr;
    }
    if (ctx->argmax_galloc) {
        ggml_gallocr_free(ctx->argmax_galloc);
        ctx->argmax_galloc = nullptr;
    }
}

extern "C" void granite_speech_set_decode_bucket(struct granite_speech_context* ctx, int bucket_len) {
    if (!ctx)
        return;
    // A new bucket length invalidates the cached graph (different Lk).
    if (bucket_len != ctx->dec_bucket_len) {
        if (ctx->cached_dec_ctx) {
            ggml_free(ctx->cached_dec_ctx);
            ctx->cached_dec_ctx = nullptr;
            ctx->cached_dec_gf = nullptr;
            ctx->cached_argmax_gf = nullptr;
        }
        granite_free_dec_gallocs(ctx); // allocators are tied to the freed graphs
        ctx->cached_dec_bucket = 0;
    }
    ctx->dec_bucket_len = bucket_len;
}

// Bucketed single-token decode: pin the KV read extent so graph topology is
// constant across steps, enabling CUDA-graph capture. See PERFORMANCE.md.
static ggml_cgraph* granite_build_bucket_decode(granite_speech_context* ctx, int bucket_len) {
    if (ctx->cached_dec_gf && ctx->cached_dec_bucket == bucket_len)
        return ctx->cached_dec_gf;

    // Free a previous cached graph built for a different bucket. The argmax
    // graph lives in the same arena, so it dies too; drop both allocators.
    if (ctx->cached_dec_ctx) {
        ggml_free(ctx->cached_dec_ctx);
        ctx->cached_dec_ctx = nullptr;
        ctx->cached_dec_gf = nullptr;
        ctx->cached_argmax_gf = nullptr;
        ctx->cached_dec_meta.assign(ctx->cached_dec_meta.size(), 0);
        granite_free_dec_gallocs(ctx);
    }

    const auto& m = ctx->model;
    const auto& hp = m.hparams;
    const int d = (int)hp.llm_d_model;
    const int n_layers = (int)hp.llm_n_layers;

    // Persistent arena for the graph's tensor metadata (must outlive all steps
    // that reuse the cached graph). Sized like compute_meta.
    ctx->cached_dec_meta.assign(ggml_tensor_overhead() * 16384 + ggml_graph_overhead_custom(16384, false), 0);
    ggml_init_params ip = {ctx->cached_dec_meta.size(), ctx->cached_dec_meta.data(), true};
    ctx->cached_dec_ctx = ggml_init(ip);
    ggml_context* ctx0 = ctx->cached_dec_ctx;
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 16384, false);

    // Single-token decode: T = 1.
    ggml_tensor* embeds = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d, 1);
    ggml_set_name(embeds, "inputs_embeds");
    ggml_set_input(embeds);

    ggml_tensor* positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    // Fixed-extent mask: (bucket_len, 1). Contents updated each step.
    ggml_tensor* causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, bucket_len, 1);
    ggml_set_name(causal_mask, "causal_mask");
    ggml_set_input(causal_mask);

    core_granite_llm::Hparams llm_hp = {};
    llm_hp.n_layers = n_layers;
    llm_hp.d_model = d;
    llm_hp.n_heads = (int)hp.llm_n_heads;
    llm_hp.n_kv_heads = (int)hp.llm_n_kv_heads;
    llm_hp.head_dim = (int)hp.llm_head_dim;
    llm_hp.rms_eps = hp.llm_rms_eps;
    llm_hp.rope_theta = hp.llm_rope_theta;
    llm_hp.rope = hp.llm_rope;
    llm_hp.embedding_multiplier = hp.embedding_multiplier;
    llm_hp.attention_multiplier = hp.attention_multiplier;
    llm_hp.residual_multiplier = hp.residual_multiplier;

    std::vector<core_granite_llm::LayerWeights> blocks(n_layers);
    for (int il = 0; il < n_layers; il++) {
        const auto& b = m.llm.blocks[il];
        blocks[il] = {b.attn_norm_w, b.attn_q_w,   b.attn_k_w, b.attn_v_w,  b.attn_out_w,
                      b.ffn_norm_w,  b.ffn_gate_w, b.ffn_up_w, b.ffn_down_w};
    }

    // fixed_kv_len pins the KV read extent; kv_indices routes the write via
    // set_rows with a runtime row index, keeping topology shape-stable.
    ggml_tensor* cur = core_granite_llm::build_decoder(ctx0, gf, embeds, positions, causal_mask, ctx->kv_k, ctx->kv_v,
                                                       /*n_past=*/0, blocks, m.llm.output_norm_w, llm_hp,
                                                       /*is_causal=*/true,
                                                       /*fixed_kv_len=*/bucket_len,
                                                       /*kv_indices=*/positions);

    cur = ggml_mul_mat(ctx0, m.llm.output_w, cur);
    cur = ggml_scale(ctx0, cur, 1.0f / hp.logits_scaling);
    ggml_set_name(cur, "logits");
    ggml_build_forward_expand(gf, cur);
    if (ctx->stable_q8_sgemm)
        core_granite_q8::mark_stable_q8_matmuls(gf);

    ctx->cached_dec_gf = gf;
    ctx->cached_dec_bucket = bucket_len;
    return gf;
}

// One bucketed single-token decode step. Reuses the cached graph; returns
// malloc'd (vocab,) logits to match the run_llm_kv contract.
static float* granite_run_bucket_decode(granite_speech_context* ctx, const float* input_embed, int n_past,
                                        int bucket_len) {
    const auto& hp = ctx->model.hparams;
    const int d = (int)hp.llm_d_model;
    const int vocab = (int)hp.llm_vocab_size;

    // n_past indexes the set_rows KV write into a fixed [0, bucket_len) view;
    // out of range would corrupt the cache. Caller (run_llm_kv) already gates on
    // n_past < dec_bucket_len, but stay self-safe and fall back on misuse.
    if (n_past < 0 || n_past >= bucket_len)
        return nullptr;

    ggml_cgraph* gf = granite_build_bucket_decode(ctx, bucket_len);
    const bool use_ga = granite_dec_use_gallocr(ctx);
    if (use_ga) {
        // Raw-gallocr: allocate the shape-stable graph once, reuse every step.
        if (!ctx->dec_galloc) {
            ctx->dec_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
            if (!ctx->dec_galloc || !ggml_gallocr_alloc_graph(ctx->dec_galloc, gf)) {
                granite_free_dec_gallocs(ctx);
                return nullptr; // caller falls back to the legacy rebuild path
            }
        }
    } else {
        // Sched path (CUDA capture): reset+alloc every step. Subsequent steps
        // reuse the allocation.
        ggml_backend_sched_reset(ctx->sched);
        if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
            return nullptr;
    }

    // positions: the single new token's absolute position.
    int32_t pos = n_past;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "positions"), &pos, 0, sizeof(int32_t));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "inputs_embeds"), input_embed, 0, (size_t)d * sizeof(float));

    // Mask slots [n_past+1 .. bucket_len) to -inf (their KV rows are stale).
    ctx->dec_mask_buf.assign((size_t)bucket_len * sizeof(ggml_fp16_t), 0);
    ggml_fp16_t* pmask = (ggml_fp16_t*)ctx->dec_mask_buf.data();
    ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
    for (int k = 0; k < bucket_len; k++)
        pmask[k] = (k <= n_past) ? zero : neg_inf;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "causal_mask"), pmask, 0, ctx->dec_mask_buf.size());

    const ggml_status st = use_ga ? ggml_backend_graph_compute(ctx->backend, gf)
                                  : core_sched_prof::compute(ctx->sched, gf, "granite-speech");
    if (st != GGML_STATUS_SUCCESS)
        return nullptr;

    ggml_tensor* logits_t = ggml_graph_get_tensor(gf, "logits");
    float* result = (float*)malloc((size_t)vocab * sizeof(float));
    ggml_backend_tensor_get(logits_t, result, 0, (size_t)vocab * sizeof(float));
    return result;
}

// Bucketed decode graph with an appended ggml_argmax over the vocab logits.
// Greedy token selection uses strict-> (lowest index), matching
// core_greedy_decode::argmax and ggml's CUDA argmax kernel — bit-identical to
// the host path. "logits" is kept as a graph output for callers needing the
// full vocab (sampling / best-of-N).
static ggml_cgraph* granite_build_argmax_decode(granite_speech_context* ctx, int bucket_len) {
    if (ctx->cached_argmax_gf && ctx->cached_dec_bucket == bucket_len)
        return ctx->cached_argmax_gf;

    // Build on the base bucket graph's arena (it owns the metadata arena);
    // argmax adds one node.
    ggml_context* ctx0 = ctx->cached_dec_ctx;
    if (!ctx0 || !ctx->cached_dec_gf || ctx->cached_dec_bucket != bucket_len) {
        granite_build_bucket_decode(ctx, bucket_len);
        ctx0 = ctx->cached_dec_ctx;
    }

    // Fused-embed mode: fold the embed lookup into this graph when the token
    // embedding is non-quantized (capture-safe get_rows). k-quant embeddings
    // can't be captured (get_rows_cuda_kquant host-syncs), so those keep the
    // embed as a separate graph and pass a pre-computed F32 input.
    const auto& m = ctx->model;
    const bool fused_embed = m.llm.token_embd_w && !ggml_is_quantized(m.llm.token_embd_w->type);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 16384, false);
    // Rebuild the forward in its own cgraph (capture keys on cgraph->nodes[0],
    // so the argmax variant must not share the logits variant's cgraph).
    const auto& hp = m.hparams;
    const int d = (int)hp.llm_d_model;
    const int n_layers = (int)hp.llm_n_layers;

    ggml_tensor* embeds;
    if (fused_embed) {
        // input_ids (1 token) -> get_rows(token_embd_w) inline.
        ggml_tensor* ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_name(ids, "input_ids");
        ggml_set_input(ids);
        embeds = ggml_get_rows(ctx0, m.llm.token_embd_w, ids);
    } else {
        embeds = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d, 1);
        ggml_set_name(embeds, "inputs_embeds");
        ggml_set_input(embeds);
    }
    ggml_tensor* positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);
    ggml_tensor* causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, bucket_len, 1);
    ggml_set_name(causal_mask, "causal_mask");
    ggml_set_input(causal_mask);

    core_granite_llm::Hparams llm_hp = {};
    llm_hp.n_layers = n_layers;
    llm_hp.d_model = d;
    llm_hp.n_heads = (int)hp.llm_n_heads;
    llm_hp.n_kv_heads = (int)hp.llm_n_kv_heads;
    llm_hp.head_dim = (int)hp.llm_head_dim;
    llm_hp.rms_eps = hp.llm_rms_eps;
    llm_hp.rope_theta = hp.llm_rope_theta;
    llm_hp.rope = hp.llm_rope;
    llm_hp.embedding_multiplier = hp.embedding_multiplier;
    llm_hp.attention_multiplier = hp.attention_multiplier;
    llm_hp.residual_multiplier = hp.residual_multiplier;

    std::vector<core_granite_llm::LayerWeights> blocks(n_layers);
    for (int il = 0; il < n_layers; il++) {
        const auto& b = m.llm.blocks[il];
        blocks[il] = {b.attn_norm_w, b.attn_q_w,   b.attn_k_w, b.attn_v_w,  b.attn_out_w,
                      b.ffn_norm_w,  b.ffn_gate_w, b.ffn_up_w, b.ffn_down_w};
    }
    ggml_tensor* cur = core_granite_llm::build_decoder(ctx0, gf, embeds, positions, causal_mask, ctx->kv_k, ctx->kv_v,
                                                       /*n_past=*/0, blocks, m.llm.output_norm_w, llm_hp,
                                                       /*is_causal=*/true, /*fixed_kv_len=*/bucket_len,
                                                       /*kv_indices=*/positions);
    cur = ggml_mul_mat(ctx0, m.llm.output_w, cur);
    cur = ggml_scale(ctx0, cur, 1.0f / hp.logits_scaling);
    ggml_set_name(cur, "logits");

    ctx->dec_fused_embed = fused_embed;
    ggml_tensor* am = ggml_argmax(ctx0, cur);
    ggml_set_name(am, "argmax");
    ggml_build_forward_expand(gf, am);
    if (ctx->stable_q8_sgemm)
        core_granite_q8::mark_stable_q8_matmuls(gf);

    ctx->cached_argmax_gf = gf;
    return gf;
}

// One argmax-fused greedy decode step. Runs the forward + argmax and returns
// the chosen token id; *out_logit (optional) receives that token's logit.
// Returns -1 on failure.
static int granite_greedy_decode_step(granite_speech_context* ctx, int32_t token_id, const float* input_embed,
                                      int n_past, int bucket_len, float* out_logit) {
    // The new token's KV is written at row n_past via set_rows into a fixed
    // [0, bucket_len) view; n_past >= bucket_len would index past it (and past
    // the KV cache, which is allocated == max bucket). Refuse rather than
    // corrupt — callers stop at the bucket ceiling. See PERFORMANCE.md §210.
    if (n_past < 0 || n_past >= bucket_len)
        return -1;
    ggml_cgraph* gf = granite_build_argmax_decode(ctx, bucket_len);
    const bool use_ga = granite_dec_use_gallocr(ctx);
    const int64_t t_alloc0 = ggml_time_us();
    if (use_ga) {
        // Raw-gallocr (Metal/Vulkan/CPU): allocate the shape-stable argmax graph
        // once and reuse it every step — no per-step sched reset+alloc.
        if (!ctx->argmax_galloc) {
            ctx->argmax_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
            if (!ctx->argmax_galloc || !ggml_gallocr_alloc_graph(ctx->argmax_galloc, gf)) {
                granite_free_dec_gallocs(ctx);
                return -1;
            }
        }
    } else {
        // Sched path: reset+alloc every step. The documented sched reuse
        // shortcut (ggml-backend.h:285) breaks CUDA-graph capture here ("CUDA
        // error: invalid argument" mid-decode), and capture already removes the
        // dominant per-launch cost there.
        ggml_backend_sched_reset(ctx->sched);
        if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
            return -1;
    }
    ctx->dec_prof_alloc_us += ggml_time_us() - t_alloc0;

    const auto& hp = ctx->model.hparams;
    const int d = (int)hp.llm_d_model;
    int32_t pos = n_past;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "positions"), &pos, 0, sizeof(int32_t));
    if (ctx->dec_fused_embed) {
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "input_ids"), &token_id, 0, sizeof(int32_t));
    } else {
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "inputs_embeds"), input_embed, 0, (size_t)d * sizeof(float));
    }

    ctx->dec_mask_buf.assign((size_t)bucket_len * sizeof(ggml_fp16_t), 0);
    ggml_fp16_t* pmask = (ggml_fp16_t*)ctx->dec_mask_buf.data();
    ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
    for (int k = 0; k < bucket_len; k++)
        pmask[k] = (k <= n_past) ? zero : neg_inf;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "causal_mask"), pmask, 0, ctx->dec_mask_buf.size());

    const int64_t t_comp0 = ggml_time_us();
    const ggml_status st = use_ga ? ggml_backend_graph_compute(ctx->backend, gf)
                                  : core_sched_prof::compute(ctx->sched, gf, "granite-speech");
    ctx->dec_prof_compute_us += ggml_time_us() - t_comp0;
    if (st != GGML_STATUS_SUCCESS)
        return -1;

    int32_t token = -1;
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "argmax"), &token, 0, sizeof(int32_t));

    if (out_logit) {
        float lv = 0.0f;
        ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "logits"), &lv, (size_t)token * sizeof(float), sizeof(float));
        *out_logit = lv;
    }
    return (int)token;
}

extern "C" int32_t* granite_speech_greedy_decode(struct granite_speech_context* ctx, int32_t first_token,
                                                 int initial_n_past, int max_new_tokens, int eos_id, int* out_n) {
    if (!ctx || ctx->dec_bucket_len <= 0 || max_new_tokens <= 0) {
        if (out_n)
            *out_n = 0;
        return nullptr;
    }
    const int bucket = ctx->dec_bucket_len;
    // Build the graph up front so dec_fused_embed is resolved before the loop.
    granite_build_argmax_decode(ctx, bucket);

    std::vector<int32_t> tokens;
    tokens.reserve((size_t)max_new_tokens);
    tokens.push_back(first_token);

    // CRISPASR_GRANITE_DEC_PROFILE=1 → report decode-loop wall time + per-step
    // cost (isolates the decode path from the encoder; A/B the gallocr vs sched
    // path with CRISPASR_GRANITE_DEC_GALLOCR).
    const bool dec_profile = std::getenv("CRISPASR_GRANITE_DEC_PROFILE") != nullptr;
    const int64_t prof_t0 = dec_profile ? ggml_time_us() : 0;
    ctx->dec_prof_alloc_us = 0;
    ctx->dec_prof_compute_us = 0;

    int n_past = initial_n_past;
    // Stop at the bucket ceiling: the per-step KV write lands at row n_past in a
    // fixed [0, bucket) view, so n_past must stay < bucket. bucket <= the KV
    // cache capacity (both 4096), so this is also the hard context limit — the
    // legacy path runs out of cache at the same point. Without this guard a
    // long generation (e.g. --max-new-tokens that pushes prompt+gen past the
    // 4096 clamp) writes out of bounds.
    while ((int)tokens.size() < max_new_tokens && tokens.back() != eos_id && n_past < bucket) {
        int32_t last = tokens.back();
        float* emb = nullptr;
        if (!ctx->dec_fused_embed) {
            emb = granite_speech_embed_tokens(ctx, &last, 1);
            if (!emb)
                break;
        }
        int nx = granite_greedy_decode_step(ctx, last, emb, n_past, bucket, /*out_logit*/ nullptr);
        std::free(emb);
        if (nx < 0)
            break;
        n_past++;
        tokens.push_back((int32_t)nx);
    }

    if (dec_profile) {
        const int64_t dt = ggml_time_us() - prof_t0;
        const int steps = (int)tokens.size() - 1; // first_token came from prefill
        const double inv = steps > 0 ? 1.0 / steps : 0.0;
        fprintf(stderr,
                "[granite dec-profile] %d steps, %.1f ms total | alloc %.0f us/step, compute %.0f us/step "
                "(gallocr=%d)\n",
                steps, dt / 1000.0, ctx->dec_prof_alloc_us * inv, ctx->dec_prof_compute_us * inv,
                granite_dec_use_gallocr(ctx) ? 1 : 0);
    }

    int32_t* out = (int32_t*)malloc(tokens.size() * sizeof(int32_t));
    if (!out) {
        if (out_n)
            *out_n = 0;
        return nullptr;
    }
    memcpy(out, tokens.data(), tokens.size() * sizeof(int32_t));
    if (out_n)
        *out_n = (int)tokens.size();
    return out;
}

extern "C" float* granite_speech_embed_tokens(struct granite_speech_context* ctx, const int32_t* input_ids,
                                              int n_tokens) {
    if (!ctx || !input_ids || n_tokens <= 0)
        return nullptr;
    const int d = (int)ctx->model.hparams.llm_d_model;

    ggml_init_params ip = {ctx->compute_meta.size(), ctx->compute_meta.data(), true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 64, false);
    ggml_tensor* ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(ids, "input_ids");
    ggml_set_input(ids);
    ggml_tensor* out = ggml_get_rows(ctx0, ctx->model.llm.token_embd_w, ids);

    // NOTE: embedding_multiplier (μP) is NOT applied here — it's applied in
    // granite_build_llm_kv to ALL inputs (text + audio) uniformly, matching HF/mlx.

    ggml_set_name(out, "embeds");
    ggml_build_forward_expand(gf, out);
    ggml_free(ctx0);

    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf))
        return nullptr;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "input_ids"), input_ids, 0, (size_t)n_tokens * sizeof(int32_t));
    if (core_sched_prof::compute(ctx->sched, gf, "granite-speech") != GGML_STATUS_SUCCESS)
        return nullptr;
    ggml_tensor* emb = ggml_graph_get_tensor(gf, "embeds");
    float* result = (float*)malloc((size_t)n_tokens * d * sizeof(float));
    ggml_backend_tensor_get(emb, result, 0, (size_t)n_tokens * d * sizeof(float));
    return result;
}

extern "C" const char* granite_speech_token_text(struct granite_speech_context* ctx, int id) {
    if (!ctx || id < 0 || id >= (int)ctx->id_to_token.size())
        return "";
    return ctx->id_to_token[id].c_str();
}

extern "C" char* granite_speech_decode_tokens(struct granite_speech_context* ctx, const int32_t* ids, int n_ids) {
    if (!ctx || !ids || n_ids <= 0)
        return nullptr;
    std::string result = core_bpe::detokenize(ctx->id_to_token, ids, (size_t)n_ids);
    char* out = (char*)malloc(result.size() + 1);
    std::memcpy(out, result.c_str(), result.size() + 1);
    return out;
}

extern "C" char* granite_speech_transcribe(struct granite_speech_context*, const float*, int) {
    fprintf(stderr, "granite_speech: full transcribe not yet implemented\n");
    return nullptr;
}

// ---------------------------------------------------------------------------
// Control-token accessors
//
// Surface the audio placeholder / EOS / vocab size from hparams so the CLI
// adapter (crispasr_backend_granite.cpp) can stop hardcoding granite-4.0-1b
// specific constants. granite-3.x variants use a different tokenizer with
// their own ids — querying at runtime lets a single backend host all four
// model revisions with no per-version branching.
// ---------------------------------------------------------------------------

extern "C" int granite_speech_audio_token_id(struct granite_speech_context* ctx) {
    return ctx ? (int)ctx->model.hparams.audio_token_index : -1;
}

extern "C" int granite_speech_eos_token_id(struct granite_speech_context* ctx) {
    return ctx ? (int)ctx->model.hparams.eos_token_id : -1;
}

extern "C" int granite_speech_vocab_size(struct granite_speech_context* ctx) {
    return ctx ? (int)ctx->model.hparams.llm_vocab_size : -1;
}

extern "C" bool granite_speech_is_plus(struct granite_speech_context* ctx) {
    return ctx && !ctx->proj_cat_layers_parsed.empty();
}
